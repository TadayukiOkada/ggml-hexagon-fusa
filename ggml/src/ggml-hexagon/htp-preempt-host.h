#ifndef HTP_PREEMPT_HOST_H
#define HTP_PREEMPT_HOST_H

#include "htp/htp-arch.h"
#include "htp/htp-preempt.h"
#include "htp_iface.h"
#include "ggml-impl.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#ifndef GGML_HEXAGON_SERIES_ID
#define GGML_HEXAGON_SERIES_ID HTP_PREEMPT_SERIES_UNKNOWN
#endif
#ifndef GGML_HEXAGON_AUTOPREEMPT_ENABLED
#define GGML_HEXAGON_AUTOPREEMPT_ENABLED 0
#endif
#ifndef GGML_HEXAGON_AUTOPREEMPT_VERSION
#define GGML_HEXAGON_AUTOPREEMPT_VERSION HTP_PREEMPT_PROTO_VERSION
#endif

static_assert(GGML_HEXAGON_AUTOPREEMPT_VERSION == HTP_PREEMPT_PROTO_VERSION,
              "GGML_HEXAGON_AUTOPREEMPT_VERSION mismatch");

struct htp_preempt_host_state {
    bool     verified       = false;
    uint32_t requested_mode = HTP_PREEMPT_MODE_COOPERATIVE;
    uint32_t effective_mode = HTP_PREEMPT_MODE_COOPERATIVE;
    uint32_t reason         = HTP_PREEMPT_REASON_OK;
    std::atomic<uint32_t> generation{0};  // read by a monitor thread too
    uint32_t cap_mask       = 0;
    uint32_t state_flags    = 0;
    uint32_t registered_tids = 0;
};

// A FastRPC call that does not answer must not take the caller with it. The call runs on its own thread and
// writes to memory that it shares with nobody else; after the timeout it is left alone. One at a time.
struct htp_preempt_rpc {
    struct call {
        std::mutex              mtx;
        std::condition_variable cv;
        bool                    done = false;
        int                     rc   = AEE_EEXPIRED;
        uint32_t                words[HTP_PREEMPT_STATS_WORDS] = {};
    };
    std::shared_ptr<call> last;

    bool pending() const {
        if (!last) {
            return false;
        }
        std::lock_guard<std::mutex> lock(last->mtx);
        return !last->done;
    }

    template <typename F> int run(uint32_t timeout_ms, uint32_t * words, int n_words, F fn) {
        if (pending()) {
            return AEE_EEXPIRED;
        }
        try {
            auto c = std::make_shared<call>();
            last = c;
            std::thread([c, fn]() {
                uint32_t w[HTP_PREEMPT_STATS_WORDS] = {};
                const int rc = fn(w);
                std::lock_guard<std::mutex> lock(c->mtx);
                std::memcpy(c->words, w, sizeof(w));
                c->rc   = rc;
                c->done = true;
                c->cv.notify_all();
            }).detach();
            std::unique_lock<std::mutex> lock(c->mtx);
            if (!c->cv.wait_for(lock, std::chrono::milliseconds(timeout_ms), [&] { return c->done; })) {
                return AEE_EEXPIRED;
            }
            if (words) {
                std::memcpy(words, c->words, (size_t) n_words * sizeof(uint32_t));
            }
            return c->rc;
        } catch (const std::exception &) {
            last.reset();  // no thread was started
            return AEE_ENOMEMORY;
        }
    }

    int stats(remote_handle64 handle, uint32_t * words, uint32_t timeout_ms) {
        return run(timeout_ms, words, HTP_PREEMPT_STATS_WORDS, [handle](uint32_t * w) {
            return (int) htp_iface_preempt_stats(handle, HTP_PREEMPT_PROTO_VERSION, w, HTP_PREEMPT_STATS_WORDS);
        });
    }
};

// Per-fence-pool slot lifetime state shared by a fence buffer and any in-flight batch records referencing its
// slots. Keeps both slot recycling and backing rpcmem storage safe across delayed responses, event reuse,
// cross-session copy fences, and isolated session quarantine (without blocking healthy sessions).
struct htp_fence_pool_state {
    std::mutex              mtx;
    uint8_t *               data        = nullptr;
    uint32_t                slot_count  = 0;
    uint32_t                slot_size   = 0;
    uint32_t                slot_head   = 0;
    std::vector<uint32_t>   free_slots;
    std::vector<uint32_t>   slot_pins;
    std::vector<uint8_t>    slot_free_deferred;
    std::vector<uint8_t>    slot_quarantined;
    std::shared_ptr<void>   mem_owner;         // keeps underlying rpcmem block alive while any ref exists
    bool *                  mem_keep           = nullptr;
    std::atomic<uint32_t> * mem_quar_refs      = nullptr;
    bool                    mem_quar_bumped    = false;

    htp_fence_pool_state(uint8_t * base, uint32_t n_slots, uint32_t stride,
                         std::shared_ptr<void> owner, bool * keep_ptr, std::atomic<uint32_t> * quar_refs_ptr)
        : data(base), slot_count(n_slots), slot_size(stride), slot_head(0),
          slot_pins(n_slots, 0), slot_free_deferred(n_slots, 0), slot_quarantined(n_slots, 0),
          mem_owner(std::move(owner)), mem_keep(keep_ptr), mem_quar_refs(quar_refs_ptr) {
        free_slots.reserve(n_slots);
    }

    bool slot_index(const void * ptr, uint32_t & out) const {
        if (!ptr || !data || slot_size == 0) {
            return false;
        }
        const auto p = reinterpret_cast<uintptr_t>(ptr);
        const auto b = reinterpret_cast<uintptr_t>(data);
        const size_t span = (size_t) slot_count * slot_size;
        if (p < b || (size_t) (p - b) >= span || ((p - b) % slot_size) != 0) {
            return false;
        }
        out = (uint32_t) ((p - b) / slot_size);
        return true;
    }

    uint8_t * alloc_slot(uint32_t n_slots = 1) {
        std::lock_guard<std::mutex> lock(mtx);
        uint8_t * ptr = nullptr;
        if (n_slots == 1 && !free_slots.empty()) {
            uint32_t slot = free_slots.back();
            free_slots.pop_back();
            ptr = data + (size_t) slot * slot_size;
        } else if (slot_head + n_slots <= slot_count) {
            uint32_t slot = slot_head;
            slot_head += n_slots;
            ptr = data + (size_t) slot * slot_size;
        }
        if (ptr) {
            std::memset(ptr, 0, (size_t) n_slots * slot_size);
        }
        return ptr;
    }

    void free_slot(void * ptr, uint32_t n_slots = 1) {
        std::lock_guard<std::mutex> lock(mtx);
        uint32_t base_slot = 0;
        if (!slot_index(ptr, base_slot) || base_slot + n_slots > slot_count) {
            return;
        }
        for (uint32_t i = 0; i < n_slots; i++) {
            const uint32_t s = base_slot + i;
            if (slot_quarantined[s]) {
                continue;  // a lost DSP may still write this slot
            }
            if (slot_pins[s] > 0) {
                slot_free_deferred[s] = 1;  // recycle once all referencing batches retire
            } else {
                free_slots.push_back(s);
            }
        }
    }

    void pin_slot(const void * ptr) {
        std::lock_guard<std::mutex> lock(mtx);
        uint32_t s = 0;
        if (slot_index(ptr, s)) {
            slot_pins[s]++;
        }
    }

    void unpin_slot(const void * ptr, bool quarantine, bool pin_backing_mem = false) {
        std::lock_guard<std::mutex> lock(mtx);
        uint32_t s = 0;
        if (!slot_index(ptr, s)) {
            return;
        }
        if (quarantine) {
            slot_quarantined[s] = 1;
            if (pin_backing_mem) {
                if (mem_keep) {
                    *mem_keep = true;
                }
                if (mem_quar_refs && !mem_quar_bumped) {
                    mem_quar_bumped = true;
                    mem_quar_refs->fetch_add(1u, std::memory_order_acq_rel);
                }
            }
        }
        if (slot_pins[s] > 0) {
            slot_pins[s]--;
        }
        if (slot_pins[s] == 0 && slot_free_deferred[s] && !slot_quarantined[s]) {
            slot_free_deferred[s] = 0;
            free_slots.push_back(s);
        }
    }
};

// Failure and end state of a session (htp-preempt-session.h). Declared before the buffers of the session,
// which ask it in their destructors whether the DSP may still use them.
struct htp_session_guard {
    struct fence {
        uint64_t                              batch_seq;
        std::shared_ptr<htp_fence_pool_state> pool;
        htp_session_guard *                   owner_guard;  // non-null when referencing a foreign session's fence pool
        volatile uint32_t *                   slot;
        uint32_t                              seq;
        bool                                  is_writer;
    };
    struct sent_batch {
        uint64_t seq;
        uint32_t n_bufs;
        uint32_t n_tensors;
        uint32_t n_ops;
        int64_t  host_ns;               // only with a batch log
    };

    // Backends, buffers, events and communication contexts. The top bit closes the session to new ones, in one
    // step with the check that there are none.
    static constexpr uint32_t USERS_CLOSED = 1u << 31;
    std::atomic<uint32_t> users{0};
    bool enter() {
        uint32_t n = users.load();
        while ((n & USERS_CLOSED) == 0u) {
            if (users.compare_exchange_weak(n, n + 1)) {
                return true;
            }
        }
        return false;
    }
    bool close_if_unused() {
        uint32_t n = 0;
        return users.compare_exchange_strong(n, USERS_CLOSED) || n == USERS_CLOSED;
    }

    std::atomic<bool>     lost{false};  // no more batches or DSP calls, except one stop
    std::atomic<bool>     ended{false};
    bool                  stopped = false;  // the DSP confirmed that it owns nothing any more
    uint32_t              end_state = HTP_PREEMPT_END_RUNNING;

    std::mutex            mtx;          // failure and the results below, for a monitor thread
    htp_preempt_failure   failure = {};
    int32_t               stop_rc = 0;
    int32_t               queue_close_rc  = 0;
    int32_t               handle_close_rc = 0;
    std::atomic<uint32_t> unmap_errors{0};
    bool                  peer_quarantined = false;  // a session of the same mdev group
    bool                  stats_valid  = false;
    uint32_t              words[HTP_PREEMPT_STATS_WORDS] = {};
    std::atomic<uint64_t> sent{0};
    std::atomic<uint64_t> answered{0};
    bool                  sync_logged = false;

    std::mutex             fences_mtx;
    std::vector<fence>     assembled_fences; // fence refs (writers + readers) in the batch being built
    std::vector<fence>     fences;           // fence refs (writers + readers) in batches without an answer
    std::deque<sent_batch> open;        // the batches without an answer
    std::vector<std::pair<const volatile uint32_t *, uint32_t>> recoverable_drops;  // host-dropped events on a healthy session
    htp_preempt_rpc       rpc;
    htp_preempt_rpc       stopper;      // the stop and its confirmation, also when a call in rpc does not return
    std::mutex            monitor_mtx;  // state queries of a monitor thread against the close of the handle
    htp_preempt_rpc       monitor;

    FILE *                 log       = nullptr;  // GGML_HEXAGON_BATCH_LOG
    std::atomic<bool>      log_ok{true};
    std::atomic<uint64_t>  log_rows{0};

    bool keeps_memory() const { return lost && !stopped; }
};

// One user of a session while it is being created. keep() hands the count over to the finished object, which
// gives it back with users--.
struct htp_session_use {
    htp_session_guard * g;
    explicit htp_session_use(htp_session_guard & guard) : g(guard.enter() ? &guard : nullptr) {}
    ~htp_session_use() { if (g) g->users--; }
    htp_session_use(const htp_session_use &) = delete;
    htp_session_use & operator=(const htp_session_use &) = delete;
    explicit operator bool() const { return g != nullptr; }
    void keep() { g = nullptr; }
};

// In place of htp_iface_munmap() and fastrpc_munmap(): a stopped session has no mappings on the DSP.
static inline int htp_session_dsp_munmap(htp_session_guard & g, remote_handle64 handle, int fd) {
    return g.stopped ? AEE_SUCCESS : htp_iface_munmap(handle, fd);
}

static inline uint32_t htp_preempt_host_parse_env_or_abort() {
    const char * val = std::getenv("GGML_HEXAGON_AUTOPREEMPT");
    uint32_t mode = HTP_PREEMPT_MODE_COOPERATIVE;
    const char * err = nullptr;
    if (!htp_preempt_parse_env_str(val, &mode, &err)) {
        GGML_ABORT("ggml-hex: %s (GGML_HEXAGON_AUTOPREEMPT='%s')\n",
                   err ? err : "invalid value", val ? val : "");
    }
    if (mode == HTP_PREEMPT_MODE_FORCED && !GGML_HEXAGON_AUTOPREEMPT_ENABLED) {
        GGML_ABORT("ggml-hex: GGML_HEXAGON_AUTOPREEMPT=1 requested, but backend was built with GGML_HEXAGON_AUTOPREEMPT=OFF\n");
    }
    return mode;
}

static inline int htp_preempt_host_select_arch(uint32_t mode, const char * override_arch, int reported, int rc) {
    static constexpr int built[] = { GGML_HEXAGON_BUILT_ARCHS };
#ifdef GGML_HEXAGON_STUB
    if (override_arch) {
        reported = 0; // The stub simulates the selected architecture.
    }
#endif
    const int selected = htp_arch_select(built, sizeof(built) / sizeof(built[0]), override_arch, reported, rc);
    if (!selected) {
        GGML_LOG_ERROR("ggml-hex: cannot select a matching built skel (FastRPC v%d, rc=%d, GGML_HEXAGON_ARCH=%s)\n",
                       reported, rc, override_arch ? override_arch : "unset");
        if (mode == HTP_PREEMPT_MODE_FORCED) {
            GGML_ABORT("ggml-hex: GGML_HEXAGON_AUTOPREEMPT=1 requires a matching skel\n");
        }
    } else if (reported == 0) {
        GGML_LOG_INFO("ggml-hex: ARCH_VER unspecified, trying v%d subject to DSP verification\n", selected);
    }
    return selected;
}

static inline void htp_preempt_host_verify_build_id(remote_handle64 handle, const char * dev_name, int arch) {
    char skel_id[256] = {};
    int id_err = htp_iface_build_id(handle, skel_id, (int) sizeof(skel_id));
    if (id_err != AEE_SUCCESS || std::strcmp(skel_id, GGML_HEXAGON_BUILD_ID) != 0) {
        GGML_LOG_ERROR("ggml-hex: %s skel libggml-htp-v%d.so does not match libggml-hexagon.so: "
                       "skel='%s' expected='%s' (err=0x%08x)\n",
                       dev_name, arch, id_err == AEE_SUCCESS ? skel_id : "(none)",
                       GGML_HEXAGON_BUILD_ID, (unsigned) id_err);
        throw std::runtime_error("ggml-hex: host/skel build_id mismatch");
    }
    // All skels from one build share the ID. Check the actual target before
    // preempt_config, even if another skel was installed under this filename.
    uint32_t words[HTP_PREEMPT_STATS_WORDS] = {};
    const int rc = htp_iface_preempt_stats(handle, HTP_PREEMPT_PROTO_VERSION, words, HTP_PREEMPT_STATS_WORDS);
    const uint32_t target = (words[HTP_PREEMPT_STAT_BUILD_FLAGS] & HTP_PREEMPT_BUILD_ARCH_MASK) >>
                             HTP_PREEMPT_BUILD_ARCH_SHIFT;
    if (rc != AEE_SUCCESS || words[HTP_PREEMPT_STAT_PROTO_VERSION] != HTP_PREEMPT_PROTO_VERSION ||
        words[HTP_PREEMPT_STAT_SERIES] != GGML_HEXAGON_SERIES_ID || target != (uint32_t) arch) {
        GGML_LOG_ERROR("ggml-hex: %s cannot verify skel target (selected v%d, skel v%u, rc=%d)\n",
                       dev_name, arch, target, rc);
        throw std::runtime_error("ggml-hex: skel architecture verification failed");
    }
    GGML_LOG_INFO("ggml-hex: %s build %s (verified v%u)\n", dev_name, GGML_HEXAGON_BUILD_ID, target);
}

// The outputs of a method that returns an error do not get through FastRPC, so what the DSP refused is read
// here. Returns whether it confirms that nothing was left behind.
static inline bool htp_preempt_host_log_start_failure(remote_handle64 handle, const char * dev_name,
                                                      htp_preempt_rpc * rpc = nullptr, uint32_t timeout_ms = 2000) {
    uint32_t words[HTP_PREEMPT_STATS_WORDS] = {};
    int serr = rpc ? rpc->stats(handle, words, timeout_ms)
                   : (int) htp_iface_preempt_stats(handle, HTP_PREEMPT_PROTO_VERSION, words, HTP_PREEMPT_STATS_WORDS);
    if (serr == AEE_SUCCESS) {
        GGML_LOG_ERROR("ggml-hex: %s preempt_stats after the failure: series=%s req=%s eff=%s reason=%s(%u) "
                       "gen=%u flags=0x%x cap=0x%x api=0x%x first_err=0x%08x stage=%u\n",
                       dev_name, htp_preempt_series_str(words[HTP_PREEMPT_STAT_SERIES]),
                       htp_preempt_mode_str(words[HTP_PREEMPT_STAT_REQUESTED_MODE]),
                       htp_preempt_mode_str(words[HTP_PREEMPT_STAT_EFFECTIVE_MODE]),
                       htp_preempt_reason_str(words[HTP_PREEMPT_STAT_REASON]),
                       (unsigned) words[HTP_PREEMPT_STAT_REASON],
                       (unsigned) words[HTP_PREEMPT_STAT_GENERATION],
                       (unsigned) words[HTP_PREEMPT_STAT_STATE_FLAGS],
                       (unsigned) words[HTP_PREEMPT_STAT_CAP_MASK],
                       (unsigned) words[HTP_PREEMPT_STAT_API_MASK],
                       (unsigned) words[HTP_PREEMPT_STAT_FIRST_ERROR_CODE],
                       (unsigned) words[HTP_PREEMPT_STAT_FIRST_ERROR_STAGE]);
    }
    return serr == AEE_SUCCESS && (words[HTP_PREEMPT_STAT_STATE_FLAGS] & HTP_PREEMPT_FLAG_OWNERSHIP_MASK) == 0u;
}

static inline void htp_preempt_host_configure(remote_handle64 handle, const char * dev_name,
                                              uint32_t requested_mode, htp_preempt_host_state & st) {
    uint32_t eff_ver  = 0;
    uint32_t eff_mode = 0;
    uint32_t reason   = 0;
    uint32_t cap_mask = 0;

    int err = htp_iface_preempt_config(handle, HTP_PREEMPT_PROTO_VERSION, requested_mode, 0u,
                                       &eff_ver, &eff_mode, &reason, &cap_mask);
    if (err != AEE_SUCCESS) {
        GGML_LOG_ERROR("ggml-hex: %s preempt_config rejected: req=%s err=0x%08x\n", dev_name,
                       htp_preempt_mode_str(requested_mode), (unsigned) err);
        (void) htp_preempt_host_log_start_failure(handle, dev_name);
        throw std::runtime_error("ggml-hex: preempt_config rejected");
    }
    if (eff_ver != HTP_PREEMPT_PROTO_VERSION) {
        GGML_LOG_ERROR("ggml-hex: %s preempt_config version mismatch: got %u expected %u\n",
                       dev_name, (unsigned) eff_ver, (unsigned) HTP_PREEMPT_PROTO_VERSION);
        throw std::runtime_error("ggml-hex: preempt_config protocol version mismatch");
    }
    if (eff_mode != requested_mode) {
        GGML_LOG_ERROR("ggml-hex: %s preempt_config mode mismatch: requested=%s effective=%s reason=%s(%u)\n",
                       dev_name, htp_preempt_mode_str(requested_mode), htp_preempt_mode_str(eff_mode),
                       htp_preempt_reason_str(reason), (unsigned) reason);
        throw std::runtime_error("ggml-hex: preempt_config effective mode mismatch");
    }
    if (requested_mode == HTP_PREEMPT_MODE_FORCED &&
        (cap_mask & HTP_PREEMPT_CAP_REQUIRED_MASK) != HTP_PREEMPT_CAP_REQUIRED_MASK) {
        GGML_LOG_ERROR("ggml-hex: %s preempt_config forced mode missing capability bits: cap=0x%x required=0x%x\n",
                       dev_name, (unsigned) cap_mask, (unsigned) HTP_PREEMPT_CAP_REQUIRED_MASK);
        throw std::runtime_error("ggml-hex: preempt_config missing required capability bits");
    }

    st.requested_mode = requested_mode;
    st.effective_mode = eff_mode;
    st.reason         = reason;
    st.cap_mask       = cap_mask;
    st.verified       = false;
}

// Verify post-start DSP state before the first opbatch is submitted.
static inline void htp_preempt_host_verify_post_start(remote_handle64 handle, const char * dev_name,
                                                      uint32_t requested_mode, htp_preempt_host_state & st,
                                                      htp_preempt_rpc * rpc = nullptr, uint32_t timeout_ms = 2000) {
    uint32_t words[HTP_PREEMPT_STATS_WORDS] = {};
    int err = rpc ? rpc->stats(handle, words, timeout_ms)
                  : (int) htp_iface_preempt_stats(handle, HTP_PREEMPT_PROTO_VERSION, words, HTP_PREEMPT_STATS_WORDS);
    if (err != AEE_SUCCESS) {
        GGML_LOG_ERROR("ggml-hex: %s post-start preempt_stats failed: err=0x%08x\n", dev_name, (unsigned) err);
        throw std::runtime_error("ggml-hex: post-start preempt_stats failed");
    }

    const uint32_t ver    = words[HTP_PREEMPT_STAT_PROTO_VERSION];
    const uint32_t series = words[HTP_PREEMPT_STAT_SERIES];
    const uint32_t req    = words[HTP_PREEMPT_STAT_REQUESTED_MODE];
    const uint32_t eff    = words[HTP_PREEMPT_STAT_EFFECTIVE_MODE];
    const uint32_t reason = words[HTP_PREEMPT_STAT_REASON];
    const uint32_t gen    = words[HTP_PREEMPT_STAT_GENERATION];
    const uint32_t flags  = words[HTP_PREEMPT_STAT_STATE_FLAGS];
    const uint32_t cap    = words[HTP_PREEMPT_STAT_CAP_MASK];
    const uint32_t api    = words[HTP_PREEMPT_STAT_API_MASK];
    const uint32_t tids   = words[HTP_PREEMPT_STAT_REGISTERED_TIDS];
    const uint64_t qticks = htp_preempt_u64_from_words(words[HTP_PREEMPT_STAT_QTIMER_TICKS_LO],
                                                       words[HTP_PREEMPT_STAT_QTIMER_TICKS_HI]);
    const uint64_t dsp_us = htp_preempt_u64_from_words(words[HTP_PREEMPT_STAT_DSP_TIME_US_LO],
                                                       words[HTP_PREEMPT_STAT_DSP_TIME_US_HI]);

    // Record the DSP's generation as soon as stats are valid so teardown via htp_session_stop()
    // can confirm a clean stop even if a post-start invariant check throws below.
    if (ver == HTP_PREEMPT_PROTO_VERSION && gen != 0u) {
        st.generation = gen;
    }

    if (ver != HTP_PREEMPT_PROTO_VERSION) {
        GGML_LOG_ERROR("ggml-hex: %s preempt_stats version mismatch: got %u expected %u\n",
                       dev_name, (unsigned) ver, (unsigned) HTP_PREEMPT_PROTO_VERSION);
        throw std::runtime_error("ggml-hex: preempt_stats version mismatch");
    }
    if (series != (uint32_t) GGML_HEXAGON_SERIES_ID) {
        GGML_LOG_ERROR("ggml-hex: %s preempt_stats series mismatch: got %s(%u) expected %s(%u)\n",
                       dev_name, htp_preempt_series_str(series), (unsigned) series,
                       htp_preempt_series_str((uint32_t) GGML_HEXAGON_SERIES_ID), (unsigned) GGML_HEXAGON_SERIES_ID);
        throw std::runtime_error("ggml-hex: preempt_stats series mismatch");
    }
    if (req != requested_mode || eff != requested_mode) {
        GGML_LOG_ERROR("ggml-hex: %s preempt_stats mode mismatch: expected=%s dsp_req=%s dsp_eff=%s reason=%s(%u)\n",
                       dev_name, htp_preempt_mode_str(requested_mode), htp_preempt_mode_str(req),
                       htp_preempt_mode_str(eff), htp_preempt_reason_str(reason), (unsigned) reason);
        throw std::runtime_error("ggml-hex: preempt_stats effective mode mismatch");
    }
    if (gen == 0u || (flags & HTP_PREEMPT_FLAG_STARTED) == 0u) {
        GGML_LOG_ERROR("ggml-hex: %s preempt_stats invalid start state: gen=%u flags=0x%x\n",
                       dev_name, (unsigned) gen, (unsigned) flags);
        throw std::runtime_error("ggml-hex: preempt_stats reports session not started");
    }
    if ((flags & (HTP_PREEMPT_FLAG_FATAL | HTP_PREEMPT_FLAG_QUARANTINED)) != 0u) {
        GGML_LOG_ERROR("ggml-hex: %s preempt_stats reports fatal/quarantined session: flags=0x%x first_err=0x%08x\n",
                       dev_name, (unsigned) flags, (unsigned) words[HTP_PREEMPT_STAT_FIRST_ERROR_CODE]);
        throw std::runtime_error("ggml-hex: session entered fatal/quarantined state at start");
    }

#ifdef GGML_HEXAGON_HTP_YIELD_IN_OPS
    // A callback cannot yield inside a must-hold op. The budget estimator
    // admits long ops assuming these yield points exist.
    if (opt_op_budget_ms > 0 && (flags & HTP_PREEMPT_FLAG_DEDICATED_MAIN) == 0u) {
        GGML_LOG_ERROR("ggml-hex: %s in-op yield budget requires a dedicated DSP main thread\n", dev_name);
        throw std::runtime_error("ggml-hex: no dedicated DSP main for in-op yield budget");
    }
#endif

    if (requested_mode == HTP_PREEMPT_MODE_FORCED) {
        const uint32_t need_flags = HTP_PREEMPT_FLAG_DEDICATED_MAIN |
                                    HTP_PREEMPT_FLAG_THREADS_REGISTERED |
                                    HTP_PREEMPT_FLAG_BACKUP_READY;
        if (reason != HTP_PREEMPT_REASON_REQUESTED_FORCED ||
            (flags & need_flags) != need_flags ||
            (cap & HTP_PREEMPT_CAP_REQUIRED_MASK) != HTP_PREEMPT_CAP_REQUIRED_MASK ||
            (api & HTP_PREEMPT_API_REQUIRED_MASK) != HTP_PREEMPT_API_REQUIRED_MASK ||
            tids == 0u) {
            GGML_LOG_ERROR("ggml-hex: %s forced preemption invariants not met after start: "
                           "reason=%s(%u) flags=0x%x(need 0x%x) cap=0x%x api=0x%x tids=%u\n",
                           dev_name, htp_preempt_reason_str(reason), (unsigned) reason,
                           (unsigned) flags, (unsigned) need_flags, (unsigned) cap,
                           (unsigned) api, (unsigned) tids);
            throw std::runtime_error("ggml-hex: forced preemption post-start invariants failed");
        }
    }

    st.requested_mode  = req;
    st.effective_mode  = eff;
    st.reason          = reason;
    st.generation      = gen;
    st.cap_mask        = cap;
    st.state_flags     = flags;
    st.registered_tids = tids;
    st.verified        = true;

    GGML_LOG_INFO("ggml-hex: %s preempt ready: series=%s proto=%u req=%s eff=%s reason=%s gen=%u "
                  "flags=0x%x cap=0x%x tids=%u qtimer=%llu dsp_us=%llu\n",
                  dev_name, htp_preempt_series_str(series), (unsigned) ver,
                  htp_preempt_mode_str(req), htp_preempt_mode_str(eff), htp_preempt_reason_str(reason),
                  (unsigned) gen, (unsigned) flags, (unsigned) cap, (unsigned) tids,
                  (unsigned long long) qticks, (unsigned long long) dsp_us);
}

#endif /* HTP_PREEMPT_HOST_H */
