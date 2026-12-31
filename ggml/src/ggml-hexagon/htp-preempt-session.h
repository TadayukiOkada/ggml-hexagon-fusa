#ifndef HTP_PREEMPT_SESSION_H
#define HTP_PREEMPT_SESSION_H

// Failure handling and end of a session, the same in cooperative and forced mode. Included once, by
// ggml-hexagon.cpp, after the session, batch and queue definitions.
//
//   running      the DSP answers; an op or a batch may have failed, the queue still works
//   released     the DSP confirmed that it stopped and owns nothing, everything was closed
//   quarantined  it is not known what the DSP still does: no new batch, no second try, nothing that is
//                shared with it is unmapped, freed or closed, and the process is not ended from here
//
// The first failure is kept and never replaced by a later answer. APIs without a result keep it in
// last_error, and what is read from a failed session is filled with 0xff (NaN), so it cannot pass as output.

#include <algorithm>
#include <array>
#include <cerrno>
#include <cinttypes>

// All of them derive from GGML_HEXAGON_DSP_STALL_MS: how long a batch may stay without any progress.
struct htp_session_limits {
    uint32_t stall_ms;  // no progress at all, by the counters of the DSP
    uint32_t query_ms;  // between two state queries, and the limit of one query
    uint32_t grace_ms;  // for the answers of a DSP that has already reported a fatal error
};

static const htp_session_limits & htp_session_get_limits() {
    static const htp_session_limits l = [] {
        const char * env = std::getenv("GGML_HEXAGON_DSP_STALL_MS");
        long v = env ? std::strtol(env, nullptr, 10) : 0;
        if (v < 100 || v > 3600000) {
            v = 60000;
        }
        htp_session_limits r;
        r.stall_ms = (uint32_t) v;
        r.query_ms = (std::max)(20u, (std::min)(2000u, r.stall_ms / 8));
        r.grace_ms = (std::min)(5000u, r.stall_ms / 2);
        return r;
    }();
    return l;
}

static const uint32_t HTP_SESSION_STOP_TIMEOUT_MS = 20000;  // the DSP gives up after 5 s per step

// Sessions that were given up. Static storage: it needs no memory when something has already failed.
struct htp_quarantine_entry {
    char            device[32];
    remote_handle64 handle;
    dspqueue_t      queue;
    void *          shm;
    int             shm_fd;
};
static std::mutex                            g_htp_quarantine_mtx;
static std::array<htp_quarantine_entry, 32>  g_htp_quarantine;
static size_t                                g_htp_quarantine_n = 0;

// First call of allocate(): there is no second try on a device whose session was given up.
static void htp_session_check_quarantine(const std::string & name) {
    std::lock_guard<std::mutex> lock(g_htp_quarantine_mtx);
    for (size_t i = 0; i < (std::min)(g_htp_quarantine_n, g_htp_quarantine.size()); i++) {
        if (name == g_htp_quarantine[i].device) {
            throw std::runtime_error("ggml-hex: device is quarantined, a new process is needed");
        }
    }
    if (g_htp_quarantine_n >= g_htp_quarantine.size()) {
        throw std::runtime_error("ggml-hex: too many quarantined sessions");
    }
}

// The signal ops of the batch that is being built, with their backing fence pool and host address.
template <typename F> static void htp_session_each_signal(ggml_hexagon_session * sess, F fn) {
    if (!sess || !sess->op_batch) {
        return;
    }
    const auto & batch = *sess->op_batch;
    for (unsigned i = 0; i < batch.n_ops; ++i) {
        const auto & op = batch.h_ops[i];
        uint16_t ti  = 0xffff;
        uint32_t seq = 0;
        if (op.opcode == HTP_OP_CPY_FENCE) {
            ti  = op.src[1];
            seq = (uint32_t) op.params[0];
        } else if (op.opcode == HTP_OP_FENCE && op.params[1] == 1) {
            ti  = op.src[0];
            seq = (uint32_t) op.params[0];
        } else if (op.opcode == HTP_OP_ALLREDUCE || op.opcode == HTP_OP_ALLREDUCE_ADD) {
            const auto * kp = reinterpret_cast<const htp_allreduce_kernel_params *>(op.kernel_params);
            const uint32_t idx = (uint32_t) kp->n_ranks + (uint32_t) kp->rank;
            if (idx < HTP_OP_MAX_INPUTS) {
                ti  = op.src[idx];
                seq = (uint32_t) op.params[1];  // exit seq >= entry seq wakes both entry and exit waiters
            }
        } else {
            continue;
        }
        if (ti >= batch.n_tens) {
            continue;
        }
        const auto & t = batch.h_tens[ti];
        if (t.bi >= batch.n_bufs) {
            continue;
        }
        const auto * sbuf = batch.h_sbufs[t.bi];
        const std::shared_ptr<htp_fence_pool_state> pool = sbuf ? sbuf->fence_pool : nullptr;
        fn(pool,
           reinterpret_cast<volatile uint32_t *>(static_cast<uintptr_t>(batch.h_bufs[t.bi].base + t.data)),
           seq,
           op.opcode);
    }
}

static void htp_session_signal_error(volatile uint32_t * slot, uint32_t seq) {
    auto * fence = reinterpret_cast<volatile std::atomic<uint32_t> *>(slot);
    if ((int32_t) (fence[0].load(std::memory_order_acquire) - seq) < 0) {
        fence[1].store(HTP_STATUS_INTERNAL_ERR, std::memory_order_relaxed);
        fence[0].store(seq, std::memory_order_release);
    }
}

static void htp_session_mark_buffers_quarantined(ggml_hexagon_session * sess) {
    auto mark = [](ggml_hexagon_shared_buffer * b) {
        if (b && b->mem && !b->mem_lost_by_sess) {
            b->mem_lost_by_sess = true;
            b->mem->quarantined_refs.fetch_add(1u, std::memory_order_acq_rel);
        }
    };
    mark(sess->shm_buf);
    mark(sess->fence_buf);
    for (auto * b : sess->buffers) {
        mark(b);
    }
    for (auto & kv : sess->cloned_buffers) {
        mark(kv.second.get());
    }
    for (auto & sub : sess->mdev.sessions) {
        htp_session_mark_buffers_quarantined(sub.get());
    }
}

static void htp_session_unmark_buffers_quarantined(ggml_hexagon_session * sess) {
    auto unmark = [](ggml_hexagon_shared_buffer * b) {
        if (b && b->mem && b->mem_lost_by_sess) {
            b->mem_lost_by_sess = false;
            b->mem->quarantined_refs.fetch_sub(1u, std::memory_order_acq_rel);
        }
    };
    unmark(sess->shm_buf);
    unmark(sess->fence_buf);
    for (auto * b : sess->buffers) {
        unmark(b);
    }
    for (auto & kv : sess->cloned_buffers) {
        unmark(kv.second.get());
    }
}

// True when shared memory for this buffer must not be overwritten or trusted because its owning session
// or any peer sharing the allocation has been lost or ended.
static bool htp_session_mem_unsafe(const ggml_hexagon_session * sess, const ggml_hexagon_shared_buffer * sbuf) {
    return sess->guard.lost || sess->guard.ended ||
           (sbuf && ((sbuf->sess && (sbuf->sess->guard.lost || sbuf->sess->guard.ended)) ||
                     (sbuf->mem && sbuf->mem->quarantined_refs.load(std::memory_order_acquire) != 0u)));
}

// Accept direct Hexagon allocations (shared_buffer) and internal fence buffers,
// rejecting wrapper buffers such as ggml_backend_multi_buffer that inherit buft.
static const ggml_hexagon_shared_buffer * htp_session_buffer_sbuf(const ggml_backend_buffer * buffer) {
    if (!buffer || !buffer->context || !ggml_backend_buffer_is_hexagon(buffer)) {
        return nullptr;
    }
    if (buffer->iface.free_buffer != ggml_backend_hexagon_buffer_free_buffer &&
        buffer->iface.free_buffer != nullptr) {
        return nullptr;
    }
    return static_cast<const ggml_hexagon_shared_buffer *>(buffer->context);
}

// The build-tree ggml-base queries individual allocations before using raw
// host pointers. A quarantined clone can belong to a different device.
static bool ggml_backend_hexagon_host_accessible(ggml_backend_buffer_t buffer) {
    if (!buffer || !ggml_backend_buffer_is_hexagon(buffer)) {
        return false;
    }
    if (buffer->size == 0 && !buffer->context && !buffer->iface.free_buffer) {
        return true;
    }
    if (!buffer->context || buffer->iface.free_buffer != ggml_backend_hexagon_buffer_free_buffer) {
        return false;
    }
    const auto * sbuf = static_cast<const ggml_hexagon_shared_buffer *>(buffer->context);
    return sbuf->sess && sbuf->sess->last_error <= HTP_STATUS_OK && !htp_session_mem_unsafe(sbuf->sess, sbuf);
}

static ggml_status ggml_backend_hexagon_compute_status(ggml_backend_t backend) {
    if (!ggml_backend_is_hexagon(backend)) {
        return GGML_STATUS_FAILED;
    }
    const auto * sess = static_cast<const ggml_hexagon_session *>(backend->context);
    return sess->last_error > HTP_STATUS_OK || htp_session_mem_unsafe(sess, nullptr)
        ? GGML_STATUS_FAILED : GGML_STATUS_SUCCESS;
}

static bool htp_session_tensor_unsafe(const ggml_hexagon_session * sess, const ggml_tensor * t) {
    if (htp_session_mem_unsafe(sess, nullptr)) {
        return true;
    }
    for (; t != nullptr; t = t->view_src) {
        if (const auto * sbuf = htp_session_buffer_sbuf(t->buffer)) {
            if (htp_session_mem_unsafe(sess, sbuf)) {
                return true;
            }
        }
    }
    return false;
}

static void htp_session_sync_failed(ggml_hexagon_session * sess, const char * api, uint32_t status);

// Synchronize both Hexagon sessions before a Hexagon-to-Hexagon tensor copy so
// a peer quarantine surfaced during flush cannot expose a raw source pointer,
// and propagate source session failures to the destination session.
static bool ggml_backend_hexagon_copy_tensor(const ggml_tensor * src, ggml_tensor * dst) {
    if (!src || !dst) {
        return false;
    }
    ggml_backend_buffer_t src_buf = src->view_src ? src->view_src->buffer : src->buffer;
    ggml_backend_buffer_t dst_buf = dst->view_src ? dst->view_src->buffer : dst->buffer;
    const auto * sbuf_src = htp_session_buffer_sbuf(src_buf);
    const auto * sbuf_dst = htp_session_buffer_sbuf(dst_buf);
    if (!sbuf_src || !sbuf_dst || !sbuf_src->sess || !sbuf_dst->sess) {
        return false;
    }

    const size_t nbytes = ggml_nbytes(src);
    if (nbytes == 0) {
        return true;
    }

    ggml_hexagon_session * sess_src = sbuf_src->sess;
    ggml_hexagon_session * sess_dst = sbuf_dst->sess;
    if (!htp_session_mem_unsafe(sess_dst, sbuf_dst)) {
        sess_dst->flush_sync();
    }
    if (sess_src != sess_dst && !htp_session_mem_unsafe(sess_src, sbuf_src)) {
        sess_src->flush_sync();
    }

    if (htp_session_tensor_unsafe(sess_dst, dst)) {
        htp_session_sync_failed(sess_dst, "copy_tensor",
                                sess_dst->last_error > HTP_STATUS_OK ? sess_dst->last_error.load() : (uint32_t) HTP_STATUS_INTERNAL_ERR);
        return true;
    }

    if (sess_src->last_error > HTP_STATUS_OK || htp_session_tensor_unsafe(sess_src, src)) {
        const uint32_t status = sess_src->last_error > HTP_STATUS_OK
            ? sess_src->last_error.load()
            : (uint32_t) HTP_STATUS_INTERNAL_ERR;
        htp_session_sync_failed(sess_src, "copy_tensor", status);
        if (sess_dst != sess_src) {
            htp_session_sync_failed(sess_dst, "copy_tensor", status);
        }
        std::vector<uint8_t> poison((std::min)(nbytes, (size_t) 65536), 0xff);
        for (size_t off = 0; off < nbytes; off += poison.size()) {
            const size_t chunk = (std::min)(poison.size(), nbytes - off);
            ggml_backend_tensor_set(dst, poison.data(), off, chunk);
        }
        return true;
    }

    if (!ggml_hexagon_tensor_is_tiled(src) && !ggml_hexagon_view_of_tiled(src) &&
        !htp_tensor_is_stored_f16(src) && sbuf_src->mem != sbuf_dst->mem) {
        ggml_backend_tensor_set(dst, src->data, 0, nbytes);
        return true;
    }

    std::vector<uint8_t> tmp(nbytes);
    ggml_backend_tensor_get(src, tmp.data(), 0, nbytes);
    ggml_backend_tensor_set(dst, tmp.data(), 0, nbytes);
    return true;
}

static bool htp_session_graph_unsafe(const ggml_hexagon_session * sess, const ggml_cgraph * graph) {
    if (htp_session_mem_unsafe(sess, nullptr)) {
        return true;
    }
    for (int i = 0; i < graph->n_nodes; ++i) {
        const ggml_tensor * n = graph->nodes[i];
        if (!n) {
            continue;
        }
        if (htp_session_tensor_unsafe(sess, n)) {
            return true;
        }
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            if (n->src[j] && htp_session_tensor_unsafe(sess, n->src[j])) {
                return true;
            }
        }
        if (const ggml_tensor * s0 = ggml_get_src_scale(n, 0)) {
            if (htp_session_tensor_unsafe(sess, s0)) {
                return true;
            }
        }
        if (const ggml_tensor * s1 = ggml_get_src_scale(n, 1)) {
            if (htp_session_tensor_unsafe(sess, s1)) {
                return true;
            }
        }
    }
    return false;
}

// Defense-in-depth at batch flush: reject any non-fence data buffer whose backing allocation has
// been quarantined by a lost peer. Fence buffers (fence_pool != nullptr) stay allowed so waiting
// consumers can still observe error signals propagated by a lost producer.
static bool htp_session_batch_has_unsafe_data(const ggml_hexagon_session * sess) {
    if (!sess->op_batch) {
        return false;
    }
    const auto & batch = *sess->op_batch;
    for (unsigned i = 0; i < batch.n_bufs; ++i) {
        const auto * sbuf = batch.h_sbufs[i];
        if (sbuf && !sbuf->fence_pool && htp_session_mem_unsafe(sess, sbuf)) {
            return true;
        }
    }
    return false;
}

static void htp_session_note_failure(ggml_hexagon_session * sess, const char * api, uint32_t rc, const char * why);
static void htp_session_set_error(ggml_hexagon_session * sess, uint32_t status = HTP_STATUS_INTERNAL_ERR);

static void htp_session_release_fence_entry(const htp_session_guard::fence & f, bool quarantine,
                                            const std::shared_ptr<htp_fence_pool_state> & own_pool) noexcept {
    if (f.pool) {
        f.pool->unpin_slot((const void *) f.slot, quarantine, /*pin_backing_mem=*/quarantine && f.pool != own_pool);
    }
    if (f.owner_guard) {
        f.owner_guard->users--;
    }
}

// Exception-safe guard for fence pins (writers + readers) taken when assembling an op into op_batch.
// Taking pins and pre-reserving assembled_fences before enqueue_op ensures that if enqueue_op flushes
// a prior batch or throws, prior batch pins stay separate, the new op's pins unwind automatically,
// and commit() is guaranteed noexcept.
struct htp_assembled_fence_pins {
    std::vector<htp_session_guard::fence> entries;

    bool add(ggml_hexagon_session * sess, const ggml_tensor * sync_tensor, uint32_t seq, bool is_writer) {
        const auto * sbuf = sync_tensor ? htp_session_buffer_sbuf(sync_tensor->buffer) : nullptr;
        if (!sbuf || !sbuf->fence_pool || !sync_tensor->data) {
            return true;
        }
        htp_session_guard * owner_guard = nullptr;
        if (sbuf->sess && sbuf->sess != sess) {
            if (!sbuf->sess->guard.enter()) {
                htp_session_note_failure(sess, "enqueue_fence", (uint32_t) AEE_EBADSTATE,
                                         "fence owner session is already ended");
                htp_session_set_error(sess);
                return false;
            }
            owner_guard = &sbuf->sess->guard;
        }
        auto * slot = reinterpret_cast<volatile uint32_t *>(sync_tensor->data);
        sbuf->fence_pool->pin_slot((const void *) slot);
        try {
            entries.push_back({ 0, sbuf->fence_pool, owner_guard, slot, seq, is_writer });
        } catch (...) {
            sbuf->fence_pool->unpin_slot((const void *) slot, /*quarantine=*/false);
            if (owner_guard) {
                owner_guard->users--;
            }
            throw;
        }
        return true;
    }

    // Reserve capacity before enqueue_op(). Because both htp_session_submit() and
    // htp_session_release_assembled_fences() use clear() (never swap()), capacity() stays
    // >= size() + entries.size() even if enqueue_op() flushes or drops a prior batch.
    void reserve_for(ggml_hexagon_session * sess) {
        if (entries.empty()) {
            return;
        }
        std::lock_guard<std::mutex> lock(sess->guard.fences_mtx);
        sess->guard.assembled_fences.reserve(sess->guard.assembled_fences.size() + entries.size());
    }

    void commit(ggml_hexagon_session * sess) noexcept {
        if (entries.empty()) {
            return;
        }
        std::lock_guard<std::mutex> lock(sess->guard.fences_mtx);
        for (auto & e : entries) {
            sess->guard.assembled_fences.push_back(std::move(e));
        }
        entries.clear();
    }

    ~htp_assembled_fence_pins() {
        for (const auto & e : entries) {
            htp_session_release_fence_entry(e, /*quarantine=*/false, nullptr);
        }
    }
};

static bool htp_session_has_foreign_fences(ggml_hexagon_session * sess) {
    auto has_own = [](ggml_hexagon_session * s) {
        auto & g = s->guard;
        std::lock_guard<std::mutex> lock(g.fences_mtx);
        for (const auto & f : g.assembled_fences) {
            if (f.owner_guard != nullptr) {
                return true;
            }
        }
        for (const auto & f : g.fences) {
            if (f.owner_guard != nullptr) {
                return true;
            }
        }
        return false;
    };
    if (has_own(sess)) {
        return true;
    }
    for (const auto & sub : sess->mdev.sessions) {
        if (has_own(sub.get())) {
            return true;
        }
    }
    return false;
}

static void htp_session_release_assembled_fences(ggml_hexagon_session * sess, bool quarantine = false) noexcept {
    auto & g = sess->guard;
    const auto own_pool = sess->fence_buf ? sess->fence_buf->fence_pool : nullptr;
    std::lock_guard<std::mutex> lock(g.fences_mtx);
    for (const auto & f : g.assembled_fences) {
        htp_session_release_fence_entry(f, quarantine, own_pool);
    }
    g.assembled_fences.clear();
}

static void htp_session_erase_recoverable_drop(ggml_hexagon_session * sess,
                                               const volatile uint32_t * slot, uint32_t seq) {
    if (!sess || !slot || seq == 0) {
        return;
    }
    std::lock_guard<std::mutex> lock(sess->guard.fences_mtx);
    auto & drops = sess->guard.recoverable_drops;
    drops.erase(std::remove_if(drops.begin(), drops.end(),
                               [slot, seq](const auto & p) {
                                   return p.first == slot && (int32_t) (seq - p.second) >= 0;
                               }),
                drops.end());
}

// Keep the first failure of the session, with what the DSP says about it.
static void htp_session_note_failure(ggml_hexagon_session * sess, const char * api, uint32_t rc, const char * why) {
    auto & g = sess->guard;
    {
        std::lock_guard<std::mutex> lock(g.mtx);
        if (g.failure.rc != 0) {
            return;
        }
        g.failure.rc         = rc != 0 ? rc : (uint32_t) AEE_EFAILED;
        g.failure.generation = sess->preempt.generation;
        g.failure.batch_seq  = (uint64_t) sess->batch_rsp_seq + 1;
        snprintf(g.failure.api, sizeof(g.failure.api), "%s", api);
        snprintf(g.failure.why, sizeof(g.failure.why), "%s", why);
    }
    uint32_t w[HTP_PREEMPT_STATS_WORDS] = {};
    if (sess->valid_handle && g.rpc.stats(sess->handle, w, htp_session_get_limits().query_ms) == AEE_SUCCESS) {
        std::lock_guard<std::mutex> lock(g.mtx);
        g.failure.dsp_code   = w[HTP_PREEMPT_STAT_FIRST_ERROR_CODE];
        g.failure.dsp_stage  = w[HTP_PREEMPT_STAT_FIRST_ERROR_STAGE];
        g.failure.dsp_reason = w[HTP_PREEMPT_STAT_REASON];
        g.failure.dsp_seq    = w[HTP_PREEMPT_STAT_FIRST_ERROR_SEQ];
        g.failure.dsp_op     = w[HTP_PREEMPT_STAT_FIRST_ERROR_OP];
        g.failure.dsp_flags  = w[HTP_PREEMPT_STAT_STATE_FLAGS];
    }
    GGML_LOG_ERROR("ggml-hex: %s failed: %s 0x%08x (%s), batch %" PRIu64 " gen %u; DSP first error 0x%08x stage %u "
                   "batch %u op %u, reason %s, flags 0x%x\n",
                   sess->c_name(), g.failure.api, (unsigned) g.failure.rc, g.failure.why, g.failure.batch_seq,
                   (unsigned) g.failure.generation, (unsigned) g.failure.dsp_code, (unsigned) g.failure.dsp_stage,
                   (unsigned) g.failure.dsp_seq, (unsigned) g.failure.dsp_op,
                   htp_preempt_reason_str(g.failure.dsp_reason), (unsigned) g.failure.dsp_flags);
}

static void htp_session_set_error(ggml_hexagon_session * sess, uint32_t status) {
    if (sess->last_error <= HTP_STATUS_OK) {
        sess->last_error = status;
    }
}

// The DSP does not answer any more, or its answers cannot be trusted. Everybody who waits for a batch of
// this session gets an error; nothing is released (see htp_session_stop).
static void htp_session_lose(ggml_hexagon_session * sess, const char * api, uint32_t rc, const char * why) {
    auto & g = sess->guard;
    htp_session_note_failure(sess, api, rc, why);
    htp_session_set_error(sess);
    htp_session_mark_buffers_quarantined(sess);
    if (g.lost.exchange(true)) {
        return;
    }
    GGML_LOG_ERROR("ggml-hex: %s is given up (%s: %s), %" PRIu64 " of %" PRIu64 " batches answered\n",
                   sess->c_name(), api, why, (uint64_t) g.answered, (uint64_t) g.sent);
    std::vector<htp_session_guard::fence> pending_fences;
    {
        std::lock_guard<std::mutex> lock(g.fences_mtx);
        pending_fences.swap(g.fences);
    }
    const auto own_pool = sess->fence_buf ? sess->fence_buf->fence_pool : nullptr;
    for (const auto & f : pending_fences) {
        if (f.is_writer) {
            htp_session_signal_error(f.slot, f.seq);
        }
        htp_session_release_fence_entry(f, /*quarantine=*/true, own_pool);
    }
}

// Unpin any tracked writer fence entries on this slot whose write has already been observed by the host.
// Reader pins stay intact until the consuming batch retires via htp_session_accept() or drop/lose.
static void htp_session_retire_fence(ggml_hexagon_session * sess, const volatile uint32_t * slot, uint32_t observed_seq) {
    auto & g = sess->guard;
    std::lock_guard<std::mutex> lock(g.fences_mtx);
    auto it = g.fences.begin();
    while (it != g.fences.end()) {
        if (it->is_writer && it->slot == slot && (int32_t) (observed_seq - it->seq) >= 0) {
            htp_session_release_fence_entry(*it, /*quarantine=*/false, nullptr);
            it = g.fences.erase(it);
        } else {
            ++it;
        }
    }
}

// Per-slot pin/quarantine tracking inside the fence pool keeps active/lost slots safe while allowing
// unrelated healthy sessions to recycle their own slots normally.
static void htp_session_free_fence(ggml_hexagon_session * sess, void * slot, size_t n) {
    sess->free_fence(slot, n);
}

// Drop the batch that is being built. Its signals carry the error.
static void htp_session_drop_batch(ggml_hexagon_session * sess) {
    if (!sess->guard.lost && !sess->guard.ended) {
        sess->flush_pending(true);  // or an older batch writes an older number over the signals below
    }
    htp_session_each_signal(sess, [](const std::shared_ptr<htp_fence_pool_state> &,
                                     volatile uint32_t * slot, uint32_t seq, uint32_t) {
        htp_session_signal_error(slot, seq);
    });
    htp_session_release_assembled_fences(sess, /*quarantine=*/false);
    if (sess->op_batch) {
        sess->op_batch->reset();
    }
    htp_session_set_error(sess);
}

// Whether the batch must not be sent. One lost member takes the whole mdev group with it, and so does an error.
static bool htp_session_refuses(ggml_hexagon_session * sess) {
    for (auto & sub : sess->mdev.sessions) {
        if (sub->guard.lost && !sess->guard.lost) {
            htp_session_lose(sess, "mdev_group", (uint32_t) AEE_EBADSTATE, "a peer of the group is lost");
        }
        if (sub->last_error > HTP_STATUS_OK) {
            htp_session_set_error(sess, sub->last_error);
        }
    }
    if (sess->last_error > HTP_STATUS_OK) {
        for (auto & sub : sess->mdev.sessions) {
            htp_session_set_error(sub.get(), sess->last_error);  // all of them get the batch as a failed one
        }
    }
    return sess->guard.lost || sess->guard.ended;
}

static int64_t htp_session_now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Send one batch. Returns false if the session was lost.
static bool htp_session_submit(ggml_hexagon_session * sess, htp_opbatch_req & req, dspqueue_buffer & dbuf,
                               ggml_hexagon_session * batch_owner = nullptr) {
    auto & g = sess->guard;
    req.failed = sess->last_error > HTP_STATUS_OK;  // the DSP may not know: a peer, or a wait of the host
    // Recorded first: a batch that the DSP has, but the host does not know, could not be answered
    try {
        g.open.push_back({ req.seq, req.n_bufs, req.n_tensors, req.n_ops, g.log ? htp_session_now_ns() : 0 });
        if (sess->mdev.idx == 0) {
            std::lock_guard<std::mutex> lock(g.fences_mtx);
            g.fences.reserve(g.fences.size() + g.assembled_fences.size());
            for (auto & f : g.assembled_fences) {
                f.batch_seq = req.seq;
                g.fences.push_back(std::move(f));
            }
            g.assembled_fences.clear();
        } else if (batch_owner) {
            // Sub-sessions of an mdev group execute wait/reader fence ops from batch_owner's op_batch.
            std::vector<htp_session_guard::fence> refs;
            {
                std::lock_guard<std::mutex> owner_lock(batch_owner->guard.fences_mtx);
                refs = batch_owner->guard.assembled_fences;
            }
            std::lock_guard<std::mutex> lock(g.fences_mtx);
            g.fences.reserve(g.fences.size() + refs.size());
            for (const auto & f : refs) {
                if (!f.is_writer && f.pool) {
                    htp_session_guard * og = f.owner_guard;
                    if (og && !og->enter()) {
                        throw std::runtime_error("fence owner session ended before mdev sub-session submit");
                    }
                    f.pool->pin_slot((const void *) f.slot);
                    try {
                        g.fences.push_back({ req.seq, f.pool, og, f.slot, f.seq, /*is_writer=*/false });
                    } catch (...) {
                        f.pool->unpin_slot((const void *) f.slot, /*quarantine=*/false);
                        if (og) {
                            og->users--;
                        }
                        throw;
                    }
                }
            }
        }
    } catch (const std::exception & exc) {
        htp_session_lose(sess, "submit", (uint32_t) AEE_ENOMEMORY, exc.what());
        return false;
    }
    // The queue has room for twice the batches in flight, so a full queue is not a normal state
    int err = AEE_SUCCESS;
    const auto start = std::chrono::steady_clock::now();
    do {
        err = dspqueue_write(sess->queue, 0, 1, &dbuf, sizeof(req), (const uint8_t *) &req, DSPQUEUE_TIMEOUT);
    } while ((err == AEE_EEXPIRED || err == AEE_EWOULDBLOCK) &&
             std::chrono::steady_clock::now() - start < std::chrono::milliseconds(htp_session_get_limits().grace_ms));
    if (err != 0) {
        htp_session_lose(sess, "dspqueue_write", (uint32_t) err, "a batch could not be sent");
        return false;
    }
    g.sent++;
    return true;
}

// Check an answer before it is used. Returns false if it does not belong to the oldest open batch: an
// answer that is late, repeated or skips one says nothing about the others.
static bool htp_session_accept(ggml_hexagon_session * sess, const htp_opbatch_rsp & rsp) {
    auto & g = sess->guard;
    if (g.open.empty() || g.open.front().seq != rsp.seq || rsp.seq != (uint64_t) sess->batch_rsp_seq + 1) {
        htp_session_lose(sess, "dspqueue_read", (uint32_t) AEE_EBADSTATE, "answer out of order");
        return false;
    }
    const auto b     = g.open.front();
    const bool whole = rsp.n_bufs == b.n_bufs && rsp.n_tensors == b.n_tensors && rsp.n_ops == b.n_ops;
    // A request that the DSP did not take comes back with an error and without counts. A status that is not
    // known is an error like the others.
    const bool taken = rsp.status <= HTP_STATUS_OK || rsp.n_bufs != 0 || rsp.n_tensors != 0 || rsp.n_ops != 0;
    if ((taken && !whole) || rsp.status < HTP_STATUS_OK || rsp.preempt_gen != sess->preempt.generation) {
        htp_session_lose(sess, "dspqueue_read", (uint32_t) AEE_EBADSTATE, "the answer does not fit its batch");
        return false;
    }
    g.open.pop_front();
    g.answered++;
    const bool quarantined = (rsp.preempt_flags & HTP_PREEMPT_FLAG_QUARANTINED) != 0u;
    if (!quarantined) {
        std::lock_guard<std::mutex> lock(g.fences_mtx);
        size_t n = 0;
        while (n < g.fences.size() && g.fences[n].batch_seq <= rsp.seq) {
            htp_session_release_fence_entry(g.fences[n], /*quarantine=*/false, nullptr);
            n++;
        }
        g.fences.erase(g.fences.begin(), g.fences.begin() + (std::ptrdiff_t) n);
    }

    if (g.log) {
        const int w = fprintf(g.log, "%s,%s,%s,%u,%" PRIu64 ",%u,%u,%" PRId64 ",%" PRId64 ",%" PRIu64 ",%" PRIu64 ",%u,0x%x\n",
                              sess->c_name(), htp_preempt_series_str((uint32_t) GGML_HEXAGON_SERIES_ID),
                              htp_preempt_mode_str(sess->preempt.effective_mode), (unsigned) rsp.preempt_gen,
                              (uint64_t) rsp.seq, (unsigned) rsp.status, (unsigned) b.n_ops, b.host_ns,
                              htp_session_now_ns(), (uint64_t) rsp.dsp_start_ticks, (uint64_t) rsp.dsp_stop_ticks,
                              (unsigned) rsp.usecs, (unsigned) rsp.preempt_flags);
        g.log_ok = g.log_ok && w > 0;
        g.log_rows++;
    }

    sess->preempt.state_flags = rsp.preempt_flags;
    if (rsp.status > HTP_STATUS_OK) {
        htp_session_note_failure(sess, "opbatch", rsp.status, "the DSP answered with an error");
    }
    if (quarantined) {
        // Keep the responding batch's fences in g.fences so htp_session_lose() can signal any
        // unsignaled writers (e.g. unmapped fence buffer) and quarantine all writer/reader slots.
        htp_session_lose(sess, "opbatch", (uint32_t) AEE_EBADSTATE, "the DSP quarantined the session");
    } else if ((rsp.preempt_flags & HTP_PREEMPT_FLAG_FATAL) != 0u) {
        htp_session_note_failure(sess, "opbatch", (uint32_t) AEE_EBADSTATE, "the DSP marked the session fatal");
        htp_session_set_error(sess);
    }
    return true;
}

// State of one wait for an answer.
struct htp_session_watch {
    using clock = std::chrono::steady_clock;
    clock::time_point next, progress, fatal;
    uint32_t seen[5]  = {};
    uint32_t n_failed = 0;
    bool     started  = false;
    bool     is_fatal = false;
};

// Called whenever a read timed out. Asks the DSP now and then whether the batch can still be answered.
// Returns true once the session is lost.
static bool htp_session_watch_poll(ggml_hexagon_session * sess, htp_session_watch & w) {
    using ms = std::chrono::milliseconds;
    const auto & lim = htp_session_get_limits();
    const auto   now = htp_session_watch::clock::now();
    if (!w.started) {
        w.started  = true;
        w.progress = now;
        w.next     = now + ms(lim.query_ms);
        return sess->guard.lost;
    }
    if (now < w.next || sess->guard.lost) {
        return sess->guard.lost;
    }
    uint32_t words[HTP_PREEMPT_STATS_WORDS] = {};
    const int rc = sess->guard.rpc.stats(sess->handle, words, lim.query_ms);
    const auto after = htp_session_watch::clock::now();
    w.next = after + ms(lim.query_ms);
    if (rc != AEE_SUCCESS) {
        if (++w.n_failed >= 3) {
            htp_session_lose(sess, "preempt_stats", (uint32_t) rc, "no answer, and the state cannot be read");
        }
        return sess->guard.lost;
    }
    w.n_failed = 0;

    const uint32_t cur[5] = { words[HTP_PREEMPT_STAT_PROGRESS_OPS], words[HTP_PREEMPT_STAT_PROGRESS_BATCHES],
                              words[HTP_PREEMPT_STAT_LAST_RSP_SEQ], words[HTP_PREEMPT_STAT_ACQUIRE_COUNT],
                              words[HTP_PREEMPT_STAT_RELEASE_COUNT] };
    if (std::memcmp(cur, w.seen, sizeof(cur)) != 0) {
        std::memcpy(w.seen, cur, sizeof(cur));
        w.progress = after;
    }
    const uint32_t flags = words[HTP_PREEMPT_STAT_STATE_FLAGS];
    if ((flags & (HTP_PREEMPT_FLAG_FATAL | HTP_PREEMPT_FLAG_QUARANTINED)) != 0u) {
        if (!w.is_fatal) {
            w.is_fatal = true;
            w.fatal    = after;
        } else if (after - w.fatal >= ms(lim.grace_ms)) {
            htp_session_lose(sess, "dspqueue_read", (uint32_t) AEE_EBADSTATE, "the DSP failed and does not answer");
        }
    } else if ((flags & HTP_PREEMPT_FLAG_STARTED) == 0u) {
        htp_session_lose(sess, "dspqueue_read", (uint32_t) AEE_EBADSTATE, "the DSP session is not running");
    } else if (after - w.progress >= ms(lim.stall_ms)) {
        htp_session_lose(sess, "dspqueue_read", (uint32_t) AEE_EEXPIRED, "the DSP makes no progress");
    }
    return sess->guard.lost;
}

// Wait of the host for a fence. Returns false when it will not be signaled any more.
struct htp_session_fence_wait {
    uint32_t n       = 0;
    bool     drained = false;
    std::chrono::steady_clock::time_point t0;
};

static bool htp_session_fence_poll(ggml_hexagon_session * sess, htp_session_fence_wait & w) {
    if (sess->guard.lost || w.drained) {
        htp_session_note_failure(sess, "event_synchronize", (uint32_t) AEE_EEXPIRED, "the fence was not signaled");
        htp_session_set_error(sess);
        return false;
    }
    if (++w.n % 1024 != 0) {
        return true;
    }
    const auto now = std::chrono::steady_clock::now();
    if (w.n == 1024) {
        w.t0 = now;
    } else if (now - w.t0 >= std::chrono::milliseconds(htp_session_get_limits().query_ms)) {
        // Read the answers: this wait has the time limits, and publishes an error if the DSP is lost
        try {
            sess->flush_pending(true);
        } catch (const std::exception & exc) {
            htp_session_note_failure(sess, "flush_pending", (uint32_t) AEE_EFAILED, exc.what());
        }
        w.drained = true;
    }
    return true;
}

// A wait without a result found an error. The caller sees it in the next graph, or in the data it reads.
static void htp_session_sync_failed(ggml_hexagon_session * sess, const char * api, uint32_t status) {
    htp_session_note_failure(sess, api, status, "error seen by a wait");
    htp_session_set_error(sess, status);
    if (!sess->guard.sync_logged) {
        sess->guard.sync_logged = true;
        GGML_LOG_ERROR("ggml-hex: %s %s failed : dsp-error %s, the session stays failed\n", sess->c_name(), api,
                       status_to_str(status));
    }
}

// The next batch reads what a session of the same HTP wrote. No fence carries its error, the host does.
static void htp_session_inherit(ggml_hexagon_session * sess, ggml_hexagon_session * peer) {
    if (peer->last_error > HTP_STATUS_OK) {
        htp_session_sync_failed(sess, "peer", peer->last_error);
    }
}

// Fill what is read from a failed or quarantined session/buffer. Returns true if there is nothing left to copy.
static bool htp_session_poison_buf(ggml_hexagon_session * sess, const ggml_hexagon_shared_buffer * sbuf,
                                   void * data, size_t size, size_t n_copies, size_t stride) {
    if (sess->last_error <= HTP_STATUS_OK && !htp_session_mem_unsafe(sess, sbuf)) {
        return false;
    }
    htp_session_sync_failed(sess, "get_tensor",
                            sess->last_error > HTP_STATUS_OK ? sess->last_error.load() : (uint32_t) HTP_STATUS_INTERNAL_ERR);
    for (size_t i = 0; i < n_copies; i++) {
        std::memset((uint8_t *) data + i * stride, 0xff, size);
    }
    return true;
}

static bool htp_session_poison(ggml_hexagon_session * sess, void * data, size_t size, size_t n_copies, size_t stride) {
    return htp_session_poison_buf(sess, nullptr, data, size, n_copies, stride);
}

// Result of htp_iface_requeue(). Returns true if the DSP uses the new queue. After a refusal it still uses the
// old one, unless its state says otherwise.
static bool htp_session_requeued(ggml_hexagon_session * sess, int err) {
    uint32_t w[HTP_PREEMPT_STATS_WORDS] = {};
    const int src = sess->guard.rpc.stats(sess->handle, w, htp_session_get_limits().query_ms);
    const uint32_t bad = HTP_PREEMPT_FLAG_FATAL | HTP_PREEMPT_FLAG_QUARANTINED;
    const uint32_t gen = w[HTP_PREEMPT_STAT_GENERATION];
    const bool     ok  = err == AEE_SUCCESS;
    if (src != AEE_SUCCESS || err == AEE_EBADSTATE || (w[HTP_PREEMPT_STAT_STATE_FLAGS] & bad) != 0u ||
        (w[HTP_PREEMPT_STAT_STATE_FLAGS] & HTP_PREEMPT_FLAG_STARTED) == 0u || (gen == sess->preempt.generation) == ok) {
        htp_session_lose(sess, "htp_iface_requeue", (uint32_t) (err ? err : src ? src : AEE_EBADSTATE),
                         "it is not known which queue the DSP uses");
        return false;
    }
    sess->preempt.generation = gen;
    return ok;
}

static void htp_session_open_log(ggml_hexagon_session * sess) {
    auto & g = sess->guard;
    const char * prefix = std::getenv("GGML_HEXAGON_BATCH_LOG");
    if (!prefix || !*prefix) {
        return;
    }
    const std::string path = std::string(prefix) + "." + sess->name + ".csv";
    g.log = fopen(path.c_str(), "wx");  // never over an earlier measurement
    g.log_ok = g.log != nullptr;
    if (!g.log) {
        GGML_LOG_ERROR("ggml-hex: %s cannot create %s: %s\n", sess->c_name(), path.c_str(), strerror(errno));
        return;
    }
    setvbuf(g.log, nullptr, _IOFBF, 1u << 20);
    g.log_ok = fprintf(g.log, "device,series,mode,gen,seq,status,n_ops,host_send_ns,host_recv_ns,"
                              "dsp_start_ticks,dsp_stop_ticks,usecs,flags\n") > 0;
}

static void htp_session_close_log(ggml_hexagon_session * sess) {
    auto & g = sess->guard;
    if (g.log) {
        const bool ok = fflush(g.log) == 0 && !ferror(g.log);
        g.log_ok = (fclose(g.log) == 0) && ok && g.log_ok;
        g.log    = nullptr;
    }
}

// The start failed. If the DSP does not confirm that nothing is left of it, release() gives the session up.
static void htp_session_start_failed(ggml_hexagon_session * sess, uint32_t rc, bool confirmed) {
    if (!confirmed) {
        htp_session_lose(sess, "htp_iface_start", rc, "the start failed and left something behind");
    }
}

static void htp_session_finish(ggml_hexagon_session * sess, uint32_t state) {
    auto & g = sess->guard;
    htp_session_release_assembled_fences(sess, /*quarantine=*/false);
    htp_session_close_log(sess);
    {
        std::lock_guard<std::mutex> lock(g.mtx);
        g.end_state = state;
    }
    g.users |= htp_session_guard::USERS_CLOSED;
    g.ended = true;
    if (state == HTP_PREEMPT_END_QUARANTINED) {
        std::lock_guard<std::mutex> lock(g_htp_quarantine_mtx);
        if (g_htp_quarantine_n < g_htp_quarantine.size()) {
            auto & e = g_htp_quarantine[g_htp_quarantine_n++];
            snprintf(e.device, sizeof(e.device), "%s", sess->c_name());
            e.handle = sess->valid_handle ? sess->handle : 0;
            e.queue  = sess->valid_queue ? sess->queue : nullptr;
            e.shm    = sess->shm_buf ? sess->shm_buf->base() : nullptr;
            e.shm_fd = sess->shm_buf ? sess->shm_buf->fd() : -1;
        }
        GGML_LOG_ERROR("ggml-hex: %s QUARANTINED: the DSP did not confirm that it stopped. Its memory, queue and handle "
                       "are kept. Leave this process running and check the DSP before anything else uses it.\n", sess->c_name());
    }
}

// Whether everything that was sent came back without an error and the DSP and all APIs confirmed the end.
static bool htp_session_is_clean(const htp_session_guard & g) {
    const bool dsp_clean = g.stats_valid &&
                           g.words[HTP_PREEMPT_STAT_UNMAP_ERRORS] == 0u &&
                           g.words[HTP_PREEMPT_STAT_FIRST_ERROR_CODE] == 0u;
    return g.end_state == HTP_PREEMPT_END_RELEASED && !g.lost && g.failure.rc == 0 && g.sent == g.answered &&
           dsp_clean && g.stop_rc == 0 && g.queue_close_rc == 0 && g.handle_close_rc == 0 && g.unmap_errors == 0;
}

// End the peers of the group, before release() deletes them. A quarantined one is never deleted: buffers of
// other sessions still refer to it.
static void htp_session_stop_peers(ggml_hexagon_session * sess) {
    for (auto & sub : sess->mdev.sessions) {
        sub->release();
        if (!htp_session_is_clean(sub->guard)) {
            htp_session_note_failure(sess, "mdev_group", (uint32_t) AEE_EBADSTATE, "a peer of the group did not end cleanly");
        }
        if (sub->guard.end_state == HTP_PREEMPT_END_QUARANTINED) {
            sess->guard.peer_quarantined = true;
            (void) sub.release();
        }
    }
}

// First step of release(): stop the DSP side, once. Returns false if the DSP does not confirm it; the caller
// then returns at once and leaves everything as it is.
static bool htp_session_stop(ggml_hexagon_session * sess) {
    auto & g = sess->guard;
    if (!sess->valid_iface) {
        if (g.lost) {
            htp_session_finish(sess, HTP_PREEMPT_END_QUARANTINED);
            return false;
        }
        return true;  // nothing was started
    }

    const uint32_t gen    = sess->preempt.generation;
    const auto     handle = sess->handle;
    const int rc = g.stopper.run(HTP_SESSION_STOP_TIMEOUT_MS, nullptr, 0,
                                 [handle](uint32_t *) { return (int) htp_iface_stop(handle); });

    uint32_t w[HTP_PREEMPT_STATS_WORDS] = {};
    const int src = g.stopper.stats(handle, w, 2000);
    const uint32_t flags = w[HTP_PREEMPT_STAT_STATE_FLAGS];
    const uint32_t done  = HTP_PREEMPT_FLAG_RELEASED | HTP_PREEMPT_FLAG_CLEAN_STOP;
    {
        std::lock_guard<std::mutex> lock(g.mtx);
        g.stop_rc     = rc;
        g.stats_valid = src == AEE_SUCCESS;
        std::memcpy(g.words, w, sizeof(w));
    }
    if (rc != AEE_SUCCESS || src != AEE_SUCCESS || (flags & done) != done || (flags & HTP_PREEMPT_FLAG_OWNERSHIP_MASK) != 0u ||
        w[HTP_PREEMPT_STAT_GENERATION] != gen || w[HTP_PREEMPT_STAT_RELEASED_GENERATION] != gen) {
        GGML_LOG_ERROR("ggml-hex: %s stop not confirmed: stop 0x%08x stats 0x%08x flags 0x%x gen %u released gen %u (expected %u)\n",
                       sess->c_name(), (unsigned) rc, (unsigned) src, (unsigned) flags, (unsigned) w[HTP_PREEMPT_STAT_GENERATION],
                       (unsigned) w[HTP_PREEMPT_STAT_RELEASED_GENERATION], (unsigned) gen);
        htp_session_lose(sess, "htp_iface_stop", (uint32_t) (rc ? rc : src ? src : AEE_EBADSTATE), "the stop was not confirmed");
        htp_session_finish(sess, HTP_PREEMPT_END_QUARANTINED);
        return false;
    }
    g.stopped         = true;
    sess->valid_iface = false;
    htp_session_unmark_buffers_quarantined(sess);
    return true;
}

// Last steps of release().
static void htp_session_close(ggml_hexagon_session * sess) {
    auto & g = sess->guard;
    int qrc = 0;
    int hrc = 0;
    if (sess->valid_queue) {
        qrc = dspqueue_close(sess->queue);
        sess->valid_queue = qrc != 0;
    }
    if (qrc == 0 && sess->valid_handle) {
        // Not under a state query of a monitor thread. A call that never came back still uses the handle.
        std::lock_guard<std::mutex> lock(g.monitor_mtx);
        hrc = g.monitor.pending() || g.rpc.pending() ? (int) AEE_EITEMBUSY : (int) htp_iface_close(sess->handle);
        sess->valid_handle = hrc != 0;
    }
    {
        std::lock_guard<std::mutex> lock(g.mtx);
        g.queue_close_rc  = qrc;
        g.handle_close_rc = hrc;
    }
    if (qrc != 0 || hrc != 0) {
        htp_session_note_failure(sess, qrc ? "dspqueue_close" : "htp_iface_close", (uint32_t) (qrc ? qrc : hrc), "close failed");
        htp_session_set_error(sess);
    }
    // The report of a group is about all its sessions
    htp_session_finish(sess, qrc != 0 || hrc != 0 || g.peer_quarantined ? HTP_PREEMPT_END_QUARANTINED : HTP_PREEMPT_END_RELEASED);
}

// Apply DSP-side error indicators from out->words (used for both final stop snapshots and live state queries).
static void htp_session_apply_dsp_stats(htp_preempt_end_report * out) {
    const uint32_t dsp_flags = out->words[HTP_PREEMPT_STAT_STATE_FLAGS];
    const bool dsp_err = out->stats_valid != 0u &&
                         (out->words[HTP_PREEMPT_STAT_UNMAP_ERRORS] != 0u ||
                          out->words[HTP_PREEMPT_STAT_FIRST_ERROR_CODE] != 0u ||
                          (dsp_flags & (HTP_PREEMPT_FLAG_FATAL | HTP_PREEMPT_FLAG_QUARANTINED)) != 0u);
    if (!dsp_err) {
        return;
    }
    out->failed = 1u;
    if (out->failure.dsp_code == 0u) {
        out->failure.dsp_code   = out->words[HTP_PREEMPT_STAT_FIRST_ERROR_CODE];
        out->failure.dsp_stage  = out->words[HTP_PREEMPT_STAT_FIRST_ERROR_STAGE];
        out->failure.dsp_reason = out->words[HTP_PREEMPT_STAT_REASON];
        out->failure.dsp_seq    = out->words[HTP_PREEMPT_STAT_FIRST_ERROR_SEQ];
        out->failure.dsp_op     = out->words[HTP_PREEMPT_STAT_FIRST_ERROR_OP];
        out->failure.dsp_flags  = out->words[HTP_PREEMPT_STAT_FIRST_ERROR_FLAGS] != 0u
                                      ? out->words[HTP_PREEMPT_STAT_FIRST_ERROR_FLAGS]
                                      : dsp_flags;
    }
}

static void htp_session_fill_report(ggml_hexagon_session * sess, htp_preempt_end_report * out) {
    auto & g = sess->guard;
    std::lock_guard<std::mutex> lock(g.mtx);
    std::memset(out, 0, sizeof(*out));
    out->struct_size = sizeof(*out);
    snprintf(out->device, sizeof(out->device), "%s", sess->c_name());
    out->state            = g.ended ? g.end_state : (uint32_t) (g.lost ? HTP_PREEMPT_END_QUARANTINED : HTP_PREEMPT_END_RUNNING);
    out->clean_stop       = g.ended && htp_session_is_clean(g) ? 1u : 0u;
    out->failed           = (g.failure.rc != 0 || g.unmap_errors != 0) ? 1u : 0u;
    out->generation       = sess->preempt.generation;
    out->batches_sent     = g.sent;
    out->batches_answered = g.answered;
    out->batch_log_rows   = g.log_rows;
    out->batch_log_ok     = g.log_ok ? 1u : 0u;
    out->stop_rc          = g.stop_rc;
    out->queue_close_rc   = g.queue_close_rc;
    out->handle_close_rc  = g.handle_close_rc;
    out->unmap_errors     = g.unmap_errors;
    out->failure          = g.failure;
    out->stats_valid      = g.stats_valid ? 1u : 0u;
    std::memcpy(out->words, g.words, sizeof(g.words));
    htp_session_apply_dsp_stats(out);
}

// get_proc_address "ggml_backend_hexagon_preempt_state": the same report without ending anything, with the
// current statistics of the DSP (a lost session is not asked). May be called from a monitor thread.
static int htp_session_state(ggml_hexagon_session * sess, htp_preempt_end_report * out, bool * out_has_handle = nullptr) {
    std::lock_guard<std::mutex> lock(sess->guard.monitor_mtx);
    if (out_has_handle) {
        *out_has_handle = sess->valid_handle;
    }
    htp_session_fill_report(sess, out);
    if (!sess->guard.ended && !sess->guard.lost && sess->valid_handle) {
        uint32_t w[HTP_PREEMPT_STATS_WORDS] = {};
        out->stats_valid = sess->guard.monitor.stats(sess->handle, w, 2000) == AEE_SUCCESS ? 1u : 0u;
        std::memcpy(out->words, w, sizeof(w));
        htp_session_apply_dsp_stats(out);
    }
    return AEE_SUCCESS;
}

static std::mutex g_htp_session_end_mtx;

// get_proc_address "ggml_backend_hexagon_preempt_end": end the session of a device and report how it ended.
// For test runs. The caller has freed its backends, buffers and events; the device cannot be used again in
// this process. Another call returns the same report.
static int htp_session_end(ggml_hexagon_session * sess, htp_preempt_end_report * out) {
    std::lock_guard<std::mutex> lock(g_htp_session_end_mtx);
    if (!sess->guard.ended) {
        if (!sess->guard.close_if_unused()) {
            GGML_LOG_ERROR("ggml-hex: %s cannot end, %u backends, buffers, events, comm contexts, or cross-device fence references are still in use\n",
                           sess->c_name(), (unsigned) sess->guard.users);
            return AEE_EITEMBUSY;
        }
        try {
            sess->flush_sync();
        } catch (const std::exception & exc) {
            htp_session_note_failure(sess, "flush_sync", (uint32_t) AEE_EFAILED, exc.what());
        }
        sess->release();
    }
    htp_session_fill_report(sess, out);
    return AEE_SUCCESS;
}

#endif /* HTP_PREEMPT_SESSION_H */
