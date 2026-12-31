// Native Linux STUB host tests for Hexagon autonomous preemption handshake,
// bounded failure/quarantine handling, buffer write/clear protection, per-slot
// fence pool isolation, DSP unmap error reporting, and concurrent stats queries.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-cpp.h"
#include "htp/htp-ops.h"
#include "htp/htp-preempt.h"
#include "htp_iface.h"
#include "dspqueue.h"

#include <dlfcn.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#define CHECK(cond)                                                                              \
    do {                                                                                         \
        if (!(cond)) {                                                                           \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                      \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

using preempt_stats_fn = int (*)(ggml_backend_dev_t, uint32_t *, int);
using preempt_end_fn   = int (*)(ggml_backend_dev_t, htp_preempt_end_report *);
using preempt_state_fn = int (*)(ggml_backend_dev_t, htp_preempt_end_report *);

namespace {

std::mutex g_mtx;

decltype(&dspqueue_write)           g_real_write          = nullptr;
decltype(&dspqueue_read)            g_real_read           = nullptr;
decltype(&htp_iface_open)           g_real_open           = nullptr;
decltype(&htp_iface_close)          g_real_close          = nullptr;
decltype(&htp_iface_preempt_config) g_real_preempt_config = nullptr;
decltype(&htp_iface_preempt_stats)  g_real_preempt_stats  = nullptr;
decltype(&htp_iface_stop)           g_real_stop           = nullptr;
decltype(&htp_iface_start)          g_real_start          = nullptr;

// Fault-injection knobs
std::atomic<uint32_t>   g_inject_rsp_flags{0};
std::atomic<bool>       g_inject_read_expire{false};
std::atomic<dspqueue_t> g_fault_queue{nullptr};
std::atomic<bool>       g_defer_reads{false};
std::atomic<bool>       g_inject_bad_post_start{false};
std::atomic<bool>       g_inject_wrong_skel{false};
std::atomic<bool>       g_callback_main{false};
std::atomic<bool>       g_inject_dsp_unmap_err{false};
std::atomic<bool>       g_clear_stub_fence_writes{false};
std::atomic<int>        g_stop_calls{0};
std::atomic<int>        g_start_calls{0};
std::atomic<int>        g_write_calls{0};
std::atomic<int>        g_post_start_faults_left{0};

struct observed_fence_op {
    uint64_t addr;
    uint32_t seq;
    bool     is_signal;
};
std::vector<observed_fence_op> g_fence_ops;

struct deferred_write {
    uint32_t             flags;
    dspqueue_buffer      buffer;
    std::vector<uint8_t> message;
};
std::unordered_map<dspqueue_t, std::deque<deferred_write>> g_deferred;

ggml_backend_reg_t load_hexagon_and_bind() {
    ggml_backend_load_all();
    ggml_backend_dev_t dev0 = ggml_backend_dev_by_name("HTP0");
    CHECK(dev0 != nullptr);
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev0);
    CHECK(reg != nullptr);

    void * proc = ggml_backend_reg_get_proc_address(reg, "ggml_backend_hexagon_preempt_stats");
    CHECK(proc != nullptr);
    Dl_info info {};
    CHECK(dladdr(proc, &info) != 0 && info.dli_fname != nullptr);
    void * mod = dlopen(info.dli_fname, RTLD_NOW | RTLD_NOLOAD);
    CHECK(mod != nullptr);

    g_real_write          = reinterpret_cast<decltype(g_real_write)>(dlsym(mod, "dspqueue_write"));
    g_real_read           = reinterpret_cast<decltype(g_real_read)>(dlsym(mod, "dspqueue_read"));
    g_real_open           = reinterpret_cast<decltype(g_real_open)>(dlsym(mod, "htp_iface_open"));
    g_real_close          = reinterpret_cast<decltype(g_real_close)>(dlsym(mod, "htp_iface_close"));
    g_real_preempt_config = reinterpret_cast<decltype(g_real_preempt_config)>(dlsym(mod, "htp_iface_preempt_config"));
    g_real_preempt_stats  = reinterpret_cast<decltype(g_real_preempt_stats)>(dlsym(mod, "htp_iface_preempt_stats"));
    g_real_stop           = reinterpret_cast<decltype(g_real_stop)>(dlsym(mod, "htp_iface_stop"));
    g_real_start          = reinterpret_cast<decltype(g_real_start)>(dlsym(mod, "htp_iface_start"));
    dlclose(mod);

    CHECK(g_real_write && g_real_write != dspqueue_write);
    CHECK(g_real_read && g_real_read != dspqueue_read);
    CHECK(g_real_open && g_real_close && g_real_preempt_config);
    CHECK(g_real_preempt_stats && g_real_preempt_stats != htp_iface_preempt_stats);
    CHECK(g_real_stop && g_real_stop != htp_iface_stop);
    CHECK(g_real_start && g_real_start != htp_iface_start);
    return reg;
}

void flush_deferred_for(dspqueue_t q) {
    std::deque<deferred_write> todo;
    {
        std::lock_guard<std::mutex> lock(g_mtx);
        auto it = g_deferred.find(q);
        if (it != g_deferred.end()) {
            todo.swap(it->second);
        }
    }
    for (auto & d : todo) {
        (void) g_real_write(q, d.flags, 1, &d.buffer, (uint32_t) d.message.size(), d.message.data(), 0);
    }
}

void run_tiny_add(ggml_backend_t backend, ggml_backend_buffer_t & out_buf, ggml_status & out_status,
                  ggml_backend_sched_t sched = nullptr) {
    const size_t ctx_sz = ggml_tensor_overhead() * 8 + ggml_graph_overhead();
    std::vector<uint8_t> mem(ctx_sz);
    ggml_init_params ip = { ctx_sz, mem.data(), true };
    ggml_context * ctx = ggml_init(ip);
    CHECK(ctx != nullptr);

    ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 32);
    ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 32);
    ggml_tensor * c = ggml_add(ctx, a, b);

    if (out_buf) {
        ggml_backend_buffer_free(out_buf);
    }
    out_buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    CHECK(out_buf != nullptr);

    std::vector<float> va(32, 2.0f);
    std::vector<float> vb(32, 3.0f);
    ggml_backend_tensor_set(a, va.data(), 0, va.size() * sizeof(float));
    ggml_backend_tensor_set(b, vb.data(), 0, vb.size() * sizeof(float));

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, c);
    if (sched) {
        CHECK(ggml_backend_sched_alloc_graph(sched, gf));
        CHECK(ggml_backend_sched_get_tensor_backend(sched, c) == backend);
        out_status = ggml_backend_sched_graph_compute(sched, gf);
        ggml_backend_sched_reset(sched);
    } else {
        out_status = ggml_backend_graph_compute(backend, gf);
    }
    ggml_free(ctx);
}

} // namespace

extern "C" int dspqueue_write(dspqueue_t queue, uint32_t flags, uint32_t num_buffers,
                              struct dspqueue_buffer * buffers, uint32_t message_length,
                              const uint8_t * message, uint32_t timeout_us) {
    CHECK(g_real_write != nullptr);
    g_write_calls.fetch_add(1);
    if (num_buffers == 1 && buffers && buffers[0].ptr && message && message_length >= sizeof(htp_opbatch_req)) {
        const auto & req  = *reinterpret_cast<const htp_opbatch_req *>(message);
        const auto * bufs = static_cast<const htp_buf_desc *>(buffers[0].ptr);
        const auto * tens = reinterpret_cast<const htp_tensor *>(bufs + req.n_bufs);
        const auto * ops  = reinterpret_cast<const htp_op_desc *>(tens + req.n_tensors);
        std::lock_guard<std::mutex> lock(g_mtx);
        for (uint32_t i = 0; i < req.n_ops; ++i) {
            if (ops[i].opcode != HTP_OP_FENCE) {
                continue;
            }
            const uint16_t ti = ops[i].src[0];
            if (ti >= req.n_tensors) {
                continue;
            }
            const auto & t = tens[ti];
            if (t.bi >= req.n_bufs || t.data > bufs[t.bi].size || bufs[t.bi].size - t.data < 8) {
                continue;
            }
            g_fence_ops.push_back({ bufs[t.bi].base + t.data, (uint32_t) ops[i].params[0], ops[i].params[1] != 0 });
        }
    }
    if (g_defer_reads.load() && num_buffers == 1 && buffers && message && message_length > 0) {
        std::lock_guard<std::mutex> lock(g_mtx);
        g_deferred[queue].push_back({ flags, buffers[0], std::vector<uint8_t>(message, message + message_length) });
        return AEE_SUCCESS;
    }
    int rc = g_real_write(queue, flags, num_buffers, buffers, message_length, message, timeout_us);
    if (rc == AEE_SUCCESS && g_clear_stub_fence_writes.load() &&
        num_buffers == 1 && buffers && buffers[0].ptr && message && message_length >= sizeof(htp_opbatch_req)) {
        // Simulate a DSP batch that failed to map/publish its signal fences before returning a response.
        const auto & req  = *reinterpret_cast<const htp_opbatch_req *>(message);
        const auto * bufs = static_cast<const htp_buf_desc *>(buffers[0].ptr);
        const auto * tens = reinterpret_cast<const htp_tensor *>(bufs + req.n_bufs);
        const auto * ops  = reinterpret_cast<const htp_op_desc *>(tens + req.n_tensors);
        for (uint32_t i = 0; i < req.n_ops; ++i) {
            if (ops[i].opcode == HTP_OP_FENCE && ops[i].params[1] != 0) {
                const uint16_t ti = ops[i].src[0];
                if (ti < req.n_tensors && tens[ti].bi < req.n_bufs) {
                    const uint64_t addr = bufs[tens[ti].bi].base + tens[ti].data;
                    auto * slot = reinterpret_cast<volatile std::atomic<uint32_t> *>(static_cast<uintptr_t>(addr));
                    slot[0].store(0u, std::memory_order_relaxed);
                    slot[1].store(0u, std::memory_order_release);
                }
            }
        }
    }
    return rc;
}

extern "C" int dspqueue_read(dspqueue_t queue, uint32_t * flags, uint32_t max_buffers, uint32_t * num_buffers,
                             struct dspqueue_buffer * buffers, uint32_t max_message_length, uint32_t * message_length,
                             uint8_t * message, uint32_t timeout_us) {
    CHECK(g_real_read != nullptr);
    dspqueue_t fq = g_fault_queue.load();
    if (g_inject_read_expire.load() && (fq == nullptr || fq == queue)) {
        return AEE_EEXPIRED;
    }
    if (g_defer_reads.load()) {
        flush_deferred_for(queue);
    }
    int rc = g_real_read(queue, flags, max_buffers, num_buffers, buffers, max_message_length, message_length, message, timeout_us);
    if (rc == AEE_SUCCESS && message && message_length && *message_length >= sizeof(htp_opbatch_rsp)) {
        uint32_t extra = g_inject_rsp_flags.load();
        if (extra != 0u && (fq == nullptr || fq == queue)) {
            auto * rsp = reinterpret_cast<htp_opbatch_rsp *>(message);
            rsp->preempt_flags |= extra;
        }
    }
    return rc;
}

extern "C" AEEResult htp_iface_start(remote_handle64 h, uint32_t sess_id, uint64_t dsp_queue_id,
                                     uint32_t n_hvx, uint32_t n_hmx, uint64_t vtcm_size,
                                     uint64_t max_vmem, uint32_t power_mode) {
    CHECK(g_real_start != nullptr);
    g_start_calls.fetch_add(1);
    return g_real_start(h, sess_id, dsp_queue_id, n_hvx, n_hmx, vtcm_size, max_vmem, power_mode);
}

extern "C" AEEResult htp_iface_stop(remote_handle64 h) {
    CHECK(g_real_stop != nullptr);
    g_stop_calls.fetch_add(1);
    return g_real_stop(h);
}

extern "C" AEEResult htp_iface_preempt_stats(remote_handle64 h, uint32_t version, uint32_t * words, int wordsLen) {
    CHECK(g_real_preempt_stats != nullptr);
    AEEResult rc = g_real_preempt_stats(h, version, words, wordsLen);
    if (rc != AEE_SUCCESS || !words || wordsLen < HTP_PREEMPT_STATS_WORDS) {
        return rc;
    }
    if (g_inject_wrong_skel.load()) {
        words[HTP_PREEMPT_STAT_BUILD_FLAGS] ^= 1u << HTP_PREEMPT_BUILD_ARCH_SHIFT;
    }
    if (g_callback_main.load()) {
        words[HTP_PREEMPT_STAT_STATE_FLAGS] &= ~HTP_PREEMPT_FLAG_DEDICATED_MAIN;
    }
    if (g_inject_bad_post_start.load() && (words[HTP_PREEMPT_STAT_STATE_FLAGS] & HTP_PREEMPT_FLAG_STARTED) != 0u) {
        if (g_post_start_faults_left.fetch_sub(1) > 0) {
            words[HTP_PREEMPT_STAT_EFFECTIVE_MODE] =
                (words[HTP_PREEMPT_STAT_EFFECTIVE_MODE] == HTP_PREEMPT_MODE_FORCED)
                    ? HTP_PREEMPT_MODE_COOPERATIVE
                    : HTP_PREEMPT_MODE_FORCED;
        }
    }
    if (g_inject_dsp_unmap_err.load()) {
        words[HTP_PREEMPT_STAT_UNMAP_ERRORS]      = 1u;
        words[HTP_PREEMPT_STAT_FIRST_ERROR_CODE]  = (uint32_t) AEE_EBADSTATE;
        words[HTP_PREEMPT_STAT_FIRST_ERROR_STAGE] = HTP_PREEMPT_STAGE_MAP;
    }
    return rc;
}

static void suite_handshake() {
    ggml_backend_reg_t reg = load_hexagon_and_bind();

    // Exercise stub M8 contract directly: rejected config blocks start, stop clears tids/backup_ready.
    remote_handle64 h = 0;
    CHECK(g_real_open("file:///stub?&_dom=cdsp", &h) == AEE_SUCCESS);
    uint32_t ev = 0, em = 0, reason = 0, cap = 0;
    CHECK(g_real_preempt_config(h, HTP_PREEMPT_PROTO_VERSION, HTP_PREEMPT_MODE_COOPERATIVE, 1u,
                                &ev, &em, &reason, &cap) == AEE_EBADPARM);
    CHECK(reason == HTP_PREEMPT_REASON_BAD_FLAGS);
    CHECK(g_real_start(h, 0, 1, 4, 1, 8ull << 20, 1ull << 30, 0) == AEE_EUNSUPPORTED);
    CHECK(g_real_close(h) == AEE_SUCCESS);

    CHECK(g_real_open("file:///stub?&_dom=cdsp", &h) == AEE_SUCCESS);
    CHECK(g_real_preempt_config(h, HTP_PREEMPT_PROTO_VERSION, HTP_PREEMPT_MODE_COOPERATIVE, 0u,
                                &ev, &em, &reason, &cap) == AEE_SUCCESS);
    CHECK(g_real_start(h, 0, 1, 4, 1, 8ull << 20, 1ull << 30, 0) == AEE_SUCCESS);
    CHECK(g_real_stop(h) == AEE_SUCCESS);
    uint32_t w[HTP_PREEMPT_STATS_WORDS] = {};
    CHECK(g_real_preempt_stats(h, HTP_PREEMPT_PROTO_VERSION, w, HTP_PREEMPT_STATS_WORDS) == AEE_SUCCESS);
    CHECK(w[HTP_PREEMPT_STAT_REGISTERED_TIDS] == 0u);
    CHECK((w[HTP_PREEMPT_STAT_STATE_FLAGS] & HTP_PREEMPT_FLAG_BACKUP_READY) == 0u);
    CHECK((w[HTP_PREEMPT_STAT_STATE_FLAGS] & HTP_PREEMPT_FLAG_CLEAN_STOP) != 0u);
    CHECK(g_real_close(h) == AEE_SUCCESS);

    auto fn_stats = reinterpret_cast<preempt_stats_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_hexagon_preempt_stats"));
    auto fn_end   = reinterpret_cast<preempt_end_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_hexagon_preempt_end"));
    auto fn_state = reinterpret_cast<preempt_state_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_hexagon_preempt_state"));
    CHECK(fn_stats && fn_end && fn_state);

    ggml_backend_dev_t dev = ggml_backend_dev_by_name("HTP0");
    CHECK(dev != nullptr);
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    CHECK(backend != nullptr);

    ggml_backend_buffer_t buf = nullptr;
    ggml_status st = GGML_STATUS_FAILED;
    run_tiny_add(backend, buf, st);
    CHECK(st == GGML_STATUS_SUCCESS);

    uint32_t stats[HTP_PREEMPT_STATS_WORDS] = {};
    CHECK(fn_stats(dev, stats, HTP_PREEMPT_STATS_WORDS) == AEE_SUCCESS);
    CHECK(stats[HTP_PREEMPT_STAT_PROTO_VERSION] == HTP_PREEMPT_PROTO_VERSION);
    CHECK(stats[HTP_PREEMPT_STAT_GENERATION] >= 1u);

    const char * env_ap = std::getenv("GGML_HEXAGON_AUTOPREEMPT");
    if (env_ap && std::strcmp(env_ap, "1") == 0) {
        CHECK(stats[HTP_PREEMPT_STAT_EFFECTIVE_MODE] == HTP_PREEMPT_MODE_FORCED);
        CHECK((stats[HTP_PREEMPT_STAT_STATE_FLAGS] & HTP_PREEMPT_FLAG_BACKUP_READY) != 0u);
    }

    ggml_backend_buffer_free(buf);
    ggml_backend_free(backend);

    htp_preempt_end_report rep = {};
    rep.struct_size = sizeof(rep);
    CHECK(fn_end(dev, &rep) == AEE_SUCCESS);
    CHECK(rep.state == HTP_PREEMPT_END_RELEASED);
    CHECK(rep.clean_stop == 1u);
    CHECK(rep.failed == 0u);
    CHECK(rep.stats_valid == 1u);
    CHECK(rep.words[HTP_PREEMPT_STAT_RELEASED_GENERATION] == rep.generation);
}

static void suite_fatal_and_quarantine() {
    setenv("GGML_HEXAGON_DEVICES", "HTP0,HTP1", 1);
    setenv("GGML_HEXAGON_DSP_STALL_MS", "200", 1);
    setenv("GGML_HEXAGON_DIAG_WAIT", "0", 1);

    ggml_backend_reg_t reg = load_hexagon_and_bind();
    auto fn_state = reinterpret_cast<preempt_state_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_hexagon_preempt_state"));
    CHECK(fn_state != nullptr);

    // HTP_PREEMPT_FLAG_FATAL on an otherwise OK response marks HTP0 failed and
    // fails both this synchronous compute and the next one. Reads must return 0xff.
    ggml_backend_dev_t dev0 = ggml_backend_dev_by_name("HTP0");
    ggml_backend_t b0 = ggml_backend_dev_init(dev0, nullptr);
    CHECK(b0 != nullptr);
    {
        const size_t ctx_sz = ggml_tensor_overhead() * 8 + ggml_graph_overhead();
        std::vector<uint8_t> mem(ctx_sz);
        ggml_init_params ip = { ctx_sz, mem.data(), true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 64);
        ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 64);
        ggml_tensor * c = ggml_add(ctx, a, b);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, b0);
        CHECK(buf != nullptr);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, c);
        g_inject_rsp_flags.store(HTP_PREEMPT_FLAG_FATAL);
        CHECK(ggml_backend_graph_compute(b0, gf) == GGML_STATUS_FAILED);
        g_inject_rsp_flags.store(0);

        htp_preempt_end_report st1 = {};
        st1.struct_size = sizeof(st1);
        CHECK(fn_state(dev0, &st1) == AEE_SUCCESS);
        CHECK(st1.failed == 1u);
        CHECK(ggml_backend_graph_compute(b0, gf) == GGML_STATUS_FAILED);

        std::vector<uint8_t> out(ggml_nbytes(a), 0x11);
        ggml_backend_tensor_get(a, out.data(), 0, out.size());
        for (uint8_t byte : out) {
            CHECK(byte == 0xff);
        }
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    ggml_backend_free(b0);

    // HTP_PREEMPT_FLAG_QUARANTINED loses HTP1 and quarantines its buffers so
    // host writes/clears do not mutate shared memory, reads poison 0xff, and alloc fails.
    ggml_backend_dev_t dev1 = ggml_backend_dev_by_name("HTP1");
    ggml_backend_t b1 = ggml_backend_dev_init(dev1, nullptr);
    CHECK(b1 != nullptr);
    {
        const size_t ctx_sz = ggml_tensor_overhead() * 8 + ggml_graph_overhead();
        std::vector<uint8_t> mem(ctx_sz);
        ggml_init_params ip = { ctx_sz, mem.data(), true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 64);
        ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 64);
        ggml_tensor * c = ggml_add(ctx, a, b);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, b1);
        CHECK(buf != nullptr);

        const size_t nbytes = ggml_nbytes(a);
        std::vector<uint8_t> init_pat(nbytes, 0x42);
        ggml_backend_tensor_set(a, init_pat.data(), 0, nbytes);
        ggml_backend_tensor_set(b, init_pat.data(), 0, nbytes);

        std::vector<uint8_t> readback(nbytes, 0x00);
        ggml_backend_tensor_get(a, readback.data(), 0, nbytes);
        CHECK(readback == init_pat);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, c);
        g_inject_rsp_flags.store(HTP_PREEMPT_FLAG_QUARANTINED);
        CHECK(ggml_backend_graph_compute(b1, gf) == GGML_STATUS_FAILED);
        g_inject_rsp_flags.store(0);

        std::vector<uint8_t> bad_pat1(nbytes, 0x99);
        std::vector<uint8_t> bad_pat2(nbytes, 0x88);
        ggml_backend_tensor_set(a, bad_pat1.data(), 0, nbytes);
        ggml_backend_tensor_set_async(b1, a, bad_pat2.data(), 0, nbytes);
        ggml_backend_buffer_clear(buf, 0x00);

        const auto * raw = static_cast<const uint8_t *>(a->data);
        for (size_t i = 0; i < nbytes; i++) {
            CHECK(raw[i] == 0x42);
        }

        std::vector<uint8_t> out(nbytes, 0x11);
        ggml_backend_tensor_get(a, out.data(), 0, nbytes);
        for (uint8_t byte : out) {
            CHECK(byte == 0xff);
        }

        ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev1);
        CHECK(ggml_backend_buft_alloc_buffer(buft, 4096) == nullptr);

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    ggml_backend_free(b1);
}

static void suite_scheduler_status() {
    setenv("GGML_HEXAGON_DEVICES", "HTP0", 1);
    load_hexagon_and_bind();
    ggml_backend_t htp = ggml_backend_dev_init(ggml_backend_dev_by_name("HTP0"), nullptr);
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    CHECK(htp && cpu);
    ggml_backend_t backends[] = {htp, cpu};
    auto sched = ggml_backend_sched_new(backends, nullptr, 2, GGML_DEFAULT_GRAPH_SIZE, false, false);
    CHECK(sched != nullptr);

    ggml_backend_buffer_t buf = nullptr;
    ggml_status st = GGML_STATUS_FAILED;
    run_tiny_add(htp, buf, st, sched);
    CHECK(st == GGML_STATUS_SUCCESS);
    g_inject_rsp_flags.store(HTP_PREEMPT_FLAG_FATAL);
    run_tiny_add(htp, buf, st, sched);
    g_inject_rsp_flags.store(0);
    CHECK(st == GGML_STATUS_FAILED);

    ggml_backend_sched_free(sched);
    ggml_backend_buffer_free(buf);
    ggml_backend_free(htp);
    ggml_backend_free(cpu);
}

static void suite_scheduler_hostbuf() {
    setenv("GGML_HEXAGON_DEVICES", "HTP0,HTP1,HTP2,HTP3", 1);
    setenv("GGML_HEXAGON_HOSTBUF", "1", 1);
    setenv("GGML_HEXAGON_DSP_STALL_MS", "200", 1);
    setenv("GGML_HEXAGON_DIAG_WAIT", "0", 1);

    ggml_backend_reg_t reg = load_hexagon_and_bind();
    auto fn_state = reinterpret_cast<preempt_state_fn>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_hexagon_preempt_state"));
    using host_accessible_fn = bool (*)(ggml_backend_buffer_t);
    auto fn_host_acc = reinterpret_cast<host_accessible_fn>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_hexagon_host_accessible"));
    CHECK(fn_state != nullptr && fn_host_acc != nullptr);

    ggml_backend_dev_t dev0 = ggml_backend_dev_by_name("HTP0");
    ggml_backend_dev_t dev1 = ggml_backend_dev_by_name("HTP1");
    ggml_backend_dev_t dev2 = ggml_backend_dev_by_name("HTP2");
    ggml_backend_dev_t dev3 = ggml_backend_dev_by_name("HTP3");
    CHECK(dev0 && dev1 && dev2 && dev3);
    ggml_backend_t htp0 = ggml_backend_dev_init(dev0, nullptr);
    ggml_backend_t htp1 = ggml_backend_dev_init(dev1, nullptr);
    ggml_backend_t htp2 = ggml_backend_dev_init(dev2, nullptr);
    ggml_backend_t htp3 = ggml_backend_dev_init(dev3, nullptr);
    ggml_backend_t cpu  = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    CHECK(htp0 && htp1 && htp2 && htp3 && cpu);

    // Mirror llama-context.cpp: CPU backend uses HTP0-HOST when GGML_HEXAGON_HOSTBUF=1.
    ggml_backend_t backends[] = { htp0, cpu };
    ggml_backend_buffer_type_t bufts[] = {
        ggml_backend_dev_buffer_type(dev0),
        ggml_backend_dev_host_buffer_type(dev0),
    };
    CHECK(bufts[0] && bufts[1] && ggml_backend_buft_is_host(bufts[1]));
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, bufts, 2, GGML_DEFAULT_GRAPH_SIZE, false, false);
    CHECK(sched != nullptr);

    auto run_step = [&](bool expect_accessible, ggml_status expected_status) {
        const size_t ctx_sz = ggml_tensor_overhead() * 8 + ggml_graph_overhead();
        std::vector<uint8_t> mem(ctx_sz);
        ggml_context * ctx = ggml_init({ ctx_sz, mem.data(), true });
        CHECK(ctx != nullptr);

        ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 32);
        ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 32);
        ggml_set_input(a);
        ggml_set_input(b);
        ggml_tensor * c = ggml_add(ctx, a, b);

        ggml_backend_buffer_t in_buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, bufts[1]);
        CHECK(in_buf != nullptr);
        // llama.cpp asserts ggml_backend_buffer_is_host() in set_inputs() even after DSP errors.
        CHECK(ggml_backend_buffer_is_host(in_buf));
        CHECK(ggml_backend_buffer_is_host(a->buffer));
        CHECK(fn_host_acc(a->buffer) == expect_accessible);

        std::vector<float> va(32, 2.0f);
        std::vector<float> vb(32, 3.0f);
        ggml_backend_tensor_set(a, va.data(), 0, va.size() * sizeof(float));
        ggml_backend_tensor_set(b, vb.data(), 0, vb.size() * sizeof(float));

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, c);
        CHECK(ggml_backend_sched_alloc_graph(sched, gf));
        ggml_status st = ggml_backend_sched_graph_compute(sched, gf);
        CHECK(st == expected_status);

        if (!expect_accessible) {
            // Raw-pointer copy from a failed HTP0-HOST buffer to CPU must still poison with 0xff.
            std::vector<uint8_t> cpu_mem(ctx_sz);
            ggml_context * cpu_ctx = ggml_init({ ctx_sz, cpu_mem.data(), true });
            ggml_tensor * cpu_dst = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_F32, 32);
            ggml_backend_buffer_t cpu_buf = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu);
            CHECK(cpu_buf != nullptr);
            std::memset(cpu_dst->data, 0x11, ggml_nbytes(cpu_dst));
            CHECK(!ggml_backend_buffer_copy_tensor(a, cpu_dst));
            ggml_backend_tensor_copy(a, cpu_dst);
            const auto * raw = static_cast<const uint8_t *>(cpu_dst->data);
            for (size_t i = 0; i < ggml_nbytes(cpu_dst); ++i) {
                CHECK(raw[i] == 0xff);
            }
            ggml_backend_buffer_free(cpu_buf);
            ggml_free(cpu_ctx);
        }

        ggml_backend_sched_reset(sched);
        ggml_backend_buffer_free(in_buf);
        ggml_free(ctx);
    };

    run_step(true, GGML_STATUS_SUCCESS);

    g_inject_rsp_flags.store(HTP_PREEMPT_FLAG_FATAL);
    run_step(true, GGML_STATUS_FAILED);
    g_inject_rsp_flags.store(0);

    // Next decode after FATAL must keep ggml_backend_buffer_is_host() true without aborting,
    // gate raw-pointer copies via hexagon_host_accessible(), and still fail graph_compute.
    run_step(false, GGML_STATUS_FAILED);

    // Scheduler copy_callback must still run for CPU weights, but must be skipped for Hexagon-backed
    // host weights so quarantined HTP0-HOST weights go through the guarded copy fallback.
    {
        const size_t ctx_sz = ggml_tensor_overhead() * 16 + ggml_graph_overhead();
        std::vector<uint8_t> mw_h(ctx_sz), mw_c(ctx_sz), mx1(ctx_sz);
        ggml_context * ctx_wh = ggml_init({ ctx_sz, mw_h.data(), true });
        ggml_context * ctx_wc = ggml_init({ ctx_sz, mw_c.data(), true });
        ggml_context * ctx_x1 = ggml_init({ ctx_sz, mx1.data(), true });
        CHECK(ctx_wh && ctx_wc && ctx_x1);

        ggml_tensor * w_hex = ggml_new_tensor_1d(ctx_wh, GGML_TYPE_F32, 32);
        ggml_tensor * w_cpu = ggml_new_tensor_1d(ctx_wc, GGML_TYPE_F32, 32);
        ggml_tensor * x1    = ggml_new_tensor_1d(ctx_x1, GGML_TYPE_F32, 32);

        ggml_backend_buffer_t bufw_h = ggml_backend_alloc_ctx_tensors_from_buft(ctx_wh, bufts[1]);
        ggml_backend_buffer_t bufw_c = ggml_backend_alloc_ctx_tensors(ctx_wc, cpu);
        ggml_backend_buffer_t bufx1  = ggml_backend_alloc_ctx_tensors(ctx_x1, htp1);
        CHECK(bufw_h && bufw_c && bufx1);
        ggml_backend_buffer_set_usage(bufw_h, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_buffer_set_usage(bufw_c, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        std::vector<float> vpat(32, 1.5f);
        ggml_backend_tensor_set(w_hex, vpat.data(), 0, vpat.size() * sizeof(float));
        ggml_backend_tensor_set(w_cpu, vpat.data(), 0, vpat.size() * sizeof(float));
        ggml_backend_tensor_set(x1, vpat.data(), 0, vpat.size() * sizeof(float));

        // Quarantine HTP0 so w_hex is quarantined while HTP1 is healthy.
        ggml_backend_event_t ev0 = ggml_backend_event_new(dev0);
        CHECK(ev0 != nullptr);
        g_inject_rsp_flags.store(HTP_PREEMPT_FLAG_QUARANTINED);
        ggml_backend_event_record(ev0, htp0);
        ggml_backend_event_synchronize(ev0);
        ggml_backend_synchronize(htp0);
        g_inject_rsp_flags.store(0);
        ggml_backend_event_free(ev0);

        htp_preempt_end_report st0 = {};
        st0.struct_size = sizeof(st0);
        CHECK(fn_state(dev0, &st0) == AEE_SUCCESS);
        CHECK(st0.state == HTP_PREEMPT_END_QUARANTINED);
        CHECK(!fn_host_acc(w_hex->buffer));

        ggml_backend_t cb_backends[] = { htp1, cpu };
        ggml_backend_sched_t sched_cb = ggml_backend_sched_new(cb_backends, nullptr, 2, GGML_DEFAULT_GRAPH_SIZE, false, false);
        CHECK(sched_cb != nullptr);

        int cb_calls = 0;
        auto copy_cb = [](ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst,
                          ggml_cgraph *, void * user_data) -> bool {
            ++(*static_cast<int *>(user_data));
            ggml_backend_tensor_set_async(backend, dst, src->data, 0, ggml_nbytes(src));
            return true;
        };
        ggml_backend_sched_set_copy_callback(sched_cb, copy_cb, &cb_calls);

        // Plain CPU weight uses callback_copy normally.
        {
            std::vector<uint8_t> mg(ctx_sz);
            ggml_context * ctx_g = ggml_init({ ctx_sz, mg.data(), true });
            ggml_tensor * out = ggml_add(ctx_g, w_cpu, x1);
            ggml_cgraph * gf = ggml_new_graph(ctx_g);
            ggml_build_forward_expand(gf, out);
            ggml_backend_sched_set_tensor_backend(sched_cb, out, htp1);
            CHECK(ggml_backend_sched_alloc_graph(sched_cb, gf));
            CHECK(ggml_backend_sched_graph_compute(sched_cb, gf) == GGML_STATUS_SUCCESS);
            CHECK(cb_calls == 1);
            ggml_backend_sched_reset(sched_cb);
            ggml_free(ctx_g);
        }

        // Quarantined HTP0-HOST weight must bypass callback_copy, poison the copy, and fail HTP1.
        {
            cb_calls = 0;
            std::vector<uint8_t> mg(ctx_sz);
            ggml_context * ctx_g = ggml_init({ ctx_sz, mg.data(), true });
            ggml_tensor * out = ggml_add(ctx_g, w_hex, x1);
            ggml_cgraph * gf = ggml_new_graph(ctx_g);
            ggml_build_forward_expand(gf, out);
            ggml_backend_sched_set_tensor_backend(sched_cb, out, htp1);
            CHECK(ggml_backend_sched_alloc_graph(sched_cb, gf));
            ggml_tensor * w_hex_cpy = out->src[0];
            CHECK(w_hex_cpy != nullptr && w_hex_cpy != w_hex && w_hex_cpy->buffer != nullptr);
            CHECK(ggml_backend_sched_graph_compute(sched_cb, gf) == GGML_STATUS_FAILED);
            CHECK(cb_calls == 0);
            const auto * cpy_raw = static_cast<const uint8_t *>(w_hex_cpy->data);
            for (size_t i = 0; i < ggml_nbytes(w_hex_cpy); ++i) {
                CHECK(cpy_raw[i] == 0xff);
            }
            htp_preempt_end_report st1 = {};
            st1.struct_size = sizeof(st1);
            CHECK(fn_state(dev1, &st1) == AEE_SUCCESS);
            CHECK(st1.failed == 1u);
            ggml_backend_sched_reset(sched_cb);
            ggml_free(ctx_g);
        }

        ggml_backend_sched_free(sched_cb);
        ggml_backend_buffer_free(bufx1);
        ggml_backend_buffer_free(bufw_c);
        ggml_backend_buffer_free(bufw_h);
        ggml_free(ctx_x1);
        ggml_free(ctx_wc);
        ggml_free(ctx_wh);
    }

    // Scheduler prefetch must skip Hexagon-backed host destinations (HTP2-HOST) so a quarantine
    // discovered during get_tensor_async flush never poisons a newly quarantined host buffer.
    {
        ggml_backend_t pf_backends[] = { htp2, htp3, cpu };
        ggml_backend_buffer_type_t pf_bufts[] = {
            ggml_backend_dev_buffer_type(dev2),
            ggml_backend_dev_buffer_type(dev3),
            ggml_backend_dev_host_buffer_type(dev2),
        };
        ggml_backend_sched_t sched_pf = ggml_backend_sched_new(pf_backends, pf_bufts, 3, GGML_DEFAULT_GRAPH_SIZE, false, false);
        CHECK(sched_pf != nullptr);

        const size_t ctx_sz = ggml_tensor_overhead() * 16 + ggml_graph_overhead();
        std::vector<uint8_t> minp(ctx_sz), mg(ctx_sz);
        ggml_context * ctx_in = ggml_init({ ctx_sz, minp.data(), true });
        ggml_context * ctx_g  = ggml_init({ ctx_sz, mg.data(), true });
        CHECK(ctx_in && ctx_g);

        ggml_tensor * in0 = ggml_new_tensor_1d(ctx_in, GGML_TYPE_F32, 32);
        ggml_tensor * in1 = ggml_new_tensor_1d(ctx_in, GGML_TYPE_F32, 32);
        ggml_set_input(in0);
        ggml_set_input(in1);
        ggml_backend_buffer_t in_buf = ggml_backend_alloc_ctx_tensors(ctx_in, htp2);
        CHECK(in_buf != nullptr);
        std::vector<float> v1(32, 1.0f);
        ggml_backend_tensor_set(in0, v1.data(), 0, v1.size() * sizeof(float));
        ggml_backend_tensor_set(in1, v1.data(), 0, v1.size() * sizeof(float));

        ggml_tensor * t0  = ggml_add(ctx_g, in0, in1);
        ggml_tensor * t1  = ggml_add(ctx_g, t0, t0);
        ggml_tensor * t2  = ggml_add(ctx_g, t1, t1);
        ggml_tensor * out = ggml_concat(ctx_g, t0, t2, 0);
        ggml_cgraph * gf  = ggml_new_graph(ctx_g);
        ggml_build_forward_expand(gf, out);

        ggml_backend_sched_set_tensor_backend(sched_pf, t0, htp2);
        ggml_backend_sched_set_tensor_backend(sched_pf, t1, htp3);
        ggml_backend_sched_set_tensor_backend(sched_pf, t2, htp2);
        ggml_backend_sched_set_tensor_backend(sched_pf, out, cpu);
        CHECK(ggml_backend_sched_alloc_graph(sched_pf, gf));
        CHECK(ggml_backend_sched_get_n_splits(sched_pf) == 4);

        ggml_tensor * t0_cpy = out->src[0];
        CHECK(t0_cpy != nullptr && t0_cpy != t0 && t0_cpy->buffer != nullptr);
        CHECK(ggml_backend_buffer_is_host(t0_cpy->buffer) && fn_host_acc(t0_cpy->buffer));
        CHECK(t0_cpy->data != out->data);

        std::vector<uint8_t> pf_pat(ggml_nbytes(t0_cpy), 0x5a);
        ggml_backend_tensor_set(t0_cpy, pf_pat.data(), 0, pf_pat.size());
        g_inject_rsp_flags.store(HTP_PREEMPT_FLAG_QUARANTINED);
        CHECK(ggml_backend_sched_graph_compute(sched_pf, gf) == GGML_STATUS_FAILED);
        g_inject_rsp_flags.store(0);

        htp_preempt_end_report st2 = {};
        st2.struct_size = sizeof(st2);
        CHECK(fn_state(dev2, &st2) == AEE_SUCCESS);
        CHECK(st2.state == HTP_PREEMPT_END_QUARANTINED);

        // Input copy slot in quarantined HTP2-HOST must not be overwritten with 0xff by prefetch.
        CHECK(std::memcmp(t0_cpy->data, pf_pat.data(), pf_pat.size()) == 0);

        ggml_backend_sched_reset(sched_pf);
        ggml_backend_sched_free(sched_pf);
        ggml_backend_buffer_free(in_buf);
        ggml_free(ctx_g);
        ggml_free(ctx_in);
    }

    ggml_backend_sched_free(sched);
    ggml_backend_free(htp3);
    ggml_backend_free(htp2);
    ggml_backend_free(htp1);
    ggml_backend_free(htp0);
    ggml_backend_free(cpu);
}

static void suite_virt_copy_quarantine() {
    // Numeric GGML_HEXAGON_DEVICES creates virtual sessions HTP0..HTP3 sharing physical HTP0.
    setenv("GGML_HEXAGON_DEVICES", "4", 1);
    setenv("GGML_HEXAGON_HOSTBUF", "1", 1);
    setenv("GGML_HEXAGON_DSP_STALL_MS", "200", 1);
    setenv("GGML_HEXAGON_DIAG_WAIT", "0", 1);

    ggml_backend_reg_t reg = load_hexagon_and_bind();
    auto fn_state = reinterpret_cast<preempt_state_fn>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_hexagon_preempt_state"));
    using host_accessible_fn = bool (*)(ggml_backend_buffer_t);
    auto fn_host_acc = reinterpret_cast<host_accessible_fn>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_hexagon_host_accessible"));
    CHECK(fn_state != nullptr && fn_host_acc != nullptr);

    ggml_backend_dev_t dev0 = ggml_backend_dev_by_name("HTP0");
    ggml_backend_dev_t dev1 = ggml_backend_dev_by_name("HTP1");
    ggml_backend_dev_t dev2 = ggml_backend_dev_by_name("HTP2");
    ggml_backend_dev_t dev3 = ggml_backend_dev_by_name("HTP3");
    CHECK(dev0 && dev1 && dev2 && dev3);
    ggml_backend_t b0 = ggml_backend_dev_init(dev0, nullptr);
    ggml_backend_t b1 = ggml_backend_dev_init(dev1, nullptr);
    ggml_backend_t b2 = ggml_backend_dev_init(dev2, nullptr);
    ggml_backend_t b3 = ggml_backend_dev_init(dev3, nullptr);
    CHECK(b0 && b1 && b2 && b3);

    const size_t ctx_sz = ggml_tensor_overhead() * 8 + ggml_graph_overhead();
    std::vector<uint8_t> m0(ctx_sz), m1(ctx_sz), m2(ctx_sz), m3(ctx_sz);
    ggml_context * ctx0 = ggml_init({ ctx_sz, m0.data(), true });
    ggml_context * ctx1 = ggml_init({ ctx_sz, m1.data(), true });
    ggml_context * ctx2 = ggml_init({ ctx_sz, m2.data(), true });
    ggml_context * ctx3 = ggml_init({ ctx_sz, m3.data(), true });
    CHECK(ctx0 && ctx1 && ctx2 && ctx3);

    ggml_tensor * src0 = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, 64);
    ggml_tensor * dst1 = ggml_new_tensor_1d(ctx1, GGML_TYPE_F32, 64);
    ggml_tensor * src2 = ggml_new_tensor_1d(ctx2, GGML_TYPE_F32, 64);
    ggml_tensor * dst3 = ggml_new_tensor_1d(ctx3, GGML_TYPE_F32, 64);

    ggml_backend_buffer_t buf0 = ggml_backend_alloc_ctx_tensors_from_buft(ctx0, ggml_backend_dev_host_buffer_type(dev0));
    ggml_backend_buffer_t buf1 = ggml_backend_alloc_ctx_tensors(ctx1, b1);
    ggml_backend_buffer_t buf2 = ggml_backend_alloc_ctx_tensors_from_buft(ctx2, ggml_backend_dev_host_buffer_type(dev2));
    ggml_backend_buffer_t buf3 = ggml_backend_alloc_ctx_tensors(ctx3, b3);
    CHECK(buf0 && buf1 && buf2 && buf3);

    std::vector<uint8_t> pat_src0(ggml_nbytes(src0), 0x3a);
    std::vector<uint8_t> pat_dst1(ggml_nbytes(dst1), 0x7b);
    std::vector<uint8_t> pat_src2(ggml_nbytes(src2), 0x5c);
    std::vector<uint8_t> pat_dst3(ggml_nbytes(dst3), 0x6d);
    ggml_backend_tensor_set(src0, pat_src0.data(), 0, pat_src0.size());
    ggml_backend_tensor_set(dst1, pat_dst1.data(), 0, pat_dst1.size());
    ggml_backend_tensor_set(src2, pat_src2.data(), 0, pat_src2.size());
    ggml_backend_tensor_set(dst3, pat_dst3.data(), 0, pat_dst3.size());

    // Case A (virtual-peer TOCTOU): HTP1 waits on HTP0's unflushed event (adding HTP0 to HTP1->virt_peers).
    // HTP0 still appears healthy before ggml_backend_tensor_copy(src0, dst1), then gets quarantined
    // during flush. dst1 must be poisoned with 0xff (never 0x3a from quarantined src0) and HTP1 must fail.
    ggml_backend_event_t ev0 = ggml_backend_event_new(dev0);
    CHECK(ev0 != nullptr);
    ggml_backend_event_record(ev0, b0);
    ggml_backend_event_wait(b1, ev0);
    CHECK(fn_host_acc(src0->buffer));

    g_inject_rsp_flags.store(HTP_PREEMPT_FLAG_QUARANTINED);
    ggml_backend_tensor_copy(src0, dst1);
    g_inject_rsp_flags.store(0);
    ggml_backend_event_free(ev0);

    htp_preempt_end_report st0 = {};
    st0.struct_size = sizeof(st0);
    CHECK(fn_state(dev0, &st0) == AEE_SUCCESS);
    CHECK(st0.state == HTP_PREEMPT_END_QUARANTINED);
    CHECK(st0.failed == 1u);

    const auto * dst1_raw = static_cast<const uint8_t *>(dst1->data);
    for (size_t i = 0; i < ggml_nbytes(dst1); ++i) {
        CHECK(dst1_raw[i] == 0xff);
    }
    htp_preempt_end_report st1 = {};
    st1.struct_size = sizeof(st1);
    CHECK(fn_state(dev1, &st1) == AEE_SUCCESS);
    CHECK(st1.failed == 1u);
    ggml_backend_buffer_t check_buf1 = nullptr;
    ggml_status check_st1 = GGML_STATUS_SUCCESS;
    run_tiny_add(b1, check_buf1, check_st1);
    CHECK(check_st1 == GGML_STATUS_FAILED);
    ggml_backend_buffer_free(check_buf1);

    // Case B (independent unflushed src): HTP3 has no peer link to HTP2, but HTP2 has an unflushed
    // event that gets quarantined when copy_tensor flushes src before inspecting either tensor.
    ggml_backend_event_t ev2 = ggml_backend_event_new(dev2);
    CHECK(ev2 != nullptr);
    ggml_backend_event_record(ev2, b2);
    CHECK(fn_host_acc(src2->buffer));

    g_inject_rsp_flags.store(HTP_PREEMPT_FLAG_QUARANTINED);
    ggml_backend_tensor_copy(src2, dst3);
    g_inject_rsp_flags.store(0);
    ggml_backend_event_free(ev2);

    htp_preempt_end_report st2 = {};
    st2.struct_size = sizeof(st2);
    CHECK(fn_state(dev2, &st2) == AEE_SUCCESS);
    CHECK(st2.state == HTP_PREEMPT_END_QUARANTINED);

    const auto * dst3_raw = static_cast<const uint8_t *>(dst3->data);
    for (size_t i = 0; i < ggml_nbytes(dst3); ++i) {
        CHECK(dst3_raw[i] == 0xff);
    }
    htp_preempt_end_report st3 = {};
    st3.struct_size = sizeof(st3);
    CHECK(fn_state(dev3, &st3) == AEE_SUCCESS);
    CHECK(st3.failed == 1u);
    ggml_backend_buffer_t check_buf3 = nullptr;
    ggml_status check_st3 = GGML_STATUS_SUCCESS;
    run_tiny_add(b3, check_buf3, check_st3);
    CHECK(check_st3 == GGML_STATUS_FAILED);
    ggml_backend_buffer_free(check_buf3);

    ggml_backend_buffer_free(buf3);
    ggml_backend_buffer_free(buf2);
    ggml_backend_buffer_free(buf1);
    ggml_backend_buffer_free(buf0);
    ggml_free(ctx3);
    ggml_free(ctx2);
    ggml_free(ctx1);
    ggml_free(ctx0);
    ggml_backend_free(b3);
    ggml_backend_free(b2);
    ggml_backend_free(b1);
    ggml_backend_free(b0);
}

static void suite_multi_dev_fences() {
    setenv("GGML_HEXAGON_DEVICES", "HTP0,HTP1,HTP2", 1);
    setenv("GGML_HEXAGON_DSP_STALL_MS", "200", 1);
    setenv("GGML_HEXAGON_DIAG_WAIT", "0", 1);

    ggml_backend_reg_t reg = load_hexagon_and_bind();
    auto fn_state = reinterpret_cast<preempt_state_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_hexagon_preempt_state"));
    auto fn_end   = reinterpret_cast<preempt_end_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_hexagon_preempt_end"));
    CHECK(fn_state && fn_end);

    ggml_backend_dev_t dev0 = ggml_backend_dev_by_name("HTP0");
    ggml_backend_dev_t dev1 = ggml_backend_dev_by_name("HTP1");
    ggml_backend_dev_t dev2 = ggml_backend_dev_by_name("HTP2");
    CHECK(dev0 && dev1 && dev2);
    ggml_backend_t b0 = ggml_backend_dev_init(dev0, nullptr);
    ggml_backend_t b1 = ggml_backend_dev_init(dev1, nullptr);
    ggml_backend_t b2 = ggml_backend_dev_init(dev2, nullptr);
    CHECK(b0 && b1 && b2);

    // Delayed cross-device consumer keeps the producer's fence slot pinned from
    // enqueue until the consumer batch finishes; producer free + realloc must not recycle
    // or clear the slot early, and the slot must recycle cleanly once the consumer completes.
    {
        {
            std::lock_guard<std::mutex> lock(g_mtx);
            g_fence_ops.clear();
        }
        ggml_backend_event_t ev_prod = ggml_backend_event_new(dev0);
        CHECK(ev_prod != nullptr);
        ggml_backend_event_record(ev_prod, b0);
        ggml_backend_event_wait(b1, ev_prod);  // consumer wait queued on HTP1, not yet flushed
        ggml_backend_event_synchronize(ev_prod);
        ggml_backend_event_free(ev_prod);

        uint64_t slot_ev = 0;
        uint32_t seq_ev  = 0;
        {
            std::lock_guard<std::mutex> lock(g_mtx);
            CHECK(!g_fence_ops.empty());
            CHECK(g_fence_ops.back().is_signal);
            slot_ev = g_fence_ops.back().addr;
            seq_ev  = g_fence_ops.back().seq;
        }
        CHECK(slot_ev != 0 && seq_ev != 0);

        ggml_backend_event_t ev_reuse = ggml_backend_event_new(dev0);
        CHECK(ev_reuse != nullptr);
        ggml_backend_event_record(ev_reuse, b0);
        ggml_backend_event_synchronize(ev_reuse);

        uint64_t slot_reuse = 0;
        {
            std::lock_guard<std::mutex> lock(g_mtx);
            CHECK(g_fence_ops.back().is_signal);
            slot_reuse = g_fence_ops.back().addr;
        }
        CHECK(slot_reuse != slot_ev);
        const auto * orig_slot = reinterpret_cast<const volatile std::atomic<uint32_t> *>(static_cast<uintptr_t>(slot_ev));
        CHECK(orig_slot[0].load(std::memory_order_acquire) == seq_ev);
        CHECK(orig_slot[1].load(std::memory_order_acquire) == HTP_STATUS_OK);

        // Now flush and complete the delayed consumer on HTP1.
        size_t before_wait_ops = 0;
        {
            std::lock_guard<std::mutex> lock(g_mtx);
            before_wait_ops = g_fence_ops.size();
        }
        ggml_backend_synchronize(b1);
        bool saw_consumer_wait = false;
        {
            std::lock_guard<std::mutex> lock(g_mtx);
            for (size_t i = before_wait_ops; i < g_fence_ops.size(); ++i) {
                if (!g_fence_ops[i].is_signal && g_fence_ops[i].addr == slot_ev && g_fence_ops[i].seq == seq_ev) {
                    saw_consumer_wait = true;
                }
            }
        }
        CHECK(saw_consumer_wait);

        // Free ev_reuse; both slot_ev (retired on HTP1 completion) and slot_reuse must now recycle.
        ggml_backend_event_free(ev_reuse);
        ggml_backend_event_t ev_a = ggml_backend_event_new(dev0);
        ggml_backend_event_t ev_b = ggml_backend_event_new(dev0);
        CHECK(ev_a && ev_b);
        ggml_backend_event_record(ev_a, b0);
        ggml_backend_event_synchronize(ev_a);
        uint64_t slot_a = 0;
        {
            std::lock_guard<std::mutex> lock(g_mtx);
            slot_a = g_fence_ops.back().addr;
        }
        ggml_backend_event_record(ev_b, b0);
        ggml_backend_event_synchronize(ev_b);
        uint64_t slot_b = 0;
        {
            std::lock_guard<std::mutex> lock(g_mtx);
            slot_b = g_fence_ops.back().addr;
        }
        CHECK(slot_a == slot_ev || slot_b == slot_ev);
        ggml_backend_event_free(ev_a);
        ggml_backend_event_free(ev_b);
        ggml_backend_synchronize(b0);
    }

    // Foreign fence teardown and reciprocal waits:
    // (a) Producer preempt_end returns AEE_EITEMBUSY while a delayed consumer (HTP1) still holds
    //     a queued foreign fence wait on HTP2.
    // (b) Reciprocal waits (HTP1 <-> HTP2) followed by freeing both backends without explicit
    //     synchronization drain foreign waits and allow clean preempt_end(HTP2).
    {
        ggml_backend_event_t ev2 = ggml_backend_event_new(dev2);
        ggml_backend_event_t ev1 = ggml_backend_event_new(dev1);
        CHECK(ev2 && ev1);
        ggml_backend_event_record(ev2, b2);
        ggml_backend_event_record(ev1, b1);
        ggml_backend_event_wait(b1, ev2);  // HTP1 holds foreign wait on HTP2
        ggml_backend_event_wait(b2, ev1);  // HTP2 holds foreign wait on HTP1
        ggml_backend_event_synchronize(ev2);
        ggml_backend_event_synchronize(ev1);
        ggml_backend_event_free(ev2);
        ggml_backend_event_free(ev1);
        htp_preempt_end_report pre2 = {};
        pre2.struct_size = sizeof(pre2);
        CHECK(fn_state(dev2, &pre2) == AEE_SUCCESS);
        CHECK(pre2.batches_sent > pre2.batches_answered);  // HTP2's batch with the wait is unanswered
        ggml_backend_free(b2);             // drains HTP2's foreign wait on HTP1
        b2 = nullptr;
        // The drain must happen in backend free itself (preempt_end(dev2) below could flush on its own).
        htp_preempt_end_report post2 = {};
        post2.struct_size = sizeof(post2);
        CHECK(fn_state(dev2, &post2) == AEE_SUCCESS);
        CHECK(post2.batches_sent == post2.batches_answered);

        htp_preempt_end_report busy_rep = {};
        busy_rep.struct_size = sizeof(busy_rep);
        CHECK(fn_end(dev2, &busy_rep) == AEE_EITEMBUSY);  // HTP1 still holds wait on HTP2

        ggml_backend_free(b1);             // drains HTP1's foreign wait on HTP2 without explicit sync
        b1 = ggml_backend_dev_init(dev1, nullptr);
        CHECK(b1 != nullptr);

        htp_preempt_end_report done_rep = {};
        done_rep.struct_size = sizeof(done_rep);
        CHECK(fn_end(dev2, &done_rep) == AEE_SUCCESS);
        CHECK(done_rep.state == HTP_PREEMPT_END_RELEASED);
        CHECK(done_rep.clean_stop == 1u);
    }

    // Free an event while its batch is in flight, allocate a new event, then flush the deferred response.
    g_defer_reads.store(true);
    ggml_backend_event_t ev_early = ggml_backend_event_new(dev1);
    CHECK(ev_early != nullptr);
    ggml_backend_event_record(ev_early, b1);
    ggml_backend_event_free(ev_early);

    ggml_backend_event_t ev_next = ggml_backend_event_new(dev1);
    CHECK(ev_next != nullptr);
    ggml_backend_event_record(ev_next, b1);
    g_defer_reads.store(false);
    ggml_backend_event_synchronize(ev_next);
    ggml_backend_event_free(ev_next);

    // Lost-consumer fence isolation:
    // HTP1 produces ev_from_1 (healthy slot1); HTP0 waits on ev_from_1 (reader ref) AND records ev0
    // (writer ref whose DSP signal is suppressed to simulate an unmapped fence on a quarantined batch).
    // On HTP0's quarantined response, htp_session_accept must keep HTP0's fences for htp_session_lose so:
    //   1) HTP0's unsignaled writer ev0 gets (seq, HTP_STATUS_INTERNAL_ERR),
    //   2) healthy HTP1's slot1 keeps HTP_STATUS_OK (lost reader must not write error), and
    //   3) slot1 is quarantined and never recycled by HTP1.
    ggml_backend_event_t ev_from_1 = ggml_backend_event_new(dev1);
    CHECK(ev_from_1 != nullptr);
    {
        std::lock_guard<std::mutex> lock(g_mtx);
        g_fence_ops.clear();
    }
    ggml_backend_event_record(ev_from_1, b1);
    ggml_backend_event_synchronize(ev_from_1);
    uint64_t slot1 = 0;
    uint32_t seq1  = 0;
    {
        std::lock_guard<std::mutex> lock(g_mtx);
        CHECK(!g_fence_ops.empty() && g_fence_ops.back().is_signal);
        slot1 = g_fence_ops.back().addr;
        seq1  = g_fence_ops.back().seq;
    }

    ggml_backend_event_t ev0 = ggml_backend_event_new(dev0);
    CHECK(ev0 != nullptr);
    ggml_backend_event_wait(b0, ev_from_1);
    ggml_backend_event_record(ev0, b0);
    g_clear_stub_fence_writes.store(true);
    g_inject_rsp_flags.store(HTP_PREEMPT_FLAG_QUARANTINED);
    ggml_backend_synchronize(b0);
    g_inject_rsp_flags.store(0);
    g_clear_stub_fence_writes.store(false);

    uint64_t slot0 = 0;
    uint32_t seq0  = 0;
    {
        std::lock_guard<std::mutex> lock(g_mtx);
        for (auto it = g_fence_ops.rbegin(); it != g_fence_ops.rend(); ++it) {
            if (it->is_signal) {
                slot0 = it->addr;
                seq0  = it->seq;
                break;
            }
        }
    }
    CHECK(slot0 != 0 && seq0 != 0);
    const auto * s0_ptr = reinterpret_cast<const volatile std::atomic<uint32_t> *>(static_cast<uintptr_t>(slot0));
    CHECK(s0_ptr[0].load(std::memory_order_acquire) == seq0);
    CHECK(s0_ptr[1].load(std::memory_order_acquire) == HTP_STATUS_INTERNAL_ERR);
    ggml_backend_event_synchronize(ev0);
    ggml_backend_event_free(ev0);

    // Lost consumer HTP0 must not have overwritten healthy HTP1's slot1, and slot1 must be quarantined.
    const auto * s1_ptr = reinterpret_cast<const volatile std::atomic<uint32_t> *>(static_cast<uintptr_t>(slot1));
    CHECK(s1_ptr[0].load(std::memory_order_acquire) == seq1);
    CHECK(s1_ptr[1].load(std::memory_order_acquire) == HTP_STATUS_OK);
    ggml_backend_event_free(ev_from_1);
    {
        ggml_backend_event_t ev1_check = ggml_backend_event_new(dev1);
        CHECK(ev1_check != nullptr);
        ggml_backend_event_record(ev1_check, b1);
        ggml_backend_event_synchronize(ev1_check);
        uint64_t slot1_next = 0;
        {
            std::lock_guard<std::mutex> lock(g_mtx);
            slot1_next = g_fence_ops.back().addr;
        }
        CHECK(slot1_next != slot1);
        ggml_backend_event_free(ev1_check);
    }

    htp_preempt_end_report st0 = {};
    st0.struct_size = sizeof(st0);
    CHECK(fn_state(dev0, &st0) == AEE_SUCCESS);
    CHECK(st0.state == HTP_PREEMPT_END_QUARANTINED);
    CHECK(st0.failed == 1u);

    // Healthy HTP1 recycles fence slots normally well past HTP_FENCE_POOL_SIZE (512).
    for (int i = 0; i < 1100; i++) {
        ggml_backend_event_t ev = ggml_backend_event_new(dev1);
        CHECK(ev != nullptr);
        ggml_backend_event_record(ev, b1);
        if ((i & 31) == 31) {
            ggml_backend_event_synchronize(ev);
        }
        ggml_backend_event_free(ev);
    }
    ggml_backend_synchronize(b1);

    // Confirm HTP1 remains healthy and computes normally after HTP0 quarantine.
    ggml_backend_buffer_t buf1 = nullptr;
    ggml_status st1 = GGML_STATUS_FAILED;
    run_tiny_add(b1, buf1, st1);
    CHECK(st1 == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(b1);
    ggml_backend_buffer_free(buf1);

    htp_preempt_end_report rep1 = {};
    rep1.struct_size = sizeof(rep1);
    CHECK(fn_state(dev1, &rep1) == AEE_SUCCESS);
    CHECK(rep1.state == HTP_PREEMPT_END_RUNNING);
    CHECK(rep1.failed == 0u);

    ggml_backend_free(b0);
    ggml_backend_free(b1);

    // Verify lost consumer HTP0 properly released its foreign session ref on healthy HTP1
    // (no leaked ownership ref blocking HTP1 teardown, while slot1 stayed quarantined).
    htp_preempt_end_report end1 = {};
    end1.struct_size = sizeof(end1);
    CHECK(fn_end(dev1, &end1) == AEE_SUCCESS);
    CHECK(end1.state == HTP_PREEMPT_END_RELEASED);
    CHECK(end1.clean_stop == 1u);
    CHECK(end1.failed == 0u);
}

static void suite_quarantine_isolation(bool host_buffers) {
    setenv("GGML_HEXAGON_HOSTBUF", host_buffers ? "1" : "0", 1);
    if (host_buffers) {
        setenv("GGML_HEXAGON_MBUF", "512,4k", 1);
    }
    setenv("GGML_HEXAGON_DEVICES", "HTP0,HTP1,HTP2,HTP3", 1);
    setenv("GGML_HEXAGON_DSP_STALL_MS", "200", 1);
    setenv("GGML_HEXAGON_DIAG_WAIT", "0", 1);

    ggml_backend_reg_t reg = load_hexagon_and_bind();
    auto fn_state = reinterpret_cast<preempt_state_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_hexagon_preempt_state"));
    using host_accessible_fn = bool (*)(ggml_backend_buffer_t);
    auto fn_host_acc = reinterpret_cast<host_accessible_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_hexagon_host_accessible"));
    CHECK(fn_state != nullptr && fn_host_acc != nullptr);

    ggml_backend_dev_t dev0 = ggml_backend_dev_by_name("HTP0");
    ggml_backend_dev_t dev1 = ggml_backend_dev_by_name("HTP1");
    ggml_backend_dev_t dev2 = ggml_backend_dev_by_name("HTP2");
    ggml_backend_dev_t dev3 = ggml_backend_dev_by_name("HTP3");
    CHECK(dev0 && dev1 && dev2 && dev3);
    ggml_backend_t b0 = ggml_backend_dev_init(dev0, nullptr);
    ggml_backend_t b1 = ggml_backend_dev_init(dev1, nullptr);
    ggml_backend_t b2 = ggml_backend_dev_init(dev2, nullptr);
    ggml_backend_t b3 = ggml_backend_dev_init(dev3, nullptr);
    CHECK(b0 && b1 && b2 && b3);

    const size_t ctx_sz = ggml_tensor_overhead() * 16 + ggml_graph_overhead() * 2;
    std::vector<uint8_t> m0(ctx_sz), mw(ctx_sz), m1(ctx_sz), mok(ctx_sz), m2(ctx_sz), mmb(ctx_sz);
    ggml_context * ctx0  = ggml_init({ ctx_sz, m0.data(), true });
    ggml_context * ctxw  = ggml_init({ ctx_sz, mw.data(), true });
    ggml_context * ctx1  = ggml_init({ ctx_sz, m1.data(), true });
    ggml_context * ctxok = ggml_init({ ctx_sz, mok.data(), true });
    ggml_context * ctx2  = ggml_init({ ctx_sz, m2.data(), true });
    ggml_context * ctxmb = host_buffers ? ggml_init({ ctx_sz, mmb.data(), true }) : nullptr;
    CHECK(ctx0 && ctxw && ctx1 && ctxok && ctx2 && (!host_buffers || ctxmb));

    ggml_tensor * a0     = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, 64);
    ggml_tensor * w0     = ggml_new_tensor_2d(ctxw, GGML_TYPE_Q4_0, 256, 64);
    ggml_tensor * x1     = ggml_new_tensor_1d(ctx1, GGML_TYPE_F32, 64);
    ggml_tensor * y1     = ggml_add(ctx1, x1, x1);
    ggml_tensor * ok_src = ggml_new_tensor_1d(ctxok, GGML_TYPE_F32, 64);
    ggml_tensor * ok_dst = ggml_new_tensor_1d(ctxok, GGML_TYPE_F32, 64);
    ggml_tensor * act1   = ggml_new_tensor_2d(ctxok, GGML_TYPE_F32, 256, 4);
    ggml_tensor * x2     = ggml_new_tensor_1d(ctx2, GGML_TYPE_F32, 64);
    ggml_tensor * y2     = ggml_add(ctx2, x2, x2);
    ggml_tensor * mb_a   = host_buffers ? ggml_new_tensor_1d(ctxmb, GGML_TYPE_F32, 1024) : nullptr;
    ggml_tensor * mb_b   = host_buffers ? ggml_new_tensor_1d(ctxmb, GGML_TYPE_F32, 1024) : nullptr;
    ggml_tensor * mb_av  = host_buffers ? ggml_view_1d(ctxmb, mb_a, 64, 0) : nullptr;

    ggml_backend_buffer_t buf0  = host_buffers
        ? ggml_backend_alloc_ctx_tensors_from_buft(ctx0, ggml_backend_dev_host_buffer_type(dev0))
        : ggml_backend_alloc_ctx_tensors(ctx0, b0);
    ggml_backend_buffer_t bufw  = ggml_backend_alloc_ctx_tensors(ctxw, b0);
    ggml_backend_buffer_t buf1  = host_buffers
        ? ggml_backend_alloc_ctx_tensors_from_buft(ctx1, ggml_backend_dev_host_buffer_type(dev1))
        : ggml_backend_alloc_ctx_tensors(ctx1, b1);
    ggml_backend_buffer_t bufok = ggml_backend_alloc_ctx_tensors(ctxok, b1);
    ggml_backend_buffer_t buf2  = ggml_backend_alloc_ctx_tensors(ctx2, b2);
    ggml_backend_buffer_t bufmb = host_buffers
        ? ggml_backend_alloc_ctx_tensors_from_buft(ctxmb, ggml_backend_dev_host_buffer_type(dev1))
        : nullptr;
    CHECK(buf0 && bufw && buf1 && bufok && buf2 && (!host_buffers || bufmb));
    CHECK(ggml_backend_buffer_is_host(buf0) == host_buffers);
    CHECK(ggml_backend_buffer_is_host(buf1) == host_buffers);
    if (host_buffers) {
        CHECK(ggml_backend_buffer_is_multi_buffer(bufmb));
        CHECK(mb_a->buffer != mb_b->buffer);
        CHECK(ggml_backend_buffer_is_host(mb_a->buffer));
        CHECK(ggml_backend_buffer_is_host(mb_b->buffer));
        CHECK(ggml_backend_buffer_is_host(bufmb));
        // Direct proc calls must never misinterpret wrapper buffer contexts.
        CHECK(!fn_host_acc(bufmb));
        ggml_backend_buffer_t zero_buf = ggml_backend_buft_alloc_buffer(ggml_backend_dev_host_buffer_type(dev1), 0);
        CHECK(zero_buf && ggml_backend_buffer_is_host(zero_buf));
        ggml_backend_buffer_free(zero_buf);
    }
    ggml_backend_buffer_set_usage(bufw, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    std::vector<uint8_t> pat_a0(ggml_nbytes(a0), 0x42);
    std::vector<uint8_t> pat_w0(ggml_nbytes(w0));
    for (size_t i = 0; i < pat_w0.size(); ++i) {
        pat_w0[i] = static_cast<uint8_t>((i * 37u + 13u) & 0xffu);
    }
    std::vector<uint8_t> pat_x1(ggml_nbytes(x1), 0x33);
    std::vector<uint8_t> pat_ok(ggml_nbytes(ok_src), 0x77);
    std::vector<uint8_t> pat_x2(ggml_nbytes(x2), 0x21);

    ggml_backend_tensor_set(a0, pat_a0.data(), 0, pat_a0.size());
    ggml_backend_tensor_set(w0, pat_w0.data(), 0, pat_w0.size());
    ggml_backend_tensor_set(x1, pat_x1.data(), 0, pat_x1.size());
    ggml_backend_tensor_set(ok_src, pat_ok.data(), 0, pat_ok.size());
    ggml_backend_tensor_set(ok_dst, pat_ok.data(), 0, pat_ok.size());
    ggml_backend_tensor_set(x2, pat_x2.data(), 0, pat_x2.size());

    // Share buf1 (HTP1), buf2 (HTP2), and mb_a's child buffer with HTP0 via cross-session copies
    // where HTP0 is src (so HTP0 clones them into its cloned_buffers) while all devices are healthy.
    std::vector<uint8_t> pat_mb(host_buffers ? ggml_nbytes(mb_a) : 0, 0x55);
    if (host_buffers) {
        ggml_backend_tensor_set(mb_a, pat_mb.data(), 0, pat_mb.size());
        ggml_backend_tensor_set(mb_b, pat_mb.data(), 0, pat_mb.size());
        ggml_backend_tensor_copy_async(b0, b1, a0, mb_av);
    }
    ggml_backend_tensor_copy_async(b0, b1, a0, x1);
    ggml_backend_tensor_copy_async(b0, b2, a0, x2);
    ggml_backend_synchronize(b0);
    ggml_backend_synchronize(b1);
    ggml_backend_synchronize(b2);
    ggml_backend_tensor_set(x1, pat_x1.data(), 0, pat_x1.size());
    ggml_backend_tensor_set(x2, pat_x2.data(), 0, pat_x2.size());
    if (host_buffers) {
        ggml_backend_tensor_set(mb_a, pat_mb.data(), 0, pat_mb.size());
    }

    // Enqueue an unflushed batch on HTP2 touching buf2 + an event BEFORE HTP0 is quarantined,
    // to exercise flush_batch() defense-in-depth on late peer quarantine.
    // First record & sync ev2 once while healthy to observe its slot address and prior sequence.
    ggml_cgraph * gf2 = ggml_new_graph(ctx2);
    ggml_build_forward_expand(gf2, y2);
    ggml_backend_event_t ev2 = ggml_backend_event_new(dev2);
    CHECK(ev2 != nullptr);
    {
        std::lock_guard<std::mutex> lock(g_mtx);
        g_fence_ops.clear();
    }
    ggml_backend_event_record(ev2, b2);
    ggml_backend_event_synchronize(ev2);
    uint64_t slot_ev2 = 0;
    uint32_t seq_ev2_prev = 0;
    {
        std::lock_guard<std::mutex> lock(g_mtx);
        CHECK(!g_fence_ops.empty() && g_fence_ops.back().is_signal);
        slot_ev2     = g_fence_ops.back().addr;
        seq_ev2_prev = g_fence_ops.back().seq;
    }
    CHECK(ggml_backend_graph_compute_async(b2, gf2) == GGML_STATUS_SUCCESS);
    ggml_backend_event_record(ev2, b2);

    // Quarantine HTP0.
    ggml_backend_event_t ev0 = ggml_backend_event_new(dev0);
    CHECK(ev0 != nullptr);
    g_inject_rsp_flags.store(HTP_PREEMPT_FLAG_QUARANTINED);
    ggml_backend_event_record(ev0, b0);
    ggml_backend_event_synchronize(ev0);
    ggml_backend_synchronize(b0);
    g_inject_rsp_flags.store(0);
    ggml_backend_event_free(ev0);

    htp_preempt_end_report st0 = {};
    st0.struct_size = sizeof(st0);
    CHECK(fn_state(dev0, &st0) == AEE_SUCCESS);
    CHECK(st0.state == HTP_PREEMPT_END_QUARANTINED);

    // 1. Healthy HTP1 must refuse graph_optimize repack & graph_compute on HTP0's quarantined weight w0
    //    without mutating w0 bytes or setting HTP_TENSOR_TILED.
    const size_t mm_sz = ggml_tensor_overhead() * 8 + ggml_graph_overhead();
    std::vector<uint8_t> m_mm(mm_sz);
    ggml_context * ctx_mm = ggml_init({ mm_sz, m_mm.data(), true });
    ggml_tensor * mm_out  = ggml_mul_mat(ctx_mm, w0, act1);
    ggml_backend_buffer_t buf_mm = ggml_backend_alloc_ctx_tensors(ctx_mm, b1);
    CHECK(buf_mm != nullptr);
    ggml_cgraph * gf_mm = ggml_new_graph(ctx_mm);
    ggml_build_forward_expand(gf_mm, mm_out);

    void * const w0_extra_before = w0->extra;
    b1->iface.graph_optimize(b1, gf_mm, nullptr);
    CHECK(std::memcmp(w0->data, pat_w0.data(), pat_w0.size()) == 0);
    CHECK(w0->extra == w0_extra_before);
    CHECK(ggml_backend_graph_compute(b1, gf_mm) == GGML_STATUS_FAILED);
    CHECK(std::memcmp(w0->data, pat_w0.data(), pat_w0.size()) == 0);
    CHECK(w0->extra == w0_extra_before);

    // 2. Healthy HTP1 must refuse graph_compute on buf1 (owned by HTP1, cloned by quarantined HTP0).
    ggml_cgraph * gf1 = ggml_new_graph(ctx1);
    ggml_build_forward_expand(gf1, y1);
    CHECK(ggml_backend_graph_compute(b1, gf1) == GGML_STATUS_FAILED);

    // 3. cpy_tensor_async must reject quarantined dst (leaving a0 bytes intact).
    //    ggml_backend_buffer_is_host() keeps static type semantics; hexagon_host_accessible() gates raw pointers.
    CHECK(ggml_backend_buffer_is_host(buf0) == host_buffers);
    CHECK(ggml_backend_buffer_is_host(buf1) == host_buffers);
    CHECK(!fn_host_acc(buf0));
    CHECK(!fn_host_acc(buf1));
    if (host_buffers) {
        CHECK(ggml_backend_buffer_is_host(mb_a->buffer));
        CHECK(ggml_backend_buffer_is_host(mb_b->buffer));
        CHECK(ggml_backend_buffer_is_host(bufmb));
        CHECK(!fn_host_acc(mb_a->buffer));
        CHECK(fn_host_acc(mb_b->buffer));
        CHECK(!fn_host_acc(bufmb));
    }
    ggml_backend_tensor_copy_async(b1, b0, ok_src, a0);
    CHECK(std::memcmp(a0->data, pat_a0.data(), pat_a0.size()) == 0);
    ggml_backend_tensor_copy(ok_src, a0);
    CHECK(std::memcmp(a0->data, pat_a0.data(), pat_a0.size()) == 0);

    // 4. HTP1 itself stays healthy for its own unshared buffers after rejecting unsafe graphs/copies.
    if (host_buffers) {
        auto fresh = ggml_backend_buft_alloc_buffer(ggml_backend_dev_host_buffer_type(dev1), 4096);
        CHECK(fresh && ggml_backend_buffer_is_host(fresh) && fn_host_acc(fresh));
        ggml_backend_buffer_free(fresh);
    }
    ggml_backend_buffer_t fresh_buf1 = nullptr;
    ggml_status fresh_st = GGML_STATUS_FAILED;
    run_tiny_add(b1, fresh_buf1, fresh_st);
    CHECK(fresh_st == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(b1);
    ggml_backend_buffer_free(fresh_buf1);

    htp_preempt_end_report rep1 = {};
    rep1.struct_size = sizeof(rep1);
    CHECK(fn_state(dev1, &rep1) == AEE_SUCCESS);
    CHECK(rep1.failed == 0u);

    // 4b. set_tensor_n with a zero-size quarantined tensor first must not fail healthy HTP1
    //     or skip the following healthy tensor on the same buffer type.
    {
        ggml_tensor * const q_t   = host_buffers ? mb_a : x1;
        ggml_tensor * const ok_t  = host_buffers ? mb_b : ok_dst;
        const auto & q_pat        = host_buffers ? pat_mb : pat_x1;
        const auto & ok_pat       = host_buffers ? pat_mb : pat_ok;
        std::vector<uint8_t> zbatch(ok_pat.size(), 0x61);
        ggml_tensor * const z_t[2] = { q_t, ok_t };
        const size_t z_offs[2]     = { 0, 0 };
        const size_t z_szs[2]      = { 0, ok_pat.size() };
        const size_t z_doffs[2]    = { 0, 0 };
        ggml_backend_tensor_set_n(z_t, zbatch.data(), z_offs, z_szs, z_doffs, 2);
        CHECK(std::memcmp(ok_t->data, zbatch.data(), ok_pat.size()) == 0);
        CHECK(std::memcmp(q_t->data, q_pat.data(), q_pat.size()) == 0);
        rep1 = {};
        rep1.struct_size = sizeof(rep1);
        CHECK(fn_state(dev1, &rep1) == AEE_SUCCESS);
        CHECK(rep1.failed == 0u);
        ggml_backend_tensor_set(ok_t, ok_pat.data(), 0, ok_pat.size());
    }

    // 4c. Zero-byte views backed by quarantined allocations must not fail healthy HTP1.
    {
        std::vector<uint8_t> mz(ctx_sz);
        ggml_context * ctx_z = ggml_init({ ctx_sz, mz.data(), true });
        CHECK(ctx_z != nullptr);
        ggml_tensor * a0_zero = ggml_view_1d(ctx_z, a0, 0, 0);
        ggml_tensor * q_zero  = ggml_view_1d(ctx_z, host_buffers ? mb_a : x1, 0, 0);
        ggml_tensor * ok_zero = ggml_view_1d(ctx_z, host_buffers ? mb_b : ok_dst, 0, 0);
        CHECK(ggml_backend_view_init(a0_zero) == GGML_STATUS_SUCCESS);
        CHECK(ggml_backend_view_init(q_zero) == GGML_STATUS_SUCCESS);
        CHECK(ggml_backend_view_init(ok_zero) == GGML_STATUS_SUCCESS);

        CHECK(b1->iface.cpy_tensor_async(b0, b1, a0_zero, ok_zero));
        CHECK(b1->iface.cpy_tensor_async(b1, b1, q_zero, ok_zero));
        ggml_backend_tensor_copy(a0_zero, ok_zero);
        ggml_backend_tensor_copy(q_zero, ok_zero);

        rep1 = {};
        rep1.struct_size = sizeof(rep1);
        CHECK(fn_state(dev1, &rep1) == AEE_SUCCESS);
        CHECK(rep1.failed == 0u);
        ggml_free(ctx_z);
    }

    // 4d. Device set_tensor_n determines weight usage per tensor, not from tensors[0].
    if (!host_buffers) {
        std::vector<uint8_t> mw1(ctx_sz), mc1(ctx_sz);
        ggml_context * ctx_w1 = ggml_init({ ctx_sz, mw1.data(), true });
        ggml_context * ctx_c1 = ggml_init({ ctx_sz, mc1.data(), true });
        CHECK(ctx_w1 && ctx_c1);
        ggml_tensor * w1 = ggml_new_tensor_1d(ctx_w1, GGML_TYPE_F32, 64);
        ggml_tensor * c1 = ggml_new_tensor_1d(ctx_c1, GGML_TYPE_F32, 64);
        ggml_backend_buffer_t bufw1 = ggml_backend_alloc_ctx_tensors(ctx_w1, b1);
        ggml_backend_buffer_t bufc1 = ggml_backend_alloc_ctx_tensors(ctx_c1, b1);
        CHECK(bufw1 && bufc1);
        ggml_backend_buffer_set_usage(bufw1, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_buffer_set_usage(bufc1, GGML_BACKEND_BUFFER_USAGE_COMPUTE);

        std::vector<uint8_t> pat_wc(ggml_nbytes(c1), 0x4b);
        const size_t offs[2]  = { 0, 0 };
        const size_t szs[2]   = { 0, pat_wc.size() };
        const size_t doffs[2] = { 0, 0 };
        ggml_tensor * const wc_t[2] = { w1, c1 };
        ggml_backend_tensor_set_n(wc_t, pat_wc.data(), offs, szs, doffs, 2);
        CHECK(std::memcmp(c1->data, pat_wc.data(), pat_wc.size()) == 0);
        CHECK((reinterpret_cast<uintptr_t>(c1->extra) & HTP_TENSOR_WEIGHT) == 0u);

        ggml_tensor * const cw_t[2] = { c1, w1 };
        ggml_backend_tensor_set_n(cw_t, pat_wc.data(), offs, szs, doffs, 2);
        CHECK(std::memcmp(w1->data, pat_wc.data(), pat_wc.size()) == 0);
        CHECK((reinterpret_cast<uintptr_t>(w1->extra) & HTP_TENSOR_WEIGHT) != 0u);

        ggml_backend_buffer_free(bufc1);
        ggml_backend_buffer_free(bufw1);
        ggml_free(ctx_c1);
        ggml_free(ctx_w1);
    }

    // 4e. Healthy Hexagon-to-Hexagon ggml_backend_tensor_copy preserves bytes across distinct
    //     allocations and across overlapping views in the same allocation.
    {
        std::vector<uint8_t> seq(ggml_nbytes(ok_src));
        for (size_t i = 0; i < seq.size(); ++i) {
            seq[i] = static_cast<uint8_t>((i * 29u + 7u) & 0xffu);
        }
        std::vector<uint8_t> alt(ggml_nbytes(ok_dst), 0x12);
        std::vector<uint8_t> m_sep(ctx_sz);
        ggml_context * ctx_sep = ggml_init({ ctx_sz, m_sep.data(), true });
        CHECK(ctx_sep != nullptr);
        ggml_tensor * sep_dst = ggml_new_tensor_1d(ctx_sep, GGML_TYPE_F32, 64);
        ggml_backend_buffer_t buf_sep = host_buffers
            ? ggml_backend_alloc_ctx_tensors_from_buft(ctx_sep, ggml_backend_dev_host_buffer_type(dev1))
            : ggml_backend_alloc_ctx_tensors(ctx_sep, b1);
        CHECK(buf_sep != nullptr && sep_dst->buffer != ok_src->buffer && sep_dst->buffer != ok_dst->buffer);

        ggml_backend_tensor_set(ok_src, seq.data(), 0, seq.size());
        ggml_backend_tensor_set(sep_dst, alt.data(), 0, alt.size());
        ggml_backend_tensor_set(ok_dst, alt.data(), 0, alt.size());
        ggml_backend_tensor_copy(ok_src, sep_dst);
        CHECK(std::memcmp(sep_dst->data, seq.data(), seq.size()) == 0);
        ggml_backend_tensor_copy(sep_dst, ok_dst);
        CHECK(std::memcmp(ok_dst->data, seq.data(), seq.size()) == 0);

        ggml_backend_buffer_free(buf_sep);
        ggml_free(ctx_sep);

        std::vector<uint8_t> mov_mem(ctx_sz);
        ggml_context * ctx_ov = ggml_init({ ctx_sz, mov_mem.data(), true });
        CHECK(ctx_ov != nullptr);
        ggml_tensor * v_lo = ggml_view_1d(ctx_ov, ok_dst, 32, 0);
        ggml_tensor * v_hi = ggml_view_1d(ctx_ov, ok_dst, 32, 16 * sizeof(float));
        CHECK(ggml_backend_view_init(v_lo) == GGML_STATUS_SUCCESS);
        CHECK(ggml_backend_view_init(v_hi) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_copy(v_lo, v_hi);
        CHECK(std::memcmp(v_hi->data, seq.data(), 32 * sizeof(float)) == 0);
        ggml_free(ctx_ov);

        ggml_backend_tensor_set(ok_src, pat_ok.data(), 0, pat_ok.size());
        ggml_backend_tensor_set(ok_dst, pat_ok.data(), 0, pat_ok.size());
        rep1 = {};
        rep1.struct_size = sizeof(rep1);
        CHECK(fn_state(dev1, &rep1) == AEE_SUCCESS);
        CHECK(rep1.failed == 0u);
    }

    // 5. Same-session cpy_tensor_async from quarantined shared src (x1) on still-healthy HTP1
    //    must refuse DSP DMA, fail HTP1 directly, and poison ok_dst with 0xff without submitting a DSP batch.
    const int writes_before_cpy = g_write_calls.load();
    CHECK(!b1->iface.cpy_tensor_async(b1, b1, x1, ok_dst));
    rep1 = {};
    rep1.struct_size = sizeof(rep1);
    CHECK(fn_state(dev1, &rep1) == AEE_SUCCESS);
    CHECK(rep1.failed == 1u);
    ggml_backend_tensor_copy_async(b1, b1, x1, ok_dst);
    CHECK(g_write_calls.load() == writes_before_cpy);
    const auto * ok_dst_raw = static_cast<const uint8_t *>(ok_dst->data);
    for (size_t i = 0; i < ggml_nbytes(ok_dst); ++i) {
        CHECK(ok_dst_raw[i] == 0xff);
    }
    ggml_backend_tensor_set(ok_dst, pat_ok.data(), 0, pat_ok.size());
    CHECK(std::memcmp(ok_dst_raw, pat_ok.data(), pat_ok.size()) == 0);
    ggml_backend_tensor_copy(x1, ok_dst);
    for (size_t i = 0; i < ggml_nbytes(ok_dst); ++i) {
        CHECK(ok_dst_raw[i] == 0xff);
    }
    CHECK(g_write_calls.load() == writes_before_cpy);

    // 5b. Cross-session cpy_tensor_async from quarantined HTP0 to independent healthy HTP3 must
    //     mark HTP3 failed before synchronous fallback, poison dst with 0xff, and fail later graphs.
    {
        std::vector<uint8_t> m3(ctx_sz);
        ggml_context * ctx3 = ggml_init({ ctx_sz, m3.data(), true });
        CHECK(ctx3 != nullptr);
        ggml_tensor * ok3 = ggml_new_tensor_1d(ctx3, GGML_TYPE_F32, 64);
        ggml_backend_buffer_t buf3 = ggml_backend_alloc_ctx_tensors(ctx3, b3);
        CHECK(buf3 != nullptr);
        ggml_backend_tensor_set(ok3, pat_ok.data(), 0, pat_ok.size());

        htp_preempt_end_report rep3 = {};
        rep3.struct_size = sizeof(rep3);
        CHECK(fn_state(dev3, &rep3) == AEE_SUCCESS);
        CHECK(rep3.failed == 0u);

        const int writes_before_xdev = g_write_calls.load();
        CHECK(!b3->iface.cpy_tensor_async(b0, b3, a0, ok3));
        rep3 = {};
        rep3.struct_size = sizeof(rep3);
        CHECK(fn_state(dev3, &rep3) == AEE_SUCCESS);
        CHECK(rep3.failed == 1u);

        ggml_backend_tensor_copy_async(b0, b3, a0, ok3);
        CHECK(g_write_calls.load() == writes_before_xdev);
        const auto * ok3_raw = static_cast<const uint8_t *>(ok3->data);
        for (size_t i = 0; i < ggml_nbytes(ok3); ++i) {
            CHECK(ok3_raw[i] == 0xff);
        }

        ggml_backend_buffer_t post_buf3 = nullptr;
        ggml_status post_st = GGML_STATUS_SUCCESS;
        run_tiny_add(b3, post_buf3, post_st);
        CHECK(post_st == GGML_STATUS_FAILED);
        ggml_backend_buffer_free(post_buf3);

        ggml_backend_buffer_free(buf3);
        ggml_free(ctx3);
    }

    // Neither raw pointer is safe when both host buffers are quarantined.
    ggml_backend_tensor_copy(x1, a0);
    CHECK(std::memcmp(a0->data, pat_a0.data(), pat_a0.size()) == 0);

    // Copying quarantined HTP0-HOST buffer to CPU must poison CPU dst with 0xff.
    if (host_buffers) {
        ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        CHECK(cpu != nullptr);
        std::vector<uint8_t> m_cpu(ctx_sz);
        ggml_context * ctx_cpu = ggml_init({ ctx_sz, m_cpu.data(), true });
        ggml_tensor * cpu_dst = ggml_new_tensor_1d(ctx_cpu, GGML_TYPE_F32, 64);
        ggml_backend_buffer_t buf_cpu = ggml_backend_alloc_ctx_tensors(ctx_cpu, cpu);
        CHECK(buf_cpu != nullptr);
        std::memset(cpu_dst->data, 0x19, ggml_nbytes(cpu_dst));
        CHECK(!ggml_backend_buffer_copy_tensor(a0, cpu_dst));
        ggml_backend_tensor_copy(a0, cpu_dst);
        const auto * cpu_raw = static_cast<const uint8_t *>(cpu_dst->data);
        for (size_t i = 0; i < ggml_nbytes(cpu_dst); ++i) {
            CHECK(cpu_raw[i] == 0xff);
        }
        ggml_backend_buffer_free(buf_cpu);
        ggml_free(ctx_cpu);
        ggml_backend_free(cpu);
    }

    // Mixed healthy + peer-quarantined set_tensor_n on the same buft (both orders + view)
    // must update healthy tensors and never mutate the quarantined tensor.
    {
        ggml_tensor * const q_t   = host_buffers ? mb_a : x1;
        ggml_tensor * const ok_t  = host_buffers ? mb_b : ok_dst;
        const auto & q_pat        = host_buffers ? pat_mb : pat_x1;
        const size_t n            = q_pat.size();
        std::vector<uint8_t> batch_a(n * 2, 0x66);
        std::vector<uint8_t> batch_b(n * 2, 0x67);
        const size_t offs[2]  = { 0, 0 };
        const size_t szs[2]   = { n, n };
        const size_t doffs[2] = { 0, n };

        ggml_tensor * const fwd_t[2] = { ok_t, q_t };
        ggml_backend_tensor_set_n(fwd_t, batch_a.data(), offs, szs, doffs, 2);
        CHECK(std::memcmp(ok_t->data, batch_a.data(), n) == 0);
        CHECK(std::memcmp(q_t->data, q_pat.data(), n) == 0);

        ggml_tensor * const rev_t[2] = { q_t, ok_t };
        ggml_backend_tensor_set_n(rev_t, batch_b.data(), offs, szs, doffs, 2);
        CHECK(std::memcmp(ok_t->data, batch_b.data() + n, n) == 0);
        CHECK(std::memcmp(q_t->data, q_pat.data(), n) == 0);

        if (host_buffers) {
            std::vector<uint8_t> batch_v(ggml_nbytes(mb_av) + n, 0x68);
            ggml_tensor * const view_t[2] = { mb_av, mb_b };
            const size_t v_szs[2]         = { ggml_nbytes(mb_av), n };
            const size_t v_doffs[2]       = { 0, ggml_nbytes(mb_av) };
            ggml_backend_tensor_set_n(view_t, batch_v.data(), offs, v_szs, v_doffs, 2);
            CHECK(std::memcmp(mb_b->data, batch_v.data() + ggml_nbytes(mb_av), n) == 0);
            CHECK(std::memcmp(mb_a->data, pat_mb.data(), n) == 0);
        }
    }

    // 6. HTP2's pre-enqueued batch referencing newly quarantined buf2 must be dropped at flush_batch()
    //    without submitting to DSP, while directly publishing INTERNAL_ERR on ev2's slot.
    const int writes_before_b2 = g_write_calls.load();
    ggml_backend_synchronize(b2);
    CHECK(g_write_calls.load() == writes_before_b2);
    const auto * ev2_slot_ptr = reinterpret_cast<const volatile std::atomic<uint32_t> *>(static_cast<uintptr_t>(slot_ev2));
    const uint32_t expected_ev2_seq = (seq_ev2_prev + 1u == 0u) ? 1u : (seq_ev2_prev + 1u);
    CHECK(ev2_slot_ptr[0].load(std::memory_order_acquire) == expected_ev2_seq);
    CHECK(ev2_slot_ptr[1].load(std::memory_order_acquire) == HTP_STATUS_INTERNAL_ERR);
    ggml_backend_event_synchronize(ev2);
    ggml_backend_event_free(ev2);

    htp_preempt_end_report rep2 = {};
    rep2.struct_size = sizeof(rep2);
    CHECK(fn_state(dev2, &rep2) == AEE_SUCCESS);
    CHECK(rep2.failed == 1u);
    CHECK(std::strcmp(rep2.failure.api, "flush_batch") == 0);

    ggml_backend_buffer_free(buf_mm);
    ggml_free(ctx_mm);
    if (bufmb) {
        ggml_backend_buffer_free(bufmb);
    }
    if (ctxmb) {
        ggml_free(ctxmb);
    }
    ggml_backend_buffer_free(buf2);
    ggml_backend_buffer_free(bufok);
    ggml_backend_buffer_free(buf1);
    ggml_backend_buffer_free(bufw);
    ggml_backend_buffer_free(buf0);
    ggml_free(ctx2);
    ggml_free(ctxok);
    ggml_free(ctx1);
    ggml_free(ctxw);
    ggml_free(ctx0);
    ggml_backend_free(b3);
    ggml_backend_free(b2);
    ggml_backend_free(b1);
    ggml_backend_free(b0);
}

static void suite_reject_skel(bool wrong_arch) {
    load_hexagon_and_bind();
    ggml_backend_dev_t dev = ggml_backend_dev_by_name("HTP0");
    CHECK(dev != nullptr);
    g_inject_wrong_skel.store(wrong_arch);
    bool rejected = false;
    try {
        ggml_backend_dev_init(dev, nullptr);
    } catch (const std::runtime_error & e) {
        rejected = std::string(e.what()).find(wrong_arch ? "skel architecture" : "preempt_config rejected") != std::string::npos;
    }
    CHECK(rejected && g_stop_calls.load() == 0);
    if (!wrong_arch) {
        return;
    }
    g_inject_wrong_skel.store(false);
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    CHECK(backend != nullptr);
    ggml_backend_free(backend);
}

static void suite_callback_main(bool must_reject, bool budget) {
    setenv("GGML_HEXAGON_DEVICES", "HTP0", 1);
    setenv("GGML_HEXAGON_OP_BUDGET_MS", budget ? "25" : "0", 1);
    load_hexagon_and_bind();
    ggml_backend_dev_t dev = ggml_backend_dev_by_name("HTP0");
    g_callback_main.store(true);
    ggml_backend_t backend = nullptr;
    try {
        backend = ggml_backend_dev_init(dev, nullptr);
    } catch (const std::runtime_error &) {
        CHECK(must_reject);
    }
    g_callback_main.store(false);
    CHECK((backend == nullptr) == must_reject);
    if (must_reject) {
        CHECK(g_stop_calls.load() >= 1);
        backend = ggml_backend_dev_init(dev, nullptr);
        CHECK(backend != nullptr);
    }
    ggml_backend_free(backend);
}

static void suite_unmap_and_post_start() {
    setenv("GGML_HEXAGON_DEVICES", "HTP0,HTP1", 1);

    ggml_backend_reg_t reg = load_hexagon_and_bind();
    auto fn_stats = reinterpret_cast<preempt_stats_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_hexagon_preempt_stats"));
    auto fn_state = reinterpret_cast<preempt_state_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_hexagon_preempt_state"));
    auto fn_end   = reinterpret_cast<preempt_end_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_hexagon_preempt_end"));
    CHECK(fn_stats && fn_state && fn_end);

    // Post-start verification failure on HTP0 throws cleanly and stops handle.
    ggml_backend_dev_t dev0 = ggml_backend_dev_by_name("HTP0");
    g_stop_calls.store(0);
    g_inject_bad_post_start.store(true);
    g_post_start_faults_left.store(1);
    bool threw = false;
    try {
        ggml_backend_t b0 = ggml_backend_dev_init(dev0, nullptr);
        CHECK(b0 == nullptr);
    } catch (const std::exception &) {
        threw = true;
    }
    g_inject_bad_post_start.store(false);
    CHECK(threw);
    CHECK(g_stop_calls.load() >= 1);

    // HTP1 runs cleanly, concurrent preempt_stats during preempt_end,
    // and DSP UNMAP_ERRORS makes preempt_end report failed=1, clean_stop=0.
    ggml_backend_dev_t dev1 = ggml_backend_dev_by_name("HTP1");
    ggml_backend_t b1 = ggml_backend_dev_init(dev1, nullptr);
    CHECK(b1 != nullptr);

    ggml_backend_buffer_t buf = nullptr;
    ggml_status st = GGML_STATUS_FAILED;
    run_tiny_add(b1, buf, st);
    CHECK(st == GGML_STATUS_SUCCESS);

    // Live preempt_state while running must also derive failed=1 and DSP error details
    // from live DSP stats words (not only cached final stop snapshots).
    g_inject_dsp_unmap_err.store(true);
    htp_preempt_end_report live_st = {};
    live_st.struct_size = sizeof(live_st);
    CHECK(fn_state(dev1, &live_st) == AEE_SUCCESS);
    CHECK(live_st.state == HTP_PREEMPT_END_RUNNING);
    CHECK(live_st.stats_valid == 1u);
    CHECK(live_st.words[HTP_PREEMPT_STAT_UNMAP_ERRORS] == 1u);
    CHECK(live_st.failed == 1u);
    CHECK(live_st.failure.dsp_code == (uint32_t) AEE_EBADSTATE);
    g_inject_dsp_unmap_err.store(false);

    ggml_backend_buffer_free(buf);
    ggml_backend_free(b1);

    std::atomic<bool> done{false};
    std::thread poller([&]() {
        uint32_t w[HTP_PREEMPT_STATS_WORDS] = {};
        while (!done.load(std::memory_order_acquire)) {
            int rc = fn_stats(dev1, w, HTP_PREEMPT_STATS_WORDS);
            CHECK(rc == AEE_SUCCESS || rc == AEE_EBADSTATE || rc == AEE_EEXPIRED);
        }
    });

    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    g_inject_dsp_unmap_err.store(true);
    htp_preempt_end_report rep = {};
    rep.struct_size = sizeof(rep);
    (void) fn_end(dev1, &rep);
    done.store(true, std::memory_order_release);
    poller.join();
    g_inject_dsp_unmap_err.store(false);

    CHECK(rep.stats_valid == 1u);
    CHECK(rep.words[HTP_PREEMPT_STAT_UNMAP_ERRORS] == 1u);
    CHECK(rep.failed == 1u);
    CHECK(rep.clean_stop == 0u);
    CHECK(rep.failure.dsp_code == (uint32_t) AEE_EBADSTATE);
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <suite>\n", argv[0]);
        return 2;
    }
    const std::string suite = argv[1];
    if (suite == "handshake") {
        suite_handshake();
    } else if (suite == "wrong_skel" || suite == "unsupported") {
        suite_reject_skel(suite == "wrong_skel");
    } else if (suite == "fatal_and_quarantine") {
        suite_fatal_and_quarantine();
    } else if (suite == "scheduler_status") {
        suite_scheduler_status();
    } else if (suite == "scheduler_hostbuf") {
        suite_scheduler_hostbuf();
    } else if (suite == "virt_copy_quarantine") {
        suite_virt_copy_quarantine();
    } else if (suite == "multi_dev_fences") {
        suite_multi_dev_fences();
    } else if (suite == "quarantine_isolation" || suite == "quarantine_hostbuf") {
        suite_quarantine_isolation(suite == "quarantine_hostbuf");
    } else if (suite == "callback_allowed" || suite == "callback_rejected" || suite == "callback_unbudgeted") {
        suite_callback_main(suite == "callback_rejected", suite != "callback_unbudgeted");
    } else if (suite == "unmap_and_post_start") {
        suite_unmap_and_post_start();
    } else {
        fprintf(stderr, "unknown suite: %s\n", suite.c_str());
        return 2;
    }
    printf("test-hexagon-preempt-host [%s]: PASS\n", suite.c_str());
    return 0;
}
