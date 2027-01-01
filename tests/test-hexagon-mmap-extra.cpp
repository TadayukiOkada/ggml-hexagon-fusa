// Native Linux STUB test for Hexagon tensor->extra isolation and fastrpc_mmap
// error recovery (error detail, remap largest-first, and drop-batch + fence signal).
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-cpp.h"
#include "htp/htp-ops.h"
#include "htp_iface.h"
#include "dspqueue.h"

#include <dlfcn.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

constexpr int BATCH_SIZE    = 2048;
constexpr int TEST_MMAP_ERR = 0x80000402;

enum class mmap_mode {
    NORMAL,
    FRAGMENTED,
    FAIL_NON_PINNED,
};

struct map_event {
    bool   is_map;
    bool   pinned;
    bool   ok;
    int    domain;
    int    fd;
    size_t length;
};

std::mutex g_mtx;
mmap_mode  g_mode = mmap_mode::NORMAL;
std::unordered_map<uint64_t, size_t> g_mapped_nonpinned;
std::unordered_map<uint64_t, size_t> g_mapped_pinned;
std::vector<map_event>               g_events;
int g_remap_fail_count = 0;
int g_fail_domain = -1;
enum class unmap_fault { NONE, DSP, RPC };
unmap_fault g_unmap_fault = unmap_fault::NONE;
int g_dsp_unmaps   = 0;
int g_rpc_unmaps   = 0;
int g_rpcmem_frees = 0;
void (*g_rpcmem_free_real)(void *) = nullptr;
size_t g_fault_length = 0; // RPC faults hit only mappings of this length (0: all)
int g_map_calls = 0;
int g_submits = 0;
int g_reductions = 0;
int g_fused_reductions = 0;
int g_copy_signals = 0;
decltype(&dspqueue_write) g_submit = nullptr;
decltype(&dspqueue_read)  g_receive = nullptr;

// The STUB runs a batch inside dspqueue_write. With g_defer it stays in flight until the
// host reads its response, as on a slow DSP.
using signal = std::pair<uint64_t, uint32_t>; // fence slot, sequence
struct held_batch {
    uint32_t             flags;
    dspqueue_buffer      buffer;
    std::vector<uint8_t> message;
    std::set<int>        fds;
    std::vector<signal>  signals;
};
bool g_defer = false;
std::unordered_map<dspqueue_t, std::deque<held_batch>> g_held;
std::set<signal> g_signals;    // of all submitted batches
int g_orphan_waits = 0;        // submitted waits that nothing can complete
int g_unmaps_in_flight = 0;

static uint32_t fence_seq(uint64_t slot) {
    return reinterpret_cast<const volatile std::atomic<uint32_t> *>(uintptr_t(slot))->load();
}

static size_t n_in_flight() {
    size_t n = 0;
    for (const auto & [queue, batches] : g_held) n += batches.size();
    return n;
}

// The slot already has the sequence that a running batch still has to write: its waiter
// passes too early, and the late write then moves the slot back.
static bool fence_overtaken() {
    for (const auto & [queue, batches] : g_held) {
        for (const auto & batch : batches) {
            for (const auto & [slot, seq] : batch.signals) {
                if (int32_t(fence_seq(slot) - seq) >= 0) return true;
            }
        }
    }
    return false;
}

static uint64_t mmap_key(int domain, int fd) {
    return (static_cast<uint64_t>(static_cast<uint32_t>(domain)) << 32) | static_cast<uint32_t>(fd);
}

static void set_mmap_mode(mmap_mode mode) {
    std::lock_guard<std::mutex> lock(g_mtx);
    g_mode = mode;
    g_events.clear();
    g_remap_fail_count = 0;
}

} // namespace

extern "C" int fastrpc_mmap(int domain, int fd, void * addr, int offset, size_t length, enum fastrpc_map_flags flags) {
    (void) addr;
    (void) offset;

    std::lock_guard<std::mutex> lock(g_mtx);
    ++g_map_calls;
    const bool     pinned = (flags == FASTRPC_MAP_FD);
    const uint64_t key    = mmap_key(domain, fd);

    if (pinned) {
        g_mapped_pinned[key] = length;
        g_events.push_back({ true, true, true, domain, fd, length });
        return 0;
    }

    if (g_mode == mmap_mode::FAIL_NON_PINNED && (g_fail_domain < 0 || domain == g_fail_domain)) {
        g_events.push_back({ true, false, false, domain, fd, length });
        errno = ENOMEM;
        return TEST_MMAP_ERR;
    }

    if (g_mode == mmap_mode::FRAGMENTED) {
        // Simulate IOVA fragmentation: fail if a strictly smaller non-pinned buffer is
        // already mapped in the same domain. Remapping largest-first avoids this.
        for (const auto & [k, sz] : g_mapped_nonpinned) {
            if (static_cast<int>(k >> 32) == domain && sz < length) {
                ++g_remap_fail_count;
                g_events.push_back({ true, false, false, domain, fd, length });
                errno = ENOMEM;
                return TEST_MMAP_ERR;
            }
        }
    }

    g_mapped_nonpinned[key] = length;
    g_events.push_back({ true, false, true, domain, fd, length });
    return 0;
}

extern "C" int fastrpc_munmap(int domain, int fd, void * addr, size_t length) {
    (void) addr;

    std::lock_guard<std::mutex> lock(g_mtx);
    const uint64_t key    = mmap_key(domain, fd);
    ++g_rpc_unmaps;
    for (const auto & [queue, batches] : g_held) {
        for (const auto & batch : batches) g_unmaps_in_flight += (int) batch.fds.count(fd);
    }
    if (g_unmap_fault == unmap_fault::RPC && (!g_fault_length || length == g_fault_length)) return AEE_EBADSTATE;
    bool           pinned = false;
    auto           pit    = g_mapped_pinned.find(key);
    if (pit != g_mapped_pinned.end()) {
        pinned = true;
        g_mapped_pinned.erase(pit);
    } else {
        g_mapped_nonpinned.erase(key);
    }
    g_events.push_back({ false, pinned, true, domain, fd, length });
    return 0;
}

extern "C" void rpcmem_free(void * p) {
    ++g_rpcmem_frees;
    if (g_rpcmem_free_real) g_rpcmem_free_real(p);
}

extern "C" AEEResult htp_iface_munmap(remote_handle64, uint32_t) {
    ++g_dsp_unmaps;
    return g_unmap_fault == unmap_fault::DSP ? AEE_EFAILED : AEE_SUCCESS;
}

// The STUB does not execute a wait. Inspect its actual slot at submission,
// then let the STUB validate descriptors and produce the normal response.
extern "C" AEEResult dspqueue_write(dspqueue_t queue, uint32_t flags, uint32_t count, dspqueue_buffer * buffers,
                                    uint32_t length, const uint8_t * message, uint32_t timeout) {
    ++g_submits;
    const auto & req = *reinterpret_cast<const htp_opbatch_req *>(message);
    const auto * bufs = static_cast<const htp_buf_desc *>(buffers[0].ptr);
    const auto * tens = reinterpret_cast<const htp_tensor *>(bufs + req.n_bufs);
    const auto * ops  = reinterpret_cast<const htp_op_desc *>(tens + req.n_tensors);
    held_batch held { flags, buffers[0], { message, message + length }, {}, {} };
    for (uint32_t i = 0; i < req.n_bufs; ++i) held.fds.insert((int) bufs[i].fd);
    for (uint32_t i = 0; i < req.n_ops; ++i) {
        const auto & op = ops[i];
        if (op.opcode == HTP_OP_ALLREDUCE) ++g_reductions;
        if (op.opcode == HTP_OP_ALLREDUCE_ADD) ++g_fused_reductions;
        const bool copy = op.opcode == HTP_OP_CPY_FENCE;
        if (!copy && op.opcode != HTP_OP_FENCE) continue;
        const uint16_t ti = op.src[copy ? 1 : 0];
        if (ti >= req.n_tensors) continue;
        const auto & t = tens[ti];
        if (t.bi >= req.n_bufs || t.data > bufs[t.bi].size || bufs[t.bi].size - t.data < 8) continue;
        const uint64_t addr = bufs[t.bi].base + t.data;
        const uint32_t seq  = uint32_t(op.params[0]);
        if (copy || op.params[1] != 0) {
            held.signals.push_back({ addr, seq });
            g_signals.insert({ addr, seq });
            continue;
        }
        auto * slot = reinterpret_cast<const volatile std::atomic<uint32_t> *>(uintptr_t(addr));
        if (seq && slot[0].load() == seq && slot[1].load() == HTP_STATUS_INTERNAL_ERR) {
            ++g_copy_signals;
        }
        if (int32_t(fence_seq(addr) - seq) < 0 && !g_signals.count({ addr, seq })) ++g_orphan_waits;
    }
    if (g_defer && count == 1) {
        g_held[queue].push_back(std::move(held));
        return AEE_SUCCESS;
    }
    return g_submit(queue, flags, count, buffers, length, message, timeout);
}

extern "C" AEEResult dspqueue_read(dspqueue_t queue, uint32_t * flags, uint32_t max_buffers, uint32_t * n_buffers,
                                   dspqueue_buffer * buffers, uint32_t max_length, uint32_t * length,
                                   uint8_t * message, uint32_t timeout) {
    auto it = g_held.find(queue);
    if (it != g_held.end() && !it->second.empty()) {
        held_batch batch = std::move(it->second.front());
        it->second.pop_front();
        const int err = g_submit(queue, batch.flags, 1, &batch.buffer, (uint32_t) batch.message.size(),
                                 batch.message.data(), timeout);
        if (err) return err;
    }
    return g_receive(queue, flags, max_buffers, n_buffers, buffers, max_length, length, message, timeout);
}

static bool fail(const char * msg) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    return false;
}

static bool test_foreign_extra(ggml_backend_t cpu, ggml_backend_t htp0) {
    set_mmap_mode(mmap_mode::NORMAL);

    // 1. Foreign (CPU) tensors with 64-bit extra pointers must not be touched by Hexagon graph passes.
    ggml_context * ctx_cpu = ggml_init({ 16 * ggml_tensor_overhead(), nullptr, true });
    ggml_context * ctx_htp = ggml_init({ 16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true });
    if (!ctx_cpu || !ctx_htp) {
        return fail("foreign-extra: ggml_init failed");
    }

    ggml_tensor * cpu_base = ggml_new_tensor_2d(ctx_cpu, GGML_TYPE_F32, 64, 4);
    ggml_tensor * cpu_view = ggml_view_2d(ctx_cpu, cpu_base, 64, 4, cpu_base->nb[1], 0);
    ggml_backend_buffer_t buf_cpu = ggml_backend_alloc_ctx_tensors(ctx_cpu, cpu);
    if (!buf_cpu) {
        return fail("foreign-extra: CPU alloc failed");
    }

    void * const sentinel_base = reinterpret_cast<void *>(static_cast<uintptr_t>(0x123456789abcdef0ULL));
    void * const sentinel_view = reinterpret_cast<void *>(static_cast<uintptr_t>(0xfeedfacecafebeefULL));
    cpu_base->extra = sentinel_base;
    cpu_view->extra = sentinel_view;

    // Graph whose inputs come from CPU tensors (including view_src) and ops live on HTP0.
    ggml_tensor * norm = ggml_rms_norm(ctx_htp, cpu_view, 1e-6f);
    ggml_tensor * out  = ggml_scale(ctx_htp, norm, 2.0f);
    ggml_set_output(out);
    ggml_backend_buffer_t buf_htp = ggml_backend_alloc_ctx_tensors(ctx_htp, htp0);
    if (!buf_htp) {
        return fail("foreign-extra: HTP0 alloc failed");
    }

    ggml_cgraph * g = ggml_new_graph(ctx_htp);
    ggml_build_forward_expand(g, out);
    htp0->iface.graph_optimize(htp0, g, nullptr);

    // graph_optimize alone does not tag this view. Compute the view-only
    // graph to run fusion tagging without submitting foreign data to HTP.
    ggml_context_ptr view_ctx(ggml_init({ ggml_graph_overhead(), nullptr, true }));
    ggml_cgraph * views = ggml_new_graph(view_ctx.get());
    ggml_build_forward_expand(views, cpu_view);
    if (ggml_backend_graph_compute(htp0, views) != GGML_STATUS_SUCCESS) {
        return fail("foreign-extra: view tagging failed");
    }

    const bool ok_base = (cpu_base->extra == sentinel_base);
    const bool ok_view = (cpu_view->extra == sentinel_view);
    if (!ok_base || !ok_view) {
        std::fprintf(stderr, "FAIL: foreign-extra corrupted: base=%p (want %p), view=%p (want %p)\n",
                     cpu_base->extra, sentinel_base, cpu_view->extra, sentinel_view);
    }

    ggml_backend_buffer_free(buf_htp);
    ggml_backend_buffer_free(buf_cpu);
    ggml_free(ctx_htp);
    ggml_free(ctx_cpu);
    if (!ok_base || !ok_view) {
        return false;
    }

    // 2. Hexagon-owned tensors must still receive internal flags (e.g. lowering / fusion).
    ggml_context * ctx_own = ggml_init({ 16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true });
    ggml_tensor *  x       = ggml_new_tensor_2d(ctx_own, GGML_TYPE_F32, 64, 4);
    ggml_tensor *  n       = ggml_rms_norm(ctx_own, x, 1e-6f);
    ggml_tensor *  y       = ggml_scale(ctx_own, n, 2.0f);
    ggml_set_output(y);
    ggml_backend_buffer_t buf_own = ggml_backend_alloc_ctx_tensors(ctx_own, htp0);
    if (!buf_own) {
        return fail("foreign-extra: HTP0 own alloc failed");
    }
    ggml_cgraph * g_own = ggml_new_graph(ctx_own);
    ggml_build_forward_expand(g_own, y);
    if (ggml_backend_graph_compute(htp0, g_own) != GGML_STATUS_SUCCESS) {
        return fail("foreign-extra: HTP0 own compute failed");
    }
    ggml_backend_synchronize(htp0);
    const bool own_tagged = (n->extra != nullptr);
    ggml_backend_buffer_free(buf_own);
    ggml_free(ctx_own);
    if (!own_tagged) {
        return fail("foreign-extra: Hexagon-owned intermediate tensor lost flags");
    }

    return true;
}

static bool test_remap_largest_first(ggml_backend_t htp0) {
    set_mmap_mode(mmap_mode::NORMAL);

    // Batch 1: map a small buffer first.
    ggml_context * ctx_small = ggml_init({ 16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true });
    ggml_tensor *  xs        = ggml_new_tensor_2d(ctx_small, GGML_TYPE_F32, 64, 4);
    ggml_tensor *  ys        = ggml_scale(ctx_small, xs, 2.0f);
    ggml_set_output(ys);
    ggml_backend_buffer_t buf_small = ggml_backend_alloc_ctx_tensors(ctx_small, htp0);
    if (!buf_small) {
        return fail("remap: small alloc failed");
    }
    const size_t small_sz = ggml_backend_buffer_get_size(buf_small);
    ggml_backend_buffer_clear(buf_small, 0);
    ggml_cgraph * g_small = ggml_new_graph(ctx_small);
    ggml_build_forward_expand(g_small, ys);
    if (ggml_backend_graph_compute(htp0, g_small) != GGML_STATUS_SUCCESS) {
        return fail("remap: small compute failed");
    }
    ggml_backend_synchronize(htp0);

    size_t small_mapped_sz = 0;
    {
        std::lock_guard<std::mutex> lock(g_mtx);
        for (const auto & ev : g_events) {
            if (ev.is_map && !ev.pinned && ev.ok) {
                small_mapped_sz = ev.length;
            }
        }
    }
    if (small_mapped_sz == 0) {
        return fail("remap: small buffer was not mapped");
    }

    // Batch 2: allocate a much larger buffer while small stays mapped, then trigger fragmentation.
    ggml_context * ctx_large = ggml_init({ 16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true });
    ggml_tensor *  xl        = ggml_new_tensor_2d(ctx_large, GGML_TYPE_F32, 1024, 256);
    ggml_tensor *  yl        = ggml_scale(ctx_large, xl, 2.0f);
    ggml_set_output(yl);
    ggml_backend_buffer_t buf_large = ggml_backend_alloc_ctx_tensors(ctx_large, htp0);
    if (!buf_large) {
        return fail("remap: large alloc failed");
    }
    if (ggml_backend_buffer_get_size(buf_large) <= small_sz) {
        return fail("remap: expected large_sz > small_sz");
    }
    ggml_backend_buffer_clear(buf_large, 0);
    ggml_cgraph * g_large = ggml_new_graph(ctx_large);
    ggml_build_forward_expand(g_large, yl);

    set_mmap_mode(mmap_mode::FRAGMENTED);
    bool threw = false;
    try {
        if (ggml_backend_graph_compute(htp0, g_large) != GGML_STATUS_SUCCESS) {
            return fail("remap: large compute returned non-success");
        }
        ggml_backend_synchronize(htp0);
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL: remap threw unexpectedly: %s\n", e.what());
        threw = true;
    }

    bool saw_fail        = false;
    bool saw_unmap_small = false;
    bool unmapped_pinned = false;
    int  idx_map_large   = -1;
    int  idx_map_small   = -1;
    {
        std::lock_guard<std::mutex> lock(g_mtx);
        saw_fail = (g_remap_fail_count > 0);
        for (size_t i = 0; i < g_events.size(); ++i) {
            const auto & ev = g_events[i];
            if (!ev.is_map && ev.pinned) {
                unmapped_pinned = true;
            }
            if (!ev.is_map && !ev.pinned && ev.length == small_mapped_sz) {
                saw_unmap_small = true;
            }
            if (saw_unmap_small && ev.is_map && ev.ok && !ev.pinned) {
                if (idx_map_large < 0 && ev.length > small_mapped_sz) {
                    idx_map_large = static_cast<int>(i);
                } else if (idx_map_small < 0 && ev.length == small_mapped_sz) {
                    idx_map_small = static_cast<int>(i);
                }
            }
        }
    }

    set_mmap_mode(mmap_mode::NORMAL);
    ggml_backend_buffer_free(buf_large);
    ggml_backend_buffer_free(buf_small);
    ggml_free(ctx_large);
    ggml_free(ctx_small);

    if (threw) {
        return false;
    }
    if (!saw_fail) {
        return fail("remap: fragmentation failure was never triggered");
    }
    if (unmapped_pinned) {
        return fail("remap: pinned buffer must never be unmapped");
    }
    if (!saw_unmap_small || idx_map_large < 0 || idx_map_small < 0 || idx_map_large >= idx_map_small) {
        std::fprintf(stderr, "FAIL: remap order wrong (unmap_small=%d large_idx=%d small_idx=%d)\n",
                     (int) saw_unmap_small, idx_map_large, idx_map_small);
        return false;
    }
    return true;
}

static bool check_error_detail(const std::string & msg, const char * dev_name) {
    if (msg.find(dev_name) == std::string::npos ||
        msg.find("fastrpc_mmap failed") == std::string::npos ||
        msg.find("size ") == std::string::npos ||
        msg.find("error 0x80000402") == std::string::npos ||
        msg.find("errno " + std::to_string(ENOMEM)) == std::string::npos) {
        std::fprintf(stderr, "FAIL: mmap error detail missing fields: '%s'\n", msg.c_str());
        return false;
    }
    return true;
}

static bool test_drop_batch_and_fences(ggml_backend_dev_t dev0, ggml_backend_t htp0, ggml_backend_t htp1) {
    // Subcase A: HTP_OP_FENCE (event record) in a batch whose mmap fails.
    {
        set_mmap_mode(mmap_mode::NORMAL);
        ggml_backend_event_t ev = ggml_backend_event_new(dev0);
        if (!ev) {
            return fail("drop-batch: event_new failed");
        }

        ggml_context * ctx = ggml_init({ 16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true });
        ggml_tensor *  x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 128, 4);
        ggml_tensor *  y   = ggml_scale(ctx, x, 3.0f);
        ggml_set_output(y);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, htp0);
        if (!buf) {
            return fail("drop-batch: alloc failed");
        }
        ggml_backend_buffer_clear(buf, 0);
        ggml_cgraph * g = ggml_new_graph(ctx);
        ggml_build_forward_expand(g, y);

        set_mmap_mode(mmap_mode::FAIL_NON_PINNED);
        if (ggml_backend_graph_compute_async(htp0, g) != GGML_STATUS_SUCCESS) {
            return fail("drop-batch: async enqueue failed");
        }
        ggml_backend_event_record(ev, htp0);

        std::string err_msg;
        try {
            ggml_backend_synchronize(htp0);
            return fail("drop-batch: expected synchronize to throw on mmap failure");
        } catch (const std::runtime_error & e) {
            err_msg = e.what();
        }

        if (!check_error_detail(err_msg, "HTP0")) {
            return false;
        }

        // The dropped batch's fence must have been signaled from the host, otherwise
        // event_synchronize would spin forever. Calling synchronize repeatedly and then
        // freeing the event must preserve session health (recoverable host drop).
        ggml_backend_event_synchronize(ev);
        ggml_backend_event_synchronize(ev);

        // A second synchronize (e.g. from ~llama_context) must not retry the dropped batch or throw.
        try {
            ggml_backend_synchronize(htp0);
        } catch (const std::exception & e) {
            std::fprintf(stderr, "FAIL: drop-batch: second synchronize threw: %s\n", e.what());
            return false;
        }

        set_mmap_mode(mmap_mode::NORMAL);
        ggml_backend_event_free(ev);

        // Verify the session remains healthy after repeated sync + free of the dropped event.
        std::vector<float> in_vals(128 * 4, 1.0f);
        ggml_backend_tensor_set(x, in_vals.data(), 0, in_vals.size() * sizeof(float));
        if (ggml_backend_graph_compute(htp0, g) != GGML_STATUS_SUCCESS) {
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return fail("drop-batch: healthy compute failed after dropped-event sync+free");
        }
        ggml_backend_synchronize(htp0);
        std::vector<float> check_x(128 * 4, -1.0f);
        ggml_backend_tensor_get(x, check_x.data(), 0, check_x.size() * sizeof(float));
        for (float v : check_x) {
            if (v != 1.0f) {
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
                return fail("drop-batch: tensor_get poisoned after dropped-event sync+free");
            }
        }

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    // Subcase B: HTP_OP_CPY_FENCE across physical sessions (HTP0 -> HTP1) when HTP0 mmap fails.
    if (htp1) {
        set_mmap_mode(mmap_mode::NORMAL);
        ggml_context * ctx0 = ggml_init({ 8 * ggml_tensor_overhead(), nullptr, true });
        ggml_context * ctx1 = ggml_init({ 8 * ggml_tensor_overhead(), nullptr, true });
        ggml_tensor *  src  = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 128, 4);
        ggml_tensor *  dst  = ggml_new_tensor_2d(ctx1, GGML_TYPE_F32, 128, 4);
        ggml_backend_buffer_t buf0 = ggml_backend_alloc_ctx_tensors(ctx0, htp0);
        ggml_backend_buffer_t buf1 = ggml_backend_alloc_ctx_tensors(ctx1, htp1);
        if (!buf0 || !buf1) {
            return fail("drop-batch-cpy: alloc failed");
        }
        ggml_backend_buffer_clear(buf0, 0);
        ggml_backend_buffer_clear(buf1, 0);

        set_mmap_mode(mmap_mode::FAIL_NON_PINNED);
        const int before = g_copy_signals;
        ggml_backend_tensor_copy_async(htp0, htp1, src, dst);

        std::string err_msg;
        try {
            ggml_backend_synchronize(htp0);
            return fail("drop-batch-cpy: expected HTP0 synchronize to throw");
        } catch (const std::runtime_error & e) {
            err_msg = e.what();
        }
        if (!check_error_detail(err_msg, "HTP0")) {
            return false;
        }

        try {
            ggml_backend_synchronize(htp0);
        } catch (const std::exception & e) {
            std::fprintf(stderr, "FAIL: drop-batch-cpy: second HTP0 synchronize threw: %s\n", e.what());
            return false;
        }

        set_mmap_mode(mmap_mode::NORMAL);
        ggml_backend_synchronize(htp1);
        if (g_copy_signals != before + 1) {
            return fail("drop-batch-cpy: missing copy signal, wrong sequence or status");
        }

        ggml_backend_buffer_free(buf1);
        ggml_backend_buffer_free(buf0);
        ggml_free(ctx1);
        ggml_free(ctx0);
    }

    return true;
}

// ADD with a leaf input that can also participate in an allreduce.
struct test_graph {
    ggml_context_ptr ctx { ggml_init({ 8 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true }) };
    ggml_tensor * x = nullptr;
    ggml_cgraph * graph = nullptr;
    ggml_backend_buffer_ptr buffer;
    ggml_backend_t backend;

    explicit test_graph(ggml_backend_t htp, int rows = 4) : backend(htp) {
        x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 128, rows);
        auto * y = ggml_add(ctx.get(), x, ggml_dup_tensor(ctx.get(), x));
        ggml_set_output(y);
        graph = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(graph, y);
        buffer.reset(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
        if (!buffer) throw std::runtime_error("buffer allocation failed");
        ggml_backend_buffer_clear(buffer.get(), 0);
    }

    void enqueue(int count = 1) {
        for (int i = 0; i < count; ++i) {
            if (ggml_backend_graph_compute_async(backend, graph) != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("async compute failed");
            }
        }
    }
};

static bool test_full_event(ggml_backend_dev_t dev, ggml_backend_t htp, bool reuse) {
    test_graph input(htp);
    ggml_backend_event_ptr ev(ggml_backend_event_new(dev));
    if (!ev) return fail("full batch: event allocation failed");
    if (reuse) {
        ggml_backend_event_record(ev.get(), htp);
        ggml_backend_event_synchronize(ev.get());
    }
    input.enqueue(BATCH_SIZE);
    set_mmap_mode(mmap_mode::FAIL_NON_PINNED);
    try {
        ggml_backend_event_record(ev.get(), htp);
        return fail("full batch: expected mmap error while recording event");
    } catch (const std::runtime_error & e) {
        if (!check_error_detail(e.what(), "HTP0")) return false;
    }
    ggml_backend_synchronize(htp);
    ev.reset(); // Waits forever if event_record published an unqueued sequence.
    set_mmap_mode(mmap_mode::NORMAL);
    return true;
}

static bool test_unmap(ggml_backend_t htp, unmap_fault fault) {
    test_graph small(htp);
    small.enqueue();
    ggml_backend_synchronize(htp);
    test_graph large(htp, 1024);
    set_mmap_mode(mmap_mode::FRAGMENTED);
    g_unmap_fault = fault;
    const int maps = g_map_calls, dsp = g_dsp_unmaps, rpc = g_rpc_unmaps, submits = g_submits;
    large.enqueue();
    try {
        ggml_backend_synchronize(htp);
        return fail("unmap: expected failure");
    } catch (const std::runtime_error & e) {
        const bool on_dsp = fault == unmap_fault::DSP;
        const std::string msg(e.what());
        if (msg.find(on_dsp ? "htp_iface_munmap" : "fastrpc_munmap") == std::string::npos ||
            msg.find("HTP0") == std::string::npos || msg.find("fd ") == std::string::npos ||
            msg.find(on_dsp ? "error 0x00000001" : "error 0x0000000a") == std::string::npos) {
            return fail("unmap: missing API, session, fd or error");
        }
    }
    ggml_backend_synchronize(htp);
    if (g_map_calls != maps + 2 || g_dsp_unmaps != dsp + 1 ||
        g_rpc_unmaps != rpc + (fault == unmap_fault::RPC) || g_submits != submits) {
        return fail("unmap: continued after a failed release");
    }
    set_mmap_mode(mmap_mode::NORMAL);
    // Even after mapping pressure is gone, another failed release must
    // block the next batch. A successful DSP release must not be repeated.
    small.enqueue();
    try {
        ggml_backend_synchronize(htp);
        return fail("unmap: reused a partially released buffer");
    } catch (const std::runtime_error & e) {
        const char * api = fault == unmap_fault::DSP ? "htp_iface_munmap" : "fastrpc_munmap";
        if (!std::strstr(e.what(), api)) return fail("unmap: retry failed for the wrong reason");
    }
    if (g_map_calls != maps + 2 || g_submits != submits) return fail("unmap: premature remap or submit");
    g_unmap_fault = unmap_fault::NONE;
    small.enqueue();
    ggml_backend_synchronize(htp);
    if (g_dsp_unmaps != dsp + (fault == unmap_fault::DSP ? 3 : 1) ||
        g_rpc_unmaps != rpc + (fault == unmap_fault::RPC ? 3 : 1) || g_submits != submits + 1) {
        return fail("unmap: failed release was not retried before reuse");
    }

    // Destruction is best effort even when the driver fails again. No exception
    // may escape the destructor. What the DSP did not release stays mapped and
    // is not freed, a failure of the driver is only reported.
    const int dsp_before_free = g_dsp_unmaps, rpc_before_free = g_rpc_unmaps, frees_before = g_rpcmem_frees;
    g_unmap_fault = fault;
    small.buffer.reset();
    g_unmap_fault = unmap_fault::NONE;
    if (g_dsp_unmaps != dsp_before_free + 1 || g_rpc_unmaps != rpc_before_free + (fault == unmap_fault::RPC) ||
        g_rpcmem_frees != frees_before + (fault == unmap_fault::RPC)) {
        return fail("unmap: missing cleanup or premature free after a release error");
    }
    return true;
}

// A copy maps the target buffer of the other session too. Such a clone is the only small
// mapping of HTP0 here, so mapping the large buffer works only after the clone is released.
static bool test_unmap_clone(ggml_backend_t htp0, ggml_backend_t htp1) {
    set_mmap_mode(mmap_mode::NORMAL);
    test_graph source(htp0, 1024), target(htp1), large(htp0, 1024);
    ggml_tensor row = *source.x;
    row.ne[1] = target.x->ne[1];
    row.nb[2] = row.nb[3] = row.nb[1] * row.ne[1];
    ggml_backend_tensor_copy_async(htp0, htp1, &row, target.x);
    ggml_backend_synchronize(htp1);
    ggml_backend_synchronize(htp0);
    size_t clone = SIZE_MAX;
    for (const auto & ev : g_events) {
        if (ev.is_map && !ev.pinned && ev.domain == CDSP_DOMAIN_ID) clone = std::min(clone, ev.length);
    }

    set_mmap_mode(mmap_mode::FRAGMENTED);
    g_unmap_fault  = unmap_fault::RPC;
    g_fault_length = clone;
    const int submits = g_submits;
    for (int attempt = 0; attempt < 2; ++attempt) {
        // The second time nothing forces a remap, and the failed release still blocks the batch.
        if (attempt) set_mmap_mode(mmap_mode::NORMAL);
        large.enqueue();
        try {
            ggml_backend_synchronize(htp0);
            return fail("clone: used a mapping whose release failed");
        } catch (const std::runtime_error & e) {
            if (!std::strstr(e.what(), "fastrpc_munmap")) return fail("clone: failed for the wrong reason");
        }
    }
    if (g_submits != submits) return fail("clone: submitted a batch without its mappings");
    g_unmap_fault  = unmap_fault::NONE;
    g_fault_length = 0;
    large.enqueue();
    ggml_backend_synchronize(htp0);
    set_mmap_mode(mmap_mode::NORMAL);
    return g_submits == submits + 1 || fail("clone: no recovery after the release");
}

struct test_comm {
    ggml_backend_comm_allreduce_tensor_t reduce;
    std::unique_ptr<void, ggml_backend_comm_free_t> comm { nullptr, nullptr };

    explicit test_comm(std::vector<ggml_backend_t> ranks) {
        auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(ranks[0]));
        auto init = (ggml_backend_comm_init_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_comm_init");
        auto release = (ggml_backend_comm_free_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_comm_free");
        reduce = (ggml_backend_comm_allreduce_tensor_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_comm_allreduce_tensor");
        if (!init || !reduce || !release) throw std::runtime_error("missing comm API");
        comm = { init(ranks.data(), ranks.size()), release };
        if (!comm) throw std::runtime_error("comm init failed");
    }

    void operator()(std::vector<ggml_tensor *> tensors) {
        if (!reduce(comm.get(), tensors.data())) throw std::runtime_error("allreduce rejected");
    }
};

// Synchronize with one domain unable to map. True if that is reported.
static bool sync_fails(ggml_backend_t backend, int failed_rank) {
    g_fail_domain = CDSP_DOMAIN_ID + failed_rank;
    set_mmap_mode(mmap_mode::FAIL_NON_PINNED);
    bool failed = false;
    try {
        ggml_backend_synchronize(backend);
    } catch (const std::runtime_error & e) {
        failed = check_error_detail(e.what(), ("HTP" + std::to_string(failed_rank)).c_str());
    }
    g_fail_domain = -1;
    set_mmap_mode(mmap_mode::NORMAL);
    return failed;
}

// A remap releases every mapping of the session. No running batch may still use one.
static bool test_remap_in_flight(ggml_backend_t * htp) {
    test_graph small(htp[0]), large(htp[0], 1024);
    ggml_backend_event_ptr ev(ggml_backend_event_new(ggml_backend_get_device(htp[0])));
    g_defer = true;
    small.enqueue();
    ggml_backend_event_record(ev.get(), htp[0]);
    ggml_backend_event_wait(htp[1], ev.get());
    ggml_backend_synchronize(htp[1]); // submits the batch of HTP0 without waiting for it
    if (n_in_flight() != 1) return fail("in flight: expected one running batch");
    set_mmap_mode(mmap_mode::FRAGMENTED);
    large.enqueue();
    ggml_backend_synchronize(htp[0]);
    const bool remapped = g_remap_fail_count > 0;
    set_mmap_mode(mmap_mode::NORMAL);
    g_defer = false;
    if (!remapped) return fail("in flight: no remap");
    return g_unmaps_in_flight == 0 || fail("in flight: released a mapping of a running batch");
}

// HTP0 has a batch in flight that signals a fence. Its next batch signals the same slot, and
// is dropped with a reduction because HTP1 cannot map. The host must not signal first.
static bool test_drop_in_flight(ggml_backend_t * htp, bool copy) {
    test_graph a(htp[0]), b(htp[1]), c(htp[2]);
    test_comm reduce({ htp[0], htp[1] });
    ggml_backend_event_ptr ev(ggml_backend_event_new(ggml_backend_get_device(htp[0])));
    auto signal_htp2 = [&]() {
        if (copy) {
            ggml_backend_tensor_copy_async(htp[0], htp[2], a.x, c.x);
        } else {
            ggml_backend_event_record(ev.get(), htp[0]);
            ggml_backend_event_wait(htp[2], ev.get());
        }
    };
    g_defer = true;
    a.enqueue();
    signal_htp2();
    ggml_backend_synchronize(htp[2]);
    if (n_in_flight() != 1) return fail("drop in flight: expected one running batch");
    signal_htp2();
    reduce({ a.x, b.x });
    if (!sync_fails(htp[1], 1)) return fail("drop in flight: expected a mapping failure");
    if (fence_overtaken()) return fail("drop in flight: signalled ahead of a running batch");
    for (int i = 0; i < 3; ++i) ggml_backend_synchronize(htp[i]);
    g_defer = false;
    return true; // releasing the event waits for its last sequence
}

// HTP2 waits for two sources and one of them cannot map. The other one must not be forgotten.
static bool test_two_sources(ggml_backend_t * htp, int failed) {
    test_graph a(htp[0]), b(htp[1]), c(htp[2]), d(htp[2]);
    ggml_backend_tensor_copy_async(htp[0], htp[2], a.x, c.x);
    ggml_backend_tensor_copy_async(htp[1], htp[2], b.x, d.x);
    if (!sync_fails(htp[2], failed)) return fail("two sources: expected a mapping failure");
    ggml_backend_synchronize(htp[2]);
    if (g_orphan_waits) return fail("two sources: submitted a wait without its source");
    for (int i = 0; i < 2; ++i) ggml_backend_synchronize(htp[i]);
    return true;
}

// The failed session is a third rank, or only feeds one of the two ranks.
static bool test_allreduce_three(ggml_backend_t * htp, int r0, int r1, int failed, bool rank) {
    test_graph a(htp[r0]), b(htp[r1]), c(htp[failed]), d(htp[r1]);
    test_comm reduce(rank ? std::vector<ggml_backend_t> { htp[r0], htp[r1], htp[failed] }
                          : std::vector<ggml_backend_t> { htp[r0], htp[r1] });
    if (rank) {
        reduce({ a.x, b.x, c.x });
    } else {
        ggml_backend_tensor_copy_async(htp[failed], htp[r1], c.x, d.x);
        reduce({ a.x, b.x });
    }
    const int before = g_reductions;
    if (!sync_fails(htp[r0], failed)) return fail("three sessions: expected a mapping failure");
    for (int i = 0; i < 3; ++i) ggml_backend_synchronize(htp[i]);
    return g_reductions == before || fail("three sessions: submitted a partial collective");
}

// full: 0 = room for the reduction, 1 = no more ops, 2 = up to n_buffers other buffers on HTP1
static bool test_allreduce(ggml_backend_t a, ggml_backend_t b, int failed_rank, bool fused, int full, int n_buffers = 0) {
    test_comm reduce({ a, b });
    test_graph left(a), right(b);
    ggml_tensor * tensors[] = { left.x, right.x };
    if (fused) {
        for (auto * x : tensors) x->extra = (void *) uintptr_t(HTP_TENSOR_FUSEABLE);
    }
    auto enqueue = [&]() {
        reduce({ left.x, right.x });
        if (fused) {
            left.enqueue();
            right.enqueue();
        }
    };

    if (full == 1) right.enqueue(BATCH_SIZE);
    std::vector<std::unique_ptr<test_graph>> others;
    for (int i = 0; i < n_buffers; ++i) {
        others.push_back(std::make_unique<test_graph>(b));
        others.back()->enqueue();
    }
    g_fail_domain = CDSP_DOMAIN_ID + failed_rank;
    set_mmap_mode(mmap_mode::FAIL_NON_PINNED);
    const int submits = g_submits;
    try {
        enqueue();
        if (full == 1) return fail("allreduce: expected error at the batch boundary");
        ggml_backend_synchronize(a);
        return fail("allreduce: expected a mapping failure");
    } catch (const std::runtime_error & e) {
        if (!check_error_detail(e.what(), failed_rank ? "HTP1" : "HTP0")) return false;
    }
    g_fail_domain = -1;
    set_mmap_mode(mmap_mode::NORMAL);
    ggml_backend_synchronize(b);
    ggml_backend_synchronize(a);
    if (g_submits != submits) return fail("allreduce: submitted a partial collective");

    // Repeat on the same sessions and verify both real opcodes at the queue.
    const int plain_before = g_reductions, fused_before = g_fused_reductions;
    enqueue();
    ggml_backend_synchronize(a);
    ggml_backend_synchronize(b);
    if (g_reductions != plain_before + (fused ? 0 : 2) ||
        g_fused_reductions != fused_before + (fused ? 2 : 0)) {
        return fail("allreduce: missing rank or unexpected fusion after recovery");
    }
    return true;
}

int main(int argc, char ** argv) {
    const std::string suite = argc > 1 ? argv[1] : "all";
    if (argc > 2 || (suite != "all" && suite != "extra" && suite != "event" &&
                     suite != "unmap" && suite != "allreduce" && suite != "inflight")) {
        std::fprintf(stderr, "usage: %s [all|extra|event|unmap|allreduce|inflight]\n", argv[0]);
        return 2;
    }
    // Use distinct physical domains (from cdsp:3) so cross-session copy
    // takes the physical HTP_OP_CPY_FENCE path.
    setenv("GGML_HEXAGON_DEVICES", "HTP0,HTP1,HTP2", 1);

    // Keep small buffers distinct in size (no 2 MiB DMA64 padding) and use
    // device buffers on every built architecture without forcing v73.
    setenv("GGML_HEXAGON_DMA64", "0", 1);
    setenv("GGML_HEXAGON_HOSTBUF", "0", 1);
    setenv("GGML_HEXAGON_OPBATCH", std::to_string(BATCH_SIZE).c_str(), 1);
    setenv("GGML_HEXAGON_OPFUSION", "1", 1);
    setenv("GGML_HEXAGON_AR_SELECT", "2", 1);
    ggml_backend_load_all();
    ggml_backend_dev_t dev_cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_dev_t dev0    = ggml_backend_dev_by_name("HTP0");
    ggml_backend_dev_t dev1    = ggml_backend_dev_by_name("HTP1");
    ggml_backend_dev_t dev2    = ggml_backend_dev_by_name("HTP2");
    if (!dev_cpu || !dev0 || !dev1 || !dev2) {
        std::fprintf(stderr, "SKIP: CPU/HTP0/HTP1/HTP2 devices unavailable\n");
        return 77;
    }

    ggml_backend_t cpu  = ggml_backend_dev_init(dev_cpu, nullptr);
    ggml_backend_t htp0 = ggml_backend_dev_init(dev0, nullptr);
    ggml_backend_t htp1 = ggml_backend_dev_init(dev1, nullptr);
    ggml_backend_t htp2 = ggml_backend_dev_init(dev2, nullptr);
    if (!cpu || !htp0 || !htp1 || !htp2) {
        std::fprintf(stderr, "FAIL: backend init failed\n");
        return 1;
    }

    Dl_info info {};
    if (!dladdr(reinterpret_cast<void *>(htp0->iface.synchronize), &info)) return 1;
    void * module = dlopen(info.dli_fname, RTLD_NOW | RTLD_NOLOAD);
    if (!module) return 1;
    g_submit = reinterpret_cast<decltype(g_submit)>(dlsym(module, "dspqueue_write"));
    g_receive = reinterpret_cast<decltype(g_receive)>(dlsym(module, "dspqueue_read"));
    g_rpcmem_free_real = reinterpret_cast<decltype(g_rpcmem_free_real)>(dlsym(module, "rpcmem_free"));
    dlclose(module); // ggml keeps the module loaded
    if (!g_submit || g_submit == dspqueue_write || !g_receive || g_receive == dspqueue_read ||
        !g_rpcmem_free_real || g_rpcmem_free_real == rpcmem_free) return 1;

    bool ok = true;
    if (suite == "extra" || suite == "all") {
        // On 32-bit IOVA (!opt_dma64, default when GGML_HEXAGON_MBUF is unset),
        // max buffer size subtracts the 4 KiB guard page so mapped DMA size stays 512 MiB exact.
        if (!std::getenv("GGML_HEXAGON_MBUF")) {
            const size_t max_sz = ggml_backend_buft_get_max_size(ggml_backend_dev_buffer_type(dev0));
            const size_t expect = 512ul * 1024 * 1024 - 4096;
            if (max_sz != expect) {
                std::fprintf(stderr, "FAIL: default 32-bit IOVA max_size=%zu expected=%zu\n", max_sz, expect);
                ok = false;
            }
        }
        ok = ok && test_foreign_extra(cpu, htp0);
        ok = ok && test_remap_largest_first(htp0);
        ok = ok && test_drop_batch_and_fences(dev0, htp0, htp1);
    }
    if (suite == "event" || suite == "all") {
        ok = ok && test_full_event(dev0, htp0, false);
        ok = ok && test_full_event(dev0, htp0, true);
    }
    if (suite == "unmap" || suite == "all") {
        ok = ok && test_unmap_clone(htp0, htp1); // first: test_unmap ends with a mapping it cannot release
        ok = ok && test_unmap(htp0, unmap_fault::DSP);
        ok = ok && test_unmap(htp0, unmap_fault::RPC);
    }
    if (suite == "allreduce" || suite == "all") {
        for (int rank : {0, 1}) {
            ok = ok && test_allreduce(htp0, htp1, rank, false, 0);
            ok = ok && test_allreduce(htp0, htp1, rank, true, 0);
        }
        ok = ok && test_allreduce(htp0, htp1, 1, false, 1);
        for (int n = HTP_OP_MAX_BUFS - 5; n < HTP_OP_MAX_BUFS; ++n) {
            ok = ok && test_allreduce(htp0, htp1, 1, false, 2, n);
        }
    }
    if (suite == "inflight" || suite == "all") {
        ggml_backend_t htp[] = { htp0, htp1, htp2 };
        ok = ok && test_remap_in_flight(htp);
        ok = ok && test_drop_in_flight(htp, false);
        ok = ok && test_drop_in_flight(htp, true);
        // The order in which peers are flushed is not fixed: fail each one in turn.
        for (int failed : {0, 1}) ok = ok && test_two_sources(htp, failed);
        for (int failed : {0, 1, 2}) {
            const int r0 = (failed + 1) % 3, r1 = (failed + 2) % 3;
            for (bool rank : {true, false}) {
                ok = ok && test_allreduce_three(htp, r0, r1, failed, rank);
                ok = ok && test_allreduce_three(htp, r1, r0, failed, rank);
            }
        }
    }

    ggml_backend_free(htp2);
    ggml_backend_free(htp1);
    ggml_backend_free(htp0);
    ggml_backend_free(cpu);

    if (!ok) {
        return 1;
    }
    std::printf("PASS hexagon-mmap-%s\n", suite.c_str());
    return 0;
}
