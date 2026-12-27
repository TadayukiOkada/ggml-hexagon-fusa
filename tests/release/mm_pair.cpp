// Host test of the v73 gate/up DMA schedule across prefetch depths. Each tile carries its
// first column index in place of the weights, so a swapped or overwritten slot is visible.
#include <cassert>
#include <cstdint>
#include <cstring>
#include <deque>
#include <vector>

#if defined(__x86_64__) && !defined(__clang__)
typedef short __fp16;
#endif
#include "htp/matmul-ops.h"

using dma_addr_t = uint64_t;
struct dma_data { void * dst; dma_addr_t src; };
struct dma_queue { std::deque<dma_data> pending; uint32_t max_depth = 16; };
struct htp_thread_t { dma_queue * dma_q; void * trace; };
struct context { struct { unsigned count; } mdev; };
struct htp_ops_context { context * ctx; unsigned n_hvx; const void * kernel_params; htp_tensor * src[2]; htp_tensor * dsts[2]; };
struct htp_mm_context {
    htp_ops_context * octx;
    htp_tensor * act;
    unsigned act_nrows;
    const float * vtcm_scales[2];
    uint8_t * vtcm_src0, * vtcm_dst, * vtcm_act;
    size_t vtcm_src0_size_per_hvx, vtcm_dst_size_per_hvx;
    void (*vec_dot_32x1_nx[2])(uint32_t, void *, const void *, const void *, unsigned, const void *, int);
};

static constexpr int hvx_tiled_store_row_f16_none = 0;
static constexpr dma_addr_t base = 1ULL << 33;
static unsigned g_k = 1536;
static unsigned g_bytes = 1536 * 18;

static dma_data dma_make_data(void * dst, dma_addr_t src) { return {dst, src}; }
static void dma_queue_push(dma_queue * q, dma_data t, unsigned ds, unsigned ss, unsigned size, unsigned rows) {
    assert(ds == g_bytes && ss == g_bytes && size == g_bytes && rows == 1);
    assert(q->pending.size() < q->max_depth);
    for (const auto & p : q->pending) {
        assert(p.dst != t.dst);
    }
    assert(t.src >= base && (t.src - base) % g_bytes == 0);
    const uint32_t col = static_cast<uint32_t>((t.src - base) / g_bytes * 32);
    memcpy(t.dst, &col, sizeof(col));
    q->pending.push_back(t);
}
static dma_data dma_queue_pop(dma_queue * q) {
    assert(!q->pending.empty());
    const auto t = q->pending.front();
    q->pending.pop_front();
    return t;
}
static void dma_sync_write(dma_queue * q, dma_addr_t dst, const void * src, size_t len) {
    assert(q->pending.empty());
    memcpy(reinterpret_cast<void *>(dst), src, len);
}
static void dot(uint32_t width, void * dst, const void * w, const void *, unsigned valid, const void * scale, int) {
    assert(width == g_k && valid == 32 && !scale);
    uint32_t col;
    memcpy(&col, w, sizeof(col));
    for (uint16_t i = 0; i < 32; ++i) {
        const uint16_t id = static_cast<uint16_t>((col + i + 1) & 0xFFFFu);
        memcpy(static_cast<uint8_t *>(dst) + 2 * i, &id, sizeof(id));
    }
}

#define htp_trace_event_start(th, evt, ct) ((void) (ct))
#define htp_trace_event_stop(th, evt, ct)  ((void) (ct))
#include "htp/htp-v73-mm-pair.h"

int main() {
    for (unsigned k : {1024u, 1536u, 2048u}) {
        g_k = k;
        g_bytes = static_cast<unsigned>(htp_mm_hvx_tiled_raw_bytes_per_col_tile(HTP_TYPE_Q4_0, k));
        const unsigned stride = static_cast<unsigned>(hex_align_up(g_bytes, 128));
        assert(stride == g_bytes);
        for (unsigned depth : {2u, 4u, 8u, 16u}) {
            for (unsigned n : {128u, 384u, 3584u, 6144u, 7680u, 12288u}) {
                std::vector<uint8_t> weights(4ull * depth * stride), output(4ull * n);
                std::vector<uint16_t> result(2ull * n);
                htp_tensor w[2] = {}, d[2] = {}, act = {};
                act.type = HTP_TYPE_F16;
                act.ne[0] = k;
                for (unsigned i = 0; i < 2; ++i) {
                    w[i].type = HTP_TYPE_Q4_0;
                    w[i].ne[0] = k;
                    w[i].ne[1] = n;
                    w[i].data = base + static_cast<dma_addr_t>(i) * (n / 32) * g_bytes;
                    d[i].type = HTP_TYPE_F16;
                    d[i].ne[0] = n;
                    d[i].data = reinterpret_cast<uintptr_t>(result.data() + static_cast<size_t>(i) * n);
                }
                htp_mm_kernel_params p = {};
                p.n_weights = 2;
                p.n_prefetch = depth;
                p.norm_w_idx = 3;
                context ctx = {{1}};
                htp_ops_context op = {&ctx, 4, &p, {w, w + 1}, {d, d + 1}};
                htp_mm_context mm = {&op, &act, 1, {}, weights.data(), output.data(), nullptr,
                                     static_cast<size_t>(depth) * stride, n, {dot, dot}};
                assert(htp_v73_mm_pair_eligible(&mm, &p));
                dma_queue q;
                q.max_depth = depth;
                htp_thread_t th = {&q, nullptr};
                for (unsigned i = 0; i < 4; ++i) {
                    htp_v73_mm_pair_worker(&th, 4, i, &mm);
                }
                assert(q.pending.empty());
                for (unsigned i = 0; i < 2 * n; ++i) {
                    assert(result[i] == static_cast<uint16_t>((i + 1) & 0xFFFFu));
                }

                auto skip = [&](auto & field, auto invalid) {
                    const auto saved = field;
                    field = invalid;
                    assert(!htp_v73_mm_pair_eligible(&mm, &p));
                    field = saved;
                };
                skip(op.n_hvx, 2);
                skip(ctx.mdev.count, 2);
                skip(p.n_weights, 3);
                skip(p.n_prefetch, 1);
                skip(p.n_prefetch, 3);
                skip(p.n_prefetch, 32);
                skip(p.scale_mask, 1);
                skip(p.norm_glu_op, 1);
                skip(w[1].ne[1], n + 128);
                skip(w[1].type, HTP_TYPE_Q8_0);
                skip(d[0].type, HTP_TYPE_F32);
                skip(mm.vtcm_dst_size_per_hvx, n - 1);
                skip(mm.vtcm_src0_size_per_hvx, static_cast<size_t>(depth) * stride - 1);
            }
        }
    }
}
