// Host test of the v73 gate/up DMA schedule across prefetch depths. Each tile carries its
// first column index in place of the weights, so a swapped or overwritten slot is visible.
#include <algorithm>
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
struct dma_queue {
    unsigned depth, tiles, worker;
    uint8_t * slots;
    const htp_tensor * outputs;
    unsigned pushed = 0, popped = 0;
    std::deque<dma_data> pending{};
};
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
// Separate mappings: neither projection has to follow the other in memory.
static constexpr dma_addr_t bases[] = {1ULL << 33, 1ULL << 35};
static unsigned g_k = 1536;
static unsigned g_bytes = 1536 * 18;

static dma_data dma_make_data(void * dst, dma_addr_t src) { return {dst, src}; }
static void dma_queue_push(dma_queue * q, dma_data t, unsigned ds, unsigned ss, unsigned size, unsigned rows) {
    assert(ds == g_bytes && ss == g_bytes && size == g_bytes && rows == 1);
    assert(q->pending.size() < q->depth);
    const uintptr_t offset = reinterpret_cast<uintptr_t>(t.dst) - reinterpret_cast<uintptr_t>(q->slots);
    assert(offset % g_bytes == 0 && offset / g_bytes < q->depth);
    for (const auto & p : q->pending) {
        assert(p.dst != t.dst);
    }
    // Each worker consumes its own contiguous stripe from each weight.
    const unsigned projection = q->pushed / q->tiles;
    const unsigned tile = q->worker * q->tiles + q->pushed % q->tiles;
    assert(projection < 2 && t.src == bases[projection] + dma_addr_t(tile) * g_bytes);
    ++q->pushed;
    const uint32_t col = (projection * 4 * q->tiles + tile) * 32;
    memcpy(t.dst, &col, sizeof(col));
    q->pending.push_back(t);
}
static dma_data dma_queue_pop(dma_queue * q) {
    // The queue must stay full across the gate/up boundary until the final drain.
    assert(q->popped < 2 * q->tiles);
    assert(q->pending.size() == std::min(q->depth, 2 * q->tiles - q->popped));
    ++q->popped;
    const auto t = q->pending.front();
    q->pending.pop_front();
    return t;
}
static void dma_sync_write(dma_queue * q, dma_addr_t dst, const void * src, size_t len) {
    assert(q->pending.empty() && q->popped == 2 * q->tiles);
    assert(len == q->tiles * 32 * sizeof(uint16_t));
    const size_t offset = q->worker * len;
    assert(dst == q->outputs[0].data + offset || dst == q->outputs[1].data + offset);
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
    constexpr unsigned gap = 79;
    constexpr uint16_t sentinel = 0xbabe;
    for (unsigned k = 1024; k <= 2048; k += 64) {
        g_k = k;
        g_bytes = static_cast<unsigned>(htp_mm_hvx_tiled_raw_bytes_per_col_tile(HTP_TYPE_Q4_0, k));
        const unsigned stride = static_cast<unsigned>(hex_align_up(g_bytes, 128));
        assert(stride == g_bytes);
        for (unsigned depth : {2u, 4u, 8u, 16u}) {
            // Include a short queue, both sides of the depth boundaries and real FFN widths.
            for (unsigned n : {128u, 256u, 384u, 512u, 640u, 896u, 1024u, 1152u, 1920u, 2048u,
                               2176u, 3584u, 6144u, 7680u, 12288u}) {
                std::vector<uint8_t> weights(4ull * depth * stride), output(4ull * n);
                std::vector<uint16_t> result(2ull * n + gap, sentinel);
                htp_tensor w[2] = {}, d[2] = {}, act = {};
                act.type = HTP_TYPE_F16;
                act.ne[0] = k;
                for (unsigned i = 0; i < 2; ++i) {
                    w[i].type = HTP_TYPE_Q4_0;
                    w[i].ne[0] = k;
                    w[i].ne[1] = n;
                    w[i].data = bases[i];
                    d[i].type = HTP_TYPE_F16;
                    d[i].ne[0] = n;
                    d[i].data = reinterpret_cast<uintptr_t>(result.data() + i * (n + gap));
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
                for (unsigned i = 0; i < 4; ++i) {
                    dma_queue q{depth, n / (4 * 32), i, weights.data() + i * depth * stride, d};
                    htp_thread_t th = {&q, nullptr};
                    htp_v73_mm_pair_worker(&th, 4, i, &mm);
                    assert(q.pending.empty() && q.popped == 2 * q.tiles);
                }
                for (unsigned i = 0; i < 2 * n; ++i) {
                    assert(result[i + (i >= n ? gap : 0)] == i + 1);
                }
                for (unsigned i = n; i < n + gap; ++i) assert(result[i] == sentinel);

                auto skip = [&](auto & field, auto invalid) {
                    const auto saved = field;
                    field = invalid;
                    assert(!htp_v73_mm_pair_eligible(&mm, &p));
                    field = saved;
                };
                skip(op.n_hvx, 2);
                skip(ctx.mdev.count, 2);
                skip(p.n_weights, 3);
                skip(p.norm_w_idx, 0);
                skip(mm.act_nrows, 2);
                skip(act.type, HTP_TYPE_F32);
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

                // One condition at a time: every other field stays consistent and the scratch is ample.
                auto reject = [&](auto change) {
                    const htp_tensor w0 = w[0], w1 = w[1], d0 = d[0], d1 = d[1], x = act;
                    const htp_mm_context saved = mm;
                    mm.vtcm_src0_size_per_hvx = mm.vtcm_dst_size_per_hvx = 1u << 30;
                    assert(htp_v73_mm_pair_eligible(&mm, &p));
                    change();
                    assert(!htp_v73_mm_pair_eligible(&mm, &p));
                    w[0] = w0; w[1] = w1; d[0] = d0; d[1] = d1; act = x; mm = saved;
                };
                for (unsigned bad_k : {960u, 1056u, 2112u}) {
                    reject([&] { act.ne[0] = w[0].ne[0] = w[1].ne[0] = bad_k; });
                }
                for (unsigned tail : {32u, 64u}) {  // a partial stripe would lose its last columns
                    reject([&] { w[0].ne[1] = w[1].ne[1] = d[0].ne[0] = d[1].ne[0] = n + tail; });
                }
                reject([&] { w[1].ne[0] = k + 64; });
                reject([&] { d[1].ne[0] = n + 128; });
                reject([&] { d[1].type = HTP_TYPE_F32; });
                static float scale;
                reject([&] { mm.vtcm_scales[1] = &scale; });
            }
        }
    }
}
