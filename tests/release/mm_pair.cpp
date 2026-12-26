// Host test of the v73 gate/up DMA schedule. Each tile carries its first
// column index in place of the weights, so a swapped or reused slot is visible.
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
struct dma_queue { std::deque<dma_data> pending; };
struct htp_thread_t { dma_queue * dma_q; };
struct context { struct { unsigned count; } mdev; };
struct htp_ops_context { context * ctx; htp_tensor * src[2]; htp_tensor * dsts[2]; };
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
static constexpr unsigned k = 1536, bytes = k * 18;
static dma_data dma_make_data(void * dst, dma_addr_t src) { return {dst, src}; }
static void dma_queue_push(dma_queue * q, dma_data t, unsigned ds, unsigned ss, unsigned size, unsigned rows) {
    assert(ds == bytes && ss == bytes && size == bytes && rows == 1);
    assert(q->pending.size() < 2 && (q->pending.empty() || t.dst != q->pending.front().dst));
    assert(t.src >= base && (t.src - base) % bytes == 0);
    const uint32_t col = (t.src - base) / bytes * 32;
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
    assert(width == k && valid == 32 && !scale);
    uint32_t col;
    memcpy(&col, w, sizeof(col));
    for (uint16_t i = 0; i < 32; ++i) {
        const uint16_t id = col + i + 1;
        memcpy(static_cast<uint8_t *>(dst) + 2 * i, &id, sizeof(id));
    }
}

#define htp_trace_event_start(th, evt, ct) ((void) (ct))
#define htp_trace_event_stop(th, evt, ct)  ((void) (ct))
#include "htp/htp-v73-mm-pair.h"

int main() {
    for (unsigned n : {128u, 384u, 6144u, 12288u}) {
        std::vector<uint8_t> weights(4 * 2 * bytes), output(4 * n);
        std::vector<uint16_t> result(2 * n);
        htp_tensor w[2] = {}, d[2] = {}, act = {};
        act.type = HTP_TYPE_F16;
        act.ne[0] = k;
        for (unsigned i = 0; i < 2; ++i) {
            w[i].type = HTP_TYPE_Q4_0;
            w[i].ne[0] = k;
            w[i].ne[1] = n;
            w[i].data = base + i * n / 32 * bytes;
            d[i].type = HTP_TYPE_F16;
            d[i].ne[0] = n;
            d[i].data = reinterpret_cast<uintptr_t>(result.data() + i * n);
        }
        context ctx = {{1}};
        htp_ops_context op = {&ctx, {w, w + 1}, {d, d + 1}};
        htp_mm_context mm = {&op, &act, 1, {}, weights.data(), output.data(), nullptr, 2 * bytes, n, {dot, dot}};
        htp_mm_kernel_params p = {};
        p.n_weights = p.n_prefetch = 2;
        p.norm_w_idx = 3;
        dma_queue q;
        htp_thread_t th = {&q};
        for (unsigned i = 0; i < 4; ++i) {
            const bool ran = htp_v73_mm_pair(&th, 4, i, &mm, &p);
            assert(ran);
        }
        for (unsigned i = 0; i < 2 * n; ++i) assert(result[i] == i + 1);

        auto skip = [&](auto & field, auto invalid) {
            const auto saved = field;
            field = invalid;
            const bool ran = htp_v73_mm_pair(&th, 4, 0, &mm, &p);
            assert(!ran && q.pending.empty());
            field = saved;
        };
        skip(p.n_prefetch, 4);
        skip(p.scale_mask, 1);
        skip(p.norm_glu_op, 1);
        skip(w[1].ne[1], n + 128);
        skip(w[1].type, HTP_TYPE_Q8_0);
        skip(d[0].type, HTP_TYPE_F32);
        skip(mm.vtcm_dst_size_per_hvx, n - 1);
        skip(mm.vtcm_src0_size_per_hvx, 2 * bytes - 1);
    }
}
