// Exercise the FuSa projection scheduler. Each handover invalidates the
// simulated VTCM row, so dispatching the next worker without a reload fails.
#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstdint>

#if defined(__x86_64__) && !defined(__clang__)
typedef short __fp16;
#endif
#include "htp/matmul-ops.h"

using work_queue_func_t = void (*)();
static void quantize() {}
static void hvx_mv_2d_tiled() {}
struct context {
    struct { unsigned count; } mdev;
    std::atomic<bool> vtcm_needs_release;
    void * hvx_queue;
};
struct htp_ops_context {
    context * ctx;
    htp_tensor * src[1];
    htp_tensor * dst;
    unsigned n_hvx, op;
};
struct htp_mm_context {
    htp_ops_context * octx;
    htp_tensor * act;
    unsigned src0_row_start, src0_row_end, src0_nrows_per_hvx, n_quant_tasks;
    struct { bool pre_fn; } preop;
    uint8_t * vtcm_act_raw;
    unsigned vtcm_act_raw_stride;
};

static unsigned rounds, releases, reloads, next_col, stage_cols;
static bool ready, copied, request_each;
static void htp_vtcm_yield(context * ctx) {
    const bool had_req = ctx->vtcm_needs_release.exchange(false);
    assert(had_req);
    assert(ready && !copied);
    ready = false;
    ++releases;
}
static void hvx_mm_transfer_act(htp_ops_context *, const htp_mm_kernel_params *, htp_tensor * act,
                                uint8_t *, unsigned, unsigned start, unsigned count) {
    assert(!ready && !copied && act->type == HTP_TYPE_F32 && start == 0 && count == 1);
    copied = true;
}
static void work_queue_run(void *, work_queue_func_t job, htp_mm_context * m, unsigned n) {
    if (job == quantize) {
        assert(n == m->n_quant_tasks && copied && !ready);
        copied = false;
        ready = true;
        ++reloads;
        return;
    }
    assert(job == hvx_mv_2d_tiled && ready && n == m->octx->n_hvx);
    const unsigned group = m->src0_nrows_per_hvx;
    assert(group > 0 && group % 32 == 0 && group <= stage_cols);
    for (unsigned i = 0; i < n; ++i) {
        const unsigned start = m->src0_row_start + group * i;
        if (start >= m->src0_row_end) continue;
        assert(start == next_col && start % 32 == 0);
        next_col = std::min(start + group, m->src0_row_end);
    }
    assert(next_col == m->src0_row_end);
    ++rounds;
    m->octx->ctx->vtcm_needs_release = request_each;
}

#ifndef MIN
#define MIN(a, b) std::min((a), (b))
#endif
#define HTP_YIELD_IN_OPS 1
#define __HVX_ARCH__ 73
#include "htp/htp-fusa-mv.h"

static void check(unsigned type, unsigned n, unsigned k, unsigned width, bool initial) {
    htp_tensor w = {}, act = {}, dst = {};
    w.type = type;
    act.ne[0] = k;
    act.type = dst.type = HTP_TYPE_F32;
    context ctx = {{1}, initial, nullptr};
    htp_ops_context op = {&ctx, {&w}, &dst, n, HTP_OP_MUL_MAT};
    htp_mm_kernel_params p = {};
    htp_mm_context m = {&op, &act, 0, width, 0, 1, {}, nullptr, 0};
    next_col = rounds = releases = reloads = 0;
    ready = true;
    copied = false;
    auto skip = [&](auto & field, auto value) {
        const auto old = field;
        field = value;
        assert(!htp_fusa_mv_limit(&m, &p, quantize));
        assert(m.src0_row_end == width && !rounds && !releases);
        field = old;
    };
    skip(ctx.mdev.count, 2);
    skip(op.op, HTP_OP_MUL_MAT_ADD);
    skip(p.scale_mask, 1);
    skip(p.norm_w_idx, 1);
    skip(m.preop.pre_fn, true);
    skip(w.type, HTP_TYPE_Q4_0);
    skip(dst.type, HTP_TYPE_F16);
    skip(act.type, HTP_TYPE_F16);
    assert(!htp_fusa_mv_limit(&m, &p, nullptr));

    const unsigned limit = htp_fusa_mv_limit(&m, &p, quantize);
    assert((limit != 0) == (width > 16384 * n));
    if (limit) {
        if (n == 4) {
            const unsigned count = (width + 65535) / 65536;
            assert(limit % 128 == 0 && limit <= 65536);
            assert(limit * count >= width && (limit - 128) * count < width);
            assert((width + limit - 1) / limit == count);
        } else {
            assert(limit == n * 16384);
        }
        const size_t row = type == HTP_TYPE_Q8_0 ? k * 34 / 32 : k * 210 / 256;
        htp_mm_hvx_vtcm_layout l = {};
        htp_mm_hvx_vtcm_layout_build_ex(&l, n > 1 ? HTP_MM_KERNEL_HVX_QUANT_BLOCK : HTP_MM_KERNEL_HVX_QUANT_ROW,
                type, k, 1, n, limit * sizeof(float), row, 4, 0, 0, 0, 0, 2, false, false, 0);
        stage_cols = l.dst_bytes / (n * sizeof(float));
        assert(stage_cols * n == limit);
        htp_fusa_mv_rounds(&m, &p, quantize, limit);
        assert(ready && next_col == width && rounds == (width + limit - 1) / limit);
        assert(releases == reloads && releases == unsigned(initial) + (request_each ? rounds - 1 : 0));
    } else {
        assert(!rounds && !releases && m.src0_row_end == width);
    }
}

int main() {
    assert(htp_fusa_mv_round_cols(75, 4, 248320, HTP_TYPE_Q8_0) == 0);
    assert(htp_fusa_mv_round_cols(73, 4, 248320, HTP_TYPE_Q8_0) == 62080);
    assert(htp_fusa_mv_round_cols(73, 4, 128000, HTP_TYPE_Q6_K) == 64000);
    assert(htp_fusa_mv_round_cols(73, 4, UINT32_MAX, HTP_TYPE_Q6_K) == 65536);
    assert(htp_fusa_mv_round_cols(73, 4, INT64_MAX, HTP_TYPE_Q8_0) == 65536);
    for (unsigned n = 1; n <= 4; ++n) {
        const unsigned limit = 16384 * n;
        for (auto type : {HTP_TYPE_Q6_K, HTP_TYPE_Q8_0}) {
            for (unsigned width : {limit - 1, limit, limit + 1, limit + 32, limit + 256, limit + 257,
                                   127999u, 128000u, 128001u, 131071u, 131072u, 131073u,
                                   196607u, 196608u, 196609u, 248319u, 248320u, 248321u,
                                   262143u, 262144u, 262145u,
                                   294911u, 294912u, 294913u}) {
                for (bool each : {false, true}) {
                    request_each = each;
                    for (unsigned k : {256u, 1024u, 1536u, 2048u}) {
                        check(type, n, k, width, false);
                        check(type, n, k, width, true);
                    }
                }
            }
        }
    }
}
