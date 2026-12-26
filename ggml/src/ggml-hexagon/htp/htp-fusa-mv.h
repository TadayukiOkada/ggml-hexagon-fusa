#pragma once

#include "htp-fusa-mv-layout.h"

// FuSa: drain all workers' weight and output DMA before handing VTCM back.
// The one quantized input row survives between rounds only if we keep VTCM.
static uint32_t htp_fusa_mv_limit(const struct htp_mm_context * mm, const struct htp_mm_kernel_params * p,
                                   work_queue_func_t quantize) {
    struct htp_ops_context * o = mm->octx;
    const struct htp_tensor * w = o->src[0];
    if (o->ctx->mdev.count > 1 || o->op != HTP_OP_MUL_MAT ||
        mm->act->type != HTP_TYPE_F32 || o->dst->type != HTP_TYPE_F32 ||
        p->scale_mask || p->norm_w_idx || mm->preop.pre_fn || !quantize) {
        return 0;
    }
    return htp_fusa_mv_round_cols(__HVX_ARCH__, o->n_hvx, mm->src0_row_end, w->type);
}

static void htp_fusa_mv_rounds(struct htp_mm_context * mm, const struct htp_mm_kernel_params * p,
                               work_queue_func_t quantize, uint32_t limit) {
    struct htp_ops_context * o = mm->octx;
    const uint32_t cols = mm->src0_row_end;

    for (uint32_t start = 0; start < cols; ) {
        const uint32_t count = MIN(cols - start, limit);
        mm->src0_row_start = start;
        mm->src0_row_end = start + count;
        mm->src0_nrows_per_hvx = hex_round_up((count + o->n_hvx - 1) / o->n_hvx, 32);
        if (atomic_load(&o->ctx->vtcm_needs_release)) {
            htp_vtcm_yield(o->ctx);
            hvx_mm_transfer_act(o, p, mm->act, mm->vtcm_act_raw, mm->vtcm_act_raw_stride, 0, 1);
            work_queue_run(o->ctx->hvx_queue, quantize, mm, mm->n_quant_tasks);
        }
        work_queue_run(o->ctx->hvx_queue, hvx_mv_2d_tiled, mm, o->n_hvx);
        start += count;
    }
}
