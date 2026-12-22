#include <HAP_farf.h>
#include <string.h>

#include "dma-queue.h"
#include "hex-common.h"
#include "htp-trace.h"
#include "hvx-utils.h"

#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "htp-ctx.h"
#include "htp-ops.h"
#include "htp-tensor.h"
#include "htp-vtcm.h"
#include "htp-v73-arange.h"

// fork: HTP_OP_ARANGE (F32 contiguous sequence dst[i] = start + step * (float) i).
// op_params[0] = start, op_params[1] = stop, op_params[2] = step (all float).

struct htp_arange_context {
    struct htp_ops_context *                octx;
    const struct htp_arange_kernel_params * kparams;
    dma_addr_t                              data_dst;
    uint8_t *                               vtcm_tile;
    size_t                                  tile_bytes;
    uint32_t                                elem_start;
    uint32_t                                total_elems;
    uint32_t                                elems_per_hvx;
    float                                   start;
    float                                   step;
};

static const int32_t arange_ramp_i32[32] __attribute__((aligned(128))) = {
     0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15,
    16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
};

static inline void arange_fill_tile_scalar(
    float * restrict dst,
    uint32_t         base_idx,
    uint32_t         n,
    float            start,
    float            step
) {
#pragma clang fp contract(off)
#pragma clang loop vectorize(disable) interleave(disable)
    for (uint32_t j = 0; j < n; ++j) {
        const float idx = (float) (base_idx + j);
        const float p   = step * idx;
        dst[j] = start + p;
    }
}

static inline void arange_fill_tile_unit_hvx(
    float * restrict dst,
    uint32_t         base_idx,
    uint32_t         n
) {
    HVX_Vector * restrict vdst   = (HVX_Vector *) dst;
    HVX_Vector            v_idx  = Q6_Vw_vadd_VwVw(Q6_V_vsplat_R((int32_t) base_idx),
                                                   *(const HVX_Vector *) arange_ramp_i32);
    const HVX_Vector      v_step = Q6_V_vsplat_R(32);

    const uint32_t nvec = n / 32u;
    const uint32_t nloe = n % 32u;

    for (uint32_t k = 0; k < nvec; ++k) {
        vdst[k] = Q6_Vsf_equals_Vw(v_idx);
        v_idx   = Q6_Vw_vadd_VwVw(v_idx, v_step);
    }
    if (nloe) {
        hvx_vec_store_a(&vdst[nvec], nloe * sizeof(float), Q6_Vsf_equals_Vw(v_idx));
    }
}

static void arange_thread(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    const struct htp_arange_context * actx = (const struct htp_arange_context *) data;

    const uint32_t end = actx->elem_start + actx->total_elems;
    const uint32_t i0  = MIN(actx->elem_start + ith * actx->elems_per_hvx, end);
    const uint32_t i1  = MIN(i0 + actx->elems_per_hvx, end);
    if (i0 >= i1) {
        return;
    }

    const size_t   tile_bytes = actx->tile_bytes;
    const uint32_t tile_elems = (uint32_t) (tile_bytes / sizeof(float));
    uint8_t *      base       = actx->vtcm_tile + (size_t) ith * 2u * tile_bytes;
    uint8_t *      tiles[2]   = { base, base + tile_bytes };

    const float start   = actx->start;
    const float step    = actx->step;
    const bool  is_unit = (start == 0.0f && step == 1.0f);

    dma_queue * dma_q     = th->dma_q;
    int         cur       = 0;
    int         in_flight = 0;

    for (uint32_t pos = i0; pos < i1; pos += tile_elems) {
        const uint32_t chunk = MIN(tile_elems, i1 - pos);
        if (in_flight == 2) {
            dma_queue_pop(dma_q);
            in_flight--;
        }

        if (is_unit && pos <= (1u << 24) && chunk <= (1u << 24) - pos) {
            arange_fill_tile_unit_hvx((float *) tiles[cur], pos, chunk);
        } else {
            arange_fill_tile_scalar((float *) tiles[cur], pos, chunk, start, step);
        }

        const size_t nbytes = (size_t) chunk * sizeof(float);
        dma_queue_push(dma_q,
                       dma_make_data(actx->data_dst + (dma_addr_t) pos * sizeof(float), tiles[cur]),
                       nbytes, nbytes, nbytes, 1);
        in_flight++;
        cur ^= 1;
    }

    while (in_flight--) {
        dma_queue_pop(dma_q);
    }
}

int op_arange(struct htp_ops_context * octx) {
    const struct htp_tensor *               dst     = octx->dst;
    const struct htp_arange_kernel_params * kparams =
        (const struct htp_arange_kernel_params *) octx->kernel_params;

    if (dst->type != HTP_TYPE_F32) {
        return HTP_STATUS_NO_SUPPORT;
    }

    uint32_t elem_start = 0;
    uint32_t elems      = kparams->total_elems;

    if (octx->ctx->mdev.count > 1) {
        const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(
            kparams->total_elems, 32,
            octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
        elem_start = range.start;
        elems      = range.count;
    }

    if (elems == 0) {
        return HTP_STATUS_OK;
    }

    if (!htp_ops_context_set_n_hvx(octx, kparams->n_hvx)) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    const uint32_t n_hvx = octx->n_hvx;

    struct htp_arange_vtcm_layout layout;
    htp_arange_vtcm_layout_build(&layout, kparams->tile_bytes, n_hvx);
    if (octx->ctx->vtcm_size < layout.total_bytes) {
        FARF(ERROR, "arange: VTCM size %zu is too small, needed %zu\n", octx->ctx->vtcm_size, layout.total_bytes);
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    float start = 0.0f;
    float step  = 1.0f;
    memcpy(&start, &octx->op_params[0], sizeof(float));
    memcpy(&step,  &octx->op_params[2], sizeof(float));

    struct htp_arange_context actx = {
        .octx          = octx,
        .kparams       = kparams,
        .data_dst      = (dma_addr_t) dst->data,
        .vtcm_tile     = VTCM_LAYOUT_PTR(uint8_t, octx->ctx->vtcm_base, layout.off_tile),
        .tile_bytes    = layout.tile_bytes,
        .elem_start    = elem_start,
        .total_elems   = elems,
        .elems_per_hvx = (uint32_t) hex_round_up(fastdiv(elems + n_hvx - 1, &octx->n_hvx_div), 32),
        .start         = start,
        .step          = step,
    };

#ifdef HTP_YIELD_IN_OPS
    // Yield VTCM between 64K-element rounds (256 KiB; < 1 ms even on the scalar path).
    const uint32_t round_elems = 65536u;
    if (elems > round_elems) {
        for (uint32_t done = 0; done < elems;) {
            const uint32_t n = MIN(round_elems, elems - done);
            actx.elem_start    = elem_start + done;
            actx.total_elems   = n;
            actx.elems_per_hvx = (uint32_t) hex_round_up(fastdiv(n + n_hvx - 1, &octx->n_hvx_div), 32);
            work_queue_run(octx->ctx->hvx_queue, arange_thread, &actx, n_hvx);
            done += n;
            if (done < elems && atomic_load(&octx->ctx->vtcm_needs_release)) {
                htp_vtcm_yield(octx->ctx);
                actx.vtcm_tile = VTCM_LAYOUT_PTR(uint8_t, octx->ctx->vtcm_base, layout.off_tile);
            }
        }
        return HTP_STATUS_OK;
    }
#endif

    work_queue_run(octx->ctx->hvx_queue, arange_thread, &actx, n_hvx);
    return HTP_STATUS_OK;
}
