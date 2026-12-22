#ifndef HTP_V73_SET_ROWS_H
#define HTP_V73_SET_ROWS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "dma-queue.h"
#include "hex-common.h"
#include "hex-fastdiv.h"
#include "htp-ctx.h"
#include "htp-ops.h"
#include "htp-tensor.h"
#include "hvx-copy.h"
#include "work-queue.h"

// fork: batched 2D gather/write DMA for SET_ROWS with many short channel rows per index
// (e.g. llama.cpp recurrent rollback snapshots: 2048 channels of 6 F32/F16 elements per slot,
// including mixed F16<->F32 when F16 lowering lowers src0 while keeping the F32 state cache).
// Instead of issuing ne02 tiny row DMAs per index, each thread gathers all ne02 rows of one
// index into VTCM with one 2D DMA, converts in VTCM when src0/dst types differ, and writes
// the contiguous block to dst with one 1D DMA.
struct htp_v73_set_rows_gather_ctx {
    struct htp_ops_context * octx;
    const uint8_t *          src1_data;
    uint32_t                 task_start;
    uint32_t                 tasks;
    uint32_t                 per_thread;
    uint32_t                 total_elems;
    size_t                   row_src;
    size_t                   block_dst;
    size_t                   spad_dst_off;
    size_t                   spad_stride;
    int                      src_type;
    int                      dst_type;
    bool                     is_i32;
};

static inline bool htp_v73_set_rows_gather_ok(
    const struct htp_ops_context * octx,
    uint32_t                       n_hvx,
    size_t *                       out_row_src,
    size_t *                       out_block_dst,
    size_t *                       out_spad_dst_off,
    size_t *                       out_spad_stride
) {
    const struct htp_tensor * src0 = octx->src[0];
    const struct htp_tensor * src1 = octx->src[1];
    const struct htp_tensor * dst  = octx->dst;

    if ((src0->type != HTP_TYPE_F32 && src0->type != HTP_TYPE_F16) ||
        (dst->type  != HTP_TYPE_F32 && dst->type  != HTP_TYPE_F16)) {
        return false;
    }

    const size_t elem_src = (src0->type == HTP_TYPE_F16) ? sizeof(_Float16) : sizeof(float);
    const size_t elem_dst = (dst->type  == HTP_TYPE_F16) ? sizeof(_Float16) : sizeof(float);
    const size_t row_src  = (size_t) src0->ne[0] * elem_src;
    const size_t row_dst  = (size_t) dst->ne[0]  * elem_dst;

    if (src0->ne[0] != dst->ne[0] || src0->ne[2] != dst->ne[2] ||
        src0->ne[3] != 1 || dst->ne[3] != 1 ||
        src1->ne[1] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) {
        return false;
    }
    if (src0->nb[0] != elem_src || dst->nb[0] != elem_dst) {
        return false;
    }
    if (src0->ne[2] < 16 || src0->ne[2] > DMA_MAX_NROWS ||
        row_src == 0 || row_src > 1024 || row_dst == 0 || row_dst > 1024 ||
        dst->nb[2] != row_dst ||
        src0->nb[2] < row_src || src0->nb[2] > DMA_MAX_2D_STRIDE) {
        return false;
    }

    const size_t block_src = row_src * (size_t) src0->ne[2];
    const size_t block_dst = row_dst * (size_t) dst->ne[2];
    if (block_src > DMA_SAFE_CHUNK_SIZE || block_dst > DMA_SAFE_CHUNK_SIZE) {
        return false;
    }

    // Round each VTCM staging buffer to 256 bytes so hvx_copy_{f32_f16,f16_f32}_aa
    // always has 128B alignment and safe vector-pair tail padding.
    const size_t spad_src_bytes = hex_round_up(block_src, 256);
    const size_t spad_dst_off   = (src0->type == dst->type) ? 0 : spad_src_bytes;
    const size_t spad_stride    = (src0->type == dst->type)
        ? spad_src_bytes
        : spad_src_bytes + hex_round_up(block_dst, 256);

    if ((size_t) n_hvx * spad_stride > octx->ctx->vtcm_size) {
        return false;
    }

    *out_row_src      = row_src;
    *out_block_dst    = block_dst;
    *out_spad_dst_off = spad_dst_off;
    *out_spad_stride  = spad_stride;
    return true;
}

static void htp_v73_set_rows_gather_thread(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    const struct htp_v73_set_rows_gather_ctx * g = (const struct htp_v73_set_rows_gather_ctx *) data;
    const struct htp_tensor * src0 = g->octx->src[0];
    const struct htp_tensor * dst  = g->octx->dst;

    const uint32_t end = g->task_start + g->tasks;
    const uint32_t i0  = MIN(g->task_start + ith * g->per_thread, end);
    const uint32_t i1  = MIN(i0 + g->per_thread, end);
    if (i0 >= i1) {
        return;
    }

    uint8_t *      spad_src = (uint8_t *) g->octx->ctx->vtcm_base + ith * g->spad_stride;
    uint8_t *      spad_dst = spad_src + g->spad_dst_off;
    const uint32_t ne02     = src0->ne[2];
    const uint32_t nb01     = src0->nb[1];
    const uint32_t nb02     = src0->nb[2];
    const uint32_t ne1      = dst->ne[1];
    const uint32_t nb1      = dst->nb[1];

    for (uint32_t i = i0; i < i1; ++i) {
        const uint64_t idx = g->is_i32
            ? (uint64_t) ((const int32_t *) g->src1_data)[i]
            : (uint64_t) ((const int64_t *) g->src1_data)[i];
        if (idx >= (uint64_t) ne1) {
            continue;
        }
        const dma_addr_t src_addr = src0->data + (size_t) i * nb01;
        const dma_addr_t dst_addr = dst->data  + (size_t) idx * nb1;
        dma_queue_push(th->dma_q, dma_make_data(spad_src, src_addr), g->row_src, nb02, g->row_src, ne02);
        dma_queue_flush(th->dma_q);

        if (g->src_type != g->dst_type) {
            if (g->dst_type == HTP_TYPE_F32) {
                hvx_copy_f32_f16_aa(spad_dst, spad_src, g->total_elems);
            } else {
                hvx_copy_f16_f32_aa(spad_dst, spad_src, g->total_elems);
            }
        }

        dma_queue_push(th->dma_q, dma_make_data(dst_addr, spad_dst), g->block_dst, g->block_dst, g->block_dst, 1);
        dma_queue_flush(th->dma_q);
    }
}

static inline bool htp_v73_set_rows_try_gather(
    struct htp_ops_context * octx,
    const void *             src1_data,
    uint32_t                 task_start,
    uint32_t                 tasks,
    uint32_t                 n_hvx,
    bool                     is_i32
) {
    size_t row_src = 0, block_dst = 0, spad_dst_off = 0, spad_stride = 0;
    if (!htp_v73_set_rows_gather_ok(octx, n_hvx, &row_src, &block_dst, &spad_dst_off, &spad_stride)) {
        return false;
    }

    struct htp_v73_set_rows_gather_ctx g = {
        .octx         = octx,
        .src1_data    = (const uint8_t *) src1_data,
        .task_start   = task_start,
        .tasks        = tasks,
        .per_thread   = fastdiv(tasks + n_hvx - 1, &octx->n_hvx_div),
        .total_elems  = octx->src[0]->ne[0] * octx->src[0]->ne[2],
        .row_src      = row_src,
        .block_dst    = block_dst,
        .spad_dst_off = spad_dst_off,
        .spad_stride  = spad_stride,
        .src_type     = octx->src[0]->type,
        .dst_type     = octx->dst->type,
        .is_i32       = is_i32,
    };

#ifdef HTP_YIELD_IN_OPS
    // Cap both total channel rows (matching set-rows-ops.c) and output bytes per round so
    // tiny-block shapes (e.g. ne00=1, ne02=16, huge tasks) still yield well inside the 50 ms
    // FuSa self-test period even on 1 HVX thread.
    const size_t   max_rows = MAX((size_t) 1,
        MIN((size_t) 32768 / octx->src[0]->ne[2], (8u << 20) / MAX(block_dst, (size_t) 1)));
    const uint32_t round    = MAX(n_hvx, (uint32_t) MIN((size_t) tasks, max_rows) / n_hvx * n_hvx);
    if (round < tasks) {
        for (uint32_t done = 0; done < tasks;) {
            const uint32_t n = MIN(round, tasks - done);
            g.task_start = task_start + done;
            g.tasks      = n;
            g.per_thread = fastdiv(n + n_hvx - 1, &octx->n_hvx_div);
            work_queue_run(octx->ctx->hvx_queue, htp_v73_set_rows_gather_thread, &g, n_hvx);
            done += n;
            if (done < tasks && atomic_load(&octx->ctx->vtcm_needs_release)) {
                htp_vtcm_yield(octx->ctx);
            }
        }
        return true;
    }
#endif

    work_queue_run(octx->ctx->hvx_queue, htp_v73_set_rows_gather_thread, &g, n_hvx);
    return true;
}

#endif // HTP_V73_SET_ROWS_H
