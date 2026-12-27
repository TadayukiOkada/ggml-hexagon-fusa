#pragma once

#include <string.h>
#include "htp-fusa-unary.h"
#include "rope-ops.h"
#include "unary-ops.h"

#define HTP_V73_QK_TOKENS 512u

static inline bool htp_v73_qk_disjoint(const struct htp_tensor * a, const struct htp_tensor * b) {
    return a->data + a->size <= b->data || b->data + b->size <= a->data;
}

// Keep the short-circuit checks at the call site. The v73 compiler generates a
// different process_ops layout even for an always_inline function. Use only
// side-effect-free arguments, with i pointing to a valid op in this batch.
#define HTP_V73_QK_MAYBE_PAIR(ops, i, n_ops, t, nt)                         \
    ((ops)[i].opcode == HTP_OP_RMS_NORM_MUL && (i) + 1 < (n_ops) &&         \
     (ops)[(i) + 1].opcode == HTP_OP_ROPE && (ops)[i].dst[0] < (nt) &&      \
     (t)[(ops)[i].dst[0]].ne[2] == HTP_V73_QK_TOKENS)

// Two adjacent operations in a single batch. ROPE must read the actual
// result tensor and replace every byte in place. Other ROPE operands
// must not depend on this write. Keep the normal F16 rounding in unary.
// Keep out of line so process_ops stays compact on single-token decode.
static __attribute__((noinline)) size_t htp_v73_qk_bytes(const struct htp_op_desc * a, const struct htp_tensor * t,
                                     uint32_t nt, size_t available) {
    const struct htp_op_desc * b = a + 1;
    const int neox = 2;
    if (a->opcode != HTP_OP_RMS_NORM_MUL || b->opcode != HTP_OP_ROPE || a->flags || b->flags || a->dst[0] != b->src[0] ||
        b->params[2] != neox || b->params[7] != 0 || b->params[15] != 0 ||
        a->src[0] >= nt || a->src[1] >= nt || a->dst[0] >= nt || b->src[1] >= nt || b->dst[0] >= nt ||
        (b->src[2] != 0xffff && b->src[2] >= nt)) {
        return 0;
    }
    const struct htp_tensor * y = t + a->dst[0];
    const struct htp_tensor * z = t + b->dst[0];
    const uint32_t width = y->ne[0], heads = y->ne[1], tokens = y->ne[2];

    // Four workers, whole tokens and full 32-row DMA chunks per worker.
    if (width != 128 || (heads != 4 && heads != 16) || tokens != HTP_V73_QK_TOKENS ||
        y->ne[3] != 1 || b->params[1] != (int) width ||
        y->type != HTP_TYPE_F16 || z->type != HTP_TYPE_F16 || y->data != z->data ||
        y->nb[0] != 2 || y->nb[1] != 2 * width || y->nb[2] != 2 * width * heads ||
        y->size != 2 * width * heads * tokens || y->size != z->size ||
        memcmp(y->ne, z->ne, sizeof(y->ne)) || memcmp(y->nb, z->nb, sizeof(y->nb)) ||
        !htp_v73_qk_disjoint(y, t + b->src[1]) ||
        (b->src[2] != 0xffff && !htp_v73_qk_disjoint(y, t + b->src[2]))) {
        return 0;
    }

    // Only the single-round broadcast kernel can redirect its writes.
    // Keep the staged rows at the top, above both original layouts.
    const struct htp_tensor * w = t + a->src[1];
    struct htp_unary_kernel_params u;
    struct htp_rope_kernel_params r;
    memcpy(&u, a->kernel_params, sizeof(u));
    memcpy(&r, b->kernel_params, sizeof(r));
    if (u.col_tile || !(u.flags & HTP_UNARY_FLAG_BCAST_SRC1) || w->ne[1] != 1 ||
        t[a->src[0]].type != HTP_TYPE_F16 || w->type != HTP_TYPE_F32 || u.n_hvx != 4 || r.n_hvx != 4 ||
        y->size > htp_fusa_unary_round_bytes(73, HTP_OP_RMS_NORM_MUL, true, true) ||
        y->size > available || u.vtcm_size > available - y->size || r.vtcm_size > available - y->size) {
        return 0;
    }
    return y->size;
}

#if defined(__HVX_ARCH__) && defined(HTP_YIELD_BETWEEN_OPS)
// A request arriving after this check belongs to the next boundary.
// Never recheck the request with live rows and then yield without spilling.
static inline bool htp_v73_qk_can_yield(struct htp_ops_context * octx) {
    if (!atomic_load(&octx->ctx->vtcm_needs_release)) {
        return false;
    }
    dma_sync_write(octx->ctx->dma[0], octx->dst->data, octx->qk_rows, octx->dst->size);
    octx->qk_rows = NULL;
    return true;
}
#endif
