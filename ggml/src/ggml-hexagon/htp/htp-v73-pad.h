#pragma once

// With no padding, pack strided F16 planes directly from DDR to DDR.
// A DMA row spans the two dense inner dimensions, skipping any gap between planes.
static inline bool htp_v73_pad_copy(struct htp_ops_context * octx, const struct htp_pad_kernel_params * kp) {
    const struct htp_tensor * src = octx->src[0];
    const struct htp_tensor * dst = octx->dst;
    if (kp->kernel_type != HTP_PAD_KERNEL_HVX || octx->ctx->mdev.count > 1 ||
        src->type != HTP_TYPE_F16 || dst->type != HTP_TYPE_F16 || src->ne[3] != 1 ||
        ((src->flags | dst->flags) & HTP_TENSOR_TILED)) {
        return false;
    }
    for (unsigned i = 0; i < HTP_OP_MAX_DIMS; ++i) {
        if (!src->ne[i] || src->ne[i] != dst->ne[i] ||
            octx->op_params[2*i] || octx->op_params[2*i + 1]) {
            return false;
        }
    }

    const uint32_t width = dst->nb[2];
    const uint32_t pitch = src->nb[2];
    const uint32_t rows  = src->ne[2];
    if (src->nb[0] != 2 || dst->nb[0] != 2 ||
        src->nb[1] != 2ull * src->ne[0] || dst->nb[1] != src->nb[1] ||
        width != (uint64_t) src->nb[1] * src->ne[1] || width > DMA_MAX_2D_ROW_SIZE ||
        pitch < width || pitch > DMA_MAX_2D_STRIDE) {
        return false;
    }

    // v73 DMA addresses are 32-bit. Include gaps in the overlap check.
    const uint64_t in  = (uint64_t) (rows - 1) * pitch + width;
    const uint64_t out = (uint64_t) rows * width;
    if (in > src->size || out > dst->size || src->data > UINT32_MAX - in || dst->data > UINT32_MAX - out ||
        (src->data < dst->data + out && dst->data < src->data + in)) {
        return false;
    }

    const uint32_t step = MIN(DMA_MAX_NROWS, (512u << 10) / width);
    for (uint32_t i = 0; i < rows;) {
        const uint32_t n = MIN(step, rows - i);
        dma_queue * q = octx->ctx->dma[0];
        dma_cpy_push_2d_chunked(q, dst->data + i * width, src->data + i * pitch, width, pitch, width, n);
        // Complete each transfer before giving up VTCM and HMX.
        dma_queue_flush(q);
        i += n;
        if (i < rows && atomic_load(&octx->ctx->vtcm_needs_release)) {
            htp_vtcm_yield(octx->ctx);
        }
    }
    return true;
}
