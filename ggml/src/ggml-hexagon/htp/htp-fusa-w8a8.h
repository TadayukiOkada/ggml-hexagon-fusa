#pragma once

#if __HVX_ARCH__ == 73 && defined(HTP_YIELD_IN_OPS)
// The caller already popped the current step. On a double-buffered path
// there can be one more step in the FIFO, including its auxiliary stream.
// Only the coordinating thread can clear the request, after all workers join.
static inline bool htp_fusa_stop_q8_act(const atomic_bool * request, dma_queue * dma, uint32_t prefetched) {
    if (!request || !atomic_load_explicit(request, memory_order_relaxed)) {
        return false;
    }
    for (uint32_t i = 0; i < prefetched; ++i) {
        dma_queue_pop(dma);
    }
    return true;
}

// The activation workers have drained their own DMA. Only the optional
// first weight is in flight and no HMX task has started. Discard the
// packed input once per row block so repeated requests cannot starve it.
static inline bool htp_fusa_yield_q8_act(struct htp_context * ctx, bool * retry, bool preissued) {
    if (!*retry || !atomic_load(&ctx->vtcm_needs_release)) {
        return false;
    }
    *retry = false;
    if (preissued) {
        dma_proxy_pop(ctx->dma_proxy);
    }
    htp_vtcm_yield(ctx);
    return true;
}
#endif
