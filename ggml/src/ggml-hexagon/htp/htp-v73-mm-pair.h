#pragma once

// Keep a second DMA in flight across the boundary between two projections.
// Each worker owns whole 32-column tiles. The F32-sized output stage holds
// both F16 results, so no write-back has to interrupt the weight queue.
static bool htp_v73_mm_pair(const htp_thread_t * th, unsigned nth, unsigned ith,
                            struct htp_mm_context * mm, const struct htp_mm_kernel_params * p) {
    const struct htp_ops_context * o = mm->octx;
    if (nth != 4 || o->ctx->mdev.count > 1 || p->n_weights != 2 || p->n_prefetch != 2 ||
        !p->norm_w_idx || p->norm_glu_op || p->scale_mask || mm->act_nrows != 1 || mm->act->type != HTP_TYPE_F16) {
        return false;
    }

    const uint32_t k = mm->act->ne[0];
    const uint32_t n = o->src[0]->ne[1];
    if (!n || n % (32 * nth) || k < 1024 || k > 2048 || !htp_mm_hvx_use_packed_tiles(HTP_TYPE_Q4_0, k)) {
        return false;
    }
    const uint32_t tiles = n / (32 * nth);
    const uint32_t bytes = htp_mm_hvx_tiled_raw_bytes_per_col_tile(HTP_TYPE_Q4_0, k);
    const uint32_t row_bytes = 32 * sizeof(__fp16);
    if (2 * bytes > mm->vtcm_src0_size_per_hvx || tiles > mm->vtcm_dst_size_per_hvx / (2 * row_bytes)) {
        return false;
    }

    dma_addr_t inputs[2];
    for (unsigned i = 0; i < 2; ++i) {
        const struct htp_tensor * w = o->src[i];
        const struct htp_tensor * d = o->dsts[i];
        if (!w || !d || w->type != HTP_TYPE_Q4_0 || w->ne[0] != k || w->ne[1] != n ||
            d->type != HTP_TYPE_F16 || d->ne[0] != n || mm->vtcm_scales[i]) {
            return false;
        }
        inputs[i] = w->data + (dma_addr_t) ith * tiles * bytes;
    }

    uint8_t * weights = mm->vtcm_src0 + ith * mm->vtcm_src0_size_per_hvx;
    uint8_t * output  = mm->vtcm_dst  + ith * mm->vtcm_dst_size_per_hvx;
    dma_queue * q = th->dma_q;
    dma_queue_push(q, dma_make_data(weights, inputs[0]), bytes, bytes, bytes, 1);
    for (uint32_t t = 0; t < 2 * tiles; ++t) {
        const uint32_t next = t + 1;
        if (next < 2 * tiles) {
            const dma_addr_t src = next < tiles ? inputs[0] + (dma_addr_t) next * bytes
                                                 : inputs[1] + (dma_addr_t) (next - tiles) * bytes;
            dma_queue_push(q, dma_make_data(weights + (next & 1) * bytes, src), bytes, bytes, bytes, 1);
        }
        const void * w = (const void *) dma_queue_pop(q).dst;
        const uint32_t ct = ith * tiles + (t < tiles ? t : t - tiles);
        htp_trace_event_start(th->trace, HTP_TRACE_EVT_HVX_COMP, ct);
        mm->vec_dot_32x1_nx[0](k, output + t * row_bytes, w, mm->vtcm_act, 32, NULL, hvx_tiled_store_row_f16_none);
        htp_trace_event_stop(th->trace, HTP_TRACE_EVT_HVX_COMP, ct);
    }
    const uint32_t size = tiles * row_bytes;
    for (unsigned i = 0; i < 2; ++i) {
        dma_sync_write(q, o->dsts[i]->data + ith * size, output + i * size, size);
    }
    return true;
}
