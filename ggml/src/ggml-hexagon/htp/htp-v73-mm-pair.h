#pragma once

// fork: keep the weight DMA pipeline full across the boundary between two equal Q4_0 projections.
// Dispatched as a standalone worker so hvx_mm_nx_2d_tiled keeps its compact I-cache footprint.
// Each worker owns whole 32-column tiles, and the F32-sized output stage holds both F16 results
// so no write-back has to interrupt the weight queue.
static bool htp_v73_mm_pair_eligible(const struct htp_mm_context * mm, const struct htp_mm_kernel_params * p) {
    const struct htp_ops_context * o = mm->octx;
    const uint32_t depth = p->n_prefetch;
    if (o->n_hvx != 4 || o->ctx->mdev.count > 1 || p->n_weights != 2 ||
        depth < 2 || depth > HTP_MM_MAX_PREFETCH || (depth & (depth - 1)) != 0 ||
        !p->norm_w_idx || p->norm_glu_op || p->scale_mask || mm->act_nrows != 1 || mm->act->type != HTP_TYPE_F16) {
        return false;
    }

    const uint32_t k = mm->act->ne[0];
    const uint32_t n = o->src[0]->ne[1];
    if (!n || n % (32 * 4) || k < 1024 || k > 2048 || !htp_mm_hvx_use_packed_tiles(HTP_TYPE_Q4_0, k)) {
        return false;
    }
    const uint32_t tiles     = n / (32 * 4);
    const uint32_t bytes     = htp_mm_hvx_tiled_raw_bytes_per_col_tile(HTP_TYPE_Q4_0, k);
    const uint32_t stride    = hex_align_up(bytes, 128);
    const uint32_t row_bytes = 32 * sizeof(__fp16);
    if ((size_t) depth * stride > mm->vtcm_src0_size_per_hvx ||
        tiles > mm->vtcm_dst_size_per_hvx / (2 * row_bytes)) {
        return false;
    }

    for (unsigned i = 0; i < 2; ++i) {
        const struct htp_tensor * w = o->src[i];
        const struct htp_tensor * d = o->dsts[i];
        if (!w || !d || w->type != HTP_TYPE_Q4_0 || w->ne[0] != k || w->ne[1] != n ||
            d->type != HTP_TYPE_F16 || d->ne[0] != n || mm->vtcm_scales[i]) {
            return false;
        }
    }
    return true;
}

static void htp_v73_mm_pair_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    struct htp_mm_context * mm = (struct htp_mm_context *) data;
    const struct htp_ops_context * o = mm->octx;
    const struct htp_mm_kernel_params * p = (const struct htp_mm_kernel_params *) o->kernel_params;

    const uint32_t k         = mm->act->ne[0];
    const uint32_t n         = o->src[0]->ne[1];
    const uint32_t tiles     = n / (32 * nth);
    const uint32_t total     = 2 * tiles;
    const uint32_t bytes     = htp_mm_hvx_tiled_raw_bytes_per_col_tile(HTP_TYPE_Q4_0, k);
    const uint32_t stride    = hex_align_up(bytes, 128);
    const uint32_t row_bytes = 32 * sizeof(__fp16);
    const uint32_t depth     = p->n_prefetch;

    dma_addr_t inputs[2];
    for (unsigned i = 0; i < 2; ++i) {
        inputs[i] = o->src[i]->data + (dma_addr_t) ith * tiles * bytes;
    }

    uint8_t * weights = mm->vtcm_src0 + ith * mm->vtcm_src0_size_per_hvx;
    uint8_t * output  = mm->vtcm_dst  + ith * mm->vtcm_dst_size_per_hvx;
    dma_queue * q     = th->dma_q;

    uint32_t push_t = 0;
    for (; push_t < depth && push_t < total; ++push_t) {
        const dma_addr_t src = push_t < tiles ? inputs[0] + (dma_addr_t) push_t * bytes
                                              : inputs[1] + (dma_addr_t) (push_t - tiles) * bytes;
        dma_queue_push(q, dma_make_data(weights + push_t * stride, src), bytes, bytes, bytes, 1);
    }

    for (uint32_t t = 0; t < total; ++t) {
        void * w = (void *) dma_queue_pop(q).dst;
        const uint32_t ct = ith * tiles + (t < tiles ? t : t - tiles);
        htp_trace_event_start(th->trace, HTP_TRACE_EVT_HVX_COMP, ct);
        mm->vec_dot_32x1_nx[0](k, output + t * row_bytes, w, mm->vtcm_act, 32, NULL, hvx_tiled_store_row_f16_none);
        htp_trace_event_stop(th->trace, HTP_TRACE_EVT_HVX_COMP, ct);
        if (push_t < total) {
            const dma_addr_t src = push_t < tiles ? inputs[0] + (dma_addr_t) push_t * bytes
                                                  : inputs[1] + (dma_addr_t) (push_t - tiles) * bytes;
            dma_queue_push(q, dma_make_data(w, src), bytes, bytes, bytes, 1);
            ++push_t;
        }
    }

    const uint32_t size = tiles * row_bytes;
    for (unsigned i = 0; i < 2; ++i) {
        dma_sync_write(q, o->dsts[i]->data + ith * size, output + i * size, size);
    }
}
