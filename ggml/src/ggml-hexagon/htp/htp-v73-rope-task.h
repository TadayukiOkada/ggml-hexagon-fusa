#pragma once

// Consume two blocks of 32 angles immediately, without writing and
// rereading a cos/sin table for each token. Keep the scalar recurrence
// and all the f32 rounding points used by rope_cache_init.
static inline __attribute__((always_inline)) void qk_rotate_token(const struct htp_rope_context * rctx, uint32_t pos, HVX_Vector * rows,
                                   uint32_t heads) {
    const HVX_Vector one = hvx_vec_splat_f16(1.0f);
    const HVX_Vector vmax = hvx_vec_splat_f32(65504.0f);
    const HVX_Vector vmin = hvx_vec_splat_f32(-65504.0f);
    const HVX_Vector powers = hvx_vmemu(rctx->theta_powers);
    const HVX_Vector freq = hvx_vec_splat_f32(rctx->freq_scale);
    const HVX_Vector scale = hvx_vec_splat_f32(rctx->attn_factor);
    float theta = (float) rctx->pos_data[pos];
    HVX_Vector c[2], s[2];
    #pragma unroll
    for (uint32_t b = 0; b < 2; ++b) {
        HVX_Vector a = hvx_vec_mul_f32_f32(hvx_vec_splat_f32(theta), powers);
        if (rctx->freq_factors) {
            a = hvx_vec_mul_f32_f32(a, hvx_vmemu(rctx->freq_factors + b * 32));
        }
        hvx_vec_sincos_f32(hvx_vec_mul_f32_f32(a, freq), &c[b], &s[b]);
        c[b] = Q6_Vqf32_vadd_VsfVsf(hvx_vec_mul_f32_f32(c[b], scale), Q6_V_vzero());
        s[b] = Q6_Vqf32_vadd_VsfVsf(hvx_vec_mul_f32_f32(s[b], scale), Q6_V_vzero());
        theta *= rctx->theta_scale_32;
    }
    for (uint32_t h = 0; h < heads; ++h) {
        HVX_Vector * row = rows + 2 * h;
        HVX_VectorPair p = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(row[0]), one);
        HVX_VectorPair q = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(row[1]), one);
        HVX_Vector u, v, r, t;
        hvx_rope_neox_mul_qf32(Q6_V_lo_W(p), Q6_V_lo_W(q), c[0], s[0], &u, &v);
        hvx_rope_neox_mul_qf32(Q6_V_hi_W(p), Q6_V_hi_W(q), c[1], s[1], &r, &t);
        row[0] = hvx_vec_f32_to_f16(hvx_vec_clamp_f16_f32_vec(u, vmin, vmax), hvx_vec_clamp_f16_f32_vec(r, vmin, vmax));
        row[1] = hvx_vec_f32_to_f16(hvx_vec_clamp_f16_f32_vec(v, vmin, vmax), hvx_vec_clamp_f16_f32_vec(t, vmin, vmax));
    }
}

// Each worker owns complete tokens. The input and the output are the same
// aligned VTCM rows. They stay valid until the final DMA drain.
static void qk_rope_task(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    const struct htp_rope_context * rctx = data;
    const struct htp_tensor * dst = rctx->octx->dst;
    const uint32_t heads = dst->ne[1], bytes = dst->nb[2];
    const uint32_t count = dst->ne[2] / nth;
    const uint32_t first = ith * count;
    dma_queue * q = th->dma_q;
    const uint32_t step = 32 / heads;
    for (uint32_t t = first; t < first + count; t += step) {
        uint8_t * p = rctx->octx->qk_rows + t * bytes;
        htp_trace_event_start(th->trace, HTP_TRACE_EVT_HVX_COMP, t);
        for (uint32_t i = 0; i < step; ++i) {
            HVX_Vector * rows = (HVX_Vector *) (p + i * bytes);
            qk_rotate_token(rctx, t + i, rows, heads);
        }
        htp_trace_event_stop(th->trace, HTP_TRACE_EVT_HVX_COMP, t);
        if (dma_queue_depth(q) >= 2) {
            dma_queue_pop(q);
        }
        dma_queue_push(q, dma_make_data(dst->data + t * bytes, p), bytes, bytes, bytes, step);
    }
    dma_queue_flush(q);
}

// Invert the private copy once. The guard requires full-width NEOX,
// no YaRN extension and 128 elements per head.
static inline void qk_rope_run(struct htp_rope_context * rctx, float * factors, uint32_t n_hvx) {
    if (factors) {
        HVX_Vector * ff = (HVX_Vector *) factors;
        for (uint32_t i = 0; i < rctx->ne_rot / 64; ++i) {
            ff[i] = hvx_vec_inverse_f32(ff[i]);
        }
    }
    work_queue_run(rctx->octx->ctx->hvx_queue, qk_rope_task, rctx, n_hvx);
}
