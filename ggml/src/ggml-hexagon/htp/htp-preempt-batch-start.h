#ifndef HTP_PREEMPT_BATCH_START_H
#define HTP_PREEMPT_BATCH_START_H

// Included by htp-preempt-batch.h and the native tests with SDK calls stubbed out.
static inline bool htp_vtcm_held(struct htp_context * ctx) {
    return atomic_load_explicit(&ctx->preempt.vtcm_held, memory_order_acquire) != 0u;
}

// The batch timer excludes time spent waiting for VTCM, including a reacquire after a map miss.
static int htp_batch_acquire(struct htp_context * ctx, uint64_t * start_ticks) {
    const uint64_t t0 = HAP_perf_get_qtimer_count();
    const int rc = vtcm_acquire(ctx);
    *start_ticks += HAP_perf_get_qtimer_count() - t0;
    return rc;
}

struct htp_batch_acquisition {
    bool attempted;
    int  rc;
};

// On cooperative v73, try to acquire before the full cache flush.
// The queue invalidates the command buffer on receipt. Treat it only as a hint until
// the full cache sync: reuse_buf writes to a private copy, never to shared memory.
// htp_batch_prep_bufs always resolves the actual descriptors after the sync.
static inline struct htp_batch_acquisition htp_batch_preacquire(struct htp_context * ctx,
        const struct htp_buf_desc * bufs, uint32_t n_bufs, uint64_t * start_ticks) {
    const struct htp_batch_acquisition deferred = { false, AEE_SUCCESS };
#if defined(HTP_YIELD_BETWEEN_OPS) && __HVX_ARCH__ == 73
    if (ctx->preempt.forced || ctx->preempt.session_failed || !n_bufs || htp_vtcm_held(ctx)) {
        return deferred;
    }
    uint64_t mask = 0;
    for (uint32_t i = 0; i < n_bufs; ++i) {
        struct htp_buf_desc probe = { .fd = bufs[i].fd, .flags = bufs[i].flags };
        if (!reuse_buf(ctx, &mask, &probe)) {
            return deferred;
        }
    }
    return (struct htp_batch_acquisition) { true, htp_batch_acquire(ctx, start_ticks) };
#else
    (void) ctx;
    (void) bufs;
    (void) n_bufs;
    (void) start_ticks;
    return deferred;
#endif
}

// In place of prep_op_bufs(). The queues are suspended and flushed since the end of the previous batch.
static void htp_batch_prep_bufs(struct htp_context * ctx, struct htp_buf_desc * bufs, uint32_t n_bufs) {
    ctx->preempt.unmapped_bufs = NULL;
    if (htp_vtcm_held(ctx)) {
        uint64_t m_reuse = 0;
        bool     missing = false;
        for (uint32_t i = 0; i < n_bufs; i++) {
            missing |= !reuse_buf(ctx, &m_reuse, &bufs[i]);  // leaves base 0 if there is no mapping
        }
        if (!missing) {
            return;
        }
        if (vtcm_release(ctx) != AEE_SUCCESS) {
            ctx->preempt.unmapped_bufs = bufs;  // the session is quarantined, htp_batch_begin() refuses the batch
            return;
        }
        if (ctx->preempt.hstate) {
            atomic_fetch_add_explicit(&ctx->preempt.hstate->map_releases, 1u, memory_order_relaxed);
        }
    }
    if (!prep_op_bufs(ctx, bufs, n_bufs)) {
        ctx->preempt.unmapped_bufs = bufs;
        FARF(ERROR, "ggml-hex: a buffer of this batch cannot be mapped, the batch fails");
        if (ctx->preempt.hstate) {
            atomic_fetch_add_explicit(&ctx->preempt.hstate->map_errors, 1u, memory_order_relaxed);
            htp_preempt_record_first_error(ctx->preempt.hstate, HTP_PREEMPT_STAGE_MAP, (uint32_t) AEE_ENOMEMORY);
        }
    }
}

// Initialize the batch and HMX exactly once, even if VTCM was already held on entry.
static void htp_batch_begin(struct htp_context * ctx, uint64_t * start_ticks, struct htp_batch_acquisition early) {
    struct htp_preempt_rt * rt = &ctx->preempt;
    rt->batch_err = 0u;
    if (ctx->hmx_queue) {
        htp_preempt_hmx_clear_error(&ctx->hmx_queue->hmx);
        ctx->hmx_queue->hmx.measure = ctx->profiler != 0;
    }

    if (rt->session_failed != 0u && htp_vtcm_held(ctx)) {
        (void) vtcm_release(ctx);  // nothing here needs it, and a yield would wait to get it back
    }
    int rc = early.rc;
    if (rc == AEE_SUCCESS) {
        if (rt->session_failed || (rt->unmapped_bufs && htp_vtcm_held(ctx))) {
            rc = AEE_EBADSTATE;
        } else if (rt->unmapped_bufs) {
            rc = AEE_ENOMEMORY;
        } else if (!early.attempted || !htp_vtcm_held(ctx)) {
            // A miss after the cache sync released VTCM before remapping.
            rc = htp_batch_acquire(ctx, start_ticks);
        }
    }

    if (rc == AEE_SUCCESS && atomic_load_explicit(&rt->fatal, memory_order_acquire) != 0u) {
        rc = AEE_EBADSTATE;  // still held after a failed release
    }
    // Stop can arrive after an early acquire or while carrying a hold across
    // batches. Both queues are suspended, so release without reacquiring.
    if (rc == AEE_SUCCESS && atomic_load_explicit(&rt->stop_req, memory_order_acquire) != 0u) {
        rc = htp_vtcm_held(ctx) && vtcm_release(ctx) != AEE_SUCCESS ? AEE_EBADSTATE : AEE_EINTERRUPTED;
    }
    if (rc != AEE_SUCCESS) {
        rt->batch_err = (uint32_t) rc;
        if (ctx->hmx_queue) {
            // WAKEUP and SUSPEND still pass through the queue: keep the worker from asking for HMX
            htp_preempt_hmx_fail(&ctx->hmx_queue->hmx, (uint32_t) rc, HTP_PREEMPT_REASON_OK);
        }
    }
#if defined(HTP_YIELD_BETWEEN_OPS) && __HVX_ARCH__ == 73
    // A release request may have arrived during the cache sync. Both queues are
    // still suspended. A failed yield sets batch_err and disables HMX before wakeup.
    if (rc == AEE_SUCCESS && !rt->forced && atomic_load(&ctx->vtcm_needs_release) && htp_vtcm_held(ctx)) {
        htp_vtcm_yield_impl(ctx, false);
    }
#endif
}

#endif // HTP_PREEMPT_BATCH_START_H
