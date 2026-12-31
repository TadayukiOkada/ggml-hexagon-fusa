#ifndef HTP_FUSA_PREEMPT_OPS_H
#define HTP_FUSA_PREEMPT_OPS_H

// HAP / QuRT runtime adapters wiring htp-fusa-preempt.h into main.c.
// Included once by htp/main.c after vtcm_release_callback() and vtcm_query_size().

static uint32_t htp_rt_query_vtcm_size(void * opaque) {
    (void) opaque;
    return (uint32_t) vtcm_query_size();
}

static void * htp_rt_alloc_aligned(void * opaque, size_t align, size_t size) {
    (void) opaque;
    return memalign(align, size);
}

static void htp_rt_free_mem(void * opaque, void * ptr) {
    (void) opaque;
    free(ptr);
}

static int htp_rt_cache_clean_backup(void * opaque, void * ptr, size_t size) {
    (void) opaque;
    return qurt_mem_cache_clean2((qurt_addr_t) ptr, (qurt_size_t) size,
                                 QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
}

static int htp_rt_vtcm_acquire_ctx(void * opaque, bool forced, uint32_t req_vtcm,
                                   void * backup_buf, uint32_t backup_size,
                                   uint32_t * out_rctx, void ** out_vtcm_ptr,
                                   uint32_t * out_actual_vtcm) {
    struct htp_context * ctx = (struct htp_context *) opaque;
    compute_res_attr_t attr;
    int rc = HAP_compute_res_attr_init(&attr);
    if (rc != 0) return rc;
    rc = HAP_compute_res_attr_set_serialize(&attr, 0);
    if (rc != 0) return rc;
    rc = HAP_compute_res_attr_set_cache_mode(&attr, 1);
    if (rc != 0) return rc;
    rc = HAP_compute_res_attr_set_vtcm_param_v2(&attr, (unsigned int) req_vtcm,
                                                (unsigned int) req_vtcm,
                                                (unsigned int) req_vtcm);
    if (rc != 0) return rc;

    if (forced) {
#if defined(HTP_AUTOPREEMPT_SUPPORTED) && (HTP_AUTOPREEMPT_SUPPORTED)
        if (!crm_attr_set_vtcm_backup) {
            return HAP_COMPUTE_RES_NOT_SUPPORTED;
        }
        rc = HAP_compute_res_attr_set_vtcm_backup(&attr, backup_buf, (unsigned int) backup_size);
        if (rc != 0) return rc;
        // Forced mode: do NOT call set_release_callback, set_hmx_param(1), or vtcm_clear_on_release(0).
#else
        (void) backup_buf;
        (void) backup_size;
        return AEE_EUNSUPPORTED;
#endif
    } else {
        HAP_compute_res_attr_set_release_callback(&attr, vtcm_release_callback, (void *) ctx);
        HAP_compute_res_attr_set_hmx_param(&attr, 1);
    }

    unsigned int rctx = HAP_compute_res_acquire(&attr, 1000000u);
    if (!rctx) {
        return AEE_ENOMEMORY;
    }
    *out_rctx = (uint32_t) rctx;

    void * vtcm_ptr = NULL;
    unsigned int actual_vtcm = 0u;
    rc = HAP_compute_res_attr_get_vtcm_ptr_v2(&attr, &vtcm_ptr, &actual_vtcm);
    if (rc != 0) {
        return rc;
    }
    *out_vtcm_ptr    = vtcm_ptr;
    *out_actual_vtcm = (uint32_t) actual_vtcm;
    return AEE_SUCCESS;
}

static int htp_rt_cached_set_threads(void * opaque, uint32_t rctx, const uint32_t * tids, uint32_t n_tids) {
    (void) opaque;
#if defined(HTP_AUTOPREEMPT_SUPPORTED) && (HTP_AUTOPREEMPT_SUPPORTED)
    if (!crm_cached_set_threads) {
        return HAP_COMPUTE_RES_NOT_SUPPORTED;
    }
    if (n_tids > HTP_PREEMPT_MAX_TIDS) {
        return AEE_EBADPARM;
    }
    unsigned int raw[HTP_PREEMPT_MAX_TIDS];
    for (uint32_t i = 0; i < n_tids; i++) {
        raw[i] = (unsigned int) tids[i];
    }
    return HAP_compute_res_cached_set_threads(HAP_COMPUTE_RES_THREADS_OVERRIDE,
                                              (unsigned int) rctx, raw, (unsigned int) n_tids);
#else
    (void) rctx;
    (void) tids;
    (void) n_tids;
    return AEE_EUNSUPPORTED;
#endif
}

static int htp_rt_acquire_cached(void * opaque, uint32_t rctx, uint32_t timeout_us) {
    (void) opaque;
    return HAP_compute_res_acquire_cached((unsigned int) rctx, (unsigned int) timeout_us);
}

static int htp_rt_release_cached(void * opaque, uint32_t rctx) {
    (void) opaque;
    return HAP_compute_res_release_cached((unsigned int) rctx);
}

static int htp_rt_final_release(void * opaque, uint32_t rctx) {
    (void) opaque;
    return HAP_compute_res_release((unsigned int) rctx);
}

static int htp_rt_update_priority(void * opaque, uint32_t rctx, uint16_t prio) {
    (void) opaque;
    return HAP_compute_res_update_priority((unsigned int) rctx, (unsigned short) prio);
}

static int htp_rt_get_preempt_data(void * opaque, uint32_t rctx,
                                   uint32_t * out_num, uint64_t * out_dur, uint64_t * out_oh) {
    (void) opaque;
#if defined(HTP_AUTOPREEMPT_SUPPORTED) && (HTP_AUTOPREEMPT_SUPPORTED)
    if (!crm_get_preempt_data) {
        return HAP_COMPUTE_RES_NOT_SUPPORTED;
    }
    compute_res_preempt_data_t pdata;
    memset(&pdata, 0, sizeof(pdata));
    int rc = HAP_compute_res_get_preempt_data((unsigned int) rctx, &pdata);
    if (rc == 0) {
        if (out_num) *out_num = (uint32_t) pdata.num_preemptions;
        if (out_dur) *out_dur = (uint64_t) pdata.preempted_duration;
        if (out_oh)  *out_oh  = (uint64_t) pdata.preemption_overhead;
    }
    return rc;
#else
    (void) rctx;
    (void) out_num;
    (void) out_dur;
    (void) out_oh;
    return AEE_EUNSUPPORTED;
#endif
}

static uint32_t htp_rt_get_tid(void * opaque) {
    (void) opaque;
    return (uint32_t) qurt_thread_get_id();
}

static int htp_rt_get_prio(void * opaque, uint32_t tid) {
    (void) opaque;
    return qurt_thread_get_priority((qurt_thread_t) tid);
}

static int htp_rt_set_prio(void * opaque, uint32_t tid, uint16_t prio) {
    (void) opaque;
    return qurt_thread_set_priority((qurt_thread_t) tid, (unsigned short) prio);
}

static uint64_t htp_rt_get_time_us(void * opaque) {
    (void) opaque;
    return (uint64_t) HAP_perf_get_time_us();
}

static void htp_rt_sleep_us(void * opaque, uint32_t us) {
    (void) opaque;
    qurt_timer_sleep((unsigned long long) us);
}

static void htp_rt_futex_wait(void * opaque, _Atomic uint32_t * addr, uint32_t expected) {
    (void) opaque;
    (void) qurt_futex_wait((void *) addr, (int) expected);
}

static void htp_rt_futex_wake(void * opaque, _Atomic uint32_t * addr, uint32_t count) {
    (void) opaque;
    (void) qurt_futex_wake((void *) addr, (int) count);
}

static int htp_rt_collect_worker_tids(void * opaque, uint32_t * out_tids, uint32_t max_tids, uint32_t * out_count) {
    struct htp_context * ctx = (struct htp_context *) opaque;
    if (!ctx || !ctx->hvx_queue || !ctx->dma_proxy || !out_count) {
        return AEE_EBADSTATE;
    }
    uint32_t n = work_queue_get_tids(ctx->hvx_queue, out_tids, max_tids);
    if (n == UINT32_MAX) {
        return AEE_EBADSTATE;
    }
    if (ctx->hmx_enabled) {
        uint32_t htid = hmx_queue_get_tid(ctx->hmx_queue);
        if (htid == 0u || n >= max_tids) {
            return AEE_EBADSTATE;
        }
        out_tids[n++] = htid;
    }
    uint32_t dtid = dma_proxy_get_tid(ctx->dma_proxy);
    if (dtid == 0u || n >= max_tids) {
        return AEE_EBADSTATE;
    }
    out_tids[n++] = dtid;
    *out_count = n;
    return AEE_SUCCESS;
}

static bool htp_rt_hmx_is_unlocked(void * opaque) {
    struct htp_context * ctx = (struct htp_context *) opaque;
    return !ctx->hmx_queue || hmx_queue_is_unlocked(ctx->hmx_queue);
}

static void htp_rt_on_rctx_changed(void * opaque, uint32_t new_rctx) {
    struct htp_context * ctx = (struct htp_context *) opaque;
    ctx->vtcm_rctx = new_rctx;
    ctx->vtcm_base = ctx->preempt.vtcm_base;
    ctx->vtcm_size = ctx->preempt.vtcm_usable_size;
    if (ctx->hmx_queue) {
        hmx_queue_set_rctx(ctx->hmx_queue, new_rctx);
    }
}

static void htp_rt_on_queue_switched(void * opaque, void * new_queue) {
    struct htp_context * ctx = (struct htp_context *) opaque;
    ctx->dsp_queue = (dspqueue_t) new_queue;
}

static void htp_rt_on_acquire_start(void * opaque) {
    struct htp_context * ctx = (struct htp_context *) opaque;
    uint32_t t0 = (uint32_t) HAP_perf_get_time_us();
    ctx->diag.acquire_us = t0 ? t0 : 1u;
    atomic_store(&ctx->vtcm_needs_release, false);
    if (ctx->profiler) {
        htp_request_arm(&ctx->resource_request, ctx->vtcm_epoch);
    }
}

static void htp_rt_on_acquire_try(void * opaque, int err) {
    struct htp_context * ctx = (struct htp_context *) opaque;
    ctx->diag.acquire_tries++;
    if (err != 0) {
        ctx->diag.acquire_err = (uint32_t) err;
    }
}

static void htp_rt_on_acquire_ok(void * opaque) {
    struct htp_context * ctx = (struct htp_context *) opaque;
    atomic_store(&ctx->vtcm_valid, true);
    ctx->vtcm_epoch++;
    ctx->diag.acquire_us = 0;
    if (ctx->profiler) {
        ctx->resource_acquired_us = HAP_perf_get_time_us();
    }
}

static void htp_rt_on_release_ok(void * opaque) {
    struct htp_context * ctx = (struct htp_context *) opaque;
    atomic_store(&ctx->vtcm_valid, false);
    atomic_store(&ctx->vtcm_needs_release, false);
    if (ctx->profiler) {
        const uint64_t request = atomic_exchange(&ctx->resource_request, 0);
        const uint64_t now = HAP_perf_get_time_us();
        const uint64_t span = now - ctx->resource_acquired_us;
        const uint32_t bounded = span > UINT32_MAX ? UINT32_MAX : (uint32_t) span;
        if (bounded > ctx->resource_hold_max_us) ctx->resource_hold_max_us = bounded;
        if (request & HTP_REQUEST_PENDING) {
            const uint32_t delay = htp_request_age(request, (uint32_t) now);
            if (delay > ctx->resource_response_max_us) ctx->resource_response_max_us = delay;
            ctx->resource_requests_served++;
        }
        ctx->resource_releases++;
        ctx->resource_acquired_us = 0;
    }
}

static int htp_rt_queue_import(void * opaque, uint64_t queue_id, void ** out_queue) {
    struct htp_context * ctx = (struct htp_context *) opaque;
    dspqueue_t q = NULL;
    int err = dspqueue_import(queue_id, NULL, NULL, ctx->owner_handle, &q);
    if (err == 0 && out_queue) {
        *out_queue = (void *) q;
    }
    return err;
}

static int htp_rt_queue_close(void * opaque, void * queue) {
    (void) opaque;
    return dspqueue_close((dspqueue_t) queue);
}

static int htp_rt_main_spawn(void * opaque) {
    struct htp_context * ctx = (struct htp_context *) opaque;
    return htp_start_main_thread(ctx);
}

static int htp_rt_main_join(void * opaque) {
    struct htp_context * ctx = (struct htp_context *) opaque;
    if (ctx->main_thread) {
        int status = 0;
        int rc = qurt_thread_join(ctx->main_thread, &status);
        // Under QuRT's default LEGACY detach state, QURT_ENOTHREAD means the thread already exited.
        if (rc != 0
#ifdef QURT_ENOTHREAD
            && rc != QURT_ENOTHREAD
#endif
        ) {
            return rc;
        }
        ctx->main_thread = 0;
    }
    return AEE_SUCCESS;
}

static struct htp_preempt_rt_ops htp_make_rt_ops(struct htp_context * ctx) {
    struct htp_preempt_rt_ops ops;
    memset(&ops, 0, sizeof(ops));
    ops.opaque              = ctx;
    ops.query_vtcm_size     = htp_rt_query_vtcm_size;
    ops.alloc_aligned       = htp_rt_alloc_aligned;
    ops.free_mem            = htp_rt_free_mem;
    ops.cache_clean_backup  = htp_rt_cache_clean_backup;
    ops.vtcm_acquire_ctx    = htp_rt_vtcm_acquire_ctx;
    ops.cached_set_threads  = htp_rt_cached_set_threads;
    ops.acquire_cached      = htp_rt_acquire_cached;
    ops.release_cached      = htp_rt_release_cached;
    ops.final_release       = htp_rt_final_release;
    ops.update_priority     = htp_rt_update_priority;
    ops.get_preempt_data    = htp_rt_get_preempt_data;
    ops.get_tid             = htp_rt_get_tid;
    ops.get_prio            = htp_rt_get_prio;
    ops.set_prio            = htp_rt_set_prio;
    ops.get_time_us         = htp_rt_get_time_us;
    ops.sleep_us            = htp_rt_sleep_us;
    ops.futex_wait          = htp_rt_futex_wait;
    ops.futex_wake          = htp_rt_futex_wake;
    ops.collect_worker_tids = htp_rt_collect_worker_tids;
    ops.hmx_is_unlocked     = htp_rt_hmx_is_unlocked;
    ops.on_rctx_changed     = htp_rt_on_rctx_changed;
    ops.on_queue_switched   = htp_rt_on_queue_switched;
    ops.on_acquire_start    = htp_rt_on_acquire_start;
    ops.on_acquire_try      = htp_rt_on_acquire_try;
    ops.on_acquire_ok       = htp_rt_on_acquire_ok;
    ops.on_release_ok       = htp_rt_on_release_ok;
    ops.queue_import        = htp_rt_queue_import;
    ops.queue_close         = htp_rt_queue_close;
    ops.main_spawn          = htp_rt_main_spawn;
    ops.main_join           = htp_rt_main_join;
    return ops;
}

static int vtcm_acquire(struct htp_context * ctx) {
    struct htp_preempt_rt_ops ops = htp_make_rt_ops(ctx);
    int rc = htp_preempt_rt_vtcm_acquire(&ctx->preempt, &ops, ctx->thread_prio + 10);
    atomic_store(&ctx->vtcm_valid, atomic_load_explicit(&ctx->preempt.vtcm_held, memory_order_acquire) != 0u);
    if (rc != AEE_SUCCESS && rc != (int) AEE_EINTERRUPTED) {
        ctx->diag.acquire_us = 0;
        FARF(ERROR, "ggml-hex: failed to acquire VTCM: 0x%08x", (unsigned) rc);
    }
    return rc;
}

static int vtcm_release(struct htp_context * ctx) {
    struct htp_preempt_rt_ops ops = htp_make_rt_ops(ctx);
    int rc = htp_preempt_rt_vtcm_release(&ctx->preempt, &ops);
    atomic_store(&ctx->vtcm_valid, atomic_load_explicit(&ctx->preempt.vtcm_held, memory_order_acquire) != 0u);
    if (rc != AEE_SUCCESS) {
        FARF(ERROR, "ggml-hex: failed to release VTCM: 0x%08x (quarantined)", (unsigned) rc);
    }
    return rc;
}

#ifdef HTP_YIELD_BETWEEN_OPS
static void vtcm_reacquire(struct htp_context * ctx) {
    struct htp_preempt_rt_ops ops = htp_make_rt_ops(ctx);
    htp_preempt_rt_vtcm_reacquire(&ctx->preempt, &ops, ctx->thread_prio + 10);
}
#endif

static int vtcm_alloc(struct htp_context * ctx, uint64_t size_override) {
    struct htp_preempt_rt_ops ops = htp_make_rt_ops(ctx);
    int rc = htp_preempt_rt_vtcm_alloc(&ctx->preempt, &ops, size_override);
    if (rc != AEE_SUCCESS) {
        FARF(ERROR, "failed to allocate VTCM (override=%llu, forced=%d, rc=0x%08x)",
             (unsigned long long) size_override, (int) ctx->preempt.forced, (unsigned) rc);
        return rc;
    }
    ctx->vtcm_base = ctx->preempt.vtcm_base;
    ctx->vtcm_size = ctx->preempt.vtcm_usable_size;
    ctx->vtcm_rctx = ctx->preempt.vtcm_rctx;
    atomic_store(&ctx->vtcm_valid, false);
    atomic_store(&ctx->vtcm_needs_release, false);
    return AEE_SUCCESS;
}

#endif /* HTP_FUSA_PREEMPT_OPS_H */
