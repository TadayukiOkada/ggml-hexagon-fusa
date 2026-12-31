#ifndef HTP_PREEMPT_BATCH_H
#define HTP_PREEMPT_BATCH_H

// Batch hooks of main.c, shared by cooperative and forced mode. Included once, by main.c, after
// vtcm_acquire/vtcm_release, reuse_buf, prep_op_bufs and execute_op.
//
//   - VTCM is acquired after the request is read and its buffers are mapped. When VTCM is still held from
//     the previous batch it is only released if one of the buffers is not mapped yet.
//   - If that release fails, nothing is mapped or unmapped any more and the batch fails.
//   - A batch that cannot get VTCM or HMX runs no more compute ops. Its sync ops still publish the error,
//     so peer devices and the host do not wait for it, and it is answered with HTP_STATUS_INTERNAL_ERR.
//   - After a batch was answered with an error, for whatever reason, all later ones fail in the same way. The
//     host may have sent them before it knew, they read what is missing, and a peer would take that for good.
//     An error that only the host has seen comes with the request (failed). The host does not drop the batches
//     of a failed session: only the DSP can publish the error in the right order, and for every kind of sync.
//   - Every request that was read is answered once. After a fatal error the main thread stays on its queue
//     until the stop and answers what the host still sends with a failure, without VTCM, HMX or workers.

#include "allreduce-ops.h"
#include "htp-ctx.h"
#include "htp-fence.h"

#define HTP_BATCH_RSP_FIRST_US 1000u     // first try, VTCM may still be held
#define HTP_BATCH_RSP_SLICE_US 100000u
#define HTP_BATCH_RSP_TOTAL_US 5000000u
#define HTP_BATCH_PEEK_US      50000u
#define HTP_BATCH_ERR_SLEEP_US 1000u

static int  proc_op_req(struct htp_ops_context * octx, struct htp_buf_desc * bufs, uint32_t n_bufs,
                        struct htp_tensor * tens, uint32_t idx, struct htp_op_desc * op);
static void process_opbatch(struct htp_context * ctx, const struct htp_opbatch_req * req,
                            const struct dspqueue_buffer * dbuf);

static inline bool htp_vtcm_held(struct htp_context * ctx) {
    return atomic_load_explicit(&ctx->preempt.vtcm_held, memory_order_acquire) != 0u;
}

// Before polling for requests. VTCM is not held here, so a release request can only be a late callback of
// an earlier hold; left set, it would end the poll loop before the request is read, over and over.
static void htp_batch_poll_begin(struct htp_context * ctx) {
    if (!htp_vtcm_held(ctx)) {
        atomic_store_explicit(&ctx->preempt.vtcm_needs_release, 0u, memory_order_release);
        atomic_store(&ctx->vtcm_needs_release, false);
    }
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

static inline bool htp_batch_is_mapped(const struct htp_context * ctx, const struct htp_tensor * t) {
    const struct htp_buf_desc * bufs = (const struct htp_buf_desc *) ctx->preempt.unmapped_bufs;
    return !bufs || (t && bufs[t->bi].base != 0);
}

// After the buffers are mapped. The wait is taken out of the batch time in *start_ticks: it is time that
// other clients used, and it was outside the batch when the acquire came before the request.
static void htp_batch_begin(struct htp_context * ctx, uint64_t * start_ticks) {
    struct htp_preempt_rt * rt = &ctx->preempt;
    rt->batch_err = 0u;
    if (ctx->hmx_queue) {
        htp_preempt_hmx_clear_error(&ctx->hmx_queue->hmx);
        ctx->hmx_queue->hmx.measure = ctx->profiler != 0;
    }

    if (rt->session_failed != 0u && htp_vtcm_held(ctx)) {
        (void) vtcm_release(ctx);  // nothing here needs it, and a yield would wait to get it back
    }
    int rc = rt->unmapped_bufs ? AEE_ENOMEMORY : AEE_EBADSTATE;
    if (rt->session_failed == 0u && (!rt->unmapped_bufs || htp_vtcm_held(ctx))) {
        const uint64_t t0 = HAP_perf_get_qtimer_count();
        rc = vtcm_acquire(ctx);
        *start_ticks += HAP_perf_get_qtimer_count() - t0;
    }

    if (rc == AEE_SUCCESS && atomic_load_explicit(&rt->fatal, memory_order_acquire) != 0u) {
        rc = AEE_EBADSTATE;  // still held after a failed release
    }
    if (rc != AEE_SUCCESS) {
        rt->batch_err = (uint32_t) rc;
        if (ctx->hmx_queue) {
            // WAKEUP and SUSPEND still pass through the queue: keep the worker from asking for HMX
            htp_preempt_hmx_fail(&ctx->hmx_queue->hmx, (uint32_t) rc, HTP_PREEMPT_REASON_OK);
        }
    }
}

// An op of a failed batch. Sync ops need no VTCM, and the others only publish the failure.
static int htp_batch_skip_op(struct htp_ops_context * octx) {
    struct htp_context * ctx = octx->ctx;
    htp_ops_context_set_status(octx, HTP_STATUS_INTERNAL_ERR);

    switch (octx->op) {
        case HTP_OP_FENCE:
            if (octx->op_params[1] != 1) {
                break;  // a wait: the batch has failed, whatever the peer does
            }
            // fallthrough
        case HTP_OP_MDEV_GROUP:
            if (htp_batch_is_mapped(ctx, octx->src[0])) {
                (void) execute_op(octx);
            }
            break;

        case HTP_OP_CPY_FENCE:
            htp_mdev_group_barrier(octx);
            if (ctx->mdev.idx == 0 && htp_batch_is_mapped(ctx, octx->src[1])) {
                htp_fence_write((void *) (uintptr_t) octx->src[1]->data, (uint32_t) octx->op_params[0], octx->status);
            }
            break;

        case HTP_OP_ALLREDUCE:
        case HTP_OP_ALLREDUCE_ADD:
            // As in the early exits of op_allreduce: peers take the status at either of their waits
            if (ctx->mdev.count <= 1 || ctx->mdev.idx == 0) {
                const struct htp_allreduce_kernel_params * kparams =
                    (const struct htp_allreduce_kernel_params *) octx->kernel_params;
                const struct htp_tensor * sync = octx->src[kparams->n_ranks + kparams->rank];
                if (htp_batch_is_mapped(ctx, sync)) {
                    htp_fence_write((void *) (uintptr_t) sync->data, (uint32_t) octx->op_params[1], octx->status);
                }
            }
            break;

        default:
            break;
    }
    return octx->status;
}

static bool htp_batch_check_hmx(struct htp_context * ctx) {
    const uint32_t err = ctx->hmx_queue ? hmx_queue_error(ctx->hmx_queue) : 0u;
    if (err != 0u && ctx->preempt.batch_err == 0u) {
        ctx->preempt.batch_err = err;
    }
    return err == 0u;
}

static inline bool htp_batch_octx_publishes(const struct htp_ops_context * octx) {
    return octx->op == HTP_OP_MDEV_GROUP || octx->op == HTP_OP_CPY_FENCE ||
           octx->op == HTP_OP_ALLREDUCE || octx->op == HTP_OP_ALLREDUCE_ADD ||
           (octx->op == HTP_OP_FENCE && octx->op_params[1] == 1);
}

static inline bool htp_batch_octx_needs_vtcm(const struct htp_ops_context * octx) {
    // Pure synchronization ops (FENCE wait/signal, MDEV_GROUP) do not touch VTCM;
    // ALLREDUCE/ALLREDUCE_ADD reacquire VTCM internally after their entry barrier.
    // Every other op, including CPY_FENCE (whose copy kernels may use VTCM scratch), requires VTCM.
    return octx->op != HTP_OP_FENCE && octx->op != HTP_OP_MDEV_GROUP &&
           octx->op != HTP_OP_ALLREDUCE && octx->op != HTP_OP_ALLREDUCE_ADD;
}

// In place of execute_op(). An op returns only after it has popped its HMX descriptors, so a skipped
// descriptor is seen here, before a later op or a fence can use the result.
static int htp_batch_execute_op(struct htp_ops_context * octx) {
    struct htp_context * ctx = octx->ctx;
    if (ctx->preempt.batch_err == 0u && octx->status > HTP_STATUS_OK) {
        ctx->preempt.batch_err = (uint32_t) octx->status;
    }
    if (ctx->preempt.batch_err == 0u &&
        atomic_load_explicit(&ctx->preempt.stop_req, memory_order_acquire) != 0u) {
        ctx->preempt.batch_err = (uint32_t) AEE_EINTERRUPTED;  // stop requested: skip remaining compute
    }
    if (ctx->preempt.batch_err == 0u && ctx->hmx_queue && htp_batch_octx_publishes(octx)) {
        hmx_queue_flush(ctx->hmx_queue);
        if (!htp_batch_check_hmx(ctx)) {
            return htp_batch_skip_op(octx);
        }
    }
    if (__builtin_expect(ctx->preempt.batch_err != 0u, 0)) {
        return htp_batch_skip_op(octx);
    }
#ifdef HTP_YIELD_BETWEEN_OPS
    // Reacquire VTCM if an earlier peer wait released it without reacquiring mid-wait.
    if (!htp_vtcm_held(ctx) && htp_batch_octx_needs_vtcm(octx)) {
        if (!htp_vtcm_reacquire_for_batch(ctx, true)) {
            return htp_batch_skip_op(octx);
        }
    }
#endif
    struct htp_preempt_handle_state * s = ctx->preempt.hstate;
    if (s) {
        atomic_store_explicit(&s->cur_op, (uint32_t) octx->op, memory_order_relaxed);
        atomic_fetch_add_explicit(&s->progress_ops, 1u, memory_order_relaxed);
    }
    const int status = execute_op(octx);
    if (__builtin_expect(status > HTP_STATUS_OK, 0)) {
        htp_preempt_record_first_error(s, HTP_PREEMPT_STAGE_OP, (uint32_t) status);
        if (ctx->preempt.batch_err == 0u) {
            ctx->preempt.batch_err = (uint32_t) status;
        }
    }
    (void) htp_batch_check_hmx(ctx);
    // batch_err: op failure, HMX failure, or a yield that failed to release/reacquire VTCM
    return __builtin_expect(ctx->preempt.batch_err != 0u, 0)
               ? (status > HTP_STATUS_OK ? status : HTP_STATUS_INTERNAL_ERR)
               : status;
}

// After SUSPEND has been processed: covers the wakeup and the unlock, which no op waits for.
static void htp_batch_end(struct htp_context * ctx, struct htp_ops_context * octx) {
    const bool hmx_ok = htp_batch_check_hmx(ctx);
    if (ctx->preempt.batch_err != 0u) {
        htp_ops_context_set_status(octx, HTP_STATUS_INTERNAL_ERR);
    }
    if (hmx_ok) {
        return;
    }
    const uint32_t err    = hmx_queue_error(ctx->hmx_queue);
    const uint32_t reason = htp_preempt_hmx_get_error_reason(&ctx->hmx_queue->hmx);
    if (reason == HTP_PREEMPT_REASON_OK) {
        return;  // set by htp_batch_begin(): already reported by the acquire
    }

    FARF(ERROR, "ggml-hex: HMX failed in this batch: %s (0x%x)", htp_preempt_reason_str(reason), (unsigned) err);
    if (!hmx_queue_is_unlocked(ctx->hmx_queue)) {
        // Do not let the next batch run on VTCM that cannot be given back
        htp_preempt_rt_quarantine(&ctx->preempt, HTP_PREEMPT_STAGE_HMX, err, reason);
    } else if (ctx->preempt.forced && err != (uint32_t) AEE_EINTERRUPTED) {
        htp_preempt_rt_mark_fatal(&ctx->preempt, HTP_PREEMPT_STAGE_HMX, err, reason);
    }
}

static inline bool htp_queue_is_timeout(int err) {
    // The timed waits sometimes return QuRT's own code instead of AEE_EEXPIRED (seen on v73)
    return err == AEE_EWOULDBLOCK || err == AEE_EEXPIRED || err == QURT_ETIMEDOUT;
}

static inline bool htp_batch_stopping(struct htp_context * ctx) {
    return atomic_load(&ctx->killed) || atomic_load_explicit(&ctx->preempt.stop_req, memory_order_acquire) != 0u;
}

// In place of dspqueue_write(..., DSPQUEUE_TIMEOUT_NONE). Everything of the batch is suspended and flushed.
// The host sizes the queue for all its batches, so a full queue means that nobody reads the answers.
static int htp_batch_write_rsp(struct htp_context * ctx, dspqueue_t queue, struct dspqueue_buffer * dbuf,
                               struct htp_opbatch_rsp * rsp) {
    struct htp_preempt_handle_state * s = ctx->preempt.hstate;
    if (atomic_load_explicit(&ctx->preempt.fatal, memory_order_acquire) != 0u ||
        atomic_load_explicit(&ctx->preempt.quarantined, memory_order_acquire) != 0u) {
        if (rsp->status <= HTP_STATUS_OK) {
            rsp->status = HTP_STATUS_INTERNAL_ERR;
        }
    }
    if (rsp->status > HTP_STATUS_OK) {
        ctx->preempt.session_failed = 1u;
    }
    rsp->dsp_start_ticks = ctx->preempt.batch_start_ticks;
    rsp->dsp_stop_ticks  = HAP_perf_get_qtimer_count();
    if (s) {
        rsp->preempt_gen   = atomic_load_explicit(&s->generation, memory_order_acquire);
        rsp->preempt_flags = atomic_load_explicit(&s->state_flags, memory_order_acquire);
        // Before the write: the host may ask for the state as soon as it has the answer
        atomic_store_explicit(&s->cur_op, HTP_PREEMPT_NO_OP, memory_order_relaxed);
        atomic_store_explicit(&s->last_rsp_seq, (uint32_t) rsp->seq, memory_order_relaxed);
        atomic_fetch_add_explicit(&s->progress_batches, 1u, memory_order_relaxed);
    }

    int err = dspqueue_write(queue, 0, 1, dbuf, sizeof(*rsp), (const uint8_t *) rsp, HTP_BATCH_RSP_FIRST_US);
    if (__builtin_expect(err == 0, 1)) {
        return 0;
    }
    if (htp_queue_is_timeout(err)) {
        if (atomic_load_explicit(&ctx->preempt.fatal, memory_order_acquire) == 0u) {
            const int rrc = vtcm_release(ctx);
            if (rrc != AEE_SUCCESS) {
                if (rsp->status <= HTP_STATUS_OK) {
                    rsp->status = HTP_STATUS_INTERNAL_ERR;
                }
                ctx->preempt.session_failed = 1u;
            }
            if (s) {
                rsp->preempt_flags = atomic_load_explicit(&s->state_flags, memory_order_acquire);
            }
        }
        const uint64_t t0 = HAP_perf_get_time_us();
        do {
            if (s) {
                rsp->preempt_flags = atomic_load_explicit(&s->state_flags, memory_order_acquire);
            }
            if (atomic_load_explicit(&ctx->preempt.fatal, memory_order_acquire) != 0u ||
                atomic_load_explicit(&ctx->preempt.quarantined, memory_order_acquire) != 0u) {
                if (rsp->status <= HTP_STATUS_OK) {
                    rsp->status = HTP_STATUS_INTERNAL_ERR;
                }
                ctx->preempt.session_failed = 1u;
            }
            err = dspqueue_write(queue, 0, 1, dbuf, sizeof(*rsp), (const uint8_t *) rsp, HTP_BATCH_RSP_SLICE_US);
        } while (htp_queue_is_timeout(err) && !htp_batch_stopping(ctx) &&
                 HAP_perf_get_time_us() - t0 < HTP_BATCH_RSP_TOTAL_US);
        if (err == 0) {
            return 0;
        }
    }
    FARF(ERROR, "dspqueue_write failed: 0x%08x", (unsigned) err);
    if (s) {
        atomic_fetch_add_explicit(&s->rsp_errors, 1u, memory_order_relaxed);
    }
    // The host can no longer match answers to its batches: it sees this in preempt_stats
    htp_preempt_rt_mark_fatal(&ctx->preempt, HTP_PREEMPT_STAGE_QUEUE, (uint32_t) err,
                              HTP_PREEMPT_REASON_RESPONSE_FAILED);
    return err;
}

// Ops that publish a status to somebody who may be waiting for it.
static inline bool htp_batch_op_publishes(const struct htp_op_desc * op) {
    return op->opcode == HTP_OP_MDEV_GROUP || op->opcode == HTP_OP_CPY_FENCE ||
           op->opcode == HTP_OP_ALLREDUCE || op->opcode == HTP_OP_ALLREDUCE_ADD ||
           (op->opcode == HTP_OP_FENCE && op->params[1] == 1);
}

// First call of process_opbatch(). Returns true if the request was answered here: it is malformed, or the
// session has failed. Uses no VTCM, HMX or worker, because it is not known what they still do.
static bool htp_batch_reject(struct htp_context * ctx, const struct htp_opbatch_req * req,
                             const struct dspqueue_buffer * dbuf) {
    struct htp_preempt_rt * rt = &ctx->preempt;
    struct htp_preempt_handle_state * s = rt->hstate;
    rt->batch_start_ticks = HAP_perf_get_qtimer_count();
    if (req->failed != 0u) {
        rt->session_failed = 1u;
    }
    if (s) {
        atomic_store_explicit(&s->cur_seq, (uint32_t) req->seq, memory_order_relaxed);
        atomic_store_explicit(&s->cur_op, HTP_PREEMPT_NO_OP, memory_order_relaxed);
    }

    const uint64_t b_size = (uint64_t) sizeof(struct htp_buf_desc) * req->n_bufs;
    const uint64_t t_size = (uint64_t) sizeof(struct htp_tensor) * req->n_tensors;
    const uint64_t o_size = (uint64_t) sizeof(struct htp_op_desc) * req->n_ops;
    const uint64_t p_size = (uint64_t) sizeof(struct htp_prof_desc) * req->n_ops +
                            (uint64_t) sizeof(struct htp_trace_desc) * req->n_traces * ctx->n_threads;
    const bool     sized  = dbuf->ptr != NULL && (uint64_t) dbuf->size >= b_size + t_size + o_size + p_size;
    const bool     failed = atomic_load_explicit(&rt->fatal, memory_order_acquire) != 0u ||
                            atomic_load_explicit(&rt->quarantined, memory_order_acquire) != 0u;
    if (__builtin_expect(sized && !failed, 1)) {
        return false;
    }

    int status = HTP_STATUS_INTERNAL_ERR;
    if (!sized) {
        FARF(ERROR, "invalid opbatch memory block size %u", dbuf->size);
        htp_preempt_record_first_error(s, HTP_PREEMPT_STAGE_QUEUE, (uint32_t) AEE_EBADSIZE);
        status = HTP_STATUS_INVAL_PARAMS;
    } else {
        struct htp_buf_desc * bufs = (struct htp_buf_desc *) dbuf->ptr;
        struct htp_tensor *   tens = (struct htp_tensor *) ((uint8_t *) dbuf->ptr + b_size);
        struct htp_op_desc *  ops  = (struct htp_op_desc *) ((uint8_t *) tens + t_size);
        uint32_t n_pub = 0;
        for (uint32_t i = 0; i < req->n_ops; i++) {
            n_pub += htp_batch_op_publishes(&ops[i]) ? 1u : 0u;
        }
        if (n_pub != 0) {
            // Clear stale trace pointers from any previous batch before entering fence/barrier helpers.
            memset(ctx->trace, 0, sizeof(ctx->trace));
            ctx->shm.fd   = dbuf->fd;
            ctx->shm.base = (uintptr_t) dbuf->ptr - dbuf->offset;
            rt->unmapped_bufs = NULL;
            if (htp_vtcm_held(ctx)) {
                uint64_t m_reuse = 0;  // nothing is mapped or unmapped while VTCM cannot be given back
                for (uint32_t i = 0; i < req->n_bufs; i++) {
                    (void) reuse_buf(ctx, &m_reuse, &bufs[i]);
                }
                rt->unmapped_bufs = bufs;
            } else if (!prep_op_bufs(ctx, bufs, req->n_bufs)) {
                rt->unmapped_bufs = bufs;
            }
            prep_tensors(ctx, bufs, tens, req->n_tensors);

            struct htp_ops_context * octx = &ctx->octx;
            htp_ops_context_reset(octx, ctx);
            mdev_group_init(ctx, req);
            octx->status  = HTP_STATUS_INTERNAL_ERR;
            rt->batch_err = (uint32_t) AEE_EBADSTATE;
            for (uint32_t i = 0; i < req->n_ops; i++) {
                if (htp_batch_op_publishes(&ops[i])) {
                    (void) proc_op_req(octx, bufs, req->n_bufs, tens, i, &ops[i]);
                } else {
                    htp_mdev_group_barrier(octx);
                }
            }
            htp_mdev_group_barrier(octx);
        }
    }

    struct htp_opbatch_rsp rsp;
    memset(&rsp, 0, sizeof(rsp));
    rsp.seq    = req->seq;
    rsp.status = (uint32_t) status;  // n_ops 0: there is nothing to profile

    struct dspqueue_buffer write_dbuf = *dbuf;
    write_dbuf.flags = DSPQUEUE_BUFFER_FLAG_FLUSH_SENDER | DSPQUEUE_BUFFER_FLAG_INVALIDATE_RECIPIENT;
    if (s) {
        atomic_fetch_add_explicit(&s->rejected_batches, 1u, memory_order_relaxed);
    }
    (void) htp_batch_write_rsp(ctx, ctx->dsp_queue, &write_dbuf, &rsp);
    return true;
}

// A message that is not a request. It has no sequence number to answer, so the session ends here: the host
// finds the fatal state when the answer does not come.
static void htp_batch_bad_request(struct htp_context * ctx) {
    htp_preempt_rt_mark_fatal(&ctx->preempt, HTP_PREEMPT_STAGE_QUEUE, (uint32_t) AEE_EBADPARM,
                              HTP_PREEMPT_REASON_BAD_REQUEST);
}

static void htp_batch_queue_error(struct htp_context * ctx, int err) {
    FARF(ERROR, "ggml-hex: dspqueue peek or read failed: 0x%08x", (unsigned) err);
    htp_preempt_handle_count_queue_error(ctx->preempt.hstate, (uint32_t) err);
}

// Answer what is already in the queue of a failed session. Does not wait.
static void htp_batch_answer_pending(struct htp_context * ctx) {
    while (atomic_load_explicit(&ctx->preempt.fatal, memory_order_acquire) != 0u && !htp_batch_stopping(ctx)) {
        struct htp_opbatch_req req;
        struct dspqueue_buffer dbuf;
        uint32_t r_size  = sizeof(req);
        uint32_t n_dbufs = 1;
        uint32_t flags   = 0;
        const int err = dspqueue_read_noblock(ctx->dsp_queue, &flags, n_dbufs, &n_dbufs, &dbuf, r_size, &r_size,
                                              (uint8_t *) &req);
        if (htp_queue_is_timeout(err)) {
            return;
        }
        if (err != 0) {
            htp_batch_queue_error(ctx, err);
            return;
        }
        if (r_size < sizeof(req) || n_dbufs != 1) {
            continue;  // already fatal
        }
        process_opbatch(ctx, &req, &dbuf);
    }
}

// Main thread of a failed session, after its normal loop and before it parks for the stop.
static void htp_batch_serve_failed(struct htp_context * ctx) {
    while (atomic_load_explicit(&ctx->preempt.fatal, memory_order_acquire) != 0u && !htp_batch_stopping(ctx)) {
        uint32_t flags = 0, n_bufs = 0, size = 0;
        const int err = dspqueue_peek(ctx->dsp_queue, &flags, &n_bufs, &size, HTP_BATCH_PEEK_US);
        if (err == 0) {
            htp_batch_answer_pending(ctx);
        } else if (!htp_queue_is_timeout(err)) {
            htp_batch_queue_error(ctx, err);
            qurt_sleep(HTP_BATCH_ERR_SLEEP_US);
        }
    }
}

// Result of every unmap. After a failure the DSP may still reach the buffer: the entry stays, marked with
// HTP_MMAP_RELEASE_PENDING, the next eviction and the stop try again, and the host does not free the buffer.
static void htp_batch_unmapped(struct htp_context * ctx, int err) {
    struct htp_preempt_handle_state * s = ctx->preempt.hstate;
    if (err == 0 || !s) {
        return;
    }
    FARF(ERROR, "ggml-hex: a buffer could not be unmapped: 0x%08x", (unsigned) err);
    atomic_fetch_add_explicit(&s->unmap_errors, 1u, memory_order_relaxed);
    htp_preempt_record_first_error(s, HTP_PREEMPT_STAGE_MAP, (uint32_t) err);
}

// Before the context is freed by a clean stop: its mappings would have no owner after that. Returns false if
// one is left, the stop is not clean then.
static bool htp_batch_unmap_all(struct htp_context * ctx) {
    bool done = true;
    for (uint32_t i = 0; i < HTP_MAX_MMAPS; i++) {
        drop_mmap(ctx, &ctx->mmap[i]);
        done = done && !ctx->mmap[i].size;
    }
    return done;
}

#endif /* HTP_PREEMPT_BATCH_H */
