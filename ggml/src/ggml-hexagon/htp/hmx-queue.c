#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

#include <qurt_thread.h>
#include <qurt_futex.h>
#include <qurt_hvx.h>
#include <qurt_timer.h>

#include <HAP_compute_res.h>
#include <HAP_perf.h>

#include "hmx-queue.h"

#define QURT_LOWEST_PRIO (254)

static int hmx_coop_lock(uint32_t rctx) {
    return HAP_compute_res_hmx_lock(rctx);
}

static int hmx_coop_unlock(uint32_t rctx) {
    return HAP_compute_res_hmx_unlock(rctx);
}

static uint64_t hmx_get_time_us(void) {
    return HAP_perf_get_time_us();
}

#if defined(HTP_AUTOPREEMPT_SUPPORTED) && (HTP_AUTOPREEMPT_SUPPORTED)
static int hmx_lock3(uint32_t rctx, struct htp_preempt_hmx_mutex * mutex, uint32_t timeout_us) {
    compute_res_hmx_mutex_t m = { 0 };
    const int err = HAP_compute_res_hmx_lock3(rctx, HAP_COMPUTE_RES_HMX_NON_SHARED, &m, timeout_us);
    mutex->mutex  = m.mutex;
    mutex->lock   = m.lock;
    mutex->unlock = m.unlock;
    return err;
}

static int hmx_unlock3(uint32_t rctx, struct htp_preempt_hmx_mutex * mutex) {
    compute_res_hmx_mutex_t m = { 0 };
    m.mutex  = mutex->mutex;
    m.lock   = mutex->lock;
    m.unlock = mutex->unlock;
    return HAP_compute_res_hmx_unlock3(rctx, HAP_COMPUTE_RES_HMX_NON_SHARED, &m);
}

static void hmx_clear_acc(void) {
    asm volatile("mxclracc.hf" ::: "memory");
}
#endif

static const struct htp_preempt_hmx_ops hmx_ops = {
    .coop_lock   = hmx_coop_lock,
    .coop_unlock = hmx_coop_unlock,
    .get_time_us = hmx_get_time_us,
#if defined(HTP_AUTOPREEMPT_SUPPORTED) && (HTP_AUTOPREEMPT_SUPPORTED)
    .lock3       = hmx_lock3,
    .unlock3     = hmx_unlock3,
    .clear_acc   = hmx_clear_acc,
#endif
};

static inline bool hmx_lock(hmx_queue_t q) {
    const bool had_error = hmx_queue_error(q) != 0;
    const int  err       = htp_preempt_hmx_lock(&q->hmx);
    if (err != 0 && !had_error) {
        FARF(ERROR, "hmx-queue: failed to lock HMX: 0x%x (forced %d)", (unsigned) err, (int) q->hmx.forced);
    }
    return err == 0;
}

static inline void hmx_unlock(hmx_queue_t q) {
    const int err = htp_preempt_hmx_unlock(&q->hmx);
    if (err != 0) {
        FARF(ERROR, "hmx-queue: failed to unlock HMX: 0x%x (forced %d)", (unsigned) err, (int) q->hmx.forced);
    }
}

static inline void hmx_queue_process(hmx_queue_t q, bool * killed) {
    uint32_t ir = atomic_load_explicit(&q->idx_read, memory_order_relaxed);

    while (ir != atomic_load_explicit(&q->idx_write, memory_order_acquire)) {
        struct hmx_queue_desc * d = &q->desc[ir & q->idx_mask];

        FARF(HIGH, "hmx-queue-process: ir %u func %p data %p", ir, d->func, d->data);

        uintptr_t sig = (uintptr_t) d->func;
        switch (sig) {
            case HMX_QUEUE_KILL:
                hmx_unlock(q);
                *killed = true;
                break;
            case HMX_QUEUE_SUSPEND:
                hmx_unlock(q);
                break;
            case HMX_QUEUE_WAKEUP:
                hmx_lock(q);
                break;
            default:
                if (!hmx_lock(q)) {
                    break;  // skipped: idx_read still advances, and the error is sticky
                }
                htp_preempt_hmx_enter(&q->hmx);
                htp_trace_event_start(q->th.trace, HTP_TRACE_EVT_HMX_COMP, ir);
                d->func(&q->th, d->data);
                // drain HMX VTCM stores before signaling completion to HVX workers
                asm volatile("syncht" ::: "memory");
                htp_trace_event_stop(q->th.trace, HTP_TRACE_EVT_HMX_COMP, ir);
                htp_preempt_hmx_leave(&q->hmx);
                break;
        }

        ir++;
        atomic_store_explicit(&q->idx_read, ir, memory_order_release);

        if (*killed) {
            break;
        }
    }
}

static void hmx_queue_thread(void * arg) {
    hmx_queue_t q = (hmx_queue_t) arg;

    atomic_store_explicit(&q->started, 1u, memory_order_release);
    if (atomic_load_explicit(&q->killed, memory_order_acquire)) {
        FARF(HIGH, "hmx-queue-thread (tid %u): aborted on late start", q->th.tid);
        return;
    }
    FARF(HIGH, "hmx-queue-thread (tid %u): started", q->th.tid);

    bool killed = false;

    unsigned int poll_cnt  = HMX_QUEUE_POLL_COUNT;
    unsigned int prev_seqn = 0;
    while (!killed && !atomic_load_explicit(&q->killed, memory_order_acquire)) {
        unsigned int seqn = atomic_load_explicit(&q->seqn, memory_order_acquire);
        if (seqn == prev_seqn) {
            // drop HVX context before spinning/sleeping
            if (poll_cnt == HMX_QUEUE_POLL_COUNT) {
                qurt_hvx_unlock();
            }
            if (--poll_cnt) {
                hex_pause();
                continue;
            }
            FARF(HIGH, "hmx-queue-thread: sleeping");
            qurt_futex_wait(&q->seqn, prev_seqn);
            poll_cnt = HMX_QUEUE_POLL_COUNT;
            continue;
        }
        prev_seqn = seqn;
        poll_cnt  = HMX_QUEUE_POLL_COUNT;

        FARF(HIGH, "hmx-queue-thread: new work");

        hmx_queue_process(q, &killed);
    }

    FARF(HIGH, "hmx-queue-thread (tid %u): stopped", q->th.tid);
}

size_t hmx_queue_sizeof(size_t capacity, uint32_t stack_size) {
    capacity = hex_ceil_pow2(capacity > 0 ? capacity : 1);
    size_t size_q     = hex_align_up(sizeof(struct hmx_queue_s), HEX_L2_LINE_SIZE);
    size_t size_desc  = hex_align_up(capacity * sizeof(struct hmx_queue_desc), HEX_L2_LINE_SIZE);
    size_t size_stack = stack_size;
    return size_q + size_desc + size_stack;
}

size_t hmx_queue_alignof(void) {
    return HEX_L2_LINE_SIZE;
}

hmx_queue_t hmx_queue_init(void * ptr, size_t capacity, uint32_t stack_size, uint32_t hap_rctx, htp_thread_alloc_t * tid_alloc, dma_queue_t * dma, struct htp_thread_trace * trace) {
    if (!ptr || !tid_alloc) {
        return NULL;
    }
    capacity = hex_ceil_pow2(capacity > 0 ? capacity : 1);
    size_t size_q    = hex_align_up(sizeof(struct hmx_queue_s), HEX_L2_LINE_SIZE);
    size_t size_desc = hex_align_up(capacity * sizeof(struct hmx_queue_desc), HEX_L2_LINE_SIZE);

    uint8_t * block = (uint8_t *) ptr;

    hmx_queue_t q = (hmx_queue_t) block;
    block += size_q;
    memset(q, 0, sizeof(struct hmx_queue_s));

    q->capacity = capacity;
    q->idx_mask = capacity - 1;
    q->idx_pop  = 0;
    htp_preempt_hmx_init(&q->hmx, &hmx_ops, hap_rctx);
    atomic_init(&q->idx_write, 0);
    atomic_init(&q->idx_read,  0);
    atomic_init(&q->seqn,      0);
    atomic_init(&q->started,   0u);
    atomic_init(&q->killed,    false);

    q->desc = (struct hmx_queue_desc *) block;
    block += size_desc;
    memset(q->desc, 0, capacity * sizeof(struct hmx_queue_desc));

    q->stack = block;
    memset(q->stack, 0, stack_size);

    if (!htp_thread_init_ctx(&q->th, tid_alloc, dma, trace)) {
        FARF(ERROR, "hmx-queue: thread slot allocation overflow");
        return NULL;
    }

    // Match caller thread priority (same pattern as work-queue.c).
    int prio = qurt_thread_get_priority(qurt_thread_get_id());
    if (prio < 1) {
        prio = 1;
    }
    if (prio > QURT_LOWEST_PRIO) {
        prio = QURT_LOWEST_PRIO;
    }

    qurt_thread_attr_t attr;
    qurt_thread_attr_init(&attr);
    qurt_thread_attr_set_stack_addr(&attr, q->stack);
    qurt_thread_attr_set_stack_size(&attr, stack_size);
    qurt_thread_attr_set_priority(&attr, prio);
    qurt_thread_attr_set_name(&attr, "hmx-queue");

    int err = qurt_thread_create(&q->thread, &attr, hmx_queue_thread, q);
    if (err) {
        FARF(ERROR, "hmx-worker: thread create failed (%d)", err);
        return NULL;
    }

    for (unsigned int wait = 0; wait < 5000u; wait++) {
        if (atomic_load_explicit(&q->started, memory_order_acquire) != 0u) {
            break;
        }
        qurt_timer_sleep(200);
    }
    if (atomic_load_explicit(&q->started, memory_order_acquire) == 0u) {
        FARF(ERROR, "hmx-queue: timed out waiting for worker thread to start");
        atomic_store_explicit(&q->killed, true, memory_order_release);
        unsigned int seqn = atomic_load_explicit(&q->seqn, memory_order_relaxed) + 1u;
        atomic_store_explicit(&q->seqn, seqn, memory_order_release);
        qurt_futex_wake(&q->seqn, 1);
        q->start_stuck = true;
        return NULL;
    }

    FARF(HIGH, "hmx-queue: capacity %u\n", capacity);

    return q;
}

int hmx_queue_free(hmx_queue_t q) {
    if (!q) {
        return 0;
    }

    if (q->thread) {
        if (atomic_load_explicit(&q->started, memory_order_acquire) == 0u) {
            // Worker never entered its body: do not block in flush/join; caller must quarantine.
            atomic_store_explicit(&q->killed, true, memory_order_release);
            unsigned int seqn = atomic_load_explicit(&q->seqn, memory_order_relaxed) + 1u;
            atomic_store_explicit(&q->seqn, seqn, memory_order_release);
            qurt_futex_wake(&q->seqn, 1);
            return -1;
        }
        // Tell the worker to exit.
        hmx_queue_flush(q);
        hmx_queue_control(q, HMX_QUEUE_KILL);
        hmx_queue_flush(q);

        int status = 0;
        int jrc = qurt_thread_join(q->thread, &status);
        // Under QuRT's default LEGACY detach state, QURT_ENOTHREAD means the thread already exited.
        if (jrc != 0
#ifdef QURT_ENOTHREAD
            && jrc != QURT_ENOTHREAD
#endif
        ) {
            return jrc;
        }
        q->thread = 0;
    }
    return 0;
}
