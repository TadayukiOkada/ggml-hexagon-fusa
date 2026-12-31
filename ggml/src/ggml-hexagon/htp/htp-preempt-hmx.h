#ifndef HTP_PREEMPT_HMX_H
#define HTP_PREEMPT_HMX_H

// HMX ownership and critical section of the hmx-queue worker.
//
// Ownership (lock/unlock) and the per-descriptor critical section (enter/leave) are separate:
//   - ownership is taken by WAKEUP or by the first descriptor and dropped by SUSPEND or KILL, always on
//     the worker thread and only while the context holds VTCM;
//   - in forced mode CRM takes the HMX mutex before it suspends the registered threads, so every
//     descriptor runs inside mutex lock ... unlock. A descriptor must not wait for another registered
//     thread there, and it cannot rely on HMX register state left by the previous descriptor.
//
// The first error is sticky until htp_preempt_hmx_clear_error(): later descriptors are skipped without
// waiting again, their waiters are still woken, and the main thread turns the error into a batch status.
//
// Pure C11 core parameterized by struct htp_preempt_hmx_ops, so host tests run the functions of the skel.

#include "htp-preempt.h"
#include "htp-preempt-state.h"

#include <AEEStdErr.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define HTP_PREEMPT_HMX_SLICE_US  10000u     // per lock3 call (>= 200 us SDK min)
#define HTP_PREEMPT_HMX_TOTAL_US  10000000u  // absolute deadline of one lock
#define HTP_PREEMPT_HMX_MAX_TRIES 1200u

enum htp_preempt_hmx_state {
    HTP_PREEMPT_HMX_FREE      = 0,
    HTP_PREEMPT_HMX_LOCKED    = 1,
    HTP_PREEMPT_HMX_UNCERTAIN = 2,  // unlock failed: VTCM must not be released any more
};

// Same members as compute_res_hmx_mutex_t, which only SDKs with autonomous preemption define.
struct htp_preempt_hmx_mutex {
    void * mutex;
    void (*lock)(void * mutex);
    void (*unlock)(void * mutex);
};

struct htp_preempt_hmx_ops {
    int      (*coop_lock)(uint32_t rctx);
    int      (*coop_unlock)(uint32_t rctx);
    int      (*lock3)(uint32_t rctx, struct htp_preempt_hmx_mutex * mutex, uint32_t timeout_us);
    int      (*unlock3)(uint32_t rctx, struct htp_preempt_hmx_mutex * mutex);
    void     (*clear_acc)(void);
    uint64_t (*get_time_us)(void);
};

struct htp_preempt_hmx {
    const struct htp_preempt_hmx_ops * ops;
    struct htp_preempt_handle_state *  hstate;
    const _Atomic uint32_t *           vtcm_held;  // NULL until attached: ownership is not checked
    const _Atomic uint32_t *           stop_req;
    uint32_t                           rctx;
    bool                               forced;
    bool                               measure;    // time the critical sections (profiling runs only)
    uint32_t                           slice_us;
    uint32_t                           total_us;
    uint32_t                           max_tries;
    uint64_t                           enter_us;
    struct htp_preempt_hmx_mutex       mutex;      // valid while LOCKED in forced mode
    _Atomic uint32_t                   state;
    _Atomic uint32_t                   err;        // first error, 0 = none
    _Atomic uint32_t                   err_reason;
};

static inline void htp_preempt_hmx_init(struct htp_preempt_hmx * g,
                                        const struct htp_preempt_hmx_ops * ops, uint32_t rctx) {
    memset(g, 0, sizeof(*g));
    g->ops       = ops;
    g->rctx      = rctx;
    g->slice_us  = HTP_PREEMPT_HMX_SLICE_US;
    g->total_us  = HTP_PREEMPT_HMX_TOTAL_US;
    g->max_tries = HTP_PREEMPT_HMX_MAX_TRIES;
}

// Before the first push only: the worker reads these fields without a lock.
static inline void htp_preempt_hmx_attach(struct htp_preempt_hmx * g, bool forced,
                                          struct htp_preempt_handle_state * hstate,
                                          const _Atomic uint32_t * vtcm_held,
                                          const _Atomic uint32_t * stop_req) {
    g->forced    = forced;
    g->hstate    = hstate;
    g->vtcm_held = vtcm_held;
    g->stop_req  = stop_req;
}

static inline uint32_t htp_preempt_hmx_get_state(const struct htp_preempt_hmx * g) {
    return atomic_load_explicit(&g->state, memory_order_acquire);
}

static inline uint32_t htp_preempt_hmx_get_error(const struct htp_preempt_hmx * g) {
    return atomic_load_explicit(&g->err, memory_order_acquire);
}

static inline uint32_t htp_preempt_hmx_get_error_reason(const struct htp_preempt_hmx * g) {
    return atomic_load_explicit(&g->err_reason, memory_order_acquire);
}

// Worker (lock, unlock) or producer (queue full). Keeps the first error.
static inline void htp_preempt_hmx_fail(struct htp_preempt_hmx * g, uint32_t err, uint32_t reason) {
    uint32_t none = 0u;
    if (err == 0u) {
        err = (uint32_t) AEE_EFAILED;
    }
    if (atomic_compare_exchange_strong_explicit(&g->err, &none, err, memory_order_acq_rel, memory_order_acquire)) {
        atomic_store_explicit(&g->err_reason, reason, memory_order_release);
    }
}

// Main thread, between batches (worker suspended and queue flushed).
static inline void htp_preempt_hmx_clear_error(struct htp_preempt_hmx * g) {
    atomic_store_explicit(&g->err_reason, 0u, memory_order_relaxed);
    atomic_store_explicit(&g->err, 0u, memory_order_release);
}

static inline void htp_preempt_hmx_count(struct htp_preempt_hmx * g, bool lock, bool ok) {
    struct htp_preempt_handle_state * s = g->hstate;
    if (!s) {
        return;
    }
    _Atomic uint32_t * c = lock ? (ok ? &s->hmx_lock_ok : &s->hmx_lock_err)
                                : (ok ? &s->hmx_unlock_ok : &s->hmx_unlock_err);
    atomic_fetch_add_explicit(c, 1u, memory_order_relaxed);
    if (ok) {
        if (lock) {
            htp_preempt_flag_set(s, HTP_PREEMPT_FLAG_HMX_LOCKED);
        } else {
            htp_preempt_flag_clear(s, HTP_PREEMPT_FLAG_HMX_LOCKED);
        }
    }
}

static inline bool htp_preempt_hmx_stopping(const struct htp_preempt_hmx * g) {
    return g->stop_req && atomic_load_explicit(g->stop_req, memory_order_acquire) != 0u;
}

// Worker thread. On failure the state stays UNCERTAIN, which blocks the release of VTCM.
static inline int htp_preempt_hmx_unlock(struct htp_preempt_hmx * g) {
    const uint32_t st = atomic_load_explicit(&g->state, memory_order_relaxed);
    if (st == HTP_PREEMPT_HMX_FREE) {
        return AEE_SUCCESS;
    }
    if (st != HTP_PREEMPT_HMX_LOCKED) {
        return AEE_EBADSTATE;
    }
    const int rc = g->forced ? g->ops->unlock3(g->rctx, &g->mutex) : g->ops->coop_unlock(g->rctx);
    htp_preempt_hmx_count(g, false, rc == 0);
    if (rc != 0) {
        htp_preempt_hmx_fail(g, (uint32_t) rc, HTP_PREEMPT_REASON_HMX_UNLOCK_FAILED);
        atomic_store_explicit(&g->state, HTP_PREEMPT_HMX_UNCERTAIN, memory_order_release);
        return rc;
    }
    memset(&g->mutex, 0, sizeof(g->mutex));
    atomic_store_explicit(&g->state, HTP_PREEMPT_HMX_FREE, memory_order_release);
    return AEE_SUCCESS;
}

// Bounded lock3: retries only recognized timeouts, up to an absolute deadline, and gives up on stop.
static inline int htp_preempt_hmx_lock3_wait(struct htp_preempt_hmx * g, struct htp_preempt_hmx_mutex * m) {
    const uint32_t slice   = g->slice_us < HTP_PREEMPT_MIN_SLICE_US ? HTP_PREEMPT_MIN_SLICE_US : g->slice_us;
    const uint64_t t0      = g->ops->get_time_us();
    uint64_t       elapsed = 0u;

    for (uint32_t tries = 1u;; tries++) {
        if (htp_preempt_hmx_stopping(g)) {
            return AEE_EINTERRUPTED;
        }
        uint32_t       this_slice = slice;
        const uint64_t left       = (uint64_t) g->total_us - elapsed;  // elapsed < total_us here
        if (left < (uint64_t) this_slice) {
            this_slice = left < HTP_PREEMPT_MIN_SLICE_US ? HTP_PREEMPT_MIN_SLICE_US : (uint32_t) left;
        }

        memset(m, 0, sizeof(*m));
        const int rc = g->ops->lock3(g->rctx, m, this_slice);
        if (rc == 0 || !htp_preempt_is_acquire_timeout(rc)) {
            return rc;
        }

        elapsed = g->ops->get_time_us() - t0;
        if (elapsed >= (uint64_t) g->total_us || tries >= g->max_tries) {
            return htp_preempt_hmx_stopping(g) ? AEE_EINTERRUPTED : AEE_EEXPIRED;
        }
    }
}

// Worker thread. Returns 0 when HMX is owned by this thread.
static inline int htp_preempt_hmx_lock(struct htp_preempt_hmx * g) {
    const uint32_t err = htp_preempt_hmx_get_error(g);
    if (err != 0u) {
        return (int) err;
    }
    const uint32_t st = atomic_load_explicit(&g->state, memory_order_relaxed);
    if (st == HTP_PREEMPT_HMX_LOCKED) {
        return AEE_SUCCESS;
    }

    int rc;
    if (st != HTP_PREEMPT_HMX_FREE) {
        rc = AEE_EBADSTATE;  // an earlier unlock failed
    } else if (g->vtcm_held && atomic_load_explicit(g->vtcm_held, memory_order_acquire) == 0u) {
        rc = AEE_EBADSTATE;  // lock3 and the ops both need VTCM
    } else if (!g->forced) {
        rc = g->ops->coop_lock(g->rctx);
    } else if (!g->ops->lock3 || !g->ops->unlock3 || !g->ops->get_time_us) {
        rc = AEE_EUNSUPPORTED;
    } else {
        rc = htp_preempt_hmx_lock3_wait(g, &g->mutex);
    }
    htp_preempt_hmx_count(g, true, rc == 0);

    if (rc == 0) {
        atomic_store_explicit(&g->state, HTP_PREEMPT_HMX_LOCKED, memory_order_release);
        if (g->forced && (!g->mutex.mutex || !g->mutex.lock || !g->mutex.unlock)) {
            rc = AEE_EBADSTATE;
        } else if (g->forced && htp_preempt_hmx_stopping(g)) {
            rc = AEE_EINTERRUPTED;
        }
        if (rc != 0) {
            htp_preempt_hmx_fail(g, (uint32_t) rc, HTP_PREEMPT_REASON_HMX_LOCK_FAILED);
            (void) htp_preempt_hmx_unlock(g);
        }
        return rc;
    }

    htp_preempt_hmx_fail(g, (uint32_t) rc, HTP_PREEMPT_REASON_HMX_LOCK_FAILED);
    return rc;
}

// Around one descriptor, after a successful lock.
static inline void htp_preempt_hmx_enter(struct htp_preempt_hmx * g) {
    if (!g->forced) {
        return;
    }
    g->mutex.lock(g->mutex.mutex);
    // Another client may have used HMX since the last descriptor. Some kernels start accumulating
    // without a clear because the store of the previous tile left the accumulator empty.
    if (g->ops->clear_acc) {
        g->ops->clear_acc();
    }
    if (g->measure) {
        g->enter_us = g->ops->get_time_us();
    }
}

// The caller has drained the HMX stores (syncht).
static inline void htp_preempt_hmx_leave(struct htp_preempt_hmx * g) {
    if (!g->forced) {
        return;
    }
    if (g->measure && g->hstate) {
        const uint64_t d  = g->ops->get_time_us() - g->enter_us;
        htp_preempt_stat_max(&g->hstate->hmx_max_cs_us, d > UINT32_MAX ? UINT32_MAX : (uint32_t) d);
        htp_preempt_flag_set(g->hstate, HTP_PREEMPT_FLAG_HMX_MEASURED);
    }
    g->mutex.unlock(g->mutex.mutex);
}

#endif /* HTP_PREEMPT_HMX_H */
