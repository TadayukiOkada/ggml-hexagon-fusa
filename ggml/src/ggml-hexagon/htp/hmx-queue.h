#ifndef HMX_QUEUE_H
#define HMX_QUEUE_H

#include <stdbool.h>
#include <stdint.h>
#include <stdatomic.h>

#include <hexagon_types.h>
#include <qurt_thread.h>
#include <qurt_futex.h>
#include <HAP_farf.h>

#include "hex-utils.h"
#include "htp-preempt-hmx.h"
#include "htp-trace.h"
#include "htp-thread.h"

#ifdef __cplusplus
extern "C" {
#endif

#if __HVX_ARCH__ > 79
#define HMX_QUEUE_POLL_COUNT 2000
#else
#define HMX_QUEUE_POLL_COUNT 1
#endif

#define HMX_QUEUE_CTRL_TRIES 3  // control signals: retries after waiting for a full queue

typedef void (*hmx_queue_func)(const htp_thread_t * th, void *);

// Dummy funcs used as signals (non-zero so NULL remains the empty sentinel)
enum hmx_queue_signal {
    HMX_QUEUE_WAKEUP  = 1,
    HMX_QUEUE_SUSPEND = 2,
    HMX_QUEUE_KILL    = 3,
};

struct hmx_queue_desc {
    hmx_queue_func func;
    void *         data;
};

struct hmx_queue_s {
    struct hmx_queue_desc * desc;
    atomic_uint             idx_write; // monotonic, updated by producer (push)
    uint32_t                idx_pop;   // monotonic, updated by producer (pop)
    uint32_t                idx_mask;
    uint32_t                capacity;
    atomic_uint             seqn;      // incremented for all pushes, used with futex

    atomic_uint             idx_read __attribute__((aligned(HEX_L2_LINE_SIZE))); // monotonic, updated by consumer

    qurt_thread_t           thread;
    _Atomic uint32_t        started;
    atomic_bool             killed;
    bool                    start_stuck;
    htp_thread_t            th;
    void *                  stack;
    struct htp_preempt_hmx  hmx;       // HMX ownership (worker thread) and first error
};

typedef struct hmx_queue_s * hmx_queue_t;

size_t      hmx_queue_sizeof(size_t capacity, uint32_t stack_size);
size_t      hmx_queue_alignof(void);
hmx_queue_t hmx_queue_init(void * ptr, size_t capacity, uint32_t stack_size, uint32_t hap_rctx, htp_thread_alloc_t * tid_alloc, dma_queue_t * dma, struct htp_thread_trace * trace);
int         hmx_queue_free(hmx_queue_t q);

static inline bool hmx_queue_has_stuck_threads(const void * ptr) {
    return ptr != NULL && ((const struct hmx_queue_s *) ptr)->start_stuck;
}

static inline uint32_t hmx_queue_get_tid(hmx_queue_t q) {
    if (!q || atomic_load_explicit(&q->started, memory_order_acquire) == 0u) {
        return 0u;
    }
    return (uint32_t) q->thread;
}

static inline void hmx_queue_set_rctx(hmx_queue_t q, uint32_t hap_rctx) {
    if (q) {
        q->hmx.rctx = hap_rctx;
    }
}

static inline struct hmx_queue_desc hmx_queue_make_desc(hmx_queue_func func, void * data) {
    struct hmx_queue_desc d = { func, data };
    return d;
}

static inline bool hmx_queue_try_push(hmx_queue_t q, struct hmx_queue_desc d) {
    uint32_t iw = atomic_load_explicit(&q->idx_write, memory_order_relaxed);

    if ((iw - q->idx_pop) >= q->capacity) {
        FARF(HIGH, "hmx-queue-push: queue is full\n");
        return false;
    }

    FARF(HIGH, "hmx-queue-push: iw %u func %p data %p\n", iw, d.func, d.data);

    q->desc[iw & q->idx_mask] = d;
    atomic_store_explicit(&q->idx_write, iw + 1, memory_order_release);

    // wake up our thread
    unsigned int seqn = atomic_load_explicit(&q->seqn, memory_order_relaxed) + 1;
    atomic_store_explicit(&q->seqn, seqn, memory_order_release);
    qurt_futex_wake(&q->seqn, 1);

    return true;
}

// The ops do not check the result: a descriptor that does not fit fails the batch.
static inline bool hmx_queue_push(hmx_queue_t q, struct hmx_queue_desc d) {
    if (!hmx_queue_try_push(q, d)) {
        htp_preempt_hmx_fail(&q->hmx, (uint32_t) AEE_EITEMBUSY, HTP_PREEMPT_REASON_HMX_QUEUE_FULL);
        return false;
    }
    return true;
}

static inline bool hmx_queue_signal(hmx_queue_t q, enum hmx_queue_signal sig) {
    return hmx_queue_try_push(q, hmx_queue_make_desc((hmx_queue_func) (uintptr_t) sig, NULL));
}

static inline bool hmx_queue_empty(hmx_queue_t q) {
    return q->idx_pop == atomic_load_explicit(&q->idx_write, memory_order_relaxed);
}

static inline uint32_t hmx_queue_depth(hmx_queue_t q) {
    return atomic_load_explicit(&q->idx_write, memory_order_relaxed) -
           atomic_load_explicit(&q->idx_read, memory_order_relaxed);
}

static inline uint32_t hmx_queue_capacity(hmx_queue_t q) {
    return q->capacity;
}

static inline struct hmx_queue_desc hmx_queue_pop_one(hmx_queue_t q) {
    uint32_t ip = q->idx_pop;
    uint32_t iw = atomic_load_explicit(&q->idx_write, memory_order_relaxed);

    struct hmx_queue_desc rd = { NULL, NULL };
    if (ip == iw) {
        return rd;
    }

    // Wait for consumer to finish slot ip
    while ((int32_t) (atomic_load_explicit(&q->idx_read, memory_order_relaxed) - ip) <= 0) {
        FARF(HIGH, "hmx-queue-pop: waiting for HMX queue : %u\n", ip);
        hex_pause();
    }
    atomic_thread_fence(memory_order_acquire);

    rd = q->desc[ip & q->idx_mask];
    q->idx_pop = ip + 1;

    FARF(HIGH, "hmx-queue-pop: ip %u func %p data %p\n", ip, rd.func, rd.data);
    return rd;
}

static inline struct hmx_queue_desc hmx_queue_pop(hmx_queue_t q) {
    while (1) {
        struct hmx_queue_desc d = hmx_queue_pop_one(q);

        uintptr_t sig = (uintptr_t) d.func;
        if (sig && sig <= HMX_QUEUE_KILL) {
            continue;
        }

        return d;
    }
}

static inline void hmx_queue_flush(hmx_queue_t q) {
    while (hmx_queue_pop_one(q).func != NULL) ;
}

// Control signals are sent between ops, so a full queue is drained and the push repeated.
static inline bool hmx_queue_control(hmx_queue_t q, enum hmx_queue_signal sig) {
    for (uint32_t i = 0; i < HMX_QUEUE_CTRL_TRIES; i++) {
        if (hmx_queue_signal(q, sig)) {
            return true;
        }
        hmx_queue_flush(q);
    }
    htp_preempt_hmx_fail(&q->hmx, (uint32_t) AEE_EITEMBUSY, HTP_PREEMPT_REASON_HMX_QUEUE_FULL);
    return false;
}

static inline bool hmx_queue_wakeup(hmx_queue_t q) {
    return hmx_queue_control(q, HMX_QUEUE_WAKEUP);
}

static inline bool hmx_queue_suspend(hmx_queue_t q) {
    return hmx_queue_control(q, HMX_QUEUE_SUSPEND);
}

// First HMX error since the last clear, 0 = none. Complete for every descriptor that was popped.
static inline uint32_t hmx_queue_error(hmx_queue_t q) {
    return htp_preempt_hmx_get_error(&q->hmx);
}

// VTCM may only be released once the worker has given HMX back.
static inline bool hmx_queue_is_unlocked(hmx_queue_t q) {
    return htp_preempt_hmx_get_state(&q->hmx) == HTP_PREEMPT_HMX_FREE;
}

#ifdef __cplusplus
}  // extern "C"
#endif

#endif /* HMX_QUEUE_H */
