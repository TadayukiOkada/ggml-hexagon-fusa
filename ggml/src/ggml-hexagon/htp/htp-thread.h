#ifndef HTP_THREAD_H
#define HTP_THREAD_H

#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>

#include "dma-queue.h"
#include "htp-trace.h"

typedef struct {
    unsigned int              tid;
    dma_queue *               dma_q;
    struct htp_thread_trace * trace;
} htp_thread_t;

// Per-context DMA/trace thread slot allocator (eliminates cross-session global counter races).
typedef struct {
    _Atomic uint32_t next_id;
    uint32_t         max_id;
} htp_thread_alloc_t;

static inline void htp_thread_alloc_init(htp_thread_alloc_t * a, uint32_t max_id) {
    atomic_store_explicit(&a->next_id, 0u, memory_order_relaxed);
    a->max_id = max_id;
}

static inline bool htp_thread_init_ctx(htp_thread_t * th,
                                       htp_thread_alloc_t * a,
                                       dma_queue_t * dma,
                                       struct htp_thread_trace * trace) {
    if (!th || !a) {
        return false;
    }
    uint32_t tid = atomic_fetch_add_explicit(&a->next_id, 1u, memory_order_relaxed);
    if (tid >= a->max_id) {
        th->tid   = 0u;
        th->dma_q = NULL;
        th->trace = NULL;
        return false;
    }
    th->tid   = (unsigned int) tid;
    th->dma_q = dma   ? dma[tid]    : NULL;
    th->trace = trace ? &trace[tid] : NULL;
    return true;
}

#endif /* HTP_THREAD_H */
