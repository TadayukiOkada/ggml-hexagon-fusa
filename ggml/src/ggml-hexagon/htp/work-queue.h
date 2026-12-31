#ifndef HTP_WORK_QUEUE_H
#define HTP_WORK_QUEUE_H

#include <stdbool.h>
#include <stdint.h>
#include <stddef.h>

#include "htp-thread.h"

typedef void (*work_queue_func_t)(const htp_thread_t * th, unsigned int n, unsigned int i, void *);

struct work_queue_s;
typedef struct work_queue_s * work_queue_t;

size_t       work_queue_sizeof(uint32_t n_threads, uint32_t stack_size);
size_t       work_queue_alignof(void);
work_queue_t work_queue_init(void * ptr, uint32_t n_threads, uint32_t stack_size, htp_thread_alloc_t * tid_alloc, dma_queue_t * dma, struct htp_thread_trace * trace);
int          work_queue_free(work_queue_t q);
bool         work_queue_has_stuck_threads(const void * ptr, uint32_t n_threads, uint32_t stack_size);

// Copy started worker QuRT TIDs into out_tids; returns count or UINT32_MAX on error.
uint32_t     work_queue_get_tids(work_queue_t q, uint32_t * out_tids, uint32_t max_tids);

void work_queue_wakeup(work_queue_t q);
void work_queue_suspend(work_queue_t q);
bool work_queue_is_active(work_queue_t q);

// active, seqn, last seqn, workers, threads not done with the current job, busy workers (bit mask)
#define WORK_QUEUE_DIAG_WORDS 6
void work_queue_diag(work_queue_t q, uint32_t out[WORK_QUEUE_DIAG_WORDS]);

bool work_queue_run(work_queue_t q, work_queue_func_t func, void * data, unsigned int n);

#endif  // #ifndef HTP_WORK_QUEUE_H
