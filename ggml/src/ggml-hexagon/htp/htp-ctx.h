#ifndef HTP_CTX_H
#define HTP_CTX_H

#include "dma-proxy.h"
#include "dma-queue.h"
#include "hmx-queue.h"
#include "htp-ops.h"
#include "htp-fusa-preempt.h"
#include "htp-thread.h"
#include "htp-trace.h"
#include "work-queue.h"
#include "hex-fastdiv.h"

#include <assert.h>
#include <dspqueue.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>

#define HTP_MAX_MMAPS 64

// Memory mapping
struct htp_mmap {
    uint64_t size;
    uint64_t base;
    uint32_t fd;
    uint32_t flags;
};

struct htp_mdev_group {
    uint16_t              idx;
    uint16_t              count;
    struct fastdiv_values count_div;
    uint8_t *             fence_base;
    uint32_t              fence_seq;
};

struct htp_context;

// Context while processing an Op
// TODO: fold this into the main context
struct htp_ops_context {
    struct htp_context * ctx;

    enum htp_op_code    op; // FIXME: rename to opcode
    int32_t             op_params[HTP_OP_MAX_PARAMS];
    int32_t             kernel_params[HTP_OP_MAX_KERN_PARAMS];

    const struct htp_tensor * src[HTP_OP_MAX_INPUTS];
    union {
        const struct htp_tensor * dst;
        const struct htp_tensor * dsts[HTP_OP_MAX_OUTPUTS];
    };

    uint32_t              flags;
    uint32_t              n_hvx;
    struct fastdiv_values n_hvx_div;
    int                   status;
    size_t                ddr_spad_used;
    const float *         fa_shifts;    // fork: optional per-mask-row offsets, valid during FA
    struct htp_fa_scan *  fa_pending;   // fork: v73 HMX can classify a Q block before scanning for offsets
    bool                  fa_wide_mask; // fork: true when a finite mask lane exceeds +-32768 (needs F32 score+mask*log2e)
#if __HVX_ARCH__ == 73
    uint8_t *             qk_rows; // fork: F16 rows live only until the adjacent in-place RoPE
#endif
    uint32_t              fa_mh_profile; // fork: consumed and cleared with each op's profile

    // Must stay last: not cleared by htp_ops_context_reset(), ops init the caches they use
    union {
        dma_cache_dm dma_cache_dm[HTP_MAX_NHVX];
        dma_cache_fa dma_cache_fa[HTP_MAX_NHVX];
    } __attribute__((aligned(128)));
};

// Main context for htp DSP backend
#define HTP_FA_MASK_CACHE 8

// Where the main thread is, for htp_iface_diag() (phases and word count in htp-ops.h)

struct htp_diag {
    volatile uint32_t phase;
    volatile uint32_t phase_us;
    volatile uint32_t batch_seq;
    volatile uint32_t n_ops;
    volatile uint32_t op_idx;
    volatile uint32_t opcode;
    volatile uint32_t n_batches;
    volatile uint32_t n_yields;       // releases inside a batch (htp_vtcm_yield)
    volatile uint32_t n_release_cb;   // release requests from the resource manager
    volatile uint32_t acquire_us;     // start of the VTCM acquire in progress, 0 if none
    volatile uint32_t acquire_tries;
    volatile uint32_t acquire_err;    // last error of a timed-out acquire
    volatile uint32_t peek_errors;    // dspqueue_peek errors other than a timeout, and the last one
    volatile uint32_t peek_err;
    volatile uint32_t read_errors;    // dspqueue_read_noblock errors other than an empty queue
    volatile uint32_t read_err;
    volatile uint32_t main_exits;     // main thread exits (a stop or a requeue)
};

struct htp_context {
    dspqueue_t             dsp_queue;

    struct htp_mmap        shm;
    struct htp_mmap        mmap[HTP_MAX_MMAPS];
    dma_queue_t            dma[HTP_MAX_NTHREADS];
    struct htp_thread_trace trace[HTP_MAX_NTHREADS];
    htp_thread_t           main_th;
    work_queue_t           hvx_queue;
    hmx_queue_t            hmx_queue;
    dma_proxy_t            dma_proxy;

    uint32_t               n_threads;
    uint32_t               n_hvx;
    struct fastdiv_values  n_hvx_div;

    int                    thread_id;
    int                    thread_prio;

    bool                   hmx_enabled;
    bool                   etm;
    uint32_t               profiler;

    uint8_t *              vtcm_base;
    size_t                 vtcm_size;
    uint32_t               vtcm_rctx;
    atomic_bool            vtcm_valid;
    atomic_bool            vtcm_needs_release;
    // Opt-in profiler diagnostics; timestamps only at resource boundaries.
    uint64_t               resource_acquired_us;
    _Atomic uint64_t       resource_request;
    uint32_t               resource_hold_max_us;
    uint32_t               resource_response_max_us;
    uint32_t               resource_requests_served;
    uint32_t               resource_releases;

    uint64_t               max_vmem;

    // Gate factors of the fused GLU store by F16 code (lora-ops.c): masters in DDR, and what the
    // copy at the end of VTCM holds
    float *                glu_lut[2];
    uint32_t               vtcm_epoch;        // counts the acquisitions of VTCM
    uint32_t               glu_lut_epoch;
    uint32_t               glu_lut_batch;
    uint32_t               glu_lut_op;
    uint32_t               glu_lut_kind;      // 1 + table index, 0 = none

    // Persistent DDR scratchpad for MUL_MAT_ID mappings
    void *                 ddr_spad_base;
    size_t                 ddr_spad_size;

    // Flash attention: per (Q block, KV block) mask flags of the masks seen in the current batch
    // (the layers of a graph share a few masks). Cleared at the start of each batch.
    uint8_t *              fa_mask_flags;
    size_t                 fa_mask_flags_size;
    uint32_t               fa_mask_n;
    struct {
        uint32_t mask, nb1, neq1, nek1, Br, Bc, off, bytes;
        uint16_t G;
        uint8_t  referenced; // fork: tile eviction
        uint8_t  unshifted;  // fork: confirmed by a complete row scan (1=plain, 2=wide)
    } fa_mask[HTP_FA_MASK_CACHE];

    struct htp_mdev_group  mdev;
    struct htp_ops_context octx;

    qurt_thread_t          main_thread;
    void *                 main_stack;
    atomic_bool            killed;
    size_t                 footprint;
    void *                 owner_handle;
    uint64_t               vtcm_size_override;
    htp_thread_alloc_t     tid_alloc;
    struct htp_preempt_rt  preempt;

    struct htp_diag        diag;
};

static inline void htp_ops_context_reset(struct htp_ops_context * octx, struct htp_context * ctx) {
    memset(octx, 0, offsetof(struct htp_ops_context, dma_cache_dm));
    octx->ctx       = ctx;
    octx->n_hvx     = ctx->n_hvx;
    octx->n_hvx_div = ctx->n_hvx_div;
}

static inline void * htp_ddr_spad_alloc(struct htp_ops_context * octx, size_t size) {
    const size_t aligned = (size + 127u) & ~(size_t) 127u;
    if (!octx->ctx->ddr_spad_base || aligned > octx->ctx->ddr_spad_size - octx->ddr_spad_used) {
        return NULL;
    }
    void * ptr = (uint8_t *) octx->ctx->ddr_spad_base + octx->ddr_spad_used;
    octx->ddr_spad_used += aligned;
    return ptr;
}

static inline void htp_ddr_spad_restore(struct htp_ops_context * octx, size_t mark) {
    octx->ddr_spad_used = mark;
}

static inline bool htp_ops_context_set_n_hvx_div(
        struct htp_ops_context * octx,
        uint32_t n_hvx,
        struct fastdiv_values n_hvx_div) {
    if (n_hvx == 0 || n_hvx > octx->ctx->n_hvx) {
        return false;
    }

    octx->n_hvx     = n_hvx;
    octx->n_hvx_div = n_hvx_div;

    return true;
}

static inline bool htp_ops_context_set_n_hvx(struct htp_ops_context * octx, uint32_t n_hvx) {
    if (n_hvx == 0 || n_hvx > octx->ctx->n_hvx) {
        return false;
    }
    if (n_hvx == octx->n_hvx) {
        return true;
    }

    const struct fastdiv_values n_hvx_div = n_hvx == octx->ctx->n_hvx
        ? octx->ctx->n_hvx_div
        : init_fastdiv_values(n_hvx);
    return htp_ops_context_set_n_hvx_div(octx, n_hvx, n_hvx_div);
}

static inline void htp_ops_context_set_status(struct htp_ops_context * octx, int status) {
    if (status > HTP_STATUS_OK && octx->status == HTP_STATUS_OK) {
        octx->status = status;
    }
}

#ifdef HTP_YIELD_BETWEEN_OPS
// Call only when all workers and DMA jobs have finished and no live data remains in VTCM.
void htp_vtcm_yield(struct htp_context * ctx);
void htp_vtcm_yield_bounded(struct htp_context * ctx);
bool htp_vtcm_release_for_wait(struct htp_context * ctx);
bool htp_vtcm_reacquire_for_batch(struct htp_context * ctx, bool wake_queues);
#endif

int op_matmul(struct htp_ops_context * octx);
int op_matmul_id(struct htp_ops_context * octx);
int op_matmul_nx(struct htp_ops_context * octx);
int op_matmul_id_nx(struct htp_ops_context * octx);
int op_lora_add(struct htp_ops_context * octx);
int op_matmul_lora(struct htp_ops_context * octx);
int op_binary(struct htp_ops_context * octx);
int op_unary(struct htp_ops_context * octx);
int op_sum(struct htp_ops_context * octx);
int op_sum_rows(struct htp_ops_context * octx);
int op_argmax(struct htp_ops_context * octx);
int op_glu(struct htp_ops_context * octx);
int op_softmax(struct htp_ops_context * octx);
int op_add_id(struct htp_ops_context * octx);
int op_rope(struct htp_ops_context * octx);
int op_flash_attn_ext(struct htp_ops_context * octx);
int op_set_rows(struct htp_ops_context * octx);
int op_get_rows(struct htp_ops_context * octx);
int op_cpy(struct htp_ops_context * octx);
int op_repeat(struct htp_ops_context * octx);
int op_argsort(struct htp_ops_context * octx);
int op_top_k(struct htp_ops_context * octx);
int op_ssm_conv(struct htp_ops_context * octx);
int op_ssm_scan(struct htp_ops_context * octx);
int op_cumsum(struct htp_ops_context * octx);
int op_top_k_mask(struct htp_ops_context * octx);
int op_fill(struct htp_ops_context * octx);
int op_arange(struct htp_ops_context * octx);
int op_concat(struct htp_ops_context * octx);
int op_diag(struct htp_ops_context * octx);
int op_solve_tri(struct htp_ops_context * octx);
int op_gated_delta_net(struct htp_ops_context * octx);
int op_pad(struct htp_ops_context * octx);
int op_im2col(struct htp_ops_context * octx);
int op_im2col_3d(struct htp_ops_context * octx);
int op_conv_2d(struct htp_ops_context * octx);
int op_conv_2d_dw(struct htp_ops_context * octx);
int op_pool_2d(struct htp_ops_context * octx);
int op_pool_1d(struct htp_ops_context * octx);
int op_allreduce(struct htp_ops_context * octx);
int op_roll(struct htp_ops_context * octx);
int op_timestep_embedding(struct htp_ops_context * octx);
int op_upscale(struct htp_ops_context * octx);
int op_lightning_indexer(struct htp_ops_context * octx);

#endif /* HTP_CTX_H */
