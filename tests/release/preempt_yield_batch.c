// Host regression tests for real DSP yield and batch VTCM reacquisition paths:
// - B-R2-1: callback-fallback mode (main_stack == NULL) skips in-op yield (must_hold == true)
//   so a failed VTCM release never resumes a kernel on uncertain VTCM, while between-op yields
//   (must_hold == false) remain active and stop cleanly via batch_err.
// - B-R2-2: after a yielding wait leaves VTCM unheld, HTP_OP_CPY_FENCE reacquires VTCM before
//   execute_op() and routes reacquisition failure through htp_batch_skip_op() to publish the
//   error fence, while pure sync ops (HTP_OP_FENCE) skip reacquisition.
#include <assert.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define HTP_YIELD_BETWEEN_OPS 1
#define HTP_STATUS_OK           1
#define HTP_STATUS_INTERNAL_ERR 2

#define HTP_OP_FENCE          1
#define HTP_OP_MDEV_GROUP     2
#define HTP_OP_CPY_FENCE      3
#define HTP_OP_ALLREDUCE      4
#define HTP_OP_ALLREDUCE_ADD  5
#define HTP_OP_ADD            6

#define HTP_DIAG_YIELD_SUSPEND 10u
#define HTP_DIAG_YIELD_WAKEUP  11u

#define HTP_PREEMPT_REASON_OK 0u
#define HTP_PREEMPT_STAGE_OP  1u

enum { AEE_SUCCESS = 0, AEE_EFAILED = 1, AEE_EBADSTATE = 10, AEE_EINTERRUPTED = 12 };

struct htp_tensor {
    uint64_t data;
    uint32_t bi;
};

struct htp_allreduce_kernel_params {
    uint32_t n_ranks;
    uint32_t rank;
};

struct htp_preempt_handle_state {
    _Atomic uint32_t cur_op;
    _Atomic uint32_t progress_ops;
    uint32_t         first_error_stage;
    uint32_t         first_error_code;
};

struct htp_preempt_rt_ops {
    int dummy;
};

struct htp_preempt_rt {
    bool                             forced;
    _Atomic uint32_t                 vtcm_held;
    _Atomic uint32_t                 stop_req;
    uint32_t                         batch_err;
    void *                           unmapped_bufs;
    struct htp_preempt_handle_state * hstate;
};

struct htp_preempt_hmx {
    uint32_t fail_rc;
};

struct hmx_queue {
    struct htp_preempt_hmx hmx;
};

struct htp_diag {
    uint32_t phase;
    uint32_t phase_us;
    uint32_t n_yields;
};

struct htp_mdev {
    uint16_t idx;
    uint16_t count;
};

struct htp_context {
    struct htp_preempt_rt preempt;
    _Atomic bool          vtcm_needs_release;
    void *                main_stack;
    struct htp_diag       diag;
    void *                hvx_queue;
    struct hmx_queue *    hmx_queue;
    void *                dma_proxy;
    struct htp_mdev       mdev;
};

struct htp_ops_context {
    struct htp_context * ctx;
    uint32_t             op;
    int                  status;
    int32_t              op_params[4];
    struct htp_tensor *  src[8];
    uint8_t              kernel_params[64];
};

static int      g_release_rc;
static int      g_acquire_rc;
static bool     g_reacquire_batch_ok;
static int      g_release_calls;
static int      g_acquire_calls;
static int      g_reacquire_calls;
static int      g_reacquire_batch_calls;
static int      g_park_calls;
static int      g_execute_calls;
static int      g_hmx_flush_calls;
static uint32_t g_hmx_err;
static int      g_fence_writes;
static uint32_t g_last_fence_seq;
static int      g_last_fence_status;

static inline bool htp_vtcm_held(struct htp_context * ctx) {
    return atomic_load_explicit(&ctx->preempt.vtcm_held, memory_order_acquire) != 0u;
}
static inline void diag_phase(struct htp_context * ctx, uint32_t phase) {
    ctx->diag.phase = phase;
}
static inline bool work_queue_is_active(void * q) { return q != NULL; }
static inline void work_queue_suspend(void * q) { (void) q; }
static inline void work_queue_wakeup(void * q) { (void) q; }
static inline void dma_proxy_flush(void * d) { (void) d; }
static inline void hmx_queue_suspend(struct hmx_queue * q) { (void) q; }
static inline void hmx_queue_flush(struct hmx_queue * q) { (void) q; g_hmx_flush_calls++; }
static inline void hmx_queue_wakeup(struct hmx_queue * q) { (void) q; }
static inline uint32_t hmx_queue_error(struct hmx_queue * q) { (void) q; return g_hmx_err; }
static inline void htp_preempt_hmx_fail(struct htp_preempt_hmx * h, uint32_t rc, uint32_t reason) {
    (void) reason;
    h->fail_rc = rc;
}
static inline struct htp_preempt_rt_ops htp_make_rt_ops(struct htp_context * ctx) {
    (void) ctx;
    struct htp_preempt_rt_ops ops = { 0 };
    return ops;
}
static inline void htp_preempt_rt_main_park(struct htp_preempt_rt * rt, struct htp_preempt_rt_ops * ops) {
    (void) rt;
    (void) ops;
    g_park_calls++;
}
static inline int vtcm_release(struct htp_context * ctx) {
    g_release_calls++;
    if (g_release_rc == AEE_SUCCESS) {
        atomic_store_explicit(&ctx->preempt.vtcm_held, 0u, memory_order_release);
    }
    return g_release_rc;
}
static inline int vtcm_acquire(struct htp_context * ctx) {
    g_acquire_calls++;
    if (g_acquire_rc == AEE_SUCCESS) {
        atomic_store_explicit(&ctx->preempt.vtcm_held, 1u, memory_order_release);
    }
    return g_acquire_rc;
}
static inline void vtcm_reacquire(struct htp_context * ctx) {
    g_reacquire_calls++;
    atomic_store_explicit(&ctx->preempt.vtcm_held, 1u, memory_order_release);
}
static inline bool htp_vtcm_reacquire_for_batch(struct htp_context * ctx, bool wakeup_queues) {
    (void) wakeup_queues;
    g_reacquire_batch_calls++;
    if (!g_reacquire_batch_ok) {
        ctx->preempt.batch_err = (uint32_t) AEE_EBADSTATE;
        return false;
    }
    atomic_store_explicit(&ctx->preempt.vtcm_held, 1u, memory_order_release);
    return true;
}
static inline void htp_ops_context_set_status(struct htp_ops_context * octx, int status) {
    octx->status = status;
}
static inline bool htp_batch_is_mapped(const struct htp_context * ctx, const struct htp_tensor * t) {
    (void) ctx;
    return t != NULL;
}
static inline void htp_mdev_group_barrier(struct htp_ops_context * octx) {
    (void) octx;
}
static inline void htp_fence_write(void * slot, uint32_t seq, int status) {
    (void) slot;
    g_fence_writes++;
    g_last_fence_seq    = seq;
    g_last_fence_status = status;
}
static inline void htp_preempt_record_first_error(struct htp_preempt_handle_state * s,
                                                  uint32_t stage, uint32_t code) {
    if (s && s->first_error_code == 0u) {
        s->first_error_stage = stage;
        s->first_error_code  = code;
    }
}
static int execute_op(struct htp_ops_context * octx) {
    g_execute_calls++;
    if (octx->op == HTP_OP_CPY_FENCE || octx->op == HTP_OP_ADD) {
        // Real kernels require VTCM to be held when execute_op runs.
        assert(htp_vtcm_held(octx->ctx));
    }
    return HTP_STATUS_OK;
}

#include "preempt_yield_batch.inc"

static void reset_mocks(struct htp_context * ctx, struct htp_preempt_handle_state * hs, struct hmx_queue * hq) {
    memset(ctx, 0, sizeof(*ctx));
    memset(hs, 0, sizeof(*hs));
    memset(hq, 0, sizeof(*hq));
    ctx->preempt.hstate = hs;
    ctx->hmx_queue      = hq;
    ctx->hvx_queue      = (void *) (uintptr_t) 0x1000u;
    ctx->mdev.count     = 1;
    g_release_rc            = AEE_SUCCESS;
    g_acquire_rc            = AEE_SUCCESS;
    g_reacquire_batch_ok    = true;
    g_release_calls         = 0;
    g_acquire_calls         = 0;
    g_reacquire_calls       = 0;
    g_reacquire_batch_calls = 0;
    g_park_calls            = 0;
    g_execute_calls         = 0;
    g_hmx_flush_calls       = 0;
    g_hmx_err               = 0;
    g_fence_writes          = 0;
    g_last_fence_seq        = 0;
    g_last_fence_status     = 0;
}

static void test_b_r2_1_callback_mode_yield(void) {
    struct htp_context ctx;
    struct htp_preempt_handle_state hs;
    struct hmx_queue hq;

    // 1. Callback-fallback mode (main_stack == NULL): in-op yield (must_hold == true)
    //    must be a no-op even when vtcm_needs_release is set and vtcm_release would fail.
    reset_mocks(&ctx, &hs, &hq);
    ctx.main_stack = NULL;
    atomic_store(&ctx.preempt.vtcm_held, 1u);
    atomic_store(&ctx.vtcm_needs_release, true);
    g_release_rc = AEE_EFAILED;

    htp_vtcm_yield_impl(&ctx, true);
    assert(g_release_calls == 0);
    assert(g_park_calls == 0);
    assert(ctx.preempt.batch_err == 0u);
    assert(htp_vtcm_held(&ctx));

    // 2. Callback-fallback mode between ops (must_hold == false): still yields and records
    //    batch_err cleanly when vtcm_release fails (no park needed because batch_execute_op stops).
    htp_vtcm_yield_impl(&ctx, false);
    assert(g_release_calls == 1);
    assert(g_park_calls == 0);
    assert(ctx.preempt.batch_err == (uint32_t) AEE_EBADSTATE);
    assert(hq.hmx.fail_rc == (uint32_t) AEE_EBADSTATE);

    // 3. Dedicated-main mode (main_stack != NULL): in-op yield with release failure parks main.
    reset_mocks(&ctx, &hs, &hq);
    ctx.main_stack = (void *) (uintptr_t) 0x2000u;
    atomic_store(&ctx.preempt.vtcm_held, 1u);
    atomic_store(&ctx.vtcm_needs_release, true);
    g_release_rc = AEE_EFAILED;

    htp_vtcm_yield_impl(&ctx, true);
    assert(g_release_calls == 1);
    assert(g_park_calls == 1);
    assert(ctx.preempt.batch_err == (uint32_t) AEE_EBADSTATE);
}

static void test_b_r2_2_cpy_fence_vtcm_reacquire(void) {
    struct htp_context ctx;
    struct htp_preempt_handle_state hs;
    struct hmx_queue hq;
    struct htp_tensor fence_t = { .data = 0x4000u, .bi = 0 };
    struct htp_ops_context octx;

    // 1. After a yielding wait leaves VTCM unheld, pure HTP_OP_FENCE must NOT reacquire VTCM.
    reset_mocks(&ctx, &hs, &hq);
    atomic_store(&ctx.preempt.vtcm_held, 0u);
    memset(&octx, 0, sizeof(octx));
    octx.ctx          = &ctx;
    octx.op           = HTP_OP_FENCE;
    octx.status       = HTP_STATUS_OK;
    octx.op_params[0] = 7;
    octx.op_params[1] = 1;
    octx.src[0]       = &fence_t;
    assert(htp_batch_execute_op(&octx) == HTP_STATUS_OK);
    assert(g_reacquire_batch_calls == 0);
    assert(g_execute_calls == 1);
    assert(!htp_vtcm_held(&ctx));

    // 2. After a yielding wait leaves VTCM unheld, HTP_OP_CPY_FENCE MUST reacquire VTCM
    //    before execute_op() runs.
    reset_mocks(&ctx, &hs, &hq);
    atomic_store(&ctx.preempt.vtcm_held, 0u);
    memset(&octx, 0, sizeof(octx));
    octx.ctx          = &ctx;
    octx.op           = HTP_OP_CPY_FENCE;
    octx.status       = HTP_STATUS_OK;
    octx.op_params[0] = 11;
    octx.src[1]       = &fence_t;
    assert(htp_batch_execute_op(&octx) == HTP_STATUS_OK);
    assert(g_reacquire_batch_calls == 1);
    assert(g_execute_calls == 1);
    assert(htp_vtcm_held(&ctx));

    // 3. When VTCM reacquisition fails before HTP_OP_CPY_FENCE, execute_op() must be skipped
    //    and htp_batch_skip_op() must publish HTP_STATUS_INTERNAL_ERR on the copy fence.
    reset_mocks(&ctx, &hs, &hq);
    atomic_store(&ctx.preempt.vtcm_held, 0u);
    g_reacquire_batch_ok = false;
    memset(&octx, 0, sizeof(octx));
    octx.ctx          = &ctx;
    octx.op           = HTP_OP_CPY_FENCE;
    octx.status       = HTP_STATUS_OK;
    octx.op_params[0] = 19;
    octx.src[1]       = &fence_t;
    assert(htp_batch_execute_op(&octx) == HTP_STATUS_INTERNAL_ERR);
    assert(g_reacquire_batch_calls == 1);
    assert(g_execute_calls == 0);
    assert(g_fence_writes == 1);
    assert(g_last_fence_seq == 19u);
    assert(g_last_fence_status == HTP_STATUS_INTERNAL_ERR);
}

int main(void) {
    test_b_r2_1_callback_mode_yield();
    test_b_r2_2_cpy_fence_vtcm_reacquire();
    printf("preempt_yield_batch: PASS\n");
    return 0;
}
