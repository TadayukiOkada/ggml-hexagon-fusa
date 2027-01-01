// Run the DSP batch entry path with the queues suspended. Only the SDK, mapping
// and yield callbacks are replaced. In particular, use the real HMX error latch.
#include "htp/htp-fusa-preempt.h"
#include "htp/htp-preempt-hmx.h"
#include "htp/htp-ops.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); exit(1); } } while (0)

struct mock_queue {
    struct htp_preempt_hmx hmx;
};

struct htp_context {
    struct htp_preempt_rt preempt;
    struct mock_queue *   hmx_queue;
    int                   profiler;
    _Atomic bool          vtcm_needs_release;
    int                   acquire_rc, release_rc, yield_rc;
    unsigned              lookups, acquires, releases, maps, yields;
    bool                  map_fail;
};

static uint64_t HAP_perf_get_qtimer_count(void) {
    static uint64_t ticks;
    return ++ticks;
}

static int vtcm_acquire(struct htp_context * ctx) {
    ++ctx->acquires;
    if (!ctx->acquire_rc) {
        atomic_store(&ctx->preempt.vtcm_held, 1u);
    }
    return ctx->acquire_rc;
}

static int vtcm_release(struct htp_context * ctx) {
    ++ctx->releases;
    if (ctx->release_rc) {
        atomic_store(&ctx->preempt.fatal, 1u);
        atomic_store(&ctx->preempt.vtcm_uncertain, 1u);
        return ctx->release_rc;
    }
    atomic_store(&ctx->preempt.vtcm_held, 0u);
    atomic_store(&ctx->vtcm_needs_release, false);
    return AEE_SUCCESS;
}

static bool reuse_buf(struct htp_context * ctx, uint64_t * mask, struct htp_buf_desc * b) {
    ++ctx->lookups;
    (void) mask;
    b->base = (b->fd == 7 && b->flags == 0) ? 4096 : 0;
    return b->base != 0;
}

static bool prep_op_bufs(struct htp_context * ctx, struct htp_buf_desc * bufs, uint32_t count) {
    CHECK(!atomic_load(&ctx->preempt.vtcm_held));
    ++ctx->maps;
    for (uint32_t i = 0; i < count; ++i) {
        bufs[i].base = ctx->map_fail ? 0 : 8192;
    }
    return !ctx->map_fail;
}

static void htp_vtcm_yield_impl(struct htp_context * ctx, bool must_hold) {
    CHECK(!must_hold && atomic_load(&ctx->vtcm_needs_release));
    CHECK(atomic_load(&ctx->preempt.vtcm_held) && ctx->preempt.batch_err == 0);
    ++ctx->yields;
    if (ctx->yield_rc) {
        ctx->preempt.batch_err = ctx->yield_rc;
        htp_preempt_hmx_fail(&ctx->hmx_queue->hmx, ctx->yield_rc, HTP_PREEMPT_REASON_OK);
    }
}

#define FARF(...) ((void) 0)
#define HTP_YIELD_BETWEEN_OPS
#define __HVX_ARCH__ 73
#include "htp/htp-preempt-batch-start.h"

enum batch_case {
    HELD = 1, FORCED = 2, SESSION_FAILED = 4, EMPTY = 8, PARTIAL_MISS = 16,
    NEW_FD = 32, RELEASE_ERROR = 64, MAP_ERROR = 128, CALLBACK = 256, YIELD_ERROR = 512,
};

static void check_batch(unsigned flags, int acquire_rc, uint32_t expected_error) {
    const bool held    = flags & HELD;
    const bool forced  = flags & FORCED;
    const bool failed  = flags & SESSION_FAILED;
    const bool empty   = flags & EMPTY;
    const bool miss    = flags & PARTIAL_MISS;
    const bool changed = flags & NEW_FD;
    struct mock_queue queue = {0};
    struct htp_context ctx = {
        .hmx_queue  = &queue,
        .profiler   = 1,
        .acquire_rc = acquire_rc,
        .release_rc = flags & RELEASE_ERROR ? AEE_EFAILED : 0,
        .map_fail   = flags & MAP_ERROR,
        .yield_rc   = flags & YIELD_ERROR ? AEE_EBADSTATE : 0,
    };
    ctx.preempt.forced = forced;
    ctx.preempt.session_failed = failed;
    ctx.preempt.batch_err = 123;
    atomic_store(&ctx.preempt.vtcm_held, held);
    htp_preempt_hmx_fail(&queue.hmx, 123, HTP_PREEMPT_REASON_OK);

    const uint32_t n = empty ? 0 : 2;
    struct htp_buf_desc bufs[] = { { .fd = 7, .base = 33 }, { .fd = 7, .base = 44, .flags = miss } };
    struct htp_buf_desc original[2];
    memcpy(original, bufs, sizeof(bufs));
    uint64_t ticks = 0;
    const bool attempt = !held && !forced && !failed && !empty && !miss;
    const struct htp_batch_acquisition early = htp_batch_preacquire(&ctx, bufs, n, &ticks);
    CHECK(early.attempted == attempt && ctx.acquires == (unsigned) attempt);
    CHECK(memcmp(original, bufs, sizeof(bufs)) == 0);
    CHECK(ctx.maps == 0 && ctx.releases == 0);
    CHECK(ctx.lookups == (held || forced || failed || empty ? 0u : n));

    // The full sync may reveal a different fd. A callback may also arrive here.
    if (changed) {
        bufs[1].fd = 8;
    }
    if (flags & CALLBACK) {
        atomic_store(&ctx.vtcm_needs_release, true);
    }
    htp_batch_prep_bufs(&ctx, bufs, n);
    htp_batch_begin(&ctx, &ticks, early);

    CHECK(ticks == ctx.acquires && queue.hmx.measure);
    CHECK(ctx.preempt.batch_err == expected_error);
    CHECK(htp_preempt_hmx_get_error(&queue.hmx) == expected_error);
    if (attempt) {
        CHECK(ctx.yields == (unsigned) ((flags & CALLBACK) && !acquire_rc && !changed));
    }
    if (flags & RELEASE_ERROR) {
        CHECK(ctx.releases == 1 && !ctx.maps && ctx.preempt.unmapped_bufs == bufs);
        CHECK(atomic_load(&ctx.preempt.vtcm_uncertain) && ctx.acquires == 1);
    } else if (flags & MAP_ERROR) {
        CHECK(ctx.releases == 1 && ctx.maps == 1 && ctx.preempt.unmapped_bufs == bufs);
        CHECK(ctx.acquires == 1);
    } else if (changed) {
        CHECK(ctx.releases == 1 && ctx.maps == 1 && bufs[1].base == 8192);
        CHECK(ctx.acquires == 2);
    } else {
        CHECK(ctx.acquires == (unsigned) !failed);
        if (attempt && !acquire_rc) {
            CHECK(!ctx.releases && !ctx.maps && bufs[0].base == 4096 && bufs[1].base == 4096);
        }
    }
}

static void check_pending(bool held, bool stop, bool callback, bool release_error) {
    struct mock_queue queue = {0};
    struct htp_context ctx = { .hmx_queue = &queue, .release_rc = release_error ? AEE_EFAILED : 0 };
    struct htp_buf_desc buf = { .fd = 7 };
    uint64_t ticks = 0;
    atomic_store(&ctx.preempt.vtcm_held, held);
    const struct htp_batch_acquisition early = htp_batch_preacquire(&ctx, &buf, 1, &ticks);
    CHECK(early.attempted == !held);
    atomic_store(&ctx.preempt.stop_req, stop);
    atomic_store(&ctx.vtcm_needs_release, callback);
    htp_batch_prep_bufs(&ctx, &buf, 1);
    htp_batch_begin(&ctx, &ticks, early);

    const uint32_t err = release_error ? AEE_EBADSTATE : stop ? AEE_EINTERRUPTED : 0;
    CHECK(ctx.preempt.batch_err == err && htp_preempt_hmx_get_error(&queue.hmx) == err);
    CHECK(ctx.acquires == 1 && ctx.releases == (unsigned) stop);
    CHECK(ctx.yields == (unsigned) (callback && !stop));
    CHECK(htp_vtcm_held(&ctx) == (!stop || release_error));
    CHECK(atomic_load(&ctx.preempt.vtcm_uncertain) == (unsigned) release_error);
}

void test_preempt_batch_start(void) {
    for (int held = 0; held <= 1; ++held) {
        check_pending(held, false, true, false);
        check_pending(held, true, false, false);
        check_pending(held, true, true, false);
        check_pending(held, true, true, true);
    }
    // All combinations of held, forced, failed, empty and partial mapping.
    for (unsigned mode = 0; mode < NEW_FD; ++mode) {
        check_batch(mode, AEE_SUCCESS, mode & SESSION_FAILED ? AEE_EBADSTATE : AEE_SUCCESS);
    }
    check_batch(NEW_FD, AEE_SUCCESS, AEE_SUCCESS);
    check_batch(NEW_FD | RELEASE_ERROR, AEE_SUCCESS, AEE_EBADSTATE);
    check_batch(NEW_FD | MAP_ERROR, AEE_SUCCESS, AEE_ENOMEMORY);
    check_batch(CALLBACK, AEE_SUCCESS, AEE_SUCCESS);
    check_batch(CALLBACK | YIELD_ERROR, AEE_SUCCESS, AEE_EBADSTATE);
    check_batch(CALLBACK, AEE_EEXPIRED, AEE_EEXPIRED);
    check_batch(CALLBACK, AEE_EINTERRUPTED, AEE_EINTERRUPTED);
    check_batch(CALLBACK, AEE_EBADSTATE, AEE_EBADSTATE);
}
