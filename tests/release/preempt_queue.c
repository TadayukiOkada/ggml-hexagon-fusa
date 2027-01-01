// The SDK and actual work are mocked. Keep the DSP state, stats and park handshake.
#include "htp/htp-fusa-preempt.h"
#include <assert.h>

#define FARF(...) ((void) 0)
#define HTP_DIAG_IDLE 1
#define HTP_BATCH_PEEK_US 50000
#define HTP_BATCH_ERR_SLEEP_US 1000
// Distinct mock values for codes missing from the native stubs.
#define QURT_ETIMEDOUT 900
#define AEE_EBADITEM 901

struct htp_context {
    struct htp_preempt_rt preempt;
    _Atomic bool killed;
    struct { unsigned phase, peek_errors, peek_err, main_exits; } diag;
    int dsp_queue;
};

static int sequence[2048];
static unsigned pos, length, processed, answered;

static int dspqueue_peek(int q, uint32_t * flags, uint32_t * nb, uint32_t * size, int timeout) {
    assert(pos < length);
    return sequence[pos++];
}

static uint32_t get_tid(void * p) { return 1; }
static void permit_exit(void * p, uint32_t us) {
    struct htp_context * ctx = p;
    assert(atomic_load(&ctx->preempt.main_parked) == 1);
    atomic_store(&ctx->preempt.main_allow_exit, 1);
}
static struct htp_preempt_rt_ops htp_make_rt_ops(struct htp_context * ctx) {
    return (struct htp_preempt_rt_ops) { .get_tid = get_tid, .sleep_us = permit_exit, .opaque = ctx };
}
static void diag_phase(struct htp_context * ctx, int phase) { ctx->diag.phase = phase; }
static void qurt_sleep(unsigned delay) {}
static void process_ops(struct htp_context * ctx) { ++processed; ctx->killed = true; }
static void htp_batch_answer_pending(struct htp_context * ctx) { ++answered; ctx->killed = true; }

#include "preempt_queue.inc"

static void check_peek(int err, unsigned count, int gap, bool fatal, bool dead) {
    struct htp_preempt_handle_state hs;
    htp_preempt_handle_init(&hs);
    struct htp_context ctx = { .preempt.hstate = &hs };
    pos = length = processed = answered = 0;
    for (unsigned i = 0; i < count; ++i) {
        if (gap && i) sequence[length++] = gap;
        sequence[length++] = err;
    }
    // A recoverable queue can still answer the pending request with failure.
    sequence[length++] = dead ? AEE_EBADSTATE : AEE_SUCCESS;
    htp_main_thread(&ctx);
    assert(pos == length && ctx.diag.main_exits == 1 && ctx.diag.peek_errors == count);
    assert(processed == !fatal && answered == (fatal && !dead));
    assert(atomic_load(&ctx.preempt.fatal) == (unsigned) fatal);
    uint32_t stats[HTP_PREEMPT_STATS_WORDS];
    assert(htp_preempt_handle_fill_stats(&hs, NULL, HTP_PREEMPT_SERIES_FUSA, 0, HTP_PREEMPT_PROTO_VERSION,
                                         stats, HTP_PREEMPT_STATS_WORDS) == AEE_SUCCESS);
    assert(stats[HTP_PREEMPT_STAT_QUEUE_ERRORS] == count + dead);
    assert(!!(stats[HTP_PREEMPT_STAT_STATE_FLAGS] & HTP_PREEMPT_FLAG_FATAL) == fatal);
    assert(stats[HTP_PREEMPT_STAT_FIRST_ERROR_CODE] == (fatal ? (uint32_t) err : 0));
    assert(stats[HTP_PREEMPT_STAT_FIRST_ERROR_STAGE] == (fatal ? HTP_PREEMPT_STAGE_QUEUE : 0));
    if (fatal) assert(stats[HTP_PREEMPT_STAT_REASON] == HTP_PREEMPT_REASON_PEEK_FAILED);
}

int main(void) {
    check_peek(0, 0, 0, false, false);
    check_peek(AEE_EBADSTATE, 1, 0, true, false);
    check_peek(AEE_EBADITEM, 1, 0, true, true);
    check_peek(AEE_EBADPARM, 1, 0, true, false);
    check_peek(AEE_EFAILED, 1000, 0, false, false);
    check_peek(AEE_EFAILED, 1001, 0, true, false);
    check_peek(AEE_EFAILED, 1001, AEE_EEXPIRED, false, false);
    check_peek(AEE_EFAILED, 1001, AEE_EWOULDBLOCK, false, false);
    check_peek(AEE_EFAILED, 1001, QURT_ETIMEDOUT, false, false);
}
