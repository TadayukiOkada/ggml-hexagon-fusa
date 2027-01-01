// Keep the DSP main loop, poll, drain, stats and park handshake. Script the SDK
// queue calls separately: a successful peek need not imply a successful read.
#include "htp/htp-fusa-preempt.h"
#include <assert.h>

#define FARF(...) ((void) 0)
#define HTP_DIAG_IDLE 1
#define HTP_DIAG_POLL 2
#define HTP_BATCH_PEEK_US 50000
#define HTP_BATCH_ERR_SLEEP_US 1000
#define HTP_YIELD_BETWEEN_OPS 1
#define QURT_ETIMEDOUT 900
#define AEE_EBADITEM 901

typedef int dspqueue_t;
struct dspqueue_buffer { int unused; };
struct htp_opbatch_req { int unused; };
struct htp_context {
    struct htp_preempt_rt preempt;
    _Atomic bool killed, vtcm_needs_release;
    struct { unsigned phase, peek_errors, peek_err, read_errors, read_err, main_exits; } diag;
    dspqueue_t dsp_queue;
};
struct htp_handle { struct htp_context * ctx; };

enum call { PEEK, READ };
static struct { enum call call; int rc; } script[4096];
static unsigned pos, length, processed, answered, retries, stop_at;
static struct htp_context ctx;
static struct htp_preempt_handle_state hs;
static bool held;

static void start(void) {
    memset(&ctx, 0, sizeof(ctx));
    htp_preempt_handle_init(&hs);
    ctx.preempt.hstate = &hs;
    pos = length = processed = answered = retries = stop_at = 0;
    held = false;
}
static void push(enum call call, int rc) {
    assert(length < sizeof(script) / sizeof(script[0]));
    script[length].call = call;
    script[length++].rc = rc;
}
static int next(enum call call) {
    assert(pos < length && script[pos].call == call);
    return script[pos++].rc;
}
static int dspqueue_peek(int q, uint32_t * flags, uint32_t * nb, uint32_t * size, int timeout) {
    return next(PEEK);
}
static int dspqueue_read_noblock(int q, uint32_t * flags, uint32_t n, uint32_t * nb,
                                 struct dspqueue_buffer * b, uint32_t size, uint32_t * len, uint8_t * out) {
    return next(READ);
}
static uint32_t get_tid(void * p) { return 1; }
static void permit_exit(void * p, uint32_t us) {
    assert(atomic_load(&ctx.preempt.main_parked) == 1);
    atomic_store(&ctx.preempt.main_allow_exit, 1);
}
static struct htp_preempt_rt_ops htp_make_rt_ops(struct htp_context * c) {
    return (struct htp_preempt_rt_ops) { .get_tid = get_tid, .sleep_us = permit_exit, .opaque = c };
}
static void diag_phase(struct htp_context * c, int phase) { c->diag.phase = phase; }
static void qurt_sleep(unsigned delay) {
    assert(!held);
    if (delay == HTP_BATCH_ERR_SLEEP_US && ++retries == stop_at) {
        atomic_store(&ctx.preempt.stop_req, 1);
    }
}
static void htp_batch_poll_begin(struct htp_context * c) {}
static void htp_batch_bad_request(struct htp_context * c) { assert(0); }
static int vtcm_release(struct htp_context * c) { held = false; return 0; }
static void process_opbatch(struct htp_context * c, const struct htp_opbatch_req * r, const struct dspqueue_buffer * b) {
    if (atomic_load(&c->preempt.fatal)) {
        ++answered;
    } else {
        ++processed;
        held = true;
    }
    if (pos == length) atomic_store(&c->killed, true);
}

#include "preempt_queue.inc"

static void read_packet(int rc) {
    push(PEEK, 0);
    push(READ, rc);
}
static void check(unsigned errors, unsigned sleeps, unsigned good, unsigned failed, int first, unsigned reason) {
    htp_main_thread(&ctx);
    assert(pos == length && ctx.diag.main_exits == 1 && !held);
    assert(ctx.diag.peek_errors + ctx.diag.read_errors == errors);
    assert(processed == good && answered == failed && retries == sleeps);
    assert(atomic_load(&ctx.preempt.fatal) == (unsigned) (first != 0));
    uint32_t stats[HTP_PREEMPT_STATS_WORDS];
    assert(htp_preempt_handle_fill_stats(&hs, NULL, HTP_PREEMPT_SERIES_FUSA, 0, HTP_PREEMPT_PROTO_VERSION,
                                         stats, HTP_PREEMPT_STATS_WORDS) == AEE_SUCCESS);
    assert(stats[HTP_PREEMPT_STAT_QUEUE_ERRORS] == errors);
    assert(!!(stats[HTP_PREEMPT_STAT_STATE_FLAGS] & HTP_PREEMPT_FLAG_FATAL) == (first != 0));
    assert(stats[HTP_PREEMPT_STAT_FIRST_ERROR_CODE] == (uint32_t) first);
    assert(stats[HTP_PREEMPT_STAT_FIRST_ERROR_STAGE] == (first ? HTP_PREEMPT_STAGE_QUEUE : 0));
    if (first) assert(stats[HTP_PREEMPT_STAT_REASON] == reason);
}

int main(void) {
    const unsigned peek = HTP_PREEMPT_REASON_PEEK_FAILED, read = HTP_PREEMPT_REASON_READ_FAILED;
    start();
    read_packet(0);
    check(0, 0, 1, 0, 0, 0);
    const int permanent[] = { AEE_EBADSTATE, AEE_EBADITEM, AEE_EBADPARM };
    for (unsigned i = 0; i < 3; ++i) {
        start();
        push(PEEK, permanent[i]);
        read_packet(0);
        check(1, 0, 0, 1, permanent[i], peek);
        start();
        read_packet(permanent[i]);
        read_packet(AEE_EFAILED);
        read_packet(AEE_EBADSTATE);
        check(3, 1, 0, 0, permanent[i], read);
    }
    start();
    push(PEEK, AEE_EBADITEM);
    push(PEEK, AEE_EBADSTATE);
    check(2, 0, 0, 0, AEE_EBADITEM, peek);

    for (int is_read = 0; is_read <= 1; ++is_read) {
        start();
        for (int i = 0; i < 1000; ++i) {
            if (is_read) read_packet(AEE_EFAILED);
            else push(PEEK, AEE_EFAILED);
        }
        read_packet(0);
        check(1000, 1000, 1, 0, 0, 0);

        start();
        for (int i = 0; i < 1001 + 17; ++i) {
            if (is_read) read_packet(AEE_EFAILED);
            else push(PEEK, AEE_EFAILED);
        }
        check(1018, 1016, 0, 0, AEE_EFAILED, is_read ? read : peek);
    }
    const int timeouts[] = { AEE_EEXPIRED, AEE_EWOULDBLOCK, QURT_ETIMEDOUT };
    for (int i = 0; i < 3; ++i) {
        start();
        for (int n = 0; n < 1000; ++n) read_packet(AEE_EFAILED);
        push(PEEK, timeouts[i]);
        push(PEEK, AEE_EFAILED);
        read_packet(0);
        check(1001, 1001, 1, 0, 0, 0);
    }
    start();
    for (int i = 0; i < 1000; ++i) push(PEEK, AEE_EFAILED);
    read_packet(AEE_EFAILED); // Peek succeeded but read did not. Switch to drain.
    for (int i = 0; i < 16; ++i) read_packet(AEE_EFAILED);
    read_packet(0);
    check(1017, 1016, 0, 1, AEE_EFAILED, read);

    start();
    for (int i = 0; i < 1000; ++i) push(PEEK, AEE_EFAILED);
    read_packet(0);
    push(READ, AEE_EFAILED); // The preceding successful read resets the streak.
    read_packet(0);
    check(1001, 1001, 2, 0, 0, 0);

    start();
    push(PEEK, AEE_EBADSTATE);
    read_packet(AEE_EFAILED);
    stop_at = 1;
    check(2, 1, 0, 0, AEE_EBADSTATE, peek);

    start();
    read_packet(AEE_EFAILED);
    stop_at = 1;
    check(1, 1, 0, 0, 0, 0);

    start();
    struct htp_handle handle = { .ctx = &ctx };
    push(READ, AEE_EFAILED);
    htp_packet_callback(0, 0, &handle);
    assert(pos == length && ctx.preempt.queue_failures == 1 && retries == 1);

    start();
    push(READ, AEE_EBADPARM);
    push(READ, AEE_EBADSTATE);
    htp_packet_callback(0, 0, &handle);
    assert(pos == length && ctx.diag.read_errors == 2 && !answered && !retries);
    push(READ, 0);
    htp_packet_callback(0, 0, &handle);
    assert(pos == length && !processed && answered == 1 && atomic_load(&ctx.preempt.fatal));
}
