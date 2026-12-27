// Host checks of the release clock and the DMA windows handed to the SCALE worker.
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stddef.h>
#include "htp-fusa-request.h"
#include "htp-fusa-unary.h"

typedef uint64_t dma_addr_t;
struct htp_context { void * hvx_queue; unsigned * dma_proxy; atomic_bool vtcm_needs_release; };
struct htp_ops_context { struct htp_context * ctx; };
struct htp_unary_kernel_params { uint32_t tiles_per_row; };
struct htp_unary_context {
    struct htp_ops_context * octx;
    const struct htp_unary_kernel_params * kparams;
    dma_addr_t data_src0, data_dst;
    uint32_t src0_nrows, src0_nrows_per_hvx, nc, col_tile, row_start;
    uint8_t * vtcm_src0, * vtcm_dst;
    size_t vtcm_src0_size_per_hvx, vtcm_dst_size_per_hvx;
};
#define MIN(x,y) ((x) < (y) ? (x) : (y))
typedef struct { unsigned int index; } htp_thread_t;
static void unary_thread_tiled(const htp_thread_t *, unsigned, unsigned, void *);
static unsigned yields, windows;
static void work_queue_run(void * q, void (*fn)(const htp_thread_t *, unsigned, unsigned, void *),
                           void * data, unsigned n) {
    (void) q;
    for (unsigned i = 0; i < n; ++i) {
        htp_thread_t th = {i};
        fn(&th, n, i, data);
    }
    windows++;
}
static void htp_vtcm_yield(struct htp_context * ctx) {
    assert(atomic_load(&ctx->vtcm_needs_release));
    assert(!ctx->dma_proxy || !*ctx->dma_proxy);
    yields++;
}
#include "htp-fusa-scale.h"

static uint32_t visited[9], width, stride, max_columns = HTP_SCALE_ROUND_ELEMS;
static uint8_t in[4*128], out[4*256];
static void unary_thread_tiled(const htp_thread_t * th, unsigned n, unsigned i, void * data) {
    struct htp_unary_context * u = data;
    assert(u->src0_nrows_per_hvx == 1 && u->src0_nrows <= n);
    assert(u->nc && u->nc <= max_columns && u->col_tile && u->col_tile <= HTP_SCALE_ROUND_ELEMS);
    assert(u->kparams->tiles_per_row == (u->nc - 1) / u->col_tile + 1);
    if (i < u->src0_nrows) {
        if (n == 1) {
            assert(u->vtcm_src0 == in + 128 * th->index);
            assert(u->vtcm_dst == out + 256 * th->index);
            assert((u->data_src0 % 128) == 0 && (u->data_dst % 128) == 0);
        }
        uint32_t r = u->row_start + i;
        assert(r >= 2 && r < 9);
        assert(u->data_src0 == UINT64_C(0x100000000) + visited[r] * stride);
        assert(u->data_dst == 128 + visited[r] * stride);
        visited[r] += u->nc;
        assert(visited[r] <= width);
    }
}

static void test_unary_rounds(void) {
    const size_t regular = 32u << 20;
    const size_t gelu = htp_fusa_unary_round_bytes(73, HTP_OP_UNARY_GELU_ERF, true, true);
    assert(gelu == 512u << 10);
    assert(gelu / (1024 * sizeof(uint16_t)) == 256);
    assert(htp_fusa_unary_round_bytes(73, HTP_OP_UNARY_GELU, true, true) == regular);
    assert(htp_fusa_unary_round_bytes(73, HTP_OP_UNARY_GELU_ERF, true, false) == regular);
    assert(htp_fusa_unary_round_bytes(73, HTP_OP_UNARY_GELU_ERF, false, true) == regular);
    assert(htp_fusa_unary_round_bytes(73, HTP_OP_UNARY_GELU_ERF, false, false) == regular);
    const uint32_t others[] = { 68, 75, 79, 81, 85 };
    for (size_t i = 0; i < sizeof(others) / sizeof(others[0]); ++i) {
        assert(htp_fusa_unary_round_bytes(others[i], HTP_OP_UNARY_GELU_ERF, true, true) == regular);
    }
}

#ifdef HTP_YIELD_IN_OPS
#define __HVX_ARCH__ 73
static void dma_proxy_pop(unsigned * pending) {
    assert(*pending == 1);
    --*pending;
}
typedef struct { unsigned pending; } dma_queue;
static void dma_queue_pop(dma_queue * q) {
    assert(q->pending);
    --q->pending;
}
#include "htp-fusa-w8a8.h"

static void check_act_stop(void) {
    // No lookahead, or one prefetched step with one or two streams.
    for (unsigned n = 0; n <= 2; ++n) {
        dma_queue q = { .pending = n };
        atomic_bool request = false;
        assert(!htp_fusa_stop_q8_act(&request, &q, n));
        assert(q.pending == n);
        atomic_store(&request, true);
        assert(!htp_fusa_stop_q8_act(NULL, &q, n));
        assert(q.pending == n);
        assert(htp_fusa_stop_q8_act(&request, &q, n));
        assert(!q.pending && atomic_load(&request));
    }
}

static void check_act_retry(void) {
    for (unsigned preissued = 0; preissued < 2; ++preissued) {
        unsigned pending = preissued;
        struct htp_context ctx = {.dma_proxy = &pending, .vtcm_needs_release = false};
        bool retry = true;
        yields = 0;
        assert(!htp_fusa_yield_q8_act(&ctx, &retry, preissued));
        assert(retry && pending == preissued && !yields);
        atomic_store(&ctx.vtcm_needs_release, true);
        assert(htp_fusa_yield_q8_act(&ctx, &retry, preissued));
        assert(!retry && !pending && yields == 1);

        // A second request must allow the first chunk to make progress.
        pending = preissued;
        assert(!htp_fusa_yield_q8_act(&ctx, &retry, preissued));
        assert(pending == preissued && yields == 1);
    }
}
#endif

int main(void) {
#ifdef HTP_YIELD_IN_OPS
    check_act_stop();
    check_act_retry();
#endif
    test_unary_rounds();
    const uint32_t limit = HTP_SCALE_ROUND_ELEMS;
    assert(!htp_fusa_parallel_scale(73, 1, limit));
    assert(!htp_fusa_parallel_scale(73, 2, limit + 1));
    assert(!htp_fusa_parallel_scale(79, 1, limit + 1));
#ifdef HTP_YIELD_IN_OPS
    assert(htp_fusa_parallel_scale(73, 1, limit + 1));
#else
    assert(!htp_fusa_parallel_scale(73, 1, limit + 1));
#endif

    _Atomic uint64_t slot = 0;
    htp_request_arm(&slot, 1);
    uint64_t before = atomic_load(&slot);
    htp_request_record(&slot, before, 0);
    assert((slot & HTP_REQUEST_PENDING) && !htp_request_age(slot, 0) && htp_request_age(slot, 1) == 1);
    htp_request_record(&slot, atomic_load(&slot), 17);
    assert(htp_request_age(atomic_exchange(&slot, 0), 21) == 21);
    htp_request_record(&slot, before, 13);
    assert(!slot);
    htp_request_arm(&slot, 2);
    htp_request_record(&slot, before, 13);
    assert(!(slot & HTP_REQUEST_PENDING));
    htp_request_record(&slot, atomic_load(&slot), UINT32_MAX - 1);
    assert(htp_request_age(slot, 3) == 5);

    struct htp_context ctx = {.vtcm_needs_release = true};
    struct htp_ops_context o = {&ctx};
    struct htp_unary_kernel_params kp = {0};
    const uint32_t tiles[] = {0, 32768, 40960, 524288};
    const uint32_t widths[] = {limit + 1, 4 * limit - 1, 4 * limit, 4 * limit + 1,
                               1048576, 1048577, 2097151, 2097152, 2097153, 4194321};
    for (stride = 2; stride <= 4; stride += 2) {
        for (unsigned w = 0; w < sizeof(widths) / sizeof(widths[0]); ++w) {
            width = widths[w];
            for (unsigned t = 0; t < sizeof(tiles) / sizeof(tiles[0]); ++t) {
                for (unsigned i = 0; i < 9; ++i) visited[i] = 0;
                struct htp_unary_context u = { &o, &kp, UINT64_C(0x100000000), 128, 7, 0, width, tiles[t], 2,
                                               in, out, 128, 256 };
                yields = windows = 0;
                htp_fusa_scale_wide(&u, 4, stride, htp_fusa_scale_round(4, false, stride == 2));
                for (unsigned i = 2; i < 9; ++i) assert(visited[i] == width);
                assert(windows == 2 * (1 + (width - 1) / limit) && yields + 1 == windows);
                for (unsigned workers = 1; workers <= 4; ++workers) {
                    for (unsigned scalar_f16 = 0; scalar_f16 <= (stride == 2); ++scalar_f16) {
                        u = (struct htp_unary_context) { &o, &kp, UINT64_C(0x100000000), 128, 1, 0, width, tiles[t], 2,
                                                         in, out, 128, 256 };
                        visited[2] = windows = yields = 0;
                        htp_fusa_scale_wide(&u, workers, stride, htp_fusa_scale_round(workers, workers > 1, scalar_f16));
                        const unsigned round = scalar_f16 ? limit : workers * limit;
                        assert(visited[2] == width);
                        assert(windows == 1 + (width - 1) / round);
                        assert(yields + 1 == windows && u.kparams == &kp);
                    }
                }
            }
        }
    }

    stride = sizeof(float);
    max_columns = HTP_SCALE_VECTOR_ROUND_ELEMS;
    for (unsigned workers = 1; workers <= 4; ++workers) {
        for (width = max_columns - 1; width <= max_columns + 1; ++width) {
            for (unsigned i = 0; i < 9; ++i) visited[i] = 0;
            struct htp_unary_context u = { &o, &kp, UINT64_C(0x100000000), 128, 7, 0, width, 32768, 2,
                                           in, out, 128, 256 };
            yields = windows = 0;
            htp_fusa_scale_wide(&u, workers, stride, max_columns);
            for (unsigned i = 2; i < 9; ++i) assert(visited[i] == width);
            assert(windows == (1 + 6 / workers) * (1 + (width - 1) / max_columns));
            assert(yields + 1 == windows && u.kparams == &kp);
        }
    }
}
