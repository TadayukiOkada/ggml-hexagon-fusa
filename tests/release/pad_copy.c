// Check the v73 PAD copy with a simulated DMA queue. Use the actual tensor
// descriptor and check that a yield can replace the queue between transfers.
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdatomic.h>

#include "htp-ops.h"

#define DMA_MAX_NROWS       UINT16_MAX
#define DMA_MAX_2D_ROW_SIZE UINT16_MAX
#define DMA_MAX_2D_STRIDE   UINT16_MAX
#define MIN(x, y) ((x) < (y) ? (x) : (y))
#define HTP_PAD_KERNEL_HVX 0

typedef struct { uint32_t pending; } dma_queue;
struct htp_context {
    struct { unsigned count; } mdev;
    atomic_bool vtcm_needs_release;
    dma_queue * dma[1];
};
struct htp_ops_context {
    struct htp_context * ctx;
    struct htp_tensor * src[1];
    struct htp_tensor * dst;
    int32_t op_params[HTP_OP_MAX_PARAMS];
};
struct htp_pad_kernel_params { unsigned kernel_type; };

static struct htp_tensor src, dst;
static dma_queue queues[2];
static uint32_t rows, transfers, releases;

static void dma_cpy_push_2d_chunked(dma_queue * q, uint32_t d, uint32_t s, uint32_t ds, uint32_t ss,
                                    uint32_t width, uint32_t n) {
    assert(q == &queues[releases % 2] && !q->pending);
    assert(n && n <= DMA_MAX_NROWS && width && width <= DMA_MAX_2D_ROW_SIZE);
    assert(n * width <= (512u << 10) && n <= src.ne[2] - rows);
    assert(width == src.ne[0] * src.ne[1] * 2 && ds == width && ss == src.nb[2]);
    assert(s == src.data + rows * ss && d == dst.data + rows * ds);
    q->pending = n;
}

static void dma_queue_flush(dma_queue * q) {
    assert(q->pending);
    rows += q->pending;
    q->pending = 0;
    transfers++;
}

static void htp_vtcm_yield(struct htp_context * ctx) {
    assert(atomic_load(&ctx->vtcm_needs_release));
    assert(!ctx->dma[0]->pending && rows < src.ne[2]);
    ctx->dma[0] = &queues[++releases % 2];
}

#include "htp-v73-pad.h"

static struct htp_context ctx = { .mdev = {1}, .dma = {queues} };
static struct htp_ops_context op = { .ctx = &ctx, .src = {&src}, .dst = &dst };
static struct htp_pad_kernel_params params = {HTP_PAD_KERNEL_HVX};

static void layout(uint32_t width, uint32_t heads, uint32_t count, uint32_t pitch) {
    const uint32_t plane = 2 * width * heads;
    src = (struct htp_tensor) {
        .data = 128, .size = (count - 1) * pitch + plane, .type = HTP_TYPE_F16,
        .ne = {width, heads, count, 1}, .nb = {2, 2 * width, pitch, 0},
    };
    dst = src;
    dst.data += src.size;
    dst.nb[2] = plane;
    dst.size = count * plane;
}

static void check(uint32_t expected, bool request) {
    rows = transfers = releases = 0;
    ctx.dma[0] = queues;
    atomic_store(&ctx.vtcm_needs_release, request);
    assert(htp_v73_pad_copy(&op, &params) == (expected != 0));
    assert(!queues[0].pending && !queues[1].pending && transfers == expected);
    assert(rows == (expected ? src.ne[2] : 0));
    assert(releases == (request && expected ? expected - 1 : 0));
}

// Each rejection must leave the original PAD path free to process the whole tensor.
#define REJECT(field, value) do { uint32_t saved = (field); (field) = (value); check(0, true); (field) = saved; } while (0)

int main(void) {
    layout(64, 16, 1423, 6144);
    check(6, true);
    check(6, false);
    for (unsigned i = 0; i < 8; ++i) {
        op.op_params[i] = 1;
        check(0, true);
        op.op_params[i] = 0;
    }
    REJECT(params.kernel_type, 1);
    REJECT(ctx.mdev.count, 2);
    REJECT(src.type, HTP_TYPE_F32);
    REJECT(dst.type, HTP_TYPE_F32);
    REJECT(src.flags, HTP_TENSOR_TILED);
    REJECT(dst.flags, HTP_TENSOR_TILED);
    REJECT(src.size, src.size - 1);
    REJECT(dst.size, dst.size - 1);
    REJECT(src.nb[0], 4);
    REJECT(dst.nb[0], 4);
    REJECT(src.nb[1], 126);
    REJECT(dst.nb[1], 126);
    REJECT(src.nb[2], 2047);
    REJECT(dst.nb[2], 2049);
    REJECT(dst.ne[2], 1422);
    src.ne[3] = dst.ne[3] = 2;
    check(0, true);
    for (unsigned i = 0; i < 4; ++i) {
        layout(64, 16, 1423, 6144);
        src.ne[i] = dst.ne[i] = 0;
        check(0, true);
    }
    layout(64, 16, 1423, 6144);
    dst.data--;
    check(0, true);
    dst.data = src.data;
    check(0, true);
    dst.data = 128;
    src.data = dst.data + dst.size - 1;
    check(0, true);
    src.data = UINT64_MAX - 1;
    check(0, true);
    src.data = 128;
    dst.data = UINT32_MAX - 16;
    check(0, true);
    layout(64, 16, 256, 2048);
    check(1, true);
    layout(64, 16, 257, 2048);
    check(2, true);
    layout(1, 1, 65536, 2);
    check(2, true);
    layout(1, 1, 2, 65535);
    check(1, true);
    layout(1, 1, 2, 65536);
    check(0, true);
    layout(128, 256, 1, 65536);
    check(0, true);
    layout(1, 1, 1, 2);
    src.ne[2] = dst.ne[2] = UINT32_MAX;
    check(0, true);
    // The dense byte counts must not wrap back to a small valid pitch.
    layout(1, 1, 1, 2);
    src.ne[0] = dst.ne[0] = UINT32_C(0x80000001);
    check(0, true);
    layout(1, 1, 1, 2);
    src.ne[1] = dst.ne[1] = UINT32_C(0x80000001);
    check(0, true);
    return 0;
}
