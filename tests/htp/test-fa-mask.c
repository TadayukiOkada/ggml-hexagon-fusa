// v73 ISA checks for row shifts, masked tails and overflow in Flash Attention.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <qurt_hvx.h>
#include <qurt_memory.h>
#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "htp-ctx.h"
#include "htp-tensor.h"
#include "hvx-utils.h"
#include "hvx-reduce.h"
#include "hvx-fa-kernels.h"

static unsigned scans;
static unsigned invalidations;
static size_t invalidated_size;
static uintptr_t invalidated_addr;
static int bad_cache_op;
static atomic_bool * request_after_scan;
static unsigned flushes, yields;
static size_t largest_span;
#define qurt_mem_cache_clean(addr, bytes, action, cache) do { \
    if ((action) != QURT_MEM_CACHE_INVALIDATE || (cache) != QURT_MEM_DCACHE) bad_cache_op = 1; \
    invalidated_addr = (addr); \
    invalidations++; invalidated_size = (bytes); \
    if (largest_span < invalidated_size) largest_span = invalidated_size; \
} while (0)
#define work_queue_run(q, fn, arg, n) do { \
    scans++; for (unsigned t = 0; t < (n); ++t) fn(NULL, n, t, arg); \
    if (request_after_scan) atomic_store(request_after_scan, true); \
} while (0)
#define dma_queue_flush(q) (++flushes)
#define htp_vtcm_yield(c) do { \
    if (++yields != flushes) bad_cache_op = 1; \
    atomic_store(&(c)->vtcm_needs_release, false); \
} while (0)
// Only normal DDR rows are used here.
#define dma_queue_push(...) ((void)0)
#define dma_queue_pop(q) ((struct { void * dst; }){NULL})
static unsigned allocations;
#define malloc(bytes) (++allocations, malloc(bytes))
#include "htp-fa-mask.h"
#undef malloc
#include "htp-v73-fa-zero.h"

static struct htp_context ctx;
static __fp16 mask[4][192] __attribute__((aligned(128)));
static float expected[4];

static int verify(struct htp_ops_context * o) {
    for (int r = 0; r < 4; ++r) {
        float shift = o->fa_shifts ? htp_fa_shift(o, r, 0, 0) : 0;
        if (shift != expected[r]) return 10 + r;
        for (int i = 0; i < 129; i += 64) {
            HVX_Vector raw = hvx_vmem(mask[r] + i);
            const HVX_Vector zero = Q6_V_vzero();
            const HVX_VectorPair zpair = htp_fa_zero_pair();
            const HVX_VectorPair m = htp_fa_mask_f32(raw, shift, false, zpair, false, zero);
            const HVX_VectorPair alibi = htp_fa_mask_f32(raw, shift, false, zpair, true, hvx_vec_splat_f16(0.917004f));
            uint16_t bits[64] __attribute__((aligned(128)));
            hvx_vmem(bits) = htp_fa_add_score_f32(zero, m, true);
            for (int j = 0; j < 64 && i + j < 129; ++j) if ((bits[j] & 0x7c00) == 0x7c00) return 20;
            hvx_vmem(bits) = htp_fa_add_score_f32(zero, alibi, true);
            for (int j = 0; j < 64 && i + j < 129; ++j) if ((bits[j] & 0x7c00) == 0x7c00) return 21;
            float delta[64] __attribute__((aligned(128)));
            hvx_vmem(delta) = Q6_V_lo_W(m);
            hvx_vmem(delta + 32) = Q6_V_hi_W(m);
            #pragma clang loop vectorize(disable)
            for (int j = 0; j < 64 && i + j < 129; ++j) {
                const float orig = (float) mask[r][i+j], want = orig - shift;
                if (orig == -INFINITY) {
                    if (!isfinite(delta[j])) return 22;
                } else if (!(fabsf(delta[j] - want) <= (want ? 2.4e-7f * (fabsf(orig) + fabsf(shift)) : 0.f))) { // QF32 rounding
                    printf("FAIL row=%d k=%d mask=%g shift=%g delta=%g expected=%g\n",
                           r, i+j, (double) orig, (double) shift, (double) delta[j], (double) want);
                    return 23;
                }
            }
        }
    }
    return HTP_STATUS_OK;
}

// Model the binary classification supplied by the HMX tile scan. Verify
// global row lookups and make sure offsets never carry over to a binary block.
static int verify_blocks(struct htp_ops_context * o) {
    if (!o->fa_pending || o->fa_shifts) return 30;
    const unsigned before = scans, clean = invalidations;
    htp_fa_prepare_block(o, 0, 2, true, NULL);
    if (o->fa_shifts || invalidations != clean || scans != before) return 31;
    htp_fa_prepare_block(o, 2, 2, false, NULL);
    if (!o->fa_shifts || invalidations != clean + 1 || scans != before + 1 ||
        invalidated_addr != (uintptr_t) mask[2] || invalidated_size != sizeof(mask[0]) + 129 * sizeof(__fp16)) return 32;
    for (int i = 2; i < 4; ++i) {
        if (htp_fa_shift(o, i, 0, 0) != expected[i]) return 33;
    }
    htp_fa_prepare_block(o, 0, 2, true, NULL);
    if (o->fa_shifts || scans != before + 1 || invalidations != clean + 1) return 34;
    return HTP_STATUS_OK;
}

#if __HVX_ARCH__ == 73
// Exercise the real slot allocator, including an overwrite of the same
// address, insufficient space, and eviction by a different mask.
static uint8_t cache[384] __attribute__((aligned(128)));
static struct htp_v73_fa_cmask_slot * get_slot(unsigned qb, uint32_t addr) {
    size_t active_off, tile_off;
    uint32_t rt;
    struct htp_v73_fa_cmask_slot * slot = htp_v73_fa_cmask_slot_get(
        &ctx, addr, sizeof(mask[0]), 4, 129, 2, 128, 4, 2, qb, &active_off, &tile_off, &rt);
    if (slot && !slot->scanned) {
        uint16_t active[] = {0};
        uint32_t tiles[1][FA_MAX_ROW_TILES] = {{1}};
        htp_v73_fa_cmask_save(slot, active_off, tile_off, rt, 1, 1, false, active, tiles);
    }
    return slot;
}

static int verify_cache(struct htp_ops_context * o) {
    ctx.fa_mask_n = 0;
    ctx.fa_mask_flags = cache;
    ctx.fa_mask_flags_size = sizeof(cache);
    const uint32_t addr = (uintptr_t) mask;
    const unsigned before = scans, clean = invalidations;
    for (int r = 0; r < 2; ++r) mask[r][0] = -1.f;
    for (int pass = 0; pass < 3; ++pass) {
        struct htp_v73_fa_cmask_slot * a = get_slot(0, addr), * b = get_slot(1, addr);
        if (!a || !b) return 50;
        htp_fa_prepare_block(o, 0, 2, false, a);
        if (o->fa_shifts || a->shift_off != UINT32_MAX) return 51;
        memset(o->fa_pending->shifts, 0, 2 * sizeof(float));
#ifdef HTP_YIELD_IN_OPS
        if (pass == 1) atomic_store(&ctx.vtcm_needs_release, true);
        if (htp_fa_prepare_block(o, 2, 2, false, b) != (pass == 1)) return 61;
#else
        if (htp_fa_prepare_block(o, 2, 2, false, b)) return 61;
#endif
        if (!o->fa_shifts || htp_fa_shift(o, 2, 0, 0) != expected[2] ||
            htp_fa_shift(o, 3, 0, 0) != expected[3]) return 52;
        if (scans != before + 2 || invalidations != clean + 2 || ctx.fa_mask[0].bytes != 256) return 53;
    }
    // Simulate the batch/overlap reset in main.c. Both slots exchange roles.
    ctx.fa_mask_n = 0;
    for (int i = 0; i < 129; ++i) mask[0][i] = -7000.f;
    for (int i = 0; i < 129; ++i) mask[2][i] = mask[3][i] = -1.f;
    htp_fa_prepare_block(o, 0, 2, false, get_slot(0, addr));
    if (!o->fa_shifts || htp_fa_shift(o, 0, 0, 0) != -7000.f) return 54;
    htp_fa_prepare_block(o, 2, 2, false, get_slot(1, addr));
    if (o->fa_shifts || scans != before + 4) return 55;
    // Fill the remaining space and wrap. Neither slot may inherit stale shifts.
    if (!get_slot(0, addr + 4096) || ctx.fa_mask_n != 2) return 56;
    struct htp_v73_fa_cmask_slot * c = get_slot(0, addr + 8192);
    if (!c || c->shift_off || ctx.fa_mask_n != 1) return 57;
    // An older slot must not grow into a newer entry even if the arena has room.
    struct htp_v73_fa_cmask_slot * newer = get_slot(0, addr);
    if (!newer || ctx.fa_mask_n != 2) return 62;
    htp_v73_fa_cache_shifts(&ctx, c, expected, 2);
    if (c->shift_off || !newer->scanned || ctx.fa_mask[1].bytes != 128) return 63;
    ctx.fa_mask_n = 0;
    ctx.fa_mask_flags_size = 128;
    for (int i = 0; i < 2; ++i) {
        c = get_slot(0, addr);
        if (!c) return 58;
        htp_fa_prepare_block(o, 0, 2, false, c);
        if (c->shift_off || !o->fa_shifts || htp_fa_shift(o, 0, 0, 0) != -7000.f) return 59;
    }
    if (scans != before + 6 || invalidations != clean + 6) return 60;
#ifdef HTP_YIELD_IN_OPS
    if (yields != 1 || flushes != 1) return 64;
#endif
    ctx.fa_mask_n = 0;
    ctx.fa_mask_flags = NULL;
    return HTP_STATUS_OK;
}

// Force both limits and change the working set between evictions.
static int verify_reclaim(void) {
    static uint8_t arena[128 * (HTP_FA_MASK_CACHE + 2)] __attribute__((aligned(128)));
    const uint32_t addr = (uintptr_t) mask;
    ctx.fa_mask_n = 0;
    ctx.fa_mask_flags = arena;
    ctx.fa_mask_flags_size = 5 * 128;
    struct htp_v73_fa_cmask_slot * first = get_slot(0, addr);
    if (!first) return 80;
    const float values[] = { -7000.f, 4096.f };
    htp_v73_fa_cache_shifts(&ctx, first, values, 2);
    for (unsigned i = 1; i < 4; ++i) {
        if (!get_slot(0, addr + i * 4096)) return 81;
    }
    struct htp_v73_fa_cmask_slot * fresh = get_slot(0, addr + 4 * 4096);
    if (!fresh || fresh->shift_off || ctx.fa_mask_n != 3 || ctx.fa_mask[2].off != 3 * 128) return 82;
    if (get_slot(0, addr) != first || first->shift_off != 128) return 83;
    const __fp16 * stored = (const __fp16 *) (arena + first->shift_off);
    if (stored[0] != values[0] || stored[1] != values[1]) return 84;
    // Only the first survivor was used before the next eviction.
    for (unsigned i = 5; i <= 6; ++i) {
        if (!get_slot(0, addr + i * 4096)) return 85;
    }
    if (ctx.fa_mask_n != 4 || ctx.fa_mask[1].off != 256 || ctx.fa_mask[0].mask != addr ||
        ctx.fa_mask[1].mask != addr + 4 * 4096) return 86;

    ctx.fa_mask_n = 0;
    ctx.fa_mask_flags_size = sizeof(arena);
    for (unsigned i = 0; i <= HTP_FA_MASK_CACHE; ++i) {
        if (!get_slot(0, addr + i * 4096)) return 87;
    }
    if (ctx.fa_mask_n != HTP_FA_MASK_CACHE - 1 || ctx.fa_mask[0].mask != addr) return 88;
    // A stream of new keys must be able to displace the entire old prefix.
    if (!get_slot(0, addr + 20 * 4096) || !get_slot(0, addr + 21 * 4096) ||
        ctx.fa_mask_n != 3 || ctx.fa_mask[0].mask != addr + HTP_FA_MASK_CACHE * 4096) return 89;

    // Move a two-block entry down by 128 bytes. Source and destination
    // overlap, and the second block's shifts start at a different offset.
    ctx.fa_mask_n = 0;
    if (!get_slot(0, addr)) return 90;
    ctx.fa_mask[0].G = 0;  // normal flags have no reference tracking
    for (unsigned qb = 0; qb < 2; ++qb) {
        struct htp_v73_fa_cmask_slot * s = get_slot(qb, addr + 4096);
        if (!s) return 91;
        const float shifts[] = { values[qb], values[1 - qb] };
        htp_v73_fa_cache_shifts(&ctx, s, shifts, 2);
    }
    if (htp_v73_fa_reclaim(&ctx, 128) != 384 || ctx.fa_mask_n != 1 || ctx.fa_mask[0].off) return 92;
    memset(arena + 384, 0, sizeof(arena) - 384);
    float restored[4] = {0, 0, 1, 2};
    struct htp_fa_scan scan = { .shifts = restored };
    struct htp_ops_context * o = &ctx.octx;
    o->fa_pending = &scan;
    for (unsigned qb = 0; qb < 2; ++qb) {
        struct htp_v73_fa_cmask_slot * s = get_slot(qb, addr + 4096);
        if (!s || !s->shift_off || htp_fa_prepare_block(o, 2 * qb, 2, false, s) ||
            o->fa_shifts != restored || restored[0] != values[qb] || restored[1] != values[1 - qb] ||
            restored[2] != 1 || restored[3] != 2) return 93;
    }
    o->fa_pending = NULL;
    o->fa_shifts = NULL;
    ctx.fa_mask_n = 0;
    ctx.fa_mask_flags = NULL;
    return HTP_STATUS_OK;
}

// 170 + 170 + 170 + 2 rows. A shift from the first group must survive
// every release and the short last group. A binary block only yields.
static __fp16 long_mask[512][6144] __attribute__((aligned(128)));

// Start at a nonzero Q block, cross a scan chunk boundary, then reuse the
// same scratch for the first block. Mask addresses remain global throughout.
static int verify_block_scratch(struct htp_ops_context * o) {
    if (!o->fa_pending || o->fa_shifts) return 94;
    const unsigned before = scans;
    const uint32_t tail = o->src[0]->ne[1] - 256;
    for (unsigned pass = 0; pass < 2; ++pass) {
        const uint32_t start = pass ? 0 : 256;
        const uint32_t count = pass ? 256 : tail;
        if (htp_fa_prepare_block(o, start, count, false, NULL) || !o->fa_shifts) return 95;
        for (uint32_t r = 0; r < count; ++r) {
            const float want = pass ? (r == 1 ? -7000.f : 0.f) : (r == 253 ? -6000.f : 0.f);
            if (htp_fa_shift(o, start + r, 0, 0) != want || o->fa_shifts[r] != want) return 96;
        }
    }
    return scans == before + 4 ? HTP_STATUS_OK : 97;
}

// With a single-row tail the tile scan cannot classify every block. The
// whole-mask scan still needs all 257 offsets, including the very last one.
static int verify_single_row_tail(struct htp_ops_context * o) {
    if (o->fa_pending || !o->fa_shifts) return 100;
    for (uint32_t r = 0; r < 257; ++r) {
        const float want = r == 1 ? -7000.f : r == 256 ? -5000.f : 0.f;
        if (htp_fa_shift(o, r, 0, 0) != want) return 101;
    }
    return HTP_STATUS_OK;
}

static int verify_long(struct htp_ops_context * o) {
    if (!o->fa_pending || o->fa_shifts) return 40;
    const unsigned before = scans, clean = invalidations;
    largest_span = 0;
    flushes = yields = 0;
    request_after_scan = &o->ctx->vtcm_needs_release;
    const bool restore = htp_fa_prepare_block(o, 0, 512, false, NULL);
    request_after_scan = NULL;
    if (!o->fa_shifts || scans != before + 4 || invalidations != clean + 4 ||
        largest_span > 2u * HTP_FA_SCAN_ELEMS || invalidated_addr != (uintptr_t) long_mask[510] ||
        invalidated_size != 2 * sizeof(long_mask[0])) return 41;
    for (int i = 0; i < 512; ++i) {
        if (htp_fa_shift(o, i, 0, 0) != (i == 1 ? -7000.f : 0.f)) return 42;
    }
#ifdef HTP_YIELD_IN_OPS
    if (!restore || yields != 4 || flushes != 4) return 43;
    atomic_store(&o->ctx->vtcm_needs_release, true);
    if (!htp_fa_prepare_block(o, 0, 512, true, NULL) || yields != 5 || flushes != 5) return 44;
#else
    if (restore || yields || flushes) return 45;
#endif
    if (htp_fa_prepare_block(o, 0, 512, true, NULL) || o->fa_shifts || scans != before + 4) return 46;
    return HTP_STATUS_OK;
}

// A 128-byte tile entry leaves exactly 256 bytes for 128 F16 shifts.
// Exercise every finite F16 magnitude that can trigger centering, both signs.
static int verify_shift_storage(struct htp_ops_context * o) {
    float values[128], restored[128];
    struct htp_fa_scan scan = { .shifts = restored };
    ctx.fa_mask_flags = cache;
    ctx.fa_mask_flags_size = sizeof(cache);
    o->fa_pending = &scan;
    const unsigned before = scans;
    const unsigned first = 0x4800; // F16 encoding of 8
    const unsigned groups = (0x7c00 - first) / 128;
    for (unsigned pass = 0; pass <= 2 * groups; ++pass) {
        for (unsigned r = 0; r < 128; ++r) {
            const uint16_t bits = pass == 2 * groups ? 0 :
                (first + (pass % groups) * 128 + r) | (pass >= groups ? 0x8000 : 0);
            // Build the exact F32 reference without a vectorized F16 conversion.
            const uint32_t f32 = bits ? ((uint32_t) (bits & 0x8000) << 16) |
                                       (((bits & 0x7fff) + 0x1c000u) << 13) : 0;
            memcpy(values + r, &f32, sizeof(f32));
        }
        ctx.fa_mask_n = 0;
        size_t ao, to;
        uint32_t rt;
        struct htp_v73_fa_cmask_slot * slot = htp_v73_fa_cmask_slot_get(
            &ctx, (uintptr_t) mask, sizeof(mask[0]), 128, 129, 128, 128, 1, 2, 0, &ao, &to, &rt);
        if (!slot || ctx.fa_mask[0].bytes != 128) return 70;
        slot->shift_off = 0;
        htp_v73_fa_cache_shifts(&ctx, slot, values, 128);
        if (slot->shift_off != 128 || ctx.fa_mask[0].bytes != sizeof(cache)) return 71;
        memset(restored, 0xff, sizeof(restored));
        if (htp_fa_prepare_block(o, 0, 128, false, slot) || o->fa_shifts != restored ||
            scans != before || memcmp(values, restored, sizeof(values))) return 72;
        // Check QF32 rounding for every positive and negative shift and zero.
        for (unsigned r = 0; r < 128; ++r) {
            const HVX_Vector ref = Q6_V_lo_W(hvx_vec_f16_to_f32(hvx_vec_splat_f16(restored[r])));
            const HVX_Vector actual = htp_fa_shift_vector(restored[r]);
            if (memcmp(&ref, &actual, sizeof(ref))) return 121;
        }
    }
    ctx.fa_mask_flags = NULL;
    ctx.fa_mask_n = 0;
    o->fa_pending = NULL;
    o->fa_shifts = NULL;
    return HTP_STATUS_OK;
}

static int verify_zero_cache(uint32_t g, uint32_t bc) {
    const uint32_t rows = 64 / g;
    const uint32_t nk   = 3 * bc + 32;
    const uint32_t full = (1u << (bc / 32)) - 1;

    // Block 1 is fully hidden. Block 2 has one nonzero tile. Block 3 is short.
    static uint32_t tiles[4][FA_MAX_ROW_TILES];
    const struct htp_tensor m = {0};
    uint16_t active[3] = {0, 2, 3};
    uint8_t zero[3];
    for (unsigned b = 0; b < 4; ++b) {
        const uint32_t bits = b == 1 ? 0 : b == 3 ? 1 : full;
        tiles[b][0] = tiles[b][1] = bits;
        if (b == 1 || b == 2) tiles[b][1] |= HTP_FA_ZERO_BIT;
        if (htp_fa_fold_zero(tiles[b], 2, tiles[b][0] | tiles[b][1], true) != bits) return 83;
    }
    if (tiles[1][1] || tiles[2][1] != full) return 84;

    ctx.fa_mask_n = 0;
    ctx.fa_mask_flags = cache;
    ctx.fa_mask_flags_size = sizeof(cache);
    size_t ao, to;
    uint32_t rt;
    struct htp_v73_fa_cmask_slot * slot = htp_v73_fa_cmask_slot_get(
        &ctx, (uintptr_t) mask, nk * sizeof(__fp16), rows, nk, rows, bc, g, 4, 0, &ao, &to, &rt);
    if (!slot || rt != 2) return 85;
    htp_v73_fa_cmask_save(slot, ao, to, rt, 2, 3, true, active, tiles);
    for (unsigned pass = 0; pass < 3; ++pass) {
        if (pass) {
            bool binary = false;
            memset(tiles, 0, sizeof(tiles));
            if (htp_v73_fa_cmask_load(slot, ao, to, rt, 2, active, tiles, &binary) != 3 || !binary) return 86;
        }
        const uint8_t * flags = htp_fa_unpack_zero(zero, tiles, active, 3, pass != 1);
        if (tiles[0][0] != full || tiles[2][0] != full || tiles[3][0] != 1) return 87;
        if (pass == 1 && flags) return 88;
        for (unsigned s = 0; s < 3; ++s) {
            const bool skip = pass != 1 && s != 1;
            if ((htp_fa_step_mask(&m, flags, s) == NULL) != skip) return 89;
        }
    }
    ctx.fa_mask_n = 0;
    ctx.fa_mask_flags = NULL;
    return HTP_STATUS_OK;
}

static int verify_zero_quads(void) {
    if (!htp_fa_single_row_zero(8, 128) || !htp_fa_single_row_zero(8, 256) ||
        htp_fa_single_row_zero(8, 192) || htp_fa_single_row_zero(8, 320) ||
        htp_fa_single_row_zero(4, 512) || htp_fa_single_row_zero(16, 128)) return 116;
    for (unsigned g = 1; g <= 16; ++g) {
        if (htp_fa_mask_quad(g, true, true) || htp_fa_mask_quad(g, false, true) != (g % 4 == 0) ||
            htp_fa_mask_quad(g, false, false) != (g % 4 == 0)) return 125;
    }
    // Compare all F16 probabilities in [0, 1] with the two-row kernel.
    const HVX_Vector one = Q6_Vh_vsplat_R(0x3c00);
    for (unsigned base = 0; base <= 0x3c00; base += 64) {
        uint16_t lanes[64] __attribute__((aligned(128)));
        for (unsigned i = 0; i < 64; ++i) lanes[i] = MIN(base + i, 0x3c00u);
        const HVX_Vector p = hvx_vmem(lanes);
        const HVX_VectorPair x = hvx_vec_f16_to_f32_shuff(p);
        const HVX_Vector ref = Q6_Vqf32_vadd_VsfVsf(Q6_V_lo_W(x), Q6_V_hi_W(x));
        const HVX_Vector actual = htp_fa_sum_lanes(Q6_Wqf32_vmpy_VhfVhf(p, one), true);
        if (memcmp(&ref, &actual, sizeof(ref))) return 126;
    }
    // Only the lane read by the two-row worker holds the expected value.
    for (unsigned row = 0; row < 64; row += 4) {
        uint16_t lanes[4][64] __attribute__((aligned(128))) = {0};
        for (unsigned i = 0; i < 4; ++i) lanes[i][row + i] = 0x3c00 + i;
        const HVX_VectorPair a = Q6_W_vcombine_VV(hvx_vmem(lanes[1]), hvx_vmem(lanes[0]));
        const HVX_VectorPair b = Q6_W_vcombine_VV(hvx_vmem(lanes[3]), hvx_vmem(lanes[2]));
        const HVX_Vector sums = htp_fa_pack_pair_sums(a, b, row);
        for (unsigned i = 0; i < 4; ++i) {
            const HVX_Vector ref = Q6_V_lo_W(hvx_vec_f16_to_f32(Q6_Vh_vsplat_R(0x3c00 + i)));
            if (Q6_R_vextract_VR(sums, 4 * i) != Q6_R_vextract_VR(ref, 0)) return 117;
        }
    }
    for (uint32_t g = 1; g <= 2; ++g) {
        if (!htp_fa_track_zero(g, 384) || htp_fa_track_zero(g, 320) || htp_fa_track_zero(g, 448)) return 80;
        int rc = verify_zero_cache(g, 384);
        if (rc) return rc;
    }
    if (!htp_fa_track_zero(4, 384) || !htp_fa_track_zero(4, 448) || !htp_fa_track_zero(4, 512) ||
        !htp_fa_track_zero(8, 128) || htp_fa_track_zero(4, 128) || htp_fa_track_zero(4, 256) ||
        htp_fa_track_zero(4, 1024) || htp_fa_track_zero(8, 64) || htp_fa_track_zero(8, 192) ||
        htp_fa_track_zero(8, 256) || htp_fa_track_zero(8, 512) || htp_fa_track_zero(16, 128)) return 80;

    const HVX_Vector neg_inf = Q6_Vh_vsplat_R(0xfc00);
    uint16_t lanes[64] __attribute__((aligned(128)));
    // Exercise every F16 encoding without converting NaNs or flushing subnormals.
    for (unsigned base = 0; base < 65536; base += 64) {
        for (unsigned i = 0; i < 64; ++i) lanes[i] = base + i;
        const HVX_Vector tags = htp_fa_mask_tags(hvx_vmem(lanes), neg_inf);
        uint16_t got[64];
        memcpy(got, &tags, sizeof(got));
        for (unsigned i = 0; i < 64; ++i) {
            const unsigned bits = base + i;
            const unsigned want = bits == 0xfc00 ? 0x8000 : (bits & 0x7fff);
            if (got[i] != want) return 81;
        }
    }
    for (unsigned i = 0; i < 64; ++i) lanes[i] = (i & 1) ? 0x8000 : 0;
    if (htp_fa_reduce_tags(htp_fa_mask_tags(hvx_vmem(lanes), neg_inf))) return 81;
    for (unsigned i = 0; i < 64; ++i) {
        const uint16_t save = lanes[i];
        lanes[i] = 0xfc00;
        const HVX_Vector hidden = htp_fa_mask_tags(hvx_vmem(lanes), neg_inf);
        if (!htp_fa_reduce_tags(hidden) || htp_fa_has_nonbinary(hidden)) return 82;
        lanes[i] = 1;
        const HVX_Vector tiny = htp_fa_mask_tags(hvx_vmem(lanes), neg_inf);
        if (!htp_fa_reduce_tags(tiny) || !htp_fa_has_nonbinary(Q6_V_vor_VV(hidden, tiny))) return 82;
        lanes[i] = save;
    }

    int rc = verify_zero_cache(4, 512);
    return rc ? rc : verify_zero_cache(8, 128);
}
#else
static uint8_t cache[384] __attribute__((aligned(128)));
static __fp16 long_mask[512][6144] __attribute__((aligned(128)));
#endif

// Simulate switching from a scan-only kernel to blocked attention, and
// mixing full and partial scans. The table has eight slots, not four pairs.
static int verify_scan_sharing(void) {
    static uint8_t arena[128 * HTP_FA_MASK_CACHE] __attribute__((aligned(128)));
    ctx.fa_mask_n = 0;
    ctx.fa_mask_flags = arena;
    ctx.fa_mask_flags_size = sizeof(arena);
    bool hit;
    htp_fa_cache_unshifted(&ctx, 128, 256, 1, 128, true);
    for (unsigned i = 0; i < HTP_FA_MASK_CACHE; ++i) {
        const uint32_t addr = 256 * (i+1);
        uint8_t * flags = htp_fa_cache_get(&ctx, addr, 256, 1, 128, 1, 64, 0, 2, &hit);
        if (!flags || hit) return 109;
        flags[0] = i+1;
        htp_fa_cache_unshifted(&ctx, addr, 256, 1, 128, false);
        if (i == 0) {
            // Promote the earlier scan-only key. The other flag data must not move.
            uint8_t * saved = htp_fa_cache_get(&ctx, 128, 256, 1, 128, 1, 64, 0, 2, &hit);
            if (!saved || hit || ctx.fa_mask[1].unshifted != 2 || saved == flags || ctx.fa_mask_n != 2) return 110;
            ctx.fa_mask_n = 1;
        }
        if (ctx.fa_mask_n != i + 1 || ctx.fa_mask[i].unshifted != 1 || flags != arena + 128*i) return 111;
    }
    for (unsigned i = 0; i < HTP_FA_MASK_CACHE; ++i) {
        uint8_t * flags = htp_fa_cache_get(&ctx, 256 * (i+1), 256, 1, 128, 1, 64, 0, 2, &hit);
        if (!flags || !hit || flags[0] != i + 1) return 112;
    }
    if (htp_fa_cache_get(&ctx, 256, 256, 1, 128, 1, 32, 0, sizeof(arena)+1, &hit)) return 113;
    if (!htp_fa_cache_get(&ctx, 256, 256, 2, 128, 1, 64, 0, 4, &hit) || hit ||
        ctx.fa_mask_n != 1 || ctx.fa_mask[0].unshifted) return 114;
    htp_fa_cache_unshifted(&ctx, 256, 256, 1, 128, false);
    if (ctx.fa_mask[0].unshifted || ctx.fa_mask_n != 2) return 115;
    ctx.fa_mask_n = 0;
    ctx.fa_mask_flags = NULL;
    ctx.fa_mask_flags_size = 0;
    return 0;
}

static __attribute__((noinline)) void add_centered(const __fp16 * qk, const __fp16 * m, float shift, bool log2, __fp16 * out) {
    hvx_vmem(out) = htp_fa_add_score_f32(hvx_vmem(qk), htp_fa_mask_f32(hvx_vmem(m), shift, false, htp_fa_zero_pair(), false, Q6_V_vzero()), log2);
}

static __attribute__((noinline)) void add_wide_alibi(const __fp16 * qk, const __fp16 * m, float slope, __fp16 * out) {
    hvx_vmem(out) = htp_fa_add_score_f32(hvx_vmem(qk), htp_fa_mask_f32(hvx_vmem(m), 0, false, htp_fa_zero_pair(), true,
                                                                       hvx_vec_splat_f16(slope)), false);
}

static __attribute__((noinline)) void add_bias_f32(const __fp16 * qk, const __fp16 * m, const float * bias, bool log2, __fp16 * out) {
    const HVX_Vector * rows = (const HVX_Vector *) bias;
    const HVX_VectorPair bp = fa_bias_load_f32(rows, 0, true);
    hvx_vmem(out) = htp_fa_add_score_f32(hvx_vmem(qk), htp_fa_mask_f32(hvx_vmem(m), 0, true, bp, false, Q6_V_vzero()), log2);
}

// Verify F32 bias, non-wide ALiBi and HMX F16 recentering across KV blocks.
static __attribute__((noinline, optnone)) int verify_f32_bias_and_recenter(void) {
    __fp16 qk[64] __attribute__((aligned(128))), m[64] __attribute__((aligned(128))), got[64] __attribute__((aligned(128)));
    float bias[64] __attribute__((aligned(128)));
    // F32 bias 40044.0 + F16 mask -40032.0 = +12.0 > QK 4.0 (F16 roundtrip gave 0.0 < 4.0).
    for (int i = 0; i < 64; ++i) {
        qk[i]   = (i & 1) ? (__fp16) 0.f : (__fp16) 4.f;
        m[i]    = (i & 1) ? (__fp16) -40032.f : (__fp16) 0.f;
        bias[i] = (i & 1) ? 40044.f : 0.f;
    }
    for (int log2 = 0; log2 <= 1; ++log2) {
        if (log2) {
            for (int i = 0; i < 64; ++i) qk[i] = (i & 1) ? (__fp16) 0.f : (__fp16) (4.f * 1.44269504f);
        }
        add_bias_f32(qk, m, bias, log2 != 0, got);
        if (!((float) got[1] > (float) got[0] + 6.f)) {
            printf("FAIL f32 bias log2=%d lane0=%g lane1=%g\n", log2, (double) got[0], (double) got[1]);
            return 144;
        }
    }
    // F32 bias above the F16 maximum cancelling a -65504.0 mask.
    for (int i = 0; i < 64; ++i) {
        qk[i]   = (__fp16) 0.f;
        m[i]    = (i & 1) ? (__fp16) -65504.f : (__fp16) 0.f;
        bias[i] = (i & 1) ? 65520.f : 8.f;
    }
    add_bias_f32(qk, m, bias, false, got);
    if (!((float) got[1] > (float) got[0] + 4.f)) return 145;

    // Non-wide mask (-30000) with ALiBi slope 0.875: -30000 * 0.875 = -26250, +26256 = +6 > 2.
    for (int i = 0; i < 64; ++i) {
        qk[i] = (i & 1) ? (__fp16) 26256.f : (__fp16) 2.f;
        m[i]  = (i & 1) ? (__fp16) -30000.f : (__fp16) 0.f;
    }
    add_wide_alibi(qk, m, 0.875f, got);
    if (!((float) got[1] > (float) got[0] + 2.f)) return 146;

    // HMX F16 recentering on saturation, multi-block continuation and an unaligned tail.
    static __fp16 s_tiles[4 * HMX_FP16_TILE_N_ELMS] __attribute__((aligned(128)));
    static __fp16 rmask[128] __attribute__((aligned(128)));
    static float  rbias[128] __attribute__((aligned(128)));
    HVX_Vector    row_buf[2] __attribute__((aligned(128)));
    memset(s_tiles, 0, sizeof(s_tiles));
    // A populated F32 maximum may exactly equal the half mask sentinel.
    if (!htp_fa_needs_recenter(false, 0xfbff, -65504.f, 1.f) ||
         htp_fa_needs_recenter(false, 0xfbff, -65504.f, 0.f) ||
         htp_fa_needs_recenter(false, 0x3c00, -65504.f, 1.f)) return 156;
    // All visible log2 scores are below -3e38, but still finite.
    memset(rmask, 0, sizeof(rmask));
    for (int i = 0; i < 64; ++i) rbias[i] = -2.2e38f;
    HVX_Vector extreme[2] = { hvx_vmem(rbias), hvx_vmem(rbias + 32) };
    const float low = htp_fa_hmx_f16_recenter_row(s_tiles, rmask, extreme, true, false, Q6_V_vzero(), false,
        0.f, 0.f, 0, -2, 64, ~0u, HTP_FA_M_INITIAL_VAL, 0.f, row_buf);
    hvx_vmem(got) = row_buf[0];
    if (!(low < -3.1e38f && low >= -FLT_MAX && (float) got[0] == 0.f)) return 158;
    // The two groups can tie after rounding the uncentered log2 scores to F16.
    // Their difference must survive both signs of the offset and a previous block.
    memset(qk, 0, sizeof(qk));
    for (int sign = 0; sign < 2; ++sign) {
        const float base = sign ? -40009.f : 40017.f;
        for (int i = 0; i < 64; ++i) {
            rmask[i] = 0;
            rbias[i] = i < 32 ? base : base - 8.f;
        }
        add_bias_f32(qk, rmask, rbias, true, got);
        uint16_t bits;
        memcpy(&bits, got, sizeof(bits));
        if (htp_fa_needs_recenter(false, bits, HTP_FA_M_INITIAL_VAL, 0.f) ||
            !htp_fa_needs_recenter(true, bits, HTP_FA_M_INITIAL_VAL, 0.f)) return 152;
        const float maximum = base * 1.44269504f;
        for (int prev = 0; prev <= 1; ++prev) {
            // Each invocation consumes a freshly gathered F32 bias row.
            HVX_Vector gathered[2] = { hvx_vmem(rbias), hvx_vmem(rbias + 32) };
            const float m_new = htp_fa_hmx_f16_recenter_row(
                s_tiles, rmask, gathered, true, false, Q6_V_vzero(), false, 0,
                0.f, 0, -2, 64, ~0u, maximum + 2.f, (float) prev, row_buf);
            hvx_vmem(got) = row_buf[0];
            if (!(fabsf(m_new - (maximum + 2.f * prev)) < 0.1f &&
                  fabsf((float) got[0] + 2.f * prev) < 0.1f &&
                  fabsf((float) got[32] + 2.f * prev + 8.f * 1.44269504f) < 0.1f)) return 153;
        }
    }
    // Populate row 0 (even) and row 1 (odd) across 2 chunks (128 cols) using Q6_W_vshuff_VVR(-2).
    __fp16 s0_c0[64] __attribute__((aligned(128))), s1_c0[64] __attribute__((aligned(128)));
    __fp16 s0_c1[64] __attribute__((aligned(128))), s1_c1[64] __attribute__((aligned(128)));
    for (int i = 0; i < 64; ++i) {
        s0_c0[i] = (i == 0) ? (__fp16) 0.f : (i == 1) ? (__fp16) -10.f : (__fp16) -20.f;
        s1_c0[i] = (__fp16) 50000.f;
        s0_c1[i] = (i == 0) ? (__fp16) 2.f : (__fp16) -30.f; // col 64: +2 higher than col 0
        s1_c1[i] = (__fp16) 50000.f;
        rmask[i]      = (__fp16) -40000.f;
        rmask[64 + i] = (i == 0) ? (__fp16) -40000.f : (__fp16) -INFINITY;
        rbias[i]      = (i == 0) ? 40000.f : 39990.f;
        rbias[64 + i] = 39980.f;
    }
    const HVX_VectorPair p0 = Q6_W_vshuff_VVR(hvx_vmem(s1_c0), hvx_vmem(s0_c0), -2);
    ((HVX_Vector *) (s_tiles + 0 * HMX_FP16_TILE_N_ELMS))[0]  = Q6_V_lo_W(p0);
    ((HVX_Vector *) (s_tiles + 0 * HMX_FP16_TILE_N_ELMS))[16] = Q6_V_hi_W(p0);
    const HVX_VectorPair p1 = Q6_W_vshuff_VVR(hvx_vmem(s1_c1), hvx_vmem(s0_c1), -2);
    ((HVX_Vector *) (s_tiles + 2 * HMX_FP16_TILE_N_ELMS))[0]  = Q6_V_lo_W(p1);
    ((HVX_Vector *) (s_tiles + 2 * HMX_FP16_TILE_N_ELMS))[16] = Q6_V_hi_W(p1);

    // The F32 score cache must skip the first chunk, honor the partial tail,
    // and preserve the running maximum when the entire active chunk is hidden.
    for (int hidden = 0; hidden <= 1; ++hidden) {
        HVX_Vector gathered[4] = { Q6_V_vzero(), Q6_V_vzero(), hvx_vmem(rbias + 64), hvx_vmem(rbias + 96) };
        row_buf[0] = Q6_Vh_vsplat_R(0x3c00);
        rmask[64] = hidden ? (__fp16) -INFINITY : (__fp16) -40000.f;
        rmask[65] = (__fp16) 0.f; // Would win if the partial tail were included.
        const float m = htp_fa_hmx_f16_recenter_row(
            s_tiles, rmask, gathered, true, false, Q6_V_vzero(), false, 0,
            0.f, 0, -2, 65, 0xcu, -40.f, 1.f, row_buf);
        const float want = hidden ? -40.f : 2.f - 20.f * 1.44269504f;
        if (!(fabsf(m - want) < 0.1f) || Q6_R_vextract_VR(row_buf[0], 0) != 0x3c003c00 ||
            Q6_R_vextract_VR(gathered[0], 0) != 0 || Q6_R_vextract_VR(gathered[1], 0) != 0) return 154;
        hvx_vmem(got) = row_buf[1];
        if ((float) got[0] != (hidden ? -65504.f : 0.f) || (float) got[1] != -65504.f) return 155;
    }
    rmask[64] = (__fp16) -40000.f;
    rmask[65] = (__fp16) -INFINITY;

    // Floor saturation (row 0, shift=+40000 => mask-shift = -80000 => log2 ~= -115415.6 < -65472), unaligned kv_rows=65.
    const float m_floor = htp_fa_hmx_f16_recenter_row(
        s_tiles, rmask, NULL, false, false, Q6_V_vzero(), false, 0,
        40000.f, 0, -2, 65, ~0u, HTP_FA_M_INITIAL_VAL, 0.0f, row_buf);
    if (!(m_floor < -115400.f && m_floor > -115430.f)) return 147;
    __fp16 out0[64] __attribute__((aligned(128))), out1[64] __attribute__((aligned(128)));
    hvx_vmem(out0) = row_buf[0];
    hvx_vmem(out1) = row_buf[1];
    // col 64 had +2.0 so it is the max (0.0); col 0 is -2.0, col 1 is -12.0; col 65 (past kv_rows=65) is -65504.
    if (fabsf((float) out1[0] - 0.f) > 0.1f || fabsf((float) out0[0] - (-2.f)) > 0.1f ||
        fabsf((float) out0[1] - (-12.f)) > 0.1f || (float) out1[1] != -65504.f) {
        printf("FAIL floor recenter m=%g c64=%g c0=%g c1=%g c65=%g\n",
               (double) m_floor, (double) out1[0], (double) out0[0], (double) out0[1], (double) out1[1]);
        return 148;
    }

    // Multi-KV-block continuation: block 1 has higher max by +5.0 -> m_new = m_floor + 5, apply_m_override preserves m_prev.
    const float m_prev_saved = m_floor - 5.f;
    const float m_cont = htp_fa_hmx_f16_recenter_row(
        s_tiles, rmask, NULL, false, false, Q6_V_vzero(), false, 0,
        40000.f, 0, -2, 65, ~0u, m_prev_saved, 1.0f, row_buf);
    if (fabsf(m_cont - m_floor) > 0.1f) return 149;

    // Ceiling saturation (row 1, S=(__fp16)50000=49984 + F32 bias +40000 * log2e => ~+107691.8 > +65504).
    for (int i = 0; i < 64; ++i) rmask[i] = (__fp16) 0.f;
    const float m_ceil = htp_fa_hmx_f16_recenter_row(
        s_tiles, rmask, (HVX_Vector *) rbias, true, false, Q6_V_vzero(), false, 0,
        0.f, 1, -2, 64, ~0u, HTP_FA_M_INITIAL_VAL, 0.0f, row_buf);
    hvx_vmem(out0) = row_buf[0];
    const float want_ceil = (float) s1_c0[0] + 40000.f * 1.44269504f;
    if (!(fabsf(m_ceil - want_ceil) < 4.f) || fabsf((float) out0[0]) > 0.1f ||
        fabsf((float) out0[1] - (-14.42695f)) > 0.25f) {
        printf("FAIL ceil recenter m=%g want=%g c0=%g c1=%g\n",
               (double) m_ceil, (double) want_ceil, (double) out0[0], (double) out0[1]);
        return 150;
    }

    // Check htp_fa_apply_m_override: lane 0 has l_prev=0 (m_prev synced to m_curr => diff=0), lane 1 has l_prev=2 (m_prev kept).
    float mp_a[32] __attribute__((aligned(128))), lp_a[32] __attribute__((aligned(128))), mc_a[32] __attribute__((aligned(128)));
    float ov[64] __attribute__((aligned(128))) = {0};
    for (int i = 0; i < 32; ++i) { mp_a[i] = HTP_FA_M_INITIAL_VAL; lp_a[i] = 0.f; mc_a[i] = HTP_FA_M_INITIAL_VAL; }
    mp_a[1] = -115420.f; lp_a[1] = 2.f;
    ov[0] = -115415.f; ov[1] = -115413.f;
    HVX_Vector mp0 = hvx_vmem(mp_a), mp1 = mp0, mc0 = hvx_vmem(mc_a), mc1 = mc0, lp0 = hvx_vmem(lp_a), lp1 = Q6_V_vzero();
    htp_fa_apply_m_override(&mp0, &mp1, &mc0, &mc1, lp0, lp1, ov, 0x3ull);
    hvx_vmem(mp_a) = mp0; hvx_vmem(mc_a) = mc0;
    if (mc_a[0] != -115415.f || mp_a[0] != -115415.f || mc_a[1] != -115413.f || mp_a[1] != -115420.f) return 151;

    return 0;
}

// A row with large positive and negative finite masks: the centered mask can leave the F16
// range, so only its sum with the QK score may be clamped. Check every key against F32, in
// both score scales (log2 for HMX, natural for HVX), and the order of two keys. optnone: the
// auto-vectorizer would compute the reference in QF32, and clang 8.7.06 stops on this function.
static __attribute__((noinline, optnone)) int verify_wide_centering(void) {
    __fp16 qk[64] __attribute__((aligned(128))), m[64] __attribute__((aligned(128))), got[64] __attribute__((aligned(128)));
    for (int log2 = 0; log2 <= 1; ++log2) {
        const float scale = log2 ? 1.44269504f : 1.f;
        for (int top = -65504; top <= 65504; top += 8188) {
            for (int base = -44000; base <= 44000; base += 2000) {
                for (int i = 0; i < 64; ++i) {
                    qk[i] = (__fp16) (base * scale);
                    m[i]  = (__fp16) (top - (top + 65504.f) * i / 63);
                }
                const float shift = (float) m[0];
                add_centered(qk, m, shift, log2, got);
                for (int i = 0; i < 64; ++i) {
                    float want = (float) qk[i] + ((float) m[i] - shift) * scale;
                    if (want > 65504.f) want = 65504.f;
                    if (want < HTP_FA_M_INITIAL_VAL) want = HTP_FA_M_INITIAL_VAL;
                    if (!(fabsf((float) got[i] - want) <= 16.5f)) {
                        printf("FAIL centering log2=%d qk=%g mask=%g shift=%g got=%g expected=%g\n", log2, (double) qk[i],
                               (double) m[i], (double) shift, (double) got[i], (double) want);
                        return 137;
                    }
                }
            }
        }
        // QK -36864 / +36864, mask +40000 / -40000: the first key wins, 3136 against -3136.
        for (int i = 0; i < 64; ++i) {
            qk[i] = (__fp16) ((i & 1 ? 36864.f : -36864.f) * scale);
            m[i]  = i & 1 ? -40000.f : 40000.f;
        }
        add_centered(qk, m, 40000.f, log2, got);
        if (!((float) got[0] > (float) got[1])) return 138;
    }
    // An unshifted wide mask with an ALiBi slope of 7/8: rounding -35028 to F16 first gives 0, not 12.
    for (int i = 0; i < 64; ++i) {
        qk[i] = i & 1 ? 35040.f : 4.f;
        m[i]  = i & 1 ? -40032.f : 0.f;
    }
    add_wide_alibi(qk, m, 0.875f, got);
    if (!((float) got[1] > (float) got[0])) return 143;
    return 0;
}

static int verify_softmax_bounds(void) {
#if __HVX_ARCH__ == 73
    size_t cols;
    for (uint32_t n = 1; n < 32; ++n) {
        const uint32_t prefix = (1u << n) - 1u;
        if (!htp_fa_quad_prefix(prefix, 1024, &cols) || cols != n * 32u ||
            !htp_fa_quad_prefix(prefix, n * 32u - 1u, &cols) || cols != n * 32u - 1u ||
            htp_fa_quad_prefix(prefix << 1, 1024, &cols)) return 122;
    }
    if (!htp_fa_quad_prefix(~0u, 2048, &cols) || cols != 2048 ||
        htp_fa_quad_prefix(0, 64, &cols) || htp_fa_quad_prefix(0xbu, 128, &cols)) return 123;

    // A subtraction immediately before exp2 must still round to F16.
    const HVX_Vector score = Q6_Vh_vsplat_R(0x18c1);
    const HVX_Vector peak  = Q6_Vh_vsplat_R(0x3400);
    const HVX_Vector diff  = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(score, peak));
    if ((uint16_t) Q6_R_vextract_VR(hvx_vec_exp2_neg_f16(diff), 0) != 0x3abc ||
        (uint16_t) Q6_R_vextract_VR(hvx_vec_exp2_neg_f16(Q6_Vh_vsplat_R(0xcb80)), 0) != 1 ||
        (uint16_t) Q6_R_vextract_VR(hvx_vec_exp2_neg_f16(Q6_Vh_vsplat_R(0xcb81)), 0) != 0) return 124;
#endif
    const HVX_Vector zero = Q6_V_vzero();
    const HVX_Vector hidden = Q6_Vh_vsplat_R(0xfbff);
    const HVX_Vector initial = hvx_vec_splat_f16(HTP_FA_M_INITIAL_VAL);
    const HVX_Vector log2e = hvx_vec_splat_f16(1.44269504f);
    const HVX_Vector slope = hvx_vec_splat_f16(1.f / 16384);
    __fp16 lanes[64] __attribute__((aligned(128)));
    for (int i = 0; i < 64; ++i) lanes[i] = i == 63 ? -INFINITY : (i & 1) ? 65504 : -65504;
    const HVX_Vector m = hvx_vmem(lanes);
    for (int bias = 0; bias <= 1; ++bias) {
        const HVX_VectorPair x = htp_fa_mask_f32(m, 65504, bias, hvx_vec_f16_to_f32(hvx_vec_splat_f16(8192)), true, slope);
        hvx_vmem(lanes) = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhfVhf(m, Q6_Vh_vsplat_R(0xfc00)),
                                        htp_fa_add_score_f32(zero, x, false), hidden);
        for (int i = 0; i < 63; ++i) {
            const float want = ((i & 1) ? 0.f : -7.99609375f) + bias * 0.5f;
            if ((float) lanes[i] != want) return 103;
        }
        if ((float) lanes[63] != -65504.f) return 104;
    }
    // Same nonzero score at all visible keys, immediately below the shift threshold.
    HVX_Vector x = htp_fa_add_score(hvx_vec_splat_f16(-4200), hvx_vec_mul_f16_f16(hvx_vec_splat_f16(-4094), log2e));
    HVX_Vector mx = Q6_Vhf_vmax_VhfVhf(initial, x);
    hvx_vmem(lanes) = hvx_vec_exp2_neg_f16(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(x, mx)));
    if (!((float) lanes[0] > 0.99f && (float) lanes[0] < 1.01f)) return 105;
    // Empty first tile, then a visible tile. Do not manufacture probability mass.
    hvx_vmem(lanes) = hvx_vec_exp2_neg_f16(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(hidden, initial)));
    if ((float) lanes[0] != 0) return 106;
    HVX_Vector jump = hvx_vec_splat_f32(-131008.f);
    hvx_vmem(lanes) = hvx_vec_exp2_neg_f16(htp_fa_rescale_diff(jump, zero));
    if ((float) lanes[0] != 0 || !((float) lanes[63] > 0.99f)) return 107;
    // Unchanged-max rescale must be exact 1.0 (0x3c00) for both +0 and -0.
    hvx_vmem(lanes) = htp_fa_rescale_exp2(htp_fa_rescale_diff(jump, zero));
    if ((float) lanes[0] != 0.f || ((const uint16_t *) lanes)[63] != 0x3c00) return 107;
    hvx_vmem(lanes) = htp_fa_rescale_exp2(Q6_Vh_vsplat_R(0x8000));
    if (((const uint16_t *) lanes)[0] != 0x3c00) return 107;
    for (int sign = -1; sign <= 1; sign += 2) {
        HVX_Vector z = hvx_vec_splat_f16(sign * 50000.f);
        hvx_vmem(lanes) = htp_fa_add_score(z, z);
        if ((float) lanes[0] != (sign < 0 ? HTP_FA_M_INITIAL_VAL : 65504.f)) return 108;
    }
    // Wide finite masks (|mask| > 32768) must not be pre-clamped before QK addition.
    __fp16 scores[64] __attribute__((aligned(128)));
    __fp16 wmask[64] __attribute__((aligned(128)));
    for (int i = 0; i < 64; ++i) {
        scores[i] = i == 0 ? 0.f : i < 3 ? 50240.f : 65504.f;
        wmask[i]  = i == 0 ? 0.f : i == 1 ? -40000.f : i == 2 ? -60000.f : i == 3 ? -65504.f : -INFINITY;
    }
    const HVX_Vector vm = hvx_vmem(wmask);
    const HVX_VectorPred keep = Q6_Q_vcmp_gt_VhfVhf(vm, Q6_Vh_vsplat_R(0xfc00));
    hvx_vmem(lanes) = Q6_V_vmux_QVV(keep, htp_fa_add_score_f32(hvx_vmem(scores),
                                    htp_fa_mask_f32(vm, 0, false, htp_fa_zero_pair(), false, zero), true), hidden);
    if ((float) lanes[0] != 0.f || (float) lanes[1] >= -7000.f || (float) lanes[2] >= -35000.f ||
        (float) lanes[3] >= -28000.f || (float) lanes[4] != -65504.f) return 133;
    int rc = verify_wide_centering();
    return rc ? rc : verify_f32_bias_and_recenter();
}

static int verify_decode_shift(struct htp_ops_context * o) {
    const float shift = o->fa_shifts ? htp_fa_shift(o, 0, 0, 0) : 0.f;
    return shift == expected[0] ? HTP_STATUS_OK : 118;
}

static unsigned ran;
static int count_run(struct htp_ops_context * o) {
    (void) o;
    ++ran;
    return HTP_STATUS_OK;
}

static int verify_wide_unshifted(struct htp_ops_context * o) {
    if (o->fa_shifts || !o->fa_wide_mask) return 134;
    return HTP_STATUS_OK;
}

#if __HVX_ARCH__ == 73
static int verify_wide_deferred(struct htp_ops_context * o) {
    ctx.fa_mask_n = 0;
    ctx.fa_mask_flags = cache;
    ctx.fa_mask_flags_size = sizeof(cache);
    const uint32_t addr = (uintptr_t) mask;
    for (int pass = 0; pass < 2; ++pass) {
        struct htp_v73_fa_cmask_slot * s = get_slot(0, addr);
        if (!s) return 135;
        htp_fa_prepare_block(o, 0, 2, false, s);
        if (o->fa_shifts || !o->fa_wide_mask || s->shift_off != HTP_FA_SHIFT_NONE_WIDE) return 136;
    }
    ctx.fa_mask_n = 0;
    ctx.fa_mask_flags = NULL;
    return HTP_STATUS_OK;
}
#endif

int main(void) {
    if (qurt_hvx_lock(QURT_HVX_MODE_128B) != 0) return 1;
    int sharing = verify_scan_sharing();
    if (sharing) {
        printf("FAIL scan sharing %d\n", sharing);
        return sharing;
    }
    // Keep the original tile lanes across split Q steps, including tails.
    for (unsigned g = 2; g <= 8; g *= 2) {
        const unsigned rows = g == 8 ? 256 : 512;
        if (htp_fa_step_rows(rows, g, 8192) != rows) return 127;
#if __HVX_ARCH__ == 73 && defined(HTP_YIELD_IN_OPS)
        if (htp_fa_step_rows(rows, g, 12288) != rows / 2) return 128;
        for (unsigned n = 1; n <= rows + 1; ++n) {
            const unsigned step = htp_fa_step_rows(n, g, 32768);
            if (!step || step > n || (step < n && (step * g) % 64)) return 129;
            if (step * g * 32768u > (g == 2 ? 8u : 16u) << 20) return 130;
        }
#else
        if (htp_fa_step_rows(rows, g, 12288) != rows) return 131;
#endif
    }
    if (htp_fa_step_rows(512, 1, 32768) != 512 || htp_fa_step_rows(512, 6, 32768) != 512) return 132;
    int bounds = verify_softmax_bounds();
    if (bounds) {
        printf("FAIL softmax bounds %d\n", bounds);
        return bounds;
    }
    puts("PASS FA shared scan slots, softmax bounds, ALiBi and bias");
    struct htp_tensor q = {.ne = {128,4,1,1}}, k = {.ne = {128,129,1,1}};
    struct htp_tensor m = {.data = (uintptr_t)mask, .size = sizeof(mask), .ne = {129,4,1,1}, .nb = {2,sizeof(mask[0])}};
    struct htp_ops_context * o = &ctx.octx;
    o->ctx = &ctx;
    o->src[0] = &q; o->src[1] = &k; o->src[3] = &m; o->n_hvx = 3;
    for (int r = 0; r < 4; ++r) {
        for (int j = 0; j < 192; ++j) mask[r][j] = j < 129 ? -INFINITY : 65504.f;
    }
    mask[0][128] = -7.99609375f;
    mask[1][0] = -65504.f;
    mask[1][128] = 0;
    for (int i = 0; i < 2; ++i) {
        ctx.diag.op_idx = i;
        if (htp_fa_run(o, verify, false) != HTP_STATUS_OK) return 2;
    }
    if (scans != 1 || o->fa_shifts || invalidations) return 3;

    // Simulate a DMA copy overwriting this mask in the same op batch.
    ctx.fa_mask_n = 0;
    ctx.diag.op_idx = 3;
    float values[] = {-7000.f, -50000.f, -65504.f, 50000.f};
    for (int r = 0; r < 4; ++r) {
        expected[r] = (float) (__fp16) values[r];
        for (int j = 0; j < 129; ++j) mask[r][j] = (__fp16) values[r];
    }
    mask[0][0] = -7100.f;
    mask[1][7] = -INFINITY;
    mask[3][0] = -65504.f;
    int rc = htp_fa_run(o, verify, false);
    if (rc != HTP_STATUS_OK || scans != 2 || o->fa_shifts) {
        printf("FAIL mask shift rc=%d scans=%u\n", rc, scans);
        return 4;
    }
    if (invalidations != 1 || invalidated_size != 3 * sizeof(mask[0]) + 129 * sizeof(__fp16)) return 5;
    struct htp_fa_kernel_params * kp = (struct htp_fa_kernel_params *) o->kernel_params;
    kp->kernel_type = HTP_FA_KERNEL_HMX_F16;
    kp->flags = HTP_FA_FLAG_MASK_BCAST;
    kp->Br = 2; kp->Bc = 128; kp->G = 4; kp->n_kv_blocks = 2;
#if __HVX_ARCH__ == 73
    if (!htp_fa_defer(kp, 4, 129) || htp_fa_defer(kp, 5, 129)) return 6;
    for (int r = 0; r < 2; ++r) {
        for (int j = 0; j < 129; ++j) mask[r][j] = j < 65 ? 0.f : -INFINITY;
    }
    rc = htp_fa_run(o, verify_blocks, true);
    if (rc != HTP_STATUS_OK || o->fa_pending || o->fa_shifts || bad_cache_op) return rc ? rc : 7;
    rc = htp_fa_run(o, verify_cache, true);
    if (rc != HTP_STATUS_OK) return rc;
    kp->kernel_type = HTP_FA_KERNEL_HMX_W8A8;
    if (htp_fa_defer(kp, 4, 129)) return 8;
    kp->kernel_type = HTP_FA_KERNEL_HMX_F16;
    kp->Br = 512; kp->Bc = 448; kp->n_kv_blocks = 14;
    if (!htp_fa_defer(kp, 512, 8192) || htp_fa_defer(kp, 512, 8193)) return 9;
    q.ne[1] = m.ne[1] = 512;
    k.ne[1] = m.ne[0] = 6144;
    m.data = (uintptr_t) long_mask; m.size = sizeof(long_mask); m.nb[1] = sizeof(long_mask[0]);
    for (unsigned j = 0; j < 6144; ++j) long_mask[1][j] = j == 6143 ? -7000.f : -8000.f;
    const unsigned before = allocations;
    rc = htp_fa_run(o, verify_long, true);
    if (rc != HTP_STATUS_OK) return rc;
    if (o->fa_pending || o->fa_shifts || bad_cache_op) return 47;
    if (allocations != before + 1) return 98;
    kp->Br = 256;
    for (unsigned j = 0; j < 6144; ++j) long_mask[509][j] = -6000.f;
    for (unsigned nq = 512; nq >= 510; nq -= 2) {
        q.ne[1] = m.ne[1] = nq;
        rc = htp_fa_run(o, verify_block_scratch, true);
        if (rc != HTP_STATUS_OK) return rc;
        if (allocations != before + 1 || o->fa_pending || o->fa_shifts || bad_cache_op) return 99;
    }
    q.ne[1] = m.ne[1] = 257;
    for (unsigned j = 0; j < 6144; ++j) long_mask[256][j] = -5000.f;
    rc = htp_fa_run(o, verify_single_row_tail, true);
    if (rc != HTP_STATUS_OK) return rc;
    if (allocations != before + 2 || o->fa_pending || o->fa_shifts || bad_cache_op) return 102;
    puts("PASS FA block scratch reuse without heap allocation and single-row tail fallback");
    rc = verify_shift_storage(o);
    if (rc != HTP_STATUS_OK) return rc;
    rc = verify_reclaim();
    if (rc != HTP_STATUS_OK) return rc;
    rc = verify_zero_quads();
    if (rc != HTP_STATUS_OK) {
        printf("FAIL FA zero block check %d\n", rc);
        return rc;
    }
    puts("PASS FA all 65536 F16 encodings, zero blocks, mixed tiles, cached masks and DMA selection");
#else
    if (htp_fa_defer(kp, 4, 129)) return 6;
    m.data = (uintptr_t) long_mask; m.size = sizeof(long_mask); m.nb[1] = sizeof(long_mask[0]);
#endif

    // One shared row. Only the last column can be visible. Reuse it, then
    // simulate a batch/overlap reset before changing the maximum.
    q.ne[0] = k.ne[0] = 256;
    q.ne[1] = m.ne[1] = 1;
    q.ne[2] = 8;
    k.ne[1] = m.ne[0] = 4352;
    kp->kernel_type = HTP_FA_KERNEL_HMX_F16;
    kp->flags = HTP_FA_FLAG_MASK_BCAST;
    kp->G = 8; kp->Br = 4; kp->Bc = 256; kp->n_kv_blocks = 17;
    ctx.diag.op_idx = 1;
    ctx.fa_mask_flags = cache;
    ctx.fa_mask_flags_size = sizeof(cache);
    for (unsigned i = 0; i < 6144; ++i) long_mask[0][i] = i < 4352 ? -INFINITY : 65504.f;
    const float maxima[] = {
        -INFINITY, -65504, -4096, -4094, -20, -8.0078125f, -8, -7.99609375f,
        -0.5f, 0, 0.5f, 7.99609375f, 8, 8.0078125f, 4094, 4096, 65504,
    };
#if __HVX_ARCH__ == 73
    const float min_shift = 8.f;
#else
    const float min_shift = 4096.f;
#endif
    for (unsigned i = 0; i < sizeof(maxima) / sizeof(maxima[0]); ++i) {
        ctx.fa_mask_n = 0;
        long_mask[0][4351] = maxima[i];
        expected[0] = isfinite(maxima[i]) && fabsf(maxima[i]) >= min_shift ? maxima[i] : 0.f;
        const unsigned clean = invalidations;
        for (unsigned pass = 0; pass < 2; ++pass) {
            rc = htp_fa_run(o, verify_decode_shift, false);
            if (rc != HTP_STATUS_OK || o->fa_shifts || o->fa_pending) return 118;
        }
        if (invalidations == clean || invalidated_size != 4352 * sizeof(__fp16) || bad_cache_op) return 119;
        if (!expected[0] && invalidations != clean + 1) return 120;
    }
    puts("PASS FA decode shift threshold, row padding and cache reuse");
    // Unshifted row with a wide finite negative entry (0 and -40000): must flag fa_wide_mask
    // in both whole-mask (cached across calls without rescanning) and deferred cached paths.
    q.ne[0] = k.ne[0] = 128;
    q.ne[1] = m.ne[1] = 4;
    q.ne[2] = 4;
    k.ne[1] = m.ne[0] = 129;
    m.data = (uintptr_t) mask; m.size = sizeof(mask); m.nb[1] = sizeof(mask[0]);
    kp->kernel_type = HTP_FA_KERNEL_HMX_F16;
    kp->flags = HTP_FA_FLAG_MASK_BCAST;
    kp->Br = 2; kp->Bc = 128; kp->G = 4; kp->n_kv_blocks = 2;
    for (int r = 0; r < 4; ++r) {
        for (int j = 0; j < 129; ++j) mask[r][j] = j < 64 ? 0.f : -40000.f;
    }
    ctx.fa_mask_n = 0;
    ctx.fa_mask_flags = cache;
    ctx.fa_mask_flags_size = sizeof(cache);
    const unsigned scans_before = scans;
    for (int pass = 0; pass < 2; ++pass) {
        rc = htp_fa_run(o, verify_wide_unshifted, false);
        if (rc != HTP_STATUS_OK || o->fa_wide_mask) return rc ? rc : 137;
    }
    if (ctx.fa_mask_n != 1 || ctx.fa_mask[0].unshifted != 2 || scans != scans_before + 1) return 138;
#if __HVX_ARCH__ == 73
    ctx.fa_mask_n = 0;
    rc = htp_fa_run(o, verify_wide_deferred, true);
    if (rc != HTP_STATUS_OK || o->fa_wide_mask) return rc ? rc : 139;
#endif
    puts("PASS FA wide finite mask detection, F32 score synthesis and deferred cache");

    // A view with too few rows must be rejected, also after a valid mask at the same address is cached.
    ctx.fa_mask_n = 0;
    kp->n_kv_blocks = 1;
    struct htp_tensor view = m;
    view.ne[1] = 1;
    view.size = sizeof(mask[0]);
    for (int pass = 0; pass < 2; ++pass) {
        ran = 0;
        o->src[3] = &view;
        if (htp_fa_run(o, count_run, false) != HTP_STATUS_INVAL_PARAMS || ran) return 140;
        o->src[3] = &m;
        if (htp_fa_run(o, count_run, false) != HTP_STATUS_OK || ran != 1) return 141;
    }
    if (!ctx.fa_mask_n) return 142;
    puts("PASS FA mask dimensions checked before the cache");
    puts("PASS FA mask shifts, tails, shared cache, partial eviction, invalidation, long scans and exact F16 storage");
    return 0;
}
