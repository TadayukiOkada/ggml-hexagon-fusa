#pragma once

#include <stdlib.h>
#include <qurt_memory.h>
#include "flash-attn-ops.h"
#include "htp-v73-fa.h"

struct htp_v73_fa_cmask_slot;

// fork: remove a large common mask offset *before* rounding the scores
// to half. Use one offset for the full row, never one per KV block.
static inline float htp_fa_row_shift(HVX_Vector maximum) {
    uint16_t bits = (uint16_t) Q6_R_vextract_VR(hvx_vec_reduce_max_f16(maximum), 0);
#if __HVX_ARCH__ == 73
    // Above this range, adding the common offset in F16 can erase QK differences.
    const uint16_t min_shift = 0x4800; // |max| >= 8
#else
    const uint16_t min_shift = 0x6c00; // |max| >= 4096
#endif
    const uint16_t magnitude = bits & 0x7fff;
    if (magnitude < min_shift || magnitude >= 0x7c00) {
        return 0;
    }
    __fp16 value;
    memcpy(&value, &bits, sizeof(value));
    return (float) value;
}

static inline HVX_Vector htp_fa_shift_vector(float shift) {
#if __HVX_ARCH__ == 73
    // The row maximum is exactly representable in F16. Match the mask
    // lanes' QF32 rounding without a scalar float-to-half conversion.
    return hvx_vec_mul_f32_f32(hvx_vec_splat_f32(shift), hvx_vec_splat_f32(1.0f));
#else
    return Q6_V_lo_W(hvx_vec_f16_to_f32(hvx_vec_splat_f16(shift)));
#endif
}

// The shift and slope are broadcast per row. A difference of two finite
// halves can reach 131008. Apply the slope before the first narrowing, and
// use the original mask to determine visibility even with an indexed bias.
static inline HVX_Vector htp_fa_mask_value(HVX_Vector mask, float shift, bool has_bias, HVX_Vector bias,
                                          bool has_alibi, HVX_Vector slope) {
    if (!shift && !has_bias) return has_alibi ? hvx_vec_mul_f16_f16(mask, slope) : mask;

    const HVX_Vector inf = Q6_Vh_vsplat_R(0xfc00);
    const HVX_VectorPred hidden = Q6_Q_vcmp_eq_VhVh(mask, inf);
    HVX_VectorPair x = hvx_vec_f16_to_f32(Q6_V_vmux_QVV(hidden, Q6_V_vzero(), mask));
    HVX_Vector lo = Q6_V_lo_W(x), hi = Q6_V_hi_W(x);
    if (shift) {
        const HVX_Vector off = htp_fa_shift_vector(shift);
        lo = HVX_OP_SUB_F32(lo, off);
        hi = HVX_OP_SUB_F32(hi, off);
    }
    if (has_bias) {
        HVX_VectorPair b = hvx_vec_f16_to_f32(bias);
        lo = HVX_OP_ADD_F32(lo, Q6_V_lo_W(b));
        hi = HVX_OP_ADD_F32(hi, Q6_V_hi_W(b));
    }
    if (has_alibi) {
        const HVX_Vector scale = Q6_V_lo_W(hvx_vec_f16_to_f32(slope));
        lo = HVX_OP_MUL_F32(lo, scale);
        hi = HVX_OP_MUL_F32(hi, scale);
    }
    return Q6_V_vmux_QVV(hidden, inf, hvx_vec_f32_to_f16_clamped(lo, hi));
}

// A finite QK plus a finite mask can overflow to a signed NaN on v73.
// Bound the half encoding by sign, reserving 0xfbff for hidden lanes.
static inline HVX_Vector htp_fa_add_score(HVX_Vector score, HVX_Vector mask) {
    const HVX_Vector sum = hvx_vec_add_f16_f16(score, mask);
    const HVX_Vector limit = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(Q6_V_vzero(), sum),
                                            Q6_Vh_vsplat_R(0xfbfe), Q6_Vh_vsplat_R(0x7bff));
    return Q6_Vuh_vmin_VuhVuh(sum, limit);
}

// Combine log2-scaled F16 scores with a natural-log F16 mask in F32 without
// pre-clamping the mask. Keeps exact winner ordering when |mask| > 32768
// (e.g. large positive QK + large negative finite mask), reserving 0xfbff for
// hidden lanes.
static inline HVX_Vector htp_fa_add_score_log2_f32(HVX_Vector score, HVX_Vector mask, HVX_VectorPred q_keep) {
    const HVX_Vector safe_s = Q6_V_vmux_QVV(q_keep, score, Q6_V_vzero());
    const HVX_Vector safe_m = Q6_V_vmux_QVV(q_keep, mask, Q6_V_vzero());
    const HVX_VectorPair sp = hvx_vec_f16_to_f32(safe_s);
    const HVX_VectorPair mp = hvx_vec_f16_to_f32(safe_m);
    const HVX_Vector log2e  = hvx_vec_splat_f32(1.4426950408889634f);
    const HVX_Vector vmax   = hvx_vec_splat_f32(65504.0f);
    const HVX_Vector vmin   = hvx_vec_splat_f32(HTP_FA_M_INITIAL_VAL);
    HVX_Vector lo = HVX_OP_ADD_F32(Q6_V_lo_W(sp), HVX_OP_MUL_F32(Q6_V_lo_W(mp), log2e));
    HVX_Vector hi = HVX_OP_ADD_F32(Q6_V_hi_W(sp), HVX_OP_MUL_F32(Q6_V_hi_W(mp), log2e));
    lo = Q6_Vsf_vmin_VsfVsf(vmax, Q6_Vsf_vmax_VsfVsf(vmin, lo));
    hi = Q6_Vsf_vmin_VsfVsf(vmax, Q6_Vsf_vmax_VsfVsf(vmin, hi));
    return hvx_vec_f32_to_f16(lo, hi);
}

// The first update or a jump between distant maxima can exceed F16 range.
// The rescale factor already rounds to zero below -32 in either exponent base.
static inline HVX_Vector htp_fa_rescale_diff(HVX_Vector lo, HVX_Vector hi) {
    const HVX_Vector floor = hvx_vec_splat_f32(-32.0f);
    return hvx_vec_f32_to_f16(Q6_Vsf_vmax_VsfVsf(lo, floor), Q6_Vsf_vmax_VsfVsf(hi, floor));
}

// Bound distant lanes after applying ALiBi. QF32 can produce NaN on narrowing
// an overflowing product, so clamping the converted result is too late.
static inline HVX_Vector htp_fa_log2_input(HVX_Vector m) {
    const HVX_Vector bound = hvx_vec_splat_f16(32768.0f);
    return Q6_Vhf_vmin_VhfVhf(bound, Q6_Vhf_vmax_VhfVhf(hvx_vec_splat_f16(-32768.0f), m));
}

struct htp_fa_scan {
    const struct htp_tensor * mask;
    uint8_t * scratch;
    float * shifts;
    uint32_t nq, nk, begin, end;
    uint32_t shift_base; // first global mask row represented by shifts[0]
    uint32_t shifted[HTP_MAX_NHVX];
    uint32_t wide[HTP_MAX_NHVX];
};

static inline HVX_Vector htp_fa_mark_wide_f16(HVX_Vector v) {
    const HVX_Vector mag = Q6_V_vand_VV(v, Q6_Vh_vsplat_R(0x7fff));
    const HVX_VectorPred over = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VhVh(mag, Q6_Vh_vsplat_R(0x7800)),
                                            Q6_Q_vcmp_gt_VhVh(Q6_Vh_vsplat_R(0x7c00), mag));
    return Q6_V_vand_QV(over, Q6_Vh_vsplat_R(1));
}

static void htp_fa_scan_worker(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    struct htp_fa_scan * scan = data;
    const struct htp_tensor * m = scan->mask;
    const HVX_Vector neg_inf = Q6_Vh_vsplat_R(0xfc00);
    HVX_Vector wide = Q6_V_vzero();
    for (uint32_t r = scan->begin + i; r < scan->end; r += n) {
        const uint32_t plane = r / scan->nq;
        const dma_addr_t row = m->data + (r % scan->nq) * m->nb[1] +
                               (plane % m->ne[2]) * m->nb[2] + (plane / m->ne[2]) * m->nb[3];
        HVX_Vector maximum = neg_inf;
        for (uint32_t c = 0; c < scan->nk;) {
            const uint32_t count = MIN(scan->nk - c, 8192u);
            const dma_addr_t addr = row + c * sizeof(__fp16);
            const __fp16 * p = (const __fp16 *) (uintptr_t) addr;
            if (htp_tensor_is_extended(m)) {
                const uint32_t bytes = count * sizeof(__fp16);
                dma_queue_push(th->dma_q, dma_make_data(scan->scratch + i * 16384u, addr), bytes, bytes, bytes, 1);
                p = (const __fp16 *) dma_queue_pop(th->dma_q).dst;
            }
            uint32_t j = 0;
            // Common aligned rows can use full-width loads. Two independent
            // reductions break the dependency chain on long KV sequences.
            if (((uintptr_t) p & 127u) == 0 && count >= 128) {
                HVX_Vector other = neg_inf;
                for (; j + 128 <= count; j += 128) {
                    const HVX_Vector v0 = hvx_vmem(p + j);
                    const HVX_Vector v1 = hvx_vmem(p + j + 64);
                    maximum = Q6_Vhf_vmax_VhfVhf(maximum, v0);
                    other = Q6_Vhf_vmax_VhfVhf(other, v1);
                    wide = Q6_V_vor_VV(wide, htp_fa_mark_wide_f16(v0));
                    wide = Q6_V_vor_VV(wide, htp_fa_mark_wide_f16(v1));
                }
                maximum = Q6_Vhf_vmax_VhfVhf(maximum, other);
            }
            for (; j + 64 <= count; j += 64) {
                const HVX_Vector v = hvx_vmemu(p + j);
                maximum = Q6_Vhf_vmax_VhfVhf(maximum, v);
                wide = Q6_V_vor_VV(wide, htp_fa_mark_wide_f16(v));
            }
            if (j < count) {
                HVX_Vector tail = neg_inf;
                memcpy(&tail, p + j, (count - j) * sizeof(__fp16));
                maximum = Q6_Vhf_vmax_VhfVhf(maximum, tail);
                wide = Q6_V_vor_VV(wide, htp_fa_mark_wide_f16(tail));
            }
            c += count;
        }
        const float shift = htp_fa_row_shift(maximum);
        scan->shifts[r - scan->shift_base] = shift;
        if (shift != 0) scan->shifted[i] = 1;
    }
    if (Q6_R_vextract_VR(hvx_vec_reduce_max_i32(wide), 0) != 0) {
        scan->wide[i] = 1;
    }
}

static inline float htp_fa_shift(const struct htp_ops_context * o, uint32_t q, uint32_t head, uint32_t batch) {
#if __HVX_ARCH__ == 73
    // Deferred scans only handle masks shared by all heads and batches.
    if (o->fa_pending) return o->fa_shifts[q - o->fa_pending->shift_base];
#endif
    const struct htp_tensor * m = o->src[3];
    return o->fa_shifts[q + o->src[0]->ne[1] * (head % m->ne[2] + m->ne[2] * (batch % m->ne[3]))];
}

// The v73 tile scan already checks every mask lane for +/-0 or -inf.
// Only defer when every Q block takes that path, including the tail.
// Restrict the fallback to direct DDR reads and a bounded Q block.
// Larger masks keep the normal whole-mask cache and yield policy.
#define HTP_FA_SCAN_ELEMS (1u << 20)
static inline bool htp_fa_defer(const struct htp_fa_kernel_params * p, uint32_t nq, uint32_t nk) {
#if __HVX_ARCH__ == 73
    return p->kernel_type == HTP_FA_KERNEL_HMX_F16 && (p->flags & HTP_FA_FLAG_MASK_BCAST) &&
           p->Br > 1 && nq % p->Br != 1 && p->Bc <= 1024 && p->n_kv_blocks <= FA_MAX_KV_BLOCKS_CMASK &&
           (uint32_t) p->Br * p->G <= FA_MAX_ROW_TILES * HMX_FP16_TILE_N_ROWS &&
           (uint64_t) p->Br * nk <= 4u * HTP_FA_SCAN_ELEMS;
#else
    (void) p; (void) nq; (void) nk;
    return false;
#endif
}

// On v73, 16M scores (8M for pairs) kept the measured 4-HVX step
// near 4 ms. Split the compute, not the mask scan. Whole 64-row
// vectors preserve the original lane of every softmax reduction.
static inline uint32_t htp_fa_step_rows(uint32_t rows, uint32_t G, uint32_t cols) {
#if __HVX_ARCH__ == 73 && defined(HTP_YIELD_IN_OPS)
    if (G == 2 || G == 4 || G == 8) {
        const uint32_t unit = 64u / G;
        const uint32_t limit = (G == 2 ? 8u : 16u) << 20;
        while (rows > unit && (uint64_t) rows * G * cols > limit) {
            rows = hex_align_up((rows + 1) / 2, unit);
        }
    }
#else
    (void) G; (void) cols;
#endif
    return rows;
}

// The tile scan has joined its workers and popped its last DMA. Active
// blocks, tile masks and row shifts are in DDR. No KV head has started.
static inline bool htp_fa_block_yield(struct htp_context * ctx) {
#ifdef HTP_YIELD_IN_OPS
    if (atomic_load(&ctx->vtcm_needs_release)) {
        dma_queue_flush(ctx->dma[0]);
        htp_vtcm_yield(ctx);
        return true;
    }
#else
    (void) ctx;
#endif
    return false;
}

// Above the deferred scan limit there is no prepare_block release point.
static inline bool htp_fa_long_scan_yield(struct htp_context * ctx, uint32_t rows, uint32_t cols) {
#if __HVX_ARCH__ == 73 && defined(HTP_YIELD_IN_OPS)
    return (uint64_t) rows * cols > 4u * HTP_FA_SCAN_ELEMS && htp_fa_block_yield(ctx);
#else
    (void) ctx; (void) rows; (void) cols;
    return false;
#endif
}

// Return true if the caller must rebuild the per-op VTCM state. Binary
// blocks need no centering. Otherwise keep each row's entire KV range
// together and check for a release request between bounded row groups.
static bool htp_fa_prepare_block(struct htp_ops_context * o, uint32_t start, uint32_t count, bool binary,
                                 struct htp_v73_fa_cmask_slot * slot) {
    struct htp_fa_scan * s = o->fa_pending;
    o->fa_shifts = NULL;
    o->fa_wide_mask = false;
    bool restore = htp_fa_block_yield(o->ctx);
    if (binary) return restore;
    s->shift_base = start;
#if __HVX_ARCH__ == 73
    if (slot && slot->shift_off) {
        if (slot->shift_off == HTP_FA_SHIFT_NONE_WIDE) {
            o->fa_wide_mask = true;
        } else if (slot->shift_off != UINT32_MAX) {
            const __fp16 * src = (const __fp16 *) ((const uint8_t *) slot + slot->shift_off);
            // Auto-vectorized F16 to F32 can differ by one ULP on v73.
            #pragma clang loop vectorize(disable) interleave(disable)
            for (uint32_t r = 0; r < count; ++r) s->shifts[r] = (float) src[r];
            o->fa_shifts = s->shifts;
        }
        return restore;
    }
#else
    (void) slot;
#endif

    const struct htp_tensor * m = s->mask;
    // Include row padding in the D-cache invalidation budget.
    const uint32_t chunk = MAX(1u, (HTP_FA_SCAN_ELEMS * sizeof(__fp16)) / m->nb[1]);
    const uint32_t n = MIN(o->n_hvx, MIN(count, chunk));
    memset(s->shifted, 0, sizeof(s->shifted));
    memset(s->wide, 0, sizeof(s->wide));
    for (s->begin = start; s->begin < start + count; s->begin = s->end) {
        const uint32_t rows = MIN(chunk, start + count - s->begin);
        s->end = s->begin + rows;
        const uint64_t off = (uint64_t) s->begin * m->nb[1];
        if (o->ctx->diag.op_idx && off < m->size) {
            const uint64_t bytes = (uint64_t) (rows - 1) * m->nb[1] + s->nk * sizeof(__fp16);
            qurt_mem_cache_clean((qurt_addr_t) (m->data + off), (size_t) MIN(bytes, m->size - off),
                                 QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);
        }
        work_queue_run(o->ctx->hvx_queue, htp_fa_scan_worker, s, MIN(n, rows));
        restore |= htp_fa_block_yield(o->ctx);
    }
    for (uint32_t i = 0; i < n; ++i) {
        if (s->shifted[i]) o->fa_shifts = s->shifts;
        if (s->wide[i]) o->fa_wide_mask = true;
    }
#if __HVX_ARCH__ == 73
    if (slot) {
        if (!o->fa_shifts && o->fa_wide_mask) {
            slot->shift_off = HTP_FA_SHIFT_NONE_WIDE;
        } else {
            htp_v73_fa_cache_shifts(o->ctx, slot, o->fa_shifts, count);
        }
    }
#endif
    return restore;
}

// Reuse the whole-mask result across kernels and block shapes.
static int htp_fa_run(struct htp_ops_context * o, int (*run)(struct htp_ops_context *), bool prefill) {
    o->fa_wide_mask = false;
    const struct htp_tensor * m = o->src[3];
    if (!m || !m->data) return run(o);
    struct htp_context * ctx = o->ctx;
    const uint32_t nq = o->src[0]->ne[1], nk = o->src[1]->ne[1];
    const bool cache = m->ne[2] == 1 && m->ne[3] == 1 && !htp_tensor_is_extended(m) &&
                       m->nb[1] >= nk * sizeof(__fp16);
    if (cache) {
        for (uint32_t e = 0; e < ctx->fa_mask_n; ++e) {
            if (ctx->fa_mask[e].unshifted &&
                htp_fa_cache_matches(ctx, e, (uint32_t) m->data, m->nb[1], nq, nk)) {
                o->fa_wide_mask = ctx->fa_mask[e].unshifted > 1;
                const int status = run(o);
                o->fa_wide_mask = false;
                return status;
            }
        }
    }
    const uint64_t rows = (uint64_t) nq * m->ne[2] * m->ne[3];
    if (!rows || !nk || nq > m->ne[1] || nk > m->ne[0] || rows > SIZE_MAX / sizeof(float)) {
        return HTP_STATUS_INVAL_PARAMS;
    }
    const struct htp_fa_kernel_params * p = (const struct htp_fa_kernel_params *) o->kernel_params;
    const bool defer = prefill && cache && htp_fa_defer(p, nq, nk);
    // Deferred HMX finishes all KV heads before preparing the next Q block.
    // Reuse the same storage even when a block needs multiple scan chunks.
    const size_t capacity = defer ? MIN(nq, p->Br) : (size_t) rows;
    float local[256];
    float * shifts = capacity <= 256 ? local : malloc(capacity * sizeof(float));
    if (!shifts) return HTP_STATUS_INTERNAL_ERR;
    struct htp_fa_scan scan = { .mask = m, .scratch = ctx->vtcm_base, .shifts = shifts, .nq = nq, .nk = nk };
    if (defer) {
        o->fa_pending = &scan;
        const int status = run(o);
        o->fa_pending = NULL;
        o->fa_shifts = NULL;
        o->fa_wide_mask = false;
        if (shifts != local) free(shifts);
        return status;
    }
    // The first op starts with a clean D-cache. Later ops can overwrite a
    // mask via bypass DMA. Refresh the region read by the cached HVX scan,
    // excluding unused padding at the end of the last plane.
    if (ctx->diag.op_idx && !htp_tensor_is_extended(m) && m->size) {
        const uint64_t span = (uint64_t) (m->ne[3] - 1) * m->nb[3] + (uint64_t) (m->ne[2] - 1) * m->nb[2] +
                              (uint64_t) (nq - 1) * m->nb[1] + nk * sizeof(__fp16);
        qurt_mem_cache_clean((qurt_addr_t) m->data, (size_t) MIN(span, m->size), QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);
    }
#if __HVX_ARCH__ == 73
    // Fetch one shared decode row after invalidation, before the first HVX read.
    if (cache && nq == 1 && nk >= 512 && nk <= 8192 && p->G == 8 && p->kernel_type == HTP_FA_KERNEL_HMX_F16) {
        hex_l2fetch((const void *) (uintptr_t) m->data, nk * sizeof(__fp16), m->nb[1], 1);
    }
#endif
    const uint32_t n = MIN(o->n_hvx, (uint32_t) rows);
    if (htp_tensor_is_extended(m) && ctx->vtcm_size < n * 16384u) {
        if (shifts != local) free(shifts);
        return HTP_STATUS_VTCM_TOO_SMALL;
    }
    const uint32_t chunk = MAX(1u, HTP_FA_SCAN_ELEMS / nk);
    while (scan.begin < rows) {
        scan.end = MIN(scan.begin + chunk, (uint32_t) rows);
        work_queue_run(ctx->hvx_queue, htp_fa_scan_worker, &scan, n);
        scan.begin = scan.end;
#ifdef HTP_YIELD_IN_OPS
        if (atomic_load(&ctx->vtcm_needs_release)) htp_vtcm_yield(ctx);
#endif
    }
    #pragma clang loop vectorize(disable)
    for (uint32_t i = 0; i < n; ++i) {
        if (scan.shifted[i]) o->fa_shifts = shifts;
        if (scan.wide[i]) o->fa_wide_mask = true;
    }
    const int status = run(o);
    if (status == HTP_STATUS_OK && !o->fa_shifts && cache) {
        htp_fa_cache_unshifted(ctx, (uint32_t) m->data, m->nb[1], nq, nk, o->fa_wide_mask);
    }
    o->fa_shifts = NULL;
    o->fa_wide_mask = false;
    if (shifts != local) free(shifts);
    return status;
}
