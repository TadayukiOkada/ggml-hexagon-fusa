#pragma once

#include <float.h>
#include <stdlib.h>
#include <qurt_memory.h>
#include "flash-attn-ops.h"
#include "hvx-fa-bias.h"
#include "htp-v73-fa.h"
#include "htp-v73-tanh.h"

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

static inline HVX_VectorPair htp_fa_zero_pair(void) {
    return Q6_W_vcombine_VV(Q6_V_vzero(), Q6_V_vzero());
}

// Mask lanes as F32 scores: ((mask - shift) + bias) * slope. The shift and slope are broadcast
// per row. The difference of two finite halves can reach 131008, so add the QK score before
// narrowing to F16: clamping the mask alone can swap the winning key. Hidden (-inf) lanes return
// a finite value. Apply the keep predicate of the original mask to the final score.
static inline HVX_VectorPair htp_fa_mask_f32(HVX_Vector mask, float shift, bool has_bias, HVX_VectorPair bias,
                                             bool has_alibi, HVX_Vector slope) {
    const HVX_VectorPred hidden = Q6_Q_vcmp_eq_VhVh(mask, Q6_Vh_vsplat_R(0xfc00));
    const HVX_VectorPair x = hvx_vec_f16_to_f32(Q6_V_vmux_QVV(hidden, Q6_V_vzero(), mask));
    HVX_Vector lo = Q6_V_lo_W(x), hi = Q6_V_hi_W(x);
    if (shift) {
        const HVX_Vector off = htp_fa_shift_vector(shift);
        lo = HVX_OP_SUB_F32(lo, off);
        hi = HVX_OP_SUB_F32(hi, off);
    }
    if (has_bias) {
        lo = HVX_OP_ADD_F32(lo, Q6_V_lo_W(bias));
        hi = HVX_OP_ADD_F32(hi, Q6_V_hi_W(bias));
    }
    if (has_alibi) {
        const HVX_Vector scale = Q6_V_lo_W(hvx_vec_f16_to_f32(slope));
        lo = HVX_OP_MUL_F32(lo, scale);
        hi = HVX_OP_MUL_F32(hi, scale);
    }
    return Q6_W_vcombine_VV(hi, lo);
}

// A finite QK plus a finite mask can overflow to a signed NaN on v73.
// Bound the half encoding by sign, reserving 0xfbff for hidden lanes.
static inline HVX_Vector htp_fa_add_score(HVX_Vector score, HVX_Vector mask) {
    const HVX_Vector sum = hvx_vec_add_f16_f16(score, mask);
    const HVX_Vector limit = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(Q6_V_vzero(), sum),
                                            Q6_Vh_vsplat_R(0xfbfe), Q6_Vh_vsplat_R(0x7bff));
    return Q6_Vuh_vmin_VuhVuh(sum, limit);
}

// Add an F32 mask to F16 scores, staying in F32 without F16 clamping.
// log2: the scores are scaled by log2(e), the mask is not.
static inline HVX_VectorPair htp_fa_add_score_f32_pair(HVX_Vector score, HVX_VectorPair mask, bool log2) {
    const HVX_VectorPair s = hvx_vec_f16_to_f32(score);
    HVX_Vector lo = Q6_V_lo_W(mask), hi = Q6_V_hi_W(mask);
    if (log2) {
        const HVX_Vector log2e = hvx_vec_splat_f32(1.4426950408889634f);
        lo = HVX_OP_MUL_F32(lo, log2e);
        hi = HVX_OP_MUL_F32(hi, log2e);
    }
    lo = HVX_OP_ADD_F32(Q6_V_lo_W(s), lo);
    hi = HVX_OP_ADD_F32(Q6_V_hi_W(s), hi);
    return Q6_W_vcombine_VV(hi, lo);
}

// Add an F32 mask to F16 scores and clamp only the sum, reserving 0xfbff for hidden lanes.
// log2: the scores are scaled by log2(e), the mask is not.
static inline HVX_Vector htp_fa_add_score_f32(HVX_Vector score, HVX_VectorPair mask, bool log2) {
    const HVX_VectorPair sum  = htp_fa_add_score_f32_pair(score, mask, log2);
    const HVX_Vector     vmax = hvx_vec_splat_f32(65504.0f);
    const HVX_Vector     vmin = hvx_vec_splat_f32(HTP_FA_M_INITIAL_VAL);
    const HVX_Vector     lo   = Q6_Vsf_vmin_VsfVsf(vmax, Q6_Vsf_vmax_VsfVsf(vmin, Q6_V_lo_W(sum)));
    const HVX_Vector     hi   = Q6_Vsf_vmin_VsfVsf(vmax, Q6_Vsf_vmax_VsfVsf(vmin, Q6_V_hi_W(sum)));
    return hvx_vec_f32_to_f16(lo, hi);
}

// True when an F16 row maximum is at or adjacent to the floor (-65472) or ceiling (+65504) clamp.
// Excludes hidden-only rows (0xfbff = -65504).
static inline bool htp_fa_f16_sat(uint16_t bits) {
    return (bits >= 0xfbfd && bits <= 0xfbfe) || (bits >= 0x7bfe && bits <= 0x7bff);
}

// F32 indexed bias always keeps the maximum in F32 across blocks.
static inline bool htp_fa_needs_recenter(bool bias_f32, uint16_t row_max, float m_prev, float l_prev) {
    // -65504 can be a real F32 maximum. If the next block is entirely
    // hidden, subtracting it from the half sentinel would give exp2(0).
    // A visible, non-saturated block always dominates that sentinel.
    return bias_f32 || htp_fa_f16_sat(row_max) ||
           (l_prev != 0.0f && (m_prev <= -65440.0f || m_prev >= 65472.0f) &&
            (m_prev != -65504.0f || row_max == 0xfbff));
}

// Expand a 64-lane F16 predicate into two 32-lane F32 predicates matching hvx_vec_f16_to_f32 lane order.
static inline void htp_fa_unpack_keep_pred(HVX_VectorPred q_keep, HVX_VectorPred * q_lo, HVX_VectorPred * q_hi) {
    const HVX_Vector     v_keep = Q6_V_vmux_QVV(q_keep, Q6_Vh_vsplat_R(1), Q6_V_vzero());
    const HVX_VectorPair vp     = Q6_Wuw_vunpack_Vuh(v_keep);
    *q_lo = Q6_Q_vcmp_gt_VwVw(Q6_V_lo_W(vp), Q6_V_vzero());
    *q_hi = Q6_Q_vcmp_gt_VwVw(Q6_V_hi_W(vp), Q6_V_vzero());
}

// The first update or a jump between distant maxima can exceed F16 range.
// The rescale factor already rounds to zero below -32 in either exponent base.
static inline HVX_Vector htp_fa_rescale_diff(HVX_Vector lo, HVX_Vector hi) {
    const HVX_Vector floor = hvx_vec_splat_f32(-32.0f);
    return hvx_vec_f32_to_f16(Q6_Vsf_vmax_VsfVsf(lo, floor), Q6_Vsf_vmax_VsfVsf(hi, floor));
}

// Keep the rescale of a row whose maximum did not change exactly 1.0 (0x3c00)
// so unchanged-max blocks do not compound hvx_vec_exp2_neg_f16(0) rounding
// across long KV caches (e.g. kv=20001 -> 313 blocks).
static inline HVX_Vector htp_fa_rescale_exp2(HVX_Vector diff_f16) {
    const HVX_Vector     res    = hvx_vec_exp2_neg_f16(diff_f16);
    const HVX_VectorPred q_same = Q6_Q_vcmp_eq_VhVh(Q6_V_vand_VV(diff_f16, Q6_Vh_vsplat_R(0x7fff)), Q6_V_vzero());
    return Q6_V_vmux_QVV(q_same, Q6_Vh_vsplat_R(0x3c00), res);
}

// F32 indexed bias uses two private gather vectors per chunk. After their
// last read we can keep the full scores there until the row maximum is known.
// The keep predicate includes both the mask and the final partial chunk.
static inline HVX_Vector htp_fa_center_cached_scores(const HVX_Vector * scores, HVX_VectorPred keep, HVX_Vector center) {
    HVX_VectorPred q_lo, q_hi;
    htp_fa_unpack_keep_pred(keep, &q_lo, &q_hi);
    const HVX_Vector lo = Q6_V_vmux_QVV(q_lo, scores[0], center);
    const HVX_Vector hi = Q6_V_vmux_QVV(q_hi, scores[1], center);
    const HVX_Vector d  = htp_fa_rescale_diff(HVX_OP_SUB_F32(lo, center), HVX_OP_SUB_F32(hi, center));
    return Q6_V_vmux_QVV(keep, d, Q6_Vh_vsplat_R(0xfbff));
}

// HMX FP16 rows with F32 bias, saturated scores or an out-of-range previous maximum.
// Consume the gathered F32 bias row if present. Write (score - m_new) clamped
// at -32 into row_buf (so the caller passes v_dup_m = 0) and return m_new.
static __attribute__((noinline)) float htp_fa_hmx_f16_recenter_row(
        const __fp16 * restrict s_ld_base,
        const __fp16 * restrict mask_row,
        HVX_Vector *            bias_rows,
        bool                    bias_f32,
        bool                    has_alibi,
        HVX_Vector              v_slope,
        bool                    has_softcap,
        float                   logit_softcap,
        float                   shift,
        uint32_t                r1,
        int                     s_deal,
        size_t                  kv_rows,
        uint32_t                cmask,
        float                   m_prev,
        float                   l_prev,
        HVX_Vector * restrict   row_buf) {
    const HVX_Vector v_threshold = Q6_Vh_vsplat_R(0xfc00);
    const HVX_Vector v_neg_inf   = Q6_Vh_vsplat_R(0xfbff);
    const HVX_Vector v_floor     = hvx_vec_splat_f32(-FLT_MAX);
    const HVX_Vector v_one_h     = Q6_Vh_vsplat_R(1);
    const HVX_Vector v_cap       = has_softcap ? hvx_vec_splat_f16((__fp16) logit_softcap) : Q6_V_vzero();
    HVX_Vector       v_max_lo    = v_floor;
    HVX_Vector       v_max_hi    = v_floor;
    HVX_Vector       v_any       = Q6_V_vzero();

    for (size_t c = 0; c < kv_rows; c += 64) {
        const size_t ci = c >> 6;
        if (cmask != ~0u && ((cmask >> (ci * 2u)) & 3u) == 0u) {
            continue;
        }
        const __fp16 *       in_dtile = s_ld_base + ci * HMX_FP16_TILE_N_ELMS * 2u;
        const HVX_Vector *   pv_s_in0 = ((const HVX_Vector *) in_dtile) + (r1 >> 1);
        const HVX_Vector *   pv_s_in1 = pv_s_in0 + 16;
        const HVX_VectorPair vp_s     = Q6_W_vdeal_VVR(*pv_s_in1, *pv_s_in0, s_deal);
        HVX_Vector           s        = (r1 & 1u) ? Q6_V_hi_W(vp_s) : Q6_V_lo_W(vp_s);
        if (has_softcap) {
            s = hvx_vec_mul_f16_f16(htp_v73_tanh_f16(s), v_cap);
        }
        const size_t         ne     = MIN(kv_rows - c, (size_t) 64);
        const HVX_Vector     v_mask = *(const HVX_Vector *) (mask_row + c);
        const HVX_VectorPred q_keep = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VhfVhf(v_mask, v_threshold),
                                                  Q6_Q_vsetq2_R(ne * sizeof(__fp16)));
        v_any = Q6_V_vor_VV(v_any, Q6_V_vmux_QVV(q_keep, v_one_h, Q6_V_vzero()));
        const HVX_VectorPair b_f32  = bias_rows ? fa_bias_load_f32(bias_rows, ci, bias_f32) : htp_fa_zero_pair();
        const HVX_VectorPair m_f32  = htp_fa_mask_f32(v_mask, shift, bias_rows != NULL, b_f32, has_alibi, v_slope);
        const HVX_VectorPair sc_f32 = htp_fa_add_score_f32_pair(s, m_f32, true);
        if (bias_f32) {
            bias_rows[2 * ci]     = Q6_V_lo_W(sc_f32);
            bias_rows[2 * ci + 1] = Q6_V_hi_W(sc_f32);
        }
        HVX_VectorPred       q_lo, q_hi;
        htp_fa_unpack_keep_pred(q_keep, &q_lo, &q_hi);
        v_max_lo = Q6_Vsf_vmax_VsfVsf(v_max_lo, Q6_V_vmux_QVV(q_lo, Q6_V_lo_W(sc_f32), v_floor));
        v_max_hi = Q6_Vsf_vmax_VsfVsf(v_max_hi, Q6_V_vmux_QVV(q_hi, Q6_V_hi_W(sc_f32), v_floor));
    }

    if (Q6_R_vextract_VR(hvx_vec_reduce_max_i32(v_any), 0) == 0) {
        for (size_t c = 0; c < kv_rows; c += 64) {
            const size_t ci = c >> 6;
            if (cmask != ~0u && ((cmask >> (ci * 2u)) & 3u) == 0u) {
                continue;
            }
            row_buf[ci] = v_neg_inf;
        }
        return m_prev;
    }

    const HVX_Vector v_blk_max = hvx_vec_reduce_max_f32(Q6_Vsf_vmax_VsfVsf(v_max_lo, v_max_hi));
    const float      blk_max   = hvx_vec_get_f32(v_blk_max);
    const float      m_new     = (l_prev == 0.0f) ? blk_max : (blk_max > m_prev ? blk_max : m_prev);
    const HVX_Vector v_m_new   = hvx_vec_splat_f32(m_new);

    for (size_t c = 0; c < kv_rows; c += 64) {
        const size_t ci = c >> 6;
        if (cmask != ~0u && ((cmask >> (ci * 2u)) & 3u) == 0u) {
            continue;
        }
        const size_t         ne     = MIN(kv_rows - c, (size_t) 64);
        const HVX_Vector     v_mask = *(const HVX_Vector *) (mask_row + c);
        const HVX_VectorPred q_keep = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VhfVhf(v_mask, v_threshold),
                                                  Q6_Q_vsetq2_R(ne * sizeof(__fp16)));
        if (bias_f32) {
            row_buf[ci] = htp_fa_center_cached_scores(bias_rows + 2 * ci, q_keep, v_m_new);
            continue;
        }
        const __fp16 *       in_dtile = s_ld_base + ci * HMX_FP16_TILE_N_ELMS * 2u;
        const HVX_Vector *   pv_s_in0 = ((const HVX_Vector *) in_dtile) + (r1 >> 1);
        const HVX_Vector *   pv_s_in1 = pv_s_in0 + 16;
        const HVX_VectorPair vp_s     = Q6_W_vdeal_VVR(*pv_s_in1, *pv_s_in0, s_deal);
        HVX_Vector           s        = (r1 & 1u) ? Q6_V_hi_W(vp_s) : Q6_V_lo_W(vp_s);
        if (has_softcap) {
            s = hvx_vec_mul_f16_f16(htp_v73_tanh_f16(s), v_cap);
        }
        const HVX_VectorPair b_f32  = bias_rows ? fa_bias_load_f32(bias_rows, ci, bias_f32) : htp_fa_zero_pair();
        const HVX_VectorPair m_f32  = htp_fa_mask_f32(v_mask, shift, bias_rows != NULL, b_f32, has_alibi, v_slope);
        const HVX_VectorPair sc_f32 = htp_fa_add_score_f32_pair(s, m_f32, true);
        HVX_VectorPred       q_lo, q_hi;
        htp_fa_unpack_keep_pred(q_keep, &q_lo, &q_hi);
        const HVX_Vector lo = Q6_V_vmux_QVV(q_lo, Q6_V_lo_W(sc_f32), v_m_new);
        const HVX_Vector hi = Q6_V_vmux_QVV(q_hi, Q6_V_hi_W(sc_f32), v_m_new);
        const HVX_Vector d  = htp_fa_rescale_diff(HVX_OP_SUB_F32(lo, v_m_new), HVX_OP_SUB_F32(hi, v_m_new));
        row_buf[ci]         = Q6_V_vmux_QVV(q_keep, d, v_neg_inf);
    }

    return m_new;
}

// Patch overridden F32 running maxima into a 64-row softmax tile pair.
// For lanes with l_prev == 0, match m_prev to m_curr so exp2(m_prev - m_curr) == 1.
static __attribute__((noinline)) void htp_fa_apply_m_override(
        HVX_Vector *  m_prev0, HVX_Vector * m_prev1,
        HVX_Vector *  m_curr0, HVX_Vector * m_curr1,
        HVX_Vector    l_prev0, HVX_Vector   l_prev1,
        const float * m_ov,    uint64_t     ov_mask) {
    float cur[64] __attribute__((aligned(128)));
    float prv[64] __attribute__((aligned(128)));
    float lpv[64] __attribute__((aligned(128)));
    hvx_vmem(&cur[0])  = *m_curr0;
    hvx_vmem(&cur[32]) = *m_curr1;
    hvx_vmem(&prv[0])  = *m_prev0;
    hvx_vmem(&prv[32]) = *m_prev1;
    hvx_vmem(&lpv[0])  = l_prev0;
    hvx_vmem(&lpv[32]) = l_prev1;
    while (ov_mask) {
        const unsigned lane = (unsigned) __builtin_ctzll(ov_mask);
        ov_mask &= ov_mask - 1;
        cur[lane] = m_ov[lane];
        if (lpv[lane] == 0.0f) {
            prv[lane] = m_ov[lane];
        }
    }
    *m_curr0 = hvx_vmem(&cur[0]);
    *m_curr1 = hvx_vmem(&cur[32]);
    *m_prev0 = hvx_vmem(&prv[0]);
    *m_prev1 = hvx_vmem(&prv[32]);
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
    // Before the cache lookup: a view with too few rows can match an entry of the same address.
    const uint64_t rows = (uint64_t) nq * m->ne[2] * m->ne[3];
    if (!rows || !nk || nq > m->ne[1] || nk > m->ne[0] || rows > SIZE_MAX / sizeof(float)) {
        return HTP_STATUS_INVAL_PARAMS;
    }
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
