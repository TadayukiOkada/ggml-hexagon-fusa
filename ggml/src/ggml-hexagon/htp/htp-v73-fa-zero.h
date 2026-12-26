#pragma once

#include "flash-attn-ops.h"
#include "hvx-utils.h"
#include "hvx-reduce.h"

// Four consecutive heads must share the mask and use halfword S tiles.
// The centered variant preserves the pair kernel's F16 row sums on v73.
static inline bool htp_fa_mask_quad(uint32_t group, bool by_word, bool shifted) {
#if __HVX_ARCH__ == 73
    (void) shifted;
#else
    if (shifted) return false;
#endif
    return (group & 3u) == 0u && !by_word;
}

// Only a low run of active 32-column tiles has no gaps. The all-ones
// sentinel also covers blocks wider than the 32-bit mask.
static inline bool htp_fa_quad_prefix(uint32_t cmask, size_t kv_rows, size_t * cols) {
#if __HVX_ARCH__ == 73
    if (cmask != 0 && (cmask & (cmask + 1u)) == 0) {
        *cols = cmask == ~0u ? kv_rows : hex_smin(kv_rows, 32u * (32u - (uint32_t) __builtin_clz(cmask)));
        return true;
    }
#else
    (void) cmask;
    (void) kv_rows;
    (void) cols;
#endif
    return false;
}

// Track all-zero masks only for prefill shapes that benefit from skipping
// mask loads. Keep the original row sums even when the DMA is skipped:
// pairs for G=1/2, groups of four for G=4/8.
static inline bool htp_fa_track_zero(uint32_t G, uint32_t Bc) {
#if __HVX_ARCH__ == 73
    return ((G == 1 || G == 2) && Bc == 384) ||
           (G == 4 && Bc >= 384 && Bc <= 512) || (G == 8 && Bc == 128);
#else
    (void) G;
    (void) Bc;
    return false;
#endif
}

// With one query, these eight rows share a single mask. The existing
// block flags identify zero blocks without a tile scan. Transposed QK
// stores pairs of halves in word lanes, so the quad worker deals by word.
static inline bool htp_fa_single_row_zero(uint32_t G, uint32_t Bc) {
#if __HVX_ARCH__ == 73
    return G == 8 && (Bc == 128 || Bc == 256);
#else
    (void) G;
    (void) Bc;
    return false;
#endif
}

// The two-row kernel converts each product to SF before adding the two
// lanes. Keep the QF addition for the original four-row kernel.
static inline HVX_Vector htp_fa_sum_lanes(HVX_VectorPair p, bool pairs) {
    if (pairs) {
        return Q6_Vqf32_vadd_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(p)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(p)));
    }
    return Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p));
}

static inline HVX_VectorPair htp_fa_finish_pair(HVX_Vector a, HVX_Vector b) {
    a = hvx_vec_reduce_sum_f32(a);
    b = hvx_vec_reduce_sum_f32(b);
    return Q6_W_vcombine_VV(hvx_vec_f32_to_f16(b, b), hvx_vec_f32_to_f16(a, a));
}

// Match the two-row worker's F16 lane for each query head. A horizontal
// sum can round differently in different lanes of the same vector.
static inline HVX_Vector htp_fa_pack_pair_sums(HVX_VectorPair a, HVX_VectorPair b, unsigned row) {
    const unsigned off = 2 * row;
    const HVX_Vector ab = Q6_V_vmux_QVV(Q6_Q_vsetq_R(off + 2), Q6_V_lo_W(a), Q6_V_hi_W(a));
    const HVX_Vector cd = Q6_V_vmux_QVV(Q6_Q_vsetq_R(off + 6), Q6_V_lo_W(b), Q6_V_hi_W(b));
    const HVX_Vector sums = Q6_V_vmux_QVV(Q6_Q_vsetq_R(off + 4), ab, cd);
    return Q6_V_lo_W(hvx_vec_f16_to_f32(Q6_V_vror_VR(sums, off)));
}

// For these widths at most 16 column bits are used. During a scan bit 31
// accumulates nonzero lanes, including -inf, across workers' disjoint
// tiles and successive strips. Ignore the sign of zero and padded lanes.
#define HTP_FA_ZERO_BIT (1u << 31)

// On v73 accumulate one tag per F16 lane. Only -inf sets bit 15.
// Other values contribute their magnitude bits, so both zeros contribute
// nothing. OR preserves both facts even if different rows set them.
static inline HVX_Vector htp_fa_mask_tags(HVX_Vector v, HVX_Vector neg_inf) {
    const HVX_Vector mag = Q6_V_vand_VV(v, Q6_Vh_vsplat_R(0x7fff));
    const HVX_VectorPred hidden = Q6_Q_vcmp_eq_VhVh(v, neg_inf);
#if __HVX_ARCH__ == 73
    return Q6_V_vmux_QVV(hidden, Q6_Vh_vsplat_R(0x8000), mag);
#else
    const HVX_VectorPred zero = Q6_Q_vcmp_eq_VhVh(mag, Q6_V_vzero());
    return Q6_V_vand_QV(Q6_Q_not_Q(Q6_Q_or_QQ(zero, hidden)), Q6_Vh_vsplat_R(1));
#endif
}

// Each half of the returned word contains the OR of alternating lanes.
static inline uint32_t htp_fa_reduce_tags(HVX_Vector v) {
    v = Q6_V_vor_VV(v, Q6_V_vror_VR(v, 64));
    v = Q6_V_vor_VV(v, Q6_V_vror_VR(v, 32));
    v = Q6_V_vor_VV(v, Q6_V_vror_VR(v, 16));
    v = Q6_V_vor_VV(v, Q6_V_vror_VR(v, 8));
    v = Q6_V_vor_VV(v, Q6_V_vror_VR(v, 4));
    return Q6_R_vextract_VR(v, 0);
}

static inline bool htp_fa_has_nonbinary(HVX_Vector tags) {
    return (htp_fa_reduce_tags(tags) & 0x7fff7fffu) != 0;
}

// Keep one marker per block in the cached tile mask. A fully hidden
// block must stay inactive. Never mark a block if the scan was skipped.
static inline uint32_t htp_fa_fold_zero(uint32_t * tiles, uint32_t n, uint32_t any, bool binary) {
    if (any & HTP_FA_ZERO_BIT) {
        for (uint32_t i = 0; i < n; ++i) tiles[i] &= ~HTP_FA_ZERO_BIT;
    } else if (binary && any) {
        tiles[0] |= HTP_FA_ZERO_BIT;
    }
    return any & ~HTP_FA_ZERO_BIT;
}

// Strip the cached marker from the working copy before any HMX or HVX
// consumer. The per-op eligibility checks are independent of the cache key.
static inline const uint8_t * htp_fa_unpack_zero(uint8_t * zero, uint32_t (*tiles)[FA_MAX_ROW_TILES],
                                                 const uint16_t * active, uint32_t count, bool eligible) {
    bool found = false;
    for (uint32_t s = 0; s < count; ++s) {
        uint32_t * first = tiles[active[s]];
        zero[s] = (*first & HTP_FA_ZERO_BIT) != 0;
        *first &= ~HTP_FA_ZERO_BIT;
        found |= zero[s];
    }
    return eligible && found ? zero : NULL;
}

// A null buffer here denotes an all-zero block on v73.
static inline bool htp_fa_implicit_zero(const __fp16 * row) {
#if __HVX_ARCH__ == 73
    return row == NULL;
#else
    (void) row;
    return false;
#endif
}

// The same decision controls enqueue, prefetch and dequeue, including
// the first block when restarting a KV head after a VTCM release.
static inline const struct htp_tensor * htp_fa_step_mask(const struct htp_tensor * mask,
                                                        const uint8_t * zero, uint32_t step) {
    return zero && zero[step] ? NULL : mask;
}
