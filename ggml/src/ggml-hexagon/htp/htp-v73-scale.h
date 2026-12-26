#ifndef HTP_V73_SCALE_H
#define HTP_V73_SCALE_H

#include <stdbool.h>
#include <stdint.h>
#if defined(__HVX_ARCH__) && __HVX_ARCH__ < 79
#include "hvx-reduce.h"
#endif

// fork: F32 SCALE of indices and small tensors in IEEE arithmetic below v79.
// HVX qf32 below v79 can land one F32 step below the exact value: 0 * -1 + 15 gives 14.999999.
// A cast to I32 truncates that to 14. llama.cpp computes recurrent rollback slots
// (ARANGE -> SCALE(-1, K - 1) -> I32) and backend sampler indices this way, producing off-by-one
// indices. Keep the small-tensor fallback for indices split across devices. Large
// non-index tensors keep the HVX loop. On v79+, HVX qf32 is exact on integers.
#define HTP_V73_SCALE_EXACT_MAX_ELEMS 512u

static inline bool htp_v73_scale_f32_use_exact(uint64_t n_elems, bool index) {
#if __HVX_ARCH__ < 79
    return index || n_elems <= HTP_V73_SCALE_EXACT_MAX_ELEMS;
#else
    (void) n_elems;
    (void) index;
    return false;
#endif
}

// For unit scales bound both integer operands by 2^23 so the sum fits
// exactly in F32. Check the input bits after a round trip through int32.
// If any lane fails, recompute the row in IEEE arithmetic from the input.
#if defined(__HVX_ARCH__) && __HVX_ARCH__ < 79
static inline uint32_t htp_v73_scale_integer_prefix(float * restrict dst, const float * restrict src,
                                                     uint32_t n, float scale, float bias) {
    if (n < 32 || (scale != 1.f && scale != -1.f) || bias == 0.f ||
        !(bias >= -8388608.f && bias <= 8388608.f) || (float) (int32_t) bias != bias ||
        (((uintptr_t) src | (uintptr_t) dst) & 127u)) {
        return 0;
    }
    // Skip a speculative vector pass on typical fractional data. The loop
    // still checks every lane, including signed zero and mixed inputs.
    const float first = src[0];
    if (!(first >= -8388608.f && first <= 8388608.f) || (float) (int32_t) first != first) {
        return 0;
    }
    const HVX_Vector offset = Q6_V_vsplat_R((int32_t) bias);
    const HVX_Vector limit = Q6_V_vsplat_R(0x4b000001); // first F32 above 2^23
    HVX_Vector invalid = Q6_V_vzero();
    const uint32_t end = n & ~31u;
    for (uint32_t i = 0; i < end; i += 32) {
        const HVX_Vector x = hvx_vmem(src + i);
        const HVX_Vector mag = Q6_V_vand_VV(x, Q6_V_vsplat_R(0x7fffffff));
        const HVX_VectorPred bounded = Q6_Q_vcmp_gt_VwVw(limit, mag);
        const HVX_Vector ints = Q6_Vw_equals_Vsf(Q6_V_vmux_QVV(bounded, x, Q6_V_vzero()));
        const HVX_VectorPred same = Q6_Q_vcmp_eq_VwVw(x, Q6_Vsf_equals_Vw(ints));
        invalid = Q6_V_vor_VV(invalid, Q6_V_vand_QR(Q6_Q_not_Q(same), 1));
        const HVX_Vector sum = scale == 1.f ? Q6_Vw_vadd_VwVw(offset, ints) : Q6_Vw_vsub_VwVw(offset, ints);
        hvx_vmem(dst + i) = Q6_Vsf_equals_Vw(sum);
    }
    return Q6_R_vextract_VR(hvx_vec_reduce_max_i32(invalid), 0) ? 0 : end;
}
#endif

// Separate IEEE F32 multiply and add (no FMA contraction; vectorizing would bring qf32 back).
// Skips the addition when bias == 0.0f so signed zero matches ggml-cpu's b == 0.0f branch.
static inline void htp_v73_scale_f32_exact(float * restrict dst, const float * restrict src, uint32_t n, float scale, float bias) {
#pragma clang fp contract(off)
    if (bias == 0.0f) {
#pragma clang loop vectorize(disable) interleave(disable)
        for (uint32_t i = 0; i < n; ++i) {
            dst[i] = src[i] * scale;
        }
        return;
    }
    uint32_t first = 0;
#if defined(__HVX_ARCH__) && __HVX_ARCH__ < 79
    first = htp_v73_scale_integer_prefix(dst, src, n, scale, bias);
#endif
#pragma clang loop vectorize(disable) interleave(disable)
    for (uint32_t i = first; i < n; ++i) {
        const float m = src[i] * scale;
        dst[i] = m + bias;
    }
}

#endif // HTP_V73_SCALE_H
