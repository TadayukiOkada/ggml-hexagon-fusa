#ifndef HTP_V73_TANH_H
#define HTP_V73_TANH_H

#include "hvx-utils.h"
#include "hvx-sigmoid.h"

// fork: FP16 tanh for the logit softcap of flash attention and for the F16 TANH op.
// hvx_vec_tanh_f16 computes 2 * sigmoid(2x) - 1 in FP16. Around x = 0 the subtraction cancels and leaves an
// absolute error of about 1e-3 (4.3e-3 max over finite x), which a softcap (30 to 50) then multiplies: attention
// scores a few hundredths off, and FLASH_ATTN_EXT with softcap 30 at 90% of its NMSE limit on average, above it in
// some runs. This version is odd, stays within 2.2 FP16 ulp for all finite x and takes fewer cycles
// (tests/htp/run-scale-sim.py --tanh-f16). The F16 GEGLU op keeps the shared function: its gate multiplies
// the error by x / 2, which is small where tanh cancels, and its results (Gemma 4) stay as they are.
#if __HVX_ARCH__ == 73
static inline HVX_Vector htp_v73_tanh_f16(HVX_Vector x) {
    const HVX_Vector v_one = Q6_Vh_vsplat_R(0x3c00);
    // min(|x|, 4.6875): tanh rounds to 1 from there on, and e below stays a normal number (infinity and NaN: +-1)
    const HVX_Vector z = Q6_Vuh_vmin_VuhVuh(Q6_V_vand_VV(x, Q6_Vh_vsplat_R(0x7fff)), Q6_Vh_vsplat_R(0x44b0));

    // z < 1: z + z * t * (c0 + c1 * t + c2 * t^2), t = z^2 (relative error of the fit 1.6e-4)
    const HVX_Vector t = hvx_vec_mul_f16_f16(z, z);
    HVX_Vector       p = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(t, Q6_Vh_vsplat_R(0xa705)), Q6_Vh_vsplat_R(0x2fb3));
    p                  = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(p, t), Q6_Vh_vsplat_R(0xb54d));
    p                  = Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(p, t), z);
    const HVX_Vector y_small = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(p, z));

    // z >= 1: 1 - 2 * m, m = e / (1 + e), e = exp(-2z) <= 0.136, so m = e + e^2 * (-1 + 0.875 * e) to 3.5e-5
    const HVX_Vector e = hvx_vec_exp2_neg_f16(hvx_vec_mul_f16_f16(z, Q6_Vh_vsplat_R(0xc1c5)));  // -2 * log2(e)
    HVX_Vector       d = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(e, Q6_Vh_vsplat_R(0x3b00)), Q6_Vh_vsplat_R(0xbc00));
    d                  = Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(d, e), e);
    const HVX_Vector m = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(d, e));
    // The subtraction is done in Q14, qf16 has too few bits near 1. m is a normal number, so adding to its
    // exponent scales it: mq = 2 * m in Q14
    const HVX_Vector mq      = Q6_Vh_equals_Vhf(Q6_Vh_vadd_VhVh(m, Q6_Vh_vsplat_R(15 << 10)));
    const HVX_Vector y_large = Q6_Vh_vsub_VhVh(Q6_Vhf_equals_Vh(Q6_Vh_vsub_VhVh(Q6_Vh_vsplat_R(1 << 14), mq)),
                                               Q6_Vh_vsplat_R(14 << 10));

    const HVX_Vector y = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(v_one, z), y_small, y_large);
    return Q6_V_vor_VV(y, Q6_V_vand_VV(x, Q6_Vh_vsplat_R(0x8000)));
}

// tanh of the F16 TANH op fused with SCALE: arguments and results in F32, the function in F16
static inline void htp_v73_tanh_pair_f16_f32(HVX_Vector u_lo, HVX_Vector u_hi, HVX_Vector * restrict y_lo, HVX_Vector * restrict y_hi) {
    const HVX_Vector vmax = hvx_vec_splat_f32(8.0f);  // keeps the conversion to F16 in range, tanh is 1 there
    const HVX_Vector vmin = hvx_vec_splat_f32(-8.0f);
    u_lo = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(u_lo, vmin), vmax);
    u_hi = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(u_hi, vmin), vmax);
    const HVX_VectorPair y = hvx_vec_f16_to_f32_shuff(htp_v73_tanh_f16(hvx_vec_f32_to_f16_shuff(u_lo, u_hi)));
    *y_lo = Q6_V_lo_W(y);
    *y_hi = Q6_V_hi_W(y);
}
#else
static inline HVX_Vector htp_v73_tanh_f16(HVX_Vector x) {
    return hvx_vec_tanh_f16(x);
}
#endif

#endif // HTP_V73_TANH_H
