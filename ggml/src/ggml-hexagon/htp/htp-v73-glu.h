#ifndef HTP_V73_GLU_H
#define HTP_V73_GLU_H

#if __HVX_ARCH__ == 73

#include <stddef.h>
#include <stdint.h>

#include "hvx-base.h"

// fork: fast single-pass HTP v73 FP16 GEGLU store using a 4-segment cubic polynomial
// for the identity gelu_tanh(g) = max(g, 0) - |g| * sigmoid(-2*sqrt(2/pi)*|g|*(1 + 0.044715*g^2)).
// Fits -g(a) * 8192 in Q13 over [0, 4.0] with exact endpoints (p(0) == -4096, p(4.0) == 0,
// p <= 0 everywhere) and max sigmoid-term error <= 4.25e-4 across [0, 4.0] (GELU error
// |g|*delta_s <= 1.7e-3 near |g|=4, below FP16 ulp 3.9e-3; NaN gate clamps to 0).
static inline HVX_Vector hvx_vec_gelu_qf16_v73(HVX_Vector g) {
    const HVX_Vector v_abs_mask  = Q6_Vh_vsplat_R(0x7FFF);
    const HVX_Vector v_amax      = Q6_Vh_vsplat_R(0x4400);  // 4.0f
    const HVX_Vector v_exp13     = Q6_Vh_vsplat_R(0x3400);  // +13 to fp16 exponent (* 8192)
    const HVX_Vector v_inv_scale = Q6_Vh_vsplat_R(0x0800);  // 2^-13
    const HVX_Vector v_zero      = Q6_V_vzero();

    const HVX_Vector a  = Q6_V_vand_VV(g, v_abs_mask);
    const HVX_Vector z  = Q6_Vuh_vmin_VuhVuh(a, v_amax);
    const HVX_Vector y  = Q6_Vh_vadd_VhVh(z, v_exp13);
    const HVX_Vector t  = Q6_Vh_equals_Vhf(y);
    const HVX_Vector vx = Q6_Vh_vasl_VhR(t, 1);

    HVX_Vector p = Q6_Vh_vlut4_VuhPh(vx, 0x040F1F633492A8FBull);
    p            = Q6_Vh_vmps_VhVhVuhPuh_sat(p, vx, 0x16FE8DC7D7F513C1ull);
    p            = Q6_Vh_vmpa_VhVhVuhPuh_sat(p, vx, 0x15C66C2E96DF6725ull);
    p            = Q6_Vh_vmps_VhVhVuhPuh_sat(p, vx, 0x06E31BEF24092000ull);

    // Multiply by z before 2^-13: Vqf16 has a 5-bit exponent [-15, 16], so z * 2^-13
    // would underflow for |z| < 0.25.
    const HVX_Vector p_hf      = Q6_Vhf_equals_Vh(p);
    const HVX_Vector neg_pz_qf = Q6_Vqf16_vmpy_VhfVhf(p_hf, z);
    const HVX_Vector neg_ag_qf = Q6_Vqf16_vmpy_Vqf16Vhf(neg_pz_qf, v_inv_scale);
    const HVX_Vector pos_g     = Q6_Vhf_vmax_VhfVhf(g, v_zero);
    return Q6_Vqf16_vadd_Vqf16Vhf(neg_ag_qf, pos_g);
}

static __attribute__((noinline)) void hmx_glu_geglu_store_strip_f16_v73(
        void * restrict dst_ptr,
        size_t dst_stride,
        const HVX_Vector * restrict g_f16,
        const HVX_Vector * restrict u_f16,
        HVX_Vector * restrict scratch,
        uint32_t n_rows) {
    (void) scratch;
    __fp16 * restrict dst = (__fp16 *) dst_ptr;
    #pragma clang loop unroll_count(2)
    for (uint32_t k = 0; k < n_rows; ++k) {
        const HVX_Vector gelu_qf = hvx_vec_gelu_qf16_v73(g_f16[k]);
        const HVX_Vector out     = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(gelu_qf, u_f16[k]));
        hvx_vmem(dst + (size_t) k * dst_stride) = out;
    }
}

static __attribute__((noinline)) void hmx_glu_geglu_store_tail_f16_v73(
        void * restrict dst_ptr,
        size_t dst_stride,
        const HVX_Vector * restrict g_hf,
        const HVX_Vector * restrict u_hf,
        uint32_t rows_and_bytes) {
    __fp16 * restrict dst         = (__fp16 *) dst_ptr;
    const uint32_t    valid_rows  = rows_and_bytes >> 16;
    const size_t      valid_bytes = rows_and_bytes & 0xffffu;
    #pragma clang loop unroll(disable)
    for (uint32_t k = 0; k < valid_rows; ++k) {
        const HVX_Vector gelu_qf = hvx_vec_gelu_qf16_v73(g_hf[k]);
        const HVX_Vector out     = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(gelu_qf, u_hf[k]));
        hvx_vec_store_u(dst + (size_t) k * dst_stride, valid_bytes, out);
    }
}

#endif /* __HVX_ARCH__ == 73 */

#endif /* HTP_V73_GLU_H */
