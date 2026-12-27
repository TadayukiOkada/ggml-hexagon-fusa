#pragma once

#include "hvx-reduce.h"
#include "hvx-inverse.h"
#include "hvx-sqrt.h"

// Preserve the per-row reduction order, interleaving independent pairs.
static inline void htp_v73_rms_norm_pairs_f16(
        uint8_t * restrict curr_buf, size_t row_bytes, const HVX_Vector * restrict v_w,
        int nvec, HVX_Vector denom_v, HVX_Vector epsilon_v) {
    for (unsigned int base = 0; base < 4; base += 2) {
        HVX_Vector * row[2];
        HVX_Vector sum0[2], sum1[2], scale[2];
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            row[t] = (HVX_Vector *) (curr_buf + (base + t) * row_bytes);
            sum0[t] = sum1[t] = Q6_V_vzero();
        }
        for (int i = 0; i < nvec; ++i) {
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                HVX_Vector v = row[t][i];
                HVX_VectorPair sq = Q6_Wqf32_vmpy_VhfVhf(v, v);
                sum0[t] = Q6_Vqf32_vadd_Vqf32Vqf32(sum0[t], Q6_V_lo_W(sq));
                sum1[t] = Q6_Vqf32_vadd_Vqf32Vqf32(sum1[t], Q6_V_hi_W(sq));
            }
        }
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            HVX_Vector sum = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(sum0[t], sum1[t]));
            HVX_Vector mean = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(hvx_vec_reduce_sum_f32(sum), denom_v), epsilon_v);
            scale[t] = hvx_vec_rsqrt_f32(Q6_Vsf_equals_Vqf32(mean));
        }
        const HVX_Vector one = Q6_Vh_vsplat_R(0x3c00);
        for (int i = 0; i < nvec; ++i) {
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                HVX_VectorPair p = Q6_Wqf32_vmpy_VhfVhf(row[t][i], one);
                HVX_Vector ws0 = Q6_Vqf32_vmpy_VsfVsf(v_w[2 * i], scale[t]);
                HVX_Vector ws1 = Q6_Vqf32_vmpy_VsfVsf(v_w[2 * i + 1], scale[t]);
                HVX_Vector r0 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(p), ws0);
                HVX_Vector r1 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(p), ws1);
                row[t][i] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(r1, r0));
            }
        }
    }
}

// Keep the lower 16 bits used by the generic path, saturate to 255,
// and reserve byte zero for the same reason the generic path clamps to 1.
static inline HVX_Vector htp_v73_pack_activations(HVX_Vector y0, HVX_Vector y1, HVX_Vector y2, HVX_Vector y3) {
    HVX_Vector lo = Q6_Vh_vpacke_VwVw(y1, y0);
    HVX_Vector hi = Q6_Vh_vpacke_VwVw(y3, y2);
    return Q6_Vub_vmax_VubVub(Q6_Vub_vpack_VhVh_sat(hi, lo), Q6_Vb_vsplat_R(1));
}

// Reduce four nonnegative per-row vectors into repeating lanes [0,1,2,3].
// Evaluate scale and reciprocal once for all four rows, then broadcast.
static inline void htp_v73_quant_scales_f16(
        HVX_Vector h0, HVX_Vector h1, HVX_Vector h2, HVX_Vector h3, uint32_t valid_rows,
        float * d_a_out, HVX_Vector * inv0, HVX_Vector * inv1, HVX_Vector * inv2, HVX_Vector * inv3) {
    const HVX_Vector v_one_f16 = hvx_vec_splat_f16(1.0f);
    HVX_Vector vmax0 = (valid_rows > 0) ? Q6_Vsf_equals_Vqf32(Q6_V_lo_W(Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(h0), v_one_f16))) : Q6_V_vzero();
    HVX_Vector vmax1 = (valid_rows > 1) ? Q6_Vsf_equals_Vqf32(Q6_V_lo_W(Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(h1), v_one_f16))) : Q6_V_vzero();
    HVX_Vector vmax2 = (valid_rows > 2) ? Q6_Vsf_equals_Vqf32(Q6_V_lo_W(Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(h2), v_one_f16))) : Q6_V_vzero();
    HVX_Vector vmax3 = (valid_rows > 3) ? Q6_Vsf_equals_Vqf32(Q6_V_lo_W(Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(h3), v_one_f16))) : Q6_V_vzero();

    HVX_VectorPair p02 = Q6_W_vshuff_VVR(vmax2, vmax0, -4);
    HVX_VectorPair p13 = Q6_W_vshuff_VVR(vmax3, vmax1, -4);
    HVX_Vector m02 = Q6_Vsf_vmax_VsfVsf(Q6_V_lo_W(p02), Q6_V_hi_W(p02));
    HVX_Vector m13 = Q6_Vsf_vmax_VsfVsf(Q6_V_lo_W(p13), Q6_V_hi_W(p13));
    HVX_VectorPair all = Q6_W_vshuff_VVR(m13, m02, -4);
    HVX_Vector mx = Q6_Vsf_vmax_VsfVsf(Q6_V_lo_W(all), Q6_V_hi_W(all));
    mx = Q6_Vsf_vmax_VsfVsf(mx, Q6_V_vror_VR(mx, 64));
    mx = Q6_Vsf_vmax_VsfVsf(mx, Q6_V_vror_VR(mx, 32));
    mx = Q6_Vsf_vmax_VsfVsf(mx, Q6_V_vror_VR(mx, 16));
    const HVX_Vector v_inv_127 = hvx_vec_splat_f32(1.0f / 127.0f);
    const HVX_Vector v_127     = hvx_vec_splat_f32(127.0f);
    const HVX_Vector v_eps     = hvx_vec_splat_f32(1e-30f);

    hvx_vec_store_u(d_a_out, 4 * sizeof(float), hvx_vec_mul_f32_f32(mx, v_inv_127));
    HVX_Vector scaled = hvx_vec_mul_f32_f32(hvx_vec_inverse_f32(mx), v_127);
    HVX_Vector inv = hvx_vec_f32_to_qf32(Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(mx, v_eps), scaled, Q6_V_vzero()));
    HVX_VectorPair eo = Q6_W_vdeal_VVR(inv, inv, -4);
    HVX_VectorPair even = Q6_W_vdeal_VVR(Q6_V_lo_W(eo), Q6_V_lo_W(eo), -4);
    HVX_VectorPair odd = Q6_W_vdeal_VVR(Q6_V_hi_W(eo), Q6_V_hi_W(eo), -4);
    *inv0 = Q6_V_lo_W(even);
    *inv1 = Q6_V_lo_W(odd);
    *inv2 = Q6_V_hi_W(even);
    *inv3 = Q6_V_hi_W(odd);
}
