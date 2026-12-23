#ifndef HTP_V73_ROPE_H
#define HTP_V73_ROPE_H

// Not in upstream: the powers theta_scale^0 .. ^31 of the ROPE angles, for HTP generations below v79.
//
// Upstream squares theta_scale four times in qf32 without rounding in between, and multiplies the results. The qf32
// product of two unnormalized qf32 products is inexact on v73: for some theta_scale the powers from ^8 on are off, by
// anything from 1e-5 to far more than their value, e.g. 64 dims with freq_base 2e6 or 768 dims with 1e4.
// Rounding to F32 after every product keeps the error below 1.3e-6 (tests/htp/run-scale-sim.py --rope-powers).

#include "hvx-utils.h"

static inline void htp_v73_rope_theta_powers(float * dst, float theta_scale) {
    static const int32_t lane_idx[32] __attribute__((aligned(128))) = {
         0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15,
        16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
    };
    const HVX_Vector v_idx = *(const HVX_Vector *) lane_idx;
    HVX_Vector       v     = hvx_vec_splat_f32(1.0f);
    HVX_Vector       p     = hvx_vec_splat_f32(theta_scale);

    #pragma clang loop unroll(full)
    for (int bit = 0; bit < 5; ++bit) {
        const HVX_Vector     mask = Q6_V_vsplat_R(1 << bit);
        const HVX_VectorPred q    = Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(v_idx, mask), mask);
        v = Q6_V_vmux_QVV(q, hvx_vec_mul_f32_f32(v, p), v);
        if (bit < 4) {
            p = hvx_vec_mul_f32_f32(p, p);
        }
    }

    hvx_vmemu(dst) = v;
}

#endif /* HTP_V73_ROPE_H */
