#pragma once

// Included after the generic FWHT store in hmx-mm-w8a8-kernels.h.
static __attribute__((always_inline)) inline void htp_q8_0_fwht32_store(
        HVX_Vector lo[8],
        HVX_Vector hi[8],
        HVX_Vector * restrict tile_dst,
        HVX_Vector * restrict v_sum_w,
        HVX_Vector * restrict v_l1_w) {
#if __HVX_ARCH__ == 73
    // Two saturated doublings and vround are equivalent to a rounded
    // shift by six. Both round negative ties toward positive infinity.
    const HVX_Vector one = Q6_Vb_vsplat_R(1);
    hmx_w8a8_fwht8_i16_inplace(lo);
    hmx_w8a8_fwht8_i16_inplace(hi);
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        HVX_Vector w = Q6_Vb_vasr_VhVhR_rnd_sat(hi[t], lo[t], 6);
        tile_dst[t] = w;
        *v_sum_w = Q6_Vw_vrmpyacc_VwVbVb(*v_sum_w, w, one);
        *v_l1_w  = Q6_Vw_vrmpyacc_VwVubVb(*v_l1_w, Q6_Vb_vabs_Vb(w), one);
    }
#else
    hmx_w8a8_fwht32_s345_store(lo, hi, tile_dst, v_sum_w, v_l1_w, 6);
#endif
}
