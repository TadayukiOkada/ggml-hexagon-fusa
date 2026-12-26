#pragma once

// v73 Q4_0 only. Subtracting one for the high nibble keeps the product
// in [-16257, 16383], so a rounded shift by 7 matches doubling then vround.
// Double the low product without saturation so 16384 wraps to -32768.
static inline void htp_v73_q4_rescale_pair_wb(
        HVX_Vector v_q0,
        HVX_Vector v_q1,
        HVX_Vector v_m_b4,
        HVX_Vector * restrict tile_dst,
        int pair_idx,
        HVX_Vector * restrict v_sum_w,
        HVX_Vector * restrict v_l1_w) {

    HVX_Vector     v_neg1_h   = Q6_Vh_vsplat_R(-1);
    HVX_VectorPair vp_tie_adj = Q6_W_vcombine_VV(v_neg1_h, v_neg1_h);
    HVX_VectorPair vp_p01     = Q6_Wh_vmpy_VbVb(v_q0, v_m_b4);
    HVX_VectorPair vp_p23     = Q6_Wh_vmpyacc_WhVbVb(vp_tie_adj, v_q1, v_m_b4);

    const HVX_VectorPair doubled = Q6_Wh_vadd_WhWh(vp_p01, vp_p01);
    HVX_Vector v_W0 = Q6_Vb_vround_VhVh_sat(Q6_V_hi_W(doubled), Q6_V_lo_W(doubled));
    HVX_Vector v_W1 = Q6_Vb_vasr_VhVhR_rnd_sat(Q6_V_hi_W(vp_p23), Q6_V_lo_W(vp_p23), 7);
    hmx_w8a8_store_and_accum_pair(tile_dst, pair_idx, v_W0, v_W1, v_sum_w, v_l1_w);
}
