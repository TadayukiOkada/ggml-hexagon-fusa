#pragma once

#include "hvx-sigmoid.h"

// For the 1024 possible FP16 mantissas the Q14 reciprocal rm is in [8196, 16384].
// With biased exponent e, the reciprocal exponent is 29 - e for rm < 16384.
// Adding rm >> 3 includes the implicit 1, so start one exponent lower.
// At rm == 16384 this also carries into the next exponent, exactly as normalization does.
static inline HVX_Vector htp_v73_inverse_pos_f16(HVX_Vector a) {
    const HVX_Vector rm = hvx_vec_recip_xp1_O3_unsigned(Q6_Vh_vasl_VhR(a, 6));
    const HVX_Vector e  = Q6_V_vand_VV(a, Q6_Vh_vsplat_R(0xfc00));
    return Q6_Vh_vadd_VhVh(Q6_Vh_vsub_VhVh(Q6_Vh_vsplat_R(28 << 10), e), Q6_Vuh_vlsr_VuhR(rm, 3));
}
