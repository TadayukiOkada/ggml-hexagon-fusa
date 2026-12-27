#pragma once

#include "htp-v73-sigmoid.h"

// The single-vector sigmoid pipeline is worthwhile on long contiguous tiles.
static __attribute__((noinline)) void htp_v73_ssm_silu_512(HVX_Vector * restrict buf) {
    _Pragma("clang loop unroll(disable)")
    for (uint32_t i = 0; i < 512; ++i) {
        const HVX_Vector u   = buf[i];
        const HVX_Vector sig = hvx_vec_fast_sigmoid_f16_with_inverse(u, htp_v73_inverse_pos_f16);
        buf[i] = hvx_vec_mul_f16_f16(u, sig);
    }
}
