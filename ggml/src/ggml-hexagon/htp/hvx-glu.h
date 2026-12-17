#ifndef HVX_GLU_H
#define HVX_GLU_H

#include "htp-ops.h"
#include "hvx-utils.h"
#include "hvx-sigmoid.h"

// Shared GLU activation helpers for matmul-ops.c, glu-ops.c, unary-ops.c, and lora-ops.c.

static inline HVX_Vector hvx_glu_geglu_arg_f16(HVX_Vector x) {
    // 0.5 * x * (1 + tanh(inner)) = x * sigmoid(2 * inner)
    const HVX_Vector v_c0 = hvx_vec_splat_f16(2.0f * 0.7978845608028654f * 0.044715f);
    const HVX_Vector v_c1 = hvx_vec_splat_f16(2.0f * 0.7978845608028654f);
    const HVX_Vector x2   = hvx_vec_mul_f16_f16(x, x);
    const HVX_Vector poly = hvx_vec_add_f16_f16(hvx_vec_mul_f16_f16(x2, v_c0), v_c1);
    return hvx_vec_mul_f16_f16(x, poly);
}

static inline HVX_Vector hvx_glu_geglu_arg_f32(HVX_Vector x) {
    const HVX_Vector v_c0 = hvx_vec_splat_f32(2.0f * 0.7978845608028654f * 0.044715f);
    const HVX_Vector v_c1 = hvx_vec_splat_f32(2.0f * 0.7978845608028654f);
    const HVX_Vector x2   = hvx_vec_mul_f32_f32(x, x);
    const HVX_Vector poly = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(x2, v_c0), v_c1);
    return hvx_vec_mul_f32_f32(x, poly);
}

#define HVX_GLU_ARG_SWIGLU_F16(x)       (x)
#define HVX_GLU_ARG_SWIGLU_F32(x)       (x)
#define HVX_GLU_ARG_GEGLU_F16(x)        hvx_glu_geglu_arg_f16(x)
#define HVX_GLU_ARG_GEGLU_F32(x)        hvx_glu_geglu_arg_f32(x)
#define HVX_GLU_ARG_GEGLU_QUICK_F16(x)  hvx_vec_mul_f16_f16((x), hvx_vec_splat_f16(1.702f))
#define HVX_GLU_ARG_GEGLU_QUICK_F32(x)  hvx_vec_mul_f32_f32((x), hvx_vec_splat_f32(1.702f))

// Per-vector GLU activations (fork). The GLU ops and the matmul/LoRA stores both use these
// operations, so fused and separate results are the same on every HVX generation.
static const float GELU_COEF_A     = 0.044715f;
static const float SQRT_2_OVER_PI  = 0.79788456080286535587989211986876f;

// The gate factor gelu(x) of geglu, with the tanh approximation (the operations of hvx_geglu_f32_aa())
static inline HVX_Vector hvx_vec_geglu_gate_f32(HVX_Vector x) {
    const HVX_Vector v_coef_a_times_sqrt = hvx_vec_splat_f32(GELU_COEF_A * SQRT_2_OVER_PI);
    const HVX_Vector v_sqrt_2_pi         = hvx_vec_splat_f32(SQRT_2_OVER_PI);
    const HVX_Vector v_one               = hvx_vec_splat_f32(1.0f);
    const HVX_Vector v_max_exp           = hvx_vec_splat_f32(87.0f);
    const HVX_Vector v_min_exp           = hvx_vec_splat_f32(-87.0f);

    HVX_Vector x2    = hvx_vec_mul_f32_f32(x, x);
    HVX_Vector coef  = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(x2, v_coef_a_times_sqrt), v_sqrt_2_pi);
    HVX_Vector inner = hvx_vec_mul_f32_f32(x, coef);
    HVX_Vector y2    = hvx_vec_add_f32_f32(inner, inner);
    HVX_Vector sig2y = hvx_vec_fast_sigmoid_f32_guard_2it(y2, v_one, v_max_exp, v_min_exp);

    return hvx_vec_mul_f32_f32(x, sig2y);
}

// geglu(x, g) = gelu(x) * g
static inline HVX_Vector hvx_vec_geglu_f32(HVX_Vector x, HVX_Vector g) {
    return hvx_vec_mul_f32_f32(hvx_vec_geglu_gate_f32(x), g);
}

// The gate factor x * sigmoid(x) of swiglu (the sigmoid pass and the first mul of the SWIGLU op)
static inline HVX_Vector hvx_vec_swiglu_gate_f32(HVX_Vector x) {
    const HVX_Vector one     = hvx_vec_splat_f32(1.f);
    const HVX_Vector max_exp = hvx_vec_splat_f32(87.f);
    const HVX_Vector min_exp = hvx_vec_splat_f32(-87.f);

    HVX_Vector sig = hvx_vec_fast_sigmoid_f32_guard(x, one, max_exp, min_exp);
    return hvx_vec_mul_f32_f32(x, sig);
}

// swiglu(x, g) = x * sigmoid(x) * g
static inline HVX_Vector hvx_vec_swiglu_f32(HVX_Vector x, HVX_Vector g) {
    return hvx_vec_mul_f32_f32(hvx_vec_swiglu_gate_f32(x), g);  // HVX_OP_MUL_F32 of the mul-mul pass
}

#endif /* HVX_GLU_H */
