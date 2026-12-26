#pragma once

#include "htp-v73-sigmoid.h"

// Only select the measured, single-device, single-group pipeline. Keep the
// normal worker partition, tail stores and VTCM layout for all shapes.
static inline bool htp_v73_use_swiglu(const struct htp_ops_context * o, const struct htp_mm_kernel_params * p,
                                      int rows, int dst_stride) {
    const struct htp_tensor * act = o->src[2];
    return p->kernel_type == HTP_MM_KERNEL_HMX_W8A8_2D && (p->flags & HTP_MM_FLAG_PIPELINE) &&
           p->glu_op == HTP_OP_GLU_SWIGLU && p->norm_w_idx && p->hmx_n_groups == 1 &&
           o->n_hvx == 4 && o->ctx->mdev.count <= 1 && rows == 512 && dst_stride == 512 &&
           p->m_chunk == 512 && p->n_chunk == 512 && o->src[0]->type == HTP_TYPE_Q4_0 &&
           o->src[0]->ne[1] == 7680 && act->ne[0] == 2048 &&
           act->type == HTP_TYPE_F16 && o->dst->type == HTP_TYPE_F16;
}

static inline HVX_Vector htp_v73_swiglu_row(HVX_Vector lo, HVX_Vector hi, uint32_t scale,
                                            HVX_Vector w0, HVX_Vector w1) {
    const HVX_Vector a = hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(lo), scale);
    const HVX_Vector b = hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(hi), scale);
    return hvx_vec_qf32_to_f16_clamped(Q6_Vqf32_vmpy_Vqf32Vqf32(a, w0), Q6_Vqf32_vmpy_Vqf32Vqf32(b, w1));
}

// Combine adjacent 32-column tiles before spilling the low qf32 half.
// The output order and the two qf32 multiplies match w8a8_sm_eval_1g_tile_*.
static __attribute__((noinline)) void htp_v73_swiglu_pack(
        const uint8_t * restrict data, const float * restrict dw, const uint32_t * restrict da,
        HVX_Vector * restrict out) {
    const HVX_Vector sign = Q6_Vb_vsplat_R(0x80);
    const HVX_Vector w0   = hvx_vec_f32_to_qf32(hvx_vmem(dw));
    const HVX_Vector w1   = hvx_vec_f32_to_qf32(hvx_vmem(dw + 32));
    #pragma clang loop unroll(disable)
    for (uint32_t q = 0; q < 8; ++q) {
        const uint8_t * p = data + 128 * q;
        const HVX_VectorPair lo = Q6_W_vshuff_VVR(
            Q6_V_vxor_VV(hvx_vmem(p), sign), hvx_vmem(p + HTP_MM_HMX_TILE_SIZE), -1);
        const HVX_VectorPair hi = Q6_W_vshuff_VVR(
            Q6_V_vxor_VV(hvx_vmem(p + 2 * HTP_MM_HMX_TILE_SIZE), sign), hvx_vmem(p + 3 * HTP_MM_HMX_TILE_SIZE), -1);
        const HVX_VectorPair a = Q6_Ww_vunpack_Vh(Q6_V_lo_W(lo));
        const HVX_VectorPair b = Q6_Ww_vunpack_Vh(Q6_V_lo_W(hi));
        const HVX_VectorPair c = Q6_Ww_vunpack_Vh(Q6_V_hi_W(lo));
        const HVX_VectorPair d = Q6_Ww_vunpack_Vh(Q6_V_hi_W(hi));
        out[0] = htp_v73_swiglu_row(Q6_V_lo_W(a), Q6_V_lo_W(b), da[0], w0, w1);
        out[1] = htp_v73_swiglu_row(Q6_V_hi_W(a), Q6_V_hi_W(b), da[1], w0, w1);
        out[2] = htp_v73_swiglu_row(Q6_V_lo_W(c), Q6_V_lo_W(d), da[2], w0, w1);
        out[3] = htp_v73_swiglu_row(Q6_V_hi_W(c), Q6_V_hi_W(d), da[3], w0, w1);
        da  += 4;
        out += 4;
    }
}

static __attribute__((noinline)) void htp_v73_swiglu_store(
        __fp16 * restrict dst, size_t stride, const HVX_Vector * restrict gate, const HVX_Vector * restrict up) {
    #pragma clang loop unroll(disable)
    for (uint32_t i = 0; i < 32; ++i) {
        const HVX_Vector g   = gate[i];
        const HVX_Vector sig = hvx_vec_fast_sigmoid_f16_with_inverse(g, htp_v73_inverse_pos_f16);
        hvx_vmem(dst + i * stride) = Q6_Vhf_equals_Vqf16(
            Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(g, sig), up[i]));
    }
}
