#pragma once

// Included after hmx-mm-f16-kernels.h. Use its 4-bit tile shuffle and FP16
// scaling, replacing the signed unpack and integer conversion with vlut16.
static void htp_v73_dequant_q4_0(const tiled_dequantize_state_t * state,
                                uint32_t start_tile, uint32_t end_tile) {
    if (start_tile >= end_tile) {
        return;
    }

    // vlut16 reads the low halfword of word q. All q - 8 are exact in FP16.
    static const __fp16 lut[64] __attribute__((aligned(VLEN))) = {
        -8, 0, -7, 0, -6, 0, -5, 0, -4, 0, -3, 0, -2, 0, -1, 0,
         0, 0,  1, 0,  2, 0,  3, 0,  4, 0,  5, 0,  6, 0,  7, 0,
    };
    const HVX_Vector table = hvx_vmem(lut);
    const HVX_Vector mask = Q6_Vb_vsplat_R(0x0f);
    const size_t stride = htp_tensor_get_tile_padded_size(HTP_TYPE_Q4_0);
    const uint8_t * restrict src = state->src + (size_t) start_tile * stride;
    __fp16 * restrict dst = state->dst + (size_t) start_tile * HTP_MM_HMX_TILE_N_ELMS;

    // Each 32x32 tile has 512 packed bytes followed by 32 scales. Prepare
    // the next scales only while they belong to this worker's tile range.
    HVX_Vector sc = hvx_vmem(src + 512);
    HVX_Vector scale = Q6_V_lo_W(Q6_W_vshuff_VVR(sc, sc, -2));
    #pragma clang loop pipeline(disable) unroll(disable)
    for (uint32_t t = start_tile; t + 1 < end_tile; ++t) {
        sc = hvx_vmem(src + stride + 512);
        HVX_Vector next = Q6_V_lo_W(Q6_W_vshuff_VVR(sc, sc, -2));
        dequantize_4bit_lut_fp16_tile_step(src, dst, scale, table, mask);
        scale = next;
        src += stride;
        dst += HTP_MM_HMX_TILE_N_ELMS;
    }
    dequantize_4bit_lut_fp16_tile_step(src, dst, scale, table, mask);
}
