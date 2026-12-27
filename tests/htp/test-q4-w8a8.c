// Compare the v73 tile step with the generic two-shift rounding sequence.
#include <stdio.h>
#include <string.h>
#include <qurt_hvx.h>
#include "matmul-hmx-w8a8.h"
#include "hmx-mm-w8a8-kernels.h"

static int check(int batch) {
    uint8_t src[512] __attribute__((aligned(VLEN)));
    int8_t lo[512], hi[512], mul[128];
    HVX_Vector ref[8], out[8], m;
    HVX_Vector sum = Q6_V_vzero(), l1 = Q6_V_vzero();
    HVX_Vector ref_sum = sum, ref_l1 = l1;

    // Every packed byte with every signed multiplier, including -128 * -128.
    for (int i = 0; i < 128; ++i) {
        mul[i] = 128 * (batch % 2) + i - 128;
    }
    memcpy(&m, mul, sizeof(m));
    for (int i = 0; i < 512; ++i) {
        src[i] = 4 * (batch / 2) + i / 128;
        lo[i] = ((src[i] & 15) - 8) * 16;
        hi[i] = ((src[i] >> 4) - 8) * 16;
    }
    for (int i = 0; i < 4; ++i) {
        HVX_Vector q0, q1;
        memcpy(&q0, lo + i * 128, sizeof(q0));
        memcpy(&q1, hi + i * 128, sizeof(q1));
        hmx_w8a8_rescale_pair_wb(q0, q1, m, ref, i, &ref_sum, &ref_l1);
    }
    rescale_q4_0_tile_step(src, out, m, Q6_Vb_vsplat_R(0xf0), Q6_Vb_vsplat_R(0x88), &sum, &l1);
    return memcmp(out, ref, sizeof(out)) || memcmp(&sum, &ref_sum, sizeof(sum)) ||
           memcmp(&l1, &ref_l1, sizeof(l1));
}

// Compare joint four-row reduction with independent per-row scales and reciprocals.
static int check_activations(void) {
    for (unsigned lane = 0; lane < 32; ++lane) {
        HVX_Vector h[4], inv[4];
        for (unsigned r = 0; r < 4; ++r) {
            __fp16 values[64] = {0};
            const unsigned i = (lane + 7 * r) % 32;
            values[i] = values[i + 32] = (__fp16) (lane == 0 ? 0 : (r + 1) * (lane + 1));
            memcpy(&h[r], values, sizeof(values));
        }
        for (unsigned valid = 0; valid <= 4; ++valid) {
            float scales[4];
            htp_v73_quant_scales_f16(h[0], h[1], h[2], h[3], valid, scales, &inv[0], &inv[1], &inv[2], &inv[3]);
            for (unsigned r = 0; r < 4; ++r) {
                HVX_VectorPair p = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(h[r]), hvx_vec_splat_f16(1.0f));
                HVX_Vector mx = r < valid ? hvx_vec_reduce_max_f32(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(p))) : Q6_V_vzero();
                HVX_Vector scale = hvx_vec_mul_f32_f32(mx, hvx_vec_splat_f32(1.0f / 127.0f));
                HVX_Vector factor = hvx_vec_mul_f32_f32(hvx_vec_inverse_f32(mx), hvx_vec_splat_f32(127.0f));
                HVX_Vector ref = hvx_vec_f32_to_qf32(Q6_V_vmux_QVV(
                    Q6_Q_vcmp_gt_VsfVsf(mx, hvx_vec_splat_f32(1e-30f)), factor, Q6_V_vzero()));
                if (memcmp(&scale, &scales[r], sizeof(float)) || memcmp(&ref, &inv[r], sizeof(ref))) {
                    return 1;
                }
            }
        }
    }

    // Exercise every signed low halfword, including both saturation boundaries.
    for (int base = -32768; base < 32768; base += 128) {
        int32_t input[128];
        uint8_t expected[128];
        for (int i = 0; i < 128; ++i) {
            int n = base + i;
            input[i] = n;
            expected[i] = n < 1 ? 1 : n > 255 ? 255 : n;
        }
        HVX_Vector v[4];
        memcpy(v, input, sizeof(v));
        HVX_Vector packed = htp_v73_pack_activations(v[0], v[1], v[2], v[3]);
        if (memcmp(&packed, expected, sizeof(expected))) {
            return 2;
        }
    }
    return 0;
}

int main(void) {
    if (qurt_hvx_lock(QURT_HVX_MODE_128B) != 0) {
        return 1;
    }
    int result = check_activations();
    if (result != 0) {
        qurt_hvx_unlock();
        printf("W8A8 activation mismatch in check %d\n", result);
        return 1;
    }
    for (int batch = 0; batch < 128; ++batch) {
        if (check(batch)) {
            qurt_hvx_unlock();
            printf("Q4_0 W8A8 mismatch in batch %d\n", batch);
            return 1;
        }
    }
    qurt_hvx_unlock();
    puts("PASS v73 Q4_0 W8A8 tiles, sums and L1 norms");
    return 0;
}
