// Cycle counts on the v73 simulator for one 2560-element row in VTCM (one HVX thread):
// exact F16 SCALE (offset 0), the scalar loop (any offset), upstream's qf32 F16 path (inexact),
// and F32 SCALE of the same element count.
#include <stdio.h>
#include <string.h>
#include <HAP_vtcm_mgr.h>
#include <qurt.h>
#include <qurt_hvx.h>
#include "hvx-utils.h"

#define N    2560
#define REPS 16

static void scalar_row(uint8_t * restrict dst, const uint8_t * restrict src, const int n, const float scale,
                       const float offset) {
    hvx_scale_offset_f16_scalar_loop();
}

static void qf32_row(uint8_t * restrict dst, const uint8_t * restrict src, const int n, const float scale,
                     const float offset) {
    HVX_Vector *       vdst = (HVX_Vector *) dst;
    const HVX_Vector * vsrc = (const HVX_Vector *) src;
    HVX_Vector         vs   = hvx_vec_splat_f32(scale);
    HVX_Vector         vo   = hvx_vec_splat_f32(offset);
    for (int i = 0; i < n / 64; ++i) {
        HVX_VectorPair p  = hvx_vec_f16_to_f32(vsrc[i]);
        HVX_Vector     r0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(p), vs), vo));
        HVX_Vector     r1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(p), vs), vo));
        vdst[i]           = hvx_vec_f32_to_f16(r0, r1);
    }
}

int main(void) {
    if (qurt_hvx_lock(QURT_HVX_MODE_128B) != 0) return 2;
    uint8_t * base = HAP_request_VTCM(256 * 1024, 1);
    if (!base) return 3;
    uint16_t * src = (uint16_t *) base;
    uint16_t * dst = (uint16_t *) (base + 64 * 1024);
    float *    s32 = (float *) (base + 128 * 1024);
    float *    d32 = (float *) (base + 192 * 1024);
    uint32_t   r   = 12345;
    for (int i = 0; i < N; ++i) {
        r      = r * 1103515245u + 12345u;
        src[i] = (uint16_t) (0x2000 + (r >> 16) % 0x2800) | (uint16_t) ((r & 1) << 15);   // normal values
        s32[i] = (float) i * 0.001f;
    }
    const float scale = 0.22f;
    unsigned long long t0, t1;

#define BENCH(label, call)                                                                    \
    do {                                                                                      \
        call;                                                                                 \
        t0 = qurt_get_core_pcycles();                                                         \
        for (int k = 0; k < REPS; ++k) {                                                      \
            call;                                                                             \
            asm volatile("" : : "r"(dst), "r"(d32) : "memory"); /* keep every rep */          \
        }                                                                                     \
        t1 = qurt_get_core_pcycles();                                                         \
        printf("BENCH %-28s %8llu pcycles/row  %.3f /elem\n", label, (t1 - t0) / REPS,      \
               (double) (t1 - t0) / REPS / N);                                                \
    } while (0)

    BENCH("f16 exact HVX (offset 0)", hvx_scale_offset_f16_aa((uint8_t *) dst, (const uint8_t *) src, N, scale, 0.0f));
    BENCH("f16 scalar loop", scalar_row((uint8_t *) dst, (const uint8_t *) src, N, scale, 0.0f));
    BENCH("f16 qf32 HVX (upstream)", qf32_row((uint8_t *) dst, (const uint8_t *) src, N, scale, 0.0f));
    BENCH("f32 qf32 HVX", hvx_scale_f32_aa((uint8_t *) d32, (const uint8_t *) s32, N, scale));
    printf("PASS bench\n");
    return 0;
}
