// FP16 tanh of the fork (htp-v73-tanh.h) over every FP16 input, on the v73 simulator.
// Writes tanh-f16.bin (uint16 out[65536] of the kernel, of its F32 pair form for TANH fused with SCALE, and of
// upstream's hvx_vec_tanh_f16 for comparison); run-scale-sim.py --tanh-f16 checks the values against numpy. BENCH lines: tanh * cap.
#include <stdint.h>
#include <stdio.h>
#include <qurt.h>
#include <qurt_hvx.h>
#include "hvx-utils.h"
#include "htp-v73-tanh.h"

#define NX 65536

static uint16_t x[NX] __attribute__((aligned(128)));
static uint16_t y[NX] __attribute__((aligned(128)));

static inline HVX_Vector tanh_pair(HVX_Vector v) {
    HVX_VectorPair p = hvx_vec_f16_to_f32_shuff(v);
    HVX_Vector     lo, hi;
    htp_v73_tanh_pair_f16_f32(Q6_V_lo_W(p), Q6_V_hi_W(p), &lo, &hi);
    return hvx_vec_f32_to_f16_shuff(lo, hi);
}

#define RUN(label, fn)                                                                                  \
    do {                                                                                                \
        for (int i = 0; i < NX; i += 64) {                                                              \
            *(HVX_Vector *) (y + i) = fn(*(const HVX_Vector *) (x + i));                                \
        }                                                                                               \
        if (fwrite(y, 2, NX, f) != NX) return 5;                                                        \
        const HVX_Vector   cap = hvx_vec_splat_f16(30.0f);                                              \
        unsigned long long t0  = 0;                                                                     \
        for (int k = 0; k < 5; ++k) { /* the first pass warms the cache */                              \
            if (k == 1) t0 = qurt_get_core_pcycles();                                                   \
            for (int i = 0; i < 2048; i += 64) {                                                        \
                *(HVX_Vector *) (y + i) = hvx_vec_mul_f16_f16(fn(*(const HVX_Vector *) (x + i)), cap);  \
            }                                                                                           \
            asm volatile("" : : "r"(y) : "memory");                                                     \
        }                                                                                               \
        printf("BENCH %-22s %.1f pcycles/vector\n", label,                                              \
               (double) (qurt_get_core_pcycles() - t0) / 4 / 32);                                       \
    } while (0)

int main(void) {
    if (qurt_hvx_lock(QURT_HVX_MODE_128B) != 0) return 2;
    for (int i = 0; i < NX; ++i) x[i] = (uint16_t) i;
    FILE * f = fopen("tanh-f16.bin", "wb");
    if (!f) return 4;
    RUN("tanh (fork)", htp_v73_tanh_f16);
    RUN("tanh pair (fork)", tanh_pair);
    RUN("hvx_vec_tanh_f16", hvx_vec_tanh_f16);
    if (fclose(f) != 0) return 6;
    // F32 values outside the F16 range reach the pair form only (SCALE before TANH)
    const float u[4] = { __builtin_inff(), -__builtin_inff(), 1e30f, -1e30f };
    for (int i = 0; i < 4; ++i) {
        HVX_Vector lo, hi;
        htp_v73_tanh_pair_f16_f32(hvx_vec_splat_f32(u[i]), hvx_vec_splat_f32(u[i]), &lo, &hi);
        const float v = hvx_vec_get_f32(lo), w = hvx_vec_get_f32(hi), r = i & 1 ? -1.0f : 1.0f;
        // qf32 may be one F32 ulp off
        if (!(__builtin_fabsf(v - r) < 1e-6f && __builtin_fabsf(w - r) < 1e-6f)) {
            printf("FAIL pair form of %g: %g %g\n", u[i], v, w);
            return 7;
        }
    }
    printf("PASS tanh-f16: outputs written\n");
    return 0;
}
