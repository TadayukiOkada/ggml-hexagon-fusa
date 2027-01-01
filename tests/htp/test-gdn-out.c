// The F16 result of GATED_DELTA_NET of the fork (htp-v73-gdn.h) on the v73 simulator: reads gdn-in.bin (inter and intra
// tiles, F16), writes scale * (inter + intra) of the fork for S_v 128, of upstream's qf16 arithmetic (a copy, without the
// row order) and of the fork for S_v 64 to gdn-out.bin; run-scale-sim.py --gdn-out checks them against F64.
#include <stdio.h>
#include <qurt.h>
#include <qurt_hvx.h>
#include "hvx-utils.h"
#include "htp-v73-gdn.h"

#define S_V 128
#define N   64  // calls of 64 tokens
#define LEN (64 * S_V)

static __fp16 in[2][N][LEN] __attribute__((aligned(128)));
static __fp16 out[3][N][LEN] __attribute__((aligned(128)));

// gdn_hvx_phase5 of upstream (llama.cpp v1.3.0, #34902), with the tile order of the input kept
static __attribute__((noinline)) void upstream(__fp16 * o, const __fp16 * a, const __fp16 * b, HVX_Vector vscale_hf) {
    for (int i = 0; i < LEN / 64; ++i) {
        hvx_vmem(o + i * 64) = Q6_Vhf_equals_Wqf32(Q6_Wqf32_vmpy_Vqf16Vhf(
            Q6_Vqf16_vadd_VhfVhf(hvx_vmem(a + i * 64), hvx_vmem(b + i * 64)), vscale_hf));
    }
}

static __attribute__((noinline)) void fork(__fp16 * o, const __fp16 * a, const __fp16 * b, HVX_Vector vscale_hf) {
    htp_v73_gdn_store_out_f16(o, a, b, S_V, vscale_hf);
}

int main(void) {
    if (qurt_hvx_lock(QURT_HVX_MODE_128B) != 0) return 2;
    FILE * f = fopen("gdn-in.bin", "rb");
    if (!f || fread(in, sizeof(in), 1, f) != 1 || fclose(f) != 0) return 3;
    const HVX_Vector s32   = hvx_vec_splat_f32(0.08838834764831845f);  // 1 / sqrt(128)
    const HVX_Vector scale = hvx_vec_f32_to_f16_shuff(s32, s32);
    unsigned long long t[2];
    for (int v = 0; v < 2; ++v) {
        t[v] = qurt_get_core_pcycles();
        for (int i = 0; i < N; ++i) {
            (v ? upstream : fork)(out[v][i], in[0][i], in[1][i], scale);
        }
        t[v] = qurt_get_core_pcycles() - t[v];
    }
    const HVX_Vector scale64 = hvx_vec_splat_f16(0.125f);  // 1 / sqrt(64); the first half of every input
    for (int i = 0; i < N; ++i) {
        htp_v73_gdn_store_out_f16(out[2][i], in[0][i], in[1][i], 64, scale64);
    }
    printf("BENCH gdn out, 64 tokens of 128: %.0f pcycles (upstream's arithmetic without the row order: %.0f)\n",
           (double) t[0] / N, (double) t[1] / N);
    f = fopen("gdn-out.bin", "wb");
    if (!f || fwrite(out, sizeof(out), 1, f) != 1 || fclose(f) != 0) return 4;
    printf("PASS gdn-out: outputs written\n");
    return 0;
}
