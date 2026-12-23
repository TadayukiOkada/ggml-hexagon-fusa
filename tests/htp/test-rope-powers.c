// The ROPE angle powers of the fork (htp-v73-rope.h) on the v73 simulator: reads rope-scales.bin (F32), writes
// scale^0 .. scale^31 for each to rope-powers.bin; run-scale-sim.py --rope-powers checks them against F64.
#include <stdio.h>
#include <qurt.h>
#include <qurt_hvx.h>
#include "hvx-utils.h"
#include "htp-v73-rope.h"

#define N 8192

static float s[N];
static float y[N][32] __attribute__((aligned(128)));

int main(void) {
    if (qurt_hvx_lock(QURT_HVX_MODE_128B) != 0) return 2;
    FILE * f = fopen("rope-scales.bin", "rb");
    if (!f || fread(s, sizeof(float), N, f) != N || fclose(f) != 0) return 3;
    const unsigned long long t0 = qurt_get_core_pcycles();
    for (int i = 0; i < N; ++i) {
        htp_v73_rope_theta_powers(y[i], s[i]);
    }
    printf("BENCH rope theta powers %.0f pcycles\n", (double) (qurt_get_core_pcycles() - t0) / N);
    f = fopen("rope-powers.bin", "wb");
    if (!f || fwrite(y, sizeof(y[0]), N, f) != N || fclose(f) != 0) return 4;
    printf("PASS rope-powers: outputs written\n");
    return 0;
}
