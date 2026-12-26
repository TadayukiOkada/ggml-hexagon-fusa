// Check all signed halfwords, including negative ties and saturation.
#include <stdio.h>
#include <string.h>
#include <qurt_hvx.h>
#include "matmul-hmx-w8a8.h"
#include "hmx-mm-w8a8-kernels.h"

static int check(int first, int row) {
    HVX_Vector lo[8] = {0}, hi[8] = {0}, ref_lo[8], ref_hi[8];
    int16_t a[64], b[64];
    for (int i = 0; i < 64; ++i) {
        a[i] = first + i;
        b[i] = -1 - a[i];
    }
    // A single nonzero row maps to a signed copy in every output row.
    memcpy(&lo[row], a, sizeof(a));
    memcpy(&hi[row], b, sizeof(b));
    memcpy(ref_lo, lo, sizeof(lo));
    memcpy(ref_hi, hi, sizeof(hi));
    HVX_Vector dst[8], ref[8];
    HVX_Vector sum = Q6_V_vsplat_R(17), l1 = Q6_V_vsplat_R(29);
    HVX_Vector ref_sum = sum, ref_l1 = l1;
    hmx_w8a8_fwht32_s345_store(ref_lo, ref_hi, ref, &ref_sum, &ref_l1, 6);
    htp_q8_0_fwht32_store(lo, hi, dst, &sum, &l1);
    return memcmp(dst, ref, sizeof(dst)) || memcmp(&sum, &ref_sum, sizeof(sum)) ||
           memcmp(&l1, &ref_l1, sizeof(l1));
}

int main(void) {
    if (qurt_hvx_lock(QURT_HVX_MODE_128B) != 0) {
        return 1;
    }
    for (int first = -32768; first < 32768; first += 64) {
        if (check(first, 0) || check(first, 7)) {
            printf("Q8_0 FWHT mismatch in block starting at %d\n", first);
            qurt_hvx_unlock();
            return 2;
        }
    }
    qurt_hvx_unlock();
    puts("PASS v73 Q8_0 FWHT tiles, sums and L1 norms");
    return 0;
}
