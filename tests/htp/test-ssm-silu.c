// Compare both halves of the F16 input space with the paired v73 SSM epilogue.
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <qurt.h>
#include <qurt_hvx.h>
#include "hvx-sigmoid.h"
#include "htp/htp-v73-ssm.h"

static HVX_Vector input[512], expected[512];

int main(void) {
    if (qurt_hvx_lock(QURT_HVX_MODE_128B)) {
        return 1;
    }
    for (int base = 0; base < 65536; base += 32768) {
        for (int i = 0; i < 512; ++i) {
            uint16_t lanes[64];
            for (int j = 0; j < 64; ++j) {
                lanes[j] = base + i * 64 + j;
            }
            memcpy(&input[i], lanes, sizeof(lanes));
            const HVX_Vector ref = hvx_vec_inverse_pos_f16(input[i]);
            const HVX_Vector got = htp_v73_inverse_pos_f16(input[i]);
            if (memcmp(&ref, &got, sizeof(ref))) {
                printf("FAIL reciprocal at vector %d\n", base / 64 + i);
                return 2;
            }
        }
        for (int i = 0; i < 512; i += 2) {
            const HVX_VectorPair sig = hvx_vec_fast_sigmoid_f16_pair(input[i], input[i + 1]);
            expected[i]     = hvx_vec_mul_f16_f16(input[i], Q6_V_lo_W(sig));
            expected[i + 1] = hvx_vec_mul_f16_f16(input[i + 1], Q6_V_hi_W(sig));
        }
        htp_v73_ssm_silu_512(input);
        if (memcmp(input, expected, sizeof(input))) {
            printf("FAIL SiLU in tile starting at %d\n", base);
            return 3;
        }
    }
    qurt_hvx_unlock();
    puts("PASS v73 SSM SiLU and reciprocal for all F16 bit patterns");
    return 0;
}
