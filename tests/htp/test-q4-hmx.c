// Compare the v73 table lookup with the generic HMX unpack, including
// signed zero, subnormal, infinity and NaN scales with their original bits.
#include <stdio.h>
#include <string.h>
#include <qurt_hvx.h>
#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "htp-ctx.h"
#include "htp-tensor.h"
#include "hvx-utils.h"
#include "matmul-hmx-f16.h"
#include "hmx-mm-f16-kernels.h"
#include "htp-v73-q4.h"

enum { TILES = 8, STRIDE = 640 };
static uint8_t input[TILES][STRIDE] __attribute__((aligned(VLEN)));
static __fp16 output[2][TILES * HTP_MM_HMX_TILE_N_ELMS] __attribute__((aligned(VLEN)));

static int compare(uint32_t first, uint32_t end) {
    tiled_dequantize_state_t state = { .src = input[0], .dst = output[0] };
    memset(output, 0xa5, sizeof(output));
    dequantize_tiled_weight_to_fp16_task_q4_0(&state, first, end);
    state.dst = output[1];
    htp_v73_dequant_q4_0(&state, first, end);
    return memcmp(output[0], output[1], sizeof(output[0])) != 0;
}

int main(void) {
    if (htp_tensor_get_tile_padded_size(HTP_TYPE_Q4_0) != STRIDE ||
        qurt_hvx_lock(QURT_HVX_MODE_128B) != 0) {
        return 1;
    }
    int failed = 0;
    for (unsigned b = 0; b < 65536 / (32 * TILES); ++b) {
        for (unsigned t = 0; t < TILES; ++t) {
            for (unsigned i = 0; i < 512; ++i) {
                input[t][i] = (uint8_t) (i * 103 + t * 79 + b * 57 + (i >> 7));
            }
            for (unsigned i = 0; i < 32; ++i) {
                uint16_t scale = (b * TILES + t) * 32 + i;
                memcpy(input[t] + 512 + i * 2, &scale, sizeof(scale));
            }
        }
        if (compare(0, TILES)) {
            printf("Q4_0 mismatch in batch %u\n", b);
            failed = 1;
            break;
        }
    }
    // Verify the preamble, final tile and untouched prefix/suffix for
    // arbitrary worker ranges, including an empty range at the end.
    for (unsigned first = 0; first <= TILES; ++first) {
        for (unsigned end = first; end <= TILES; ++end) {
            failed |= compare(first, end);
        }
    }
    qurt_hvx_unlock();
    if (!failed) {
        puts("PASS Q4_0 HMX: all F16 scales and worker ranges");
    }
    return failed;
}
