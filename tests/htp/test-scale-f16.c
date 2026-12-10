// F16 SCALE on v73 against a golden corpus of s*x + 0.0f rounded the way the CPU backend does
// (F32 multiply RNE, then F32 -> F16 RNE). File: uint32 count; per case: float scale;
// uint16 expected[65536] for the inputs 0..65535.
// 1. Kernel (exact-path scales): every input through hvx_scale_f16_exact_v, bit for bit (NaN too).
// 2. Row functions over rows of several lengths (the rows of 64 or more elements cover all inputs):
//    the aligned variant and the dispatcher with unaligned dst/src, including misalignments whose
//    tail store spans two vectors; input bytes after the row are poisoned with inf/NaN, and the
//    128 output bytes before and after the row must stay untouched. dst and src never overlap (the
//    row functions take restrict pointers, as upstream).
// 3. Routing: offset -0.0f / 1.0f and scales outside the exact range must give exactly what the
//    scalar loop gives. For those scales, the only differences from the golden allowed are the
//    known ones of the (unchanged) scalar loop: a product below the normal F32 range that the CPU
//    rounds to +0 (s*x = -0, + 0.0f = +0) and FMA contraction keeps as -0, and NaN results that are
//    Hexagon's default NaN instead of x made quiet.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <HAP_vtcm_mgr.h>
#include <qurt_hvx.h>
#include "hvx-utils.h"

#define NX 65536

static void scalar_ref(uint8_t * restrict dst, const uint8_t * restrict src, const int n, const float scale,
                       const float offset) {
    hvx_scale_offset_f16_scalar_loop();
}

int main(void) {
    if (qurt_hvx_lock(QURT_HVX_MODE_128B) != 0) return 2;
    uint8_t * base = HAP_request_VTCM(1024 * 1024, 1);
    if (!base) return 3;
    FILE * f = fopen("scale-f16-golden.bin", "rb");
    if (!f) return 4;
    uint32_t count;
    if (fread(&count, 4, 1, f) != 1) return 5;

    uint16_t * x    = (uint16_t *) base;                     // 128 KiB
    uint16_t * ref  = (uint16_t *) (base + 128 * 1024);      // 128 KiB
    uint16_t * got  = (uint16_t *) (base + 256 * 1024);      // 128 KiB; rows: 128-byte guard + row + guard
    uint8_t *  srcb = base + 512 * 1024;                     // row source (+ up to 126 bytes misaligned)
    uint16_t * got2 = (uint16_t *) (base + 768 * 1024);
    for (uint32_t i = 0; i < NX; ++i) x[i] = (uint16_t) i;

    static const int row_lens[] = { 2560, 64, 1, 63, 65, 127, 1000, 4096, 0 };
    uint64_t n_rows = 0, n_known = 0, n_known_nan = 0, n_exact_scales = 0;
    for (uint32_t c = 0; c < count; ++c) {
        float scale;
        if (fread(&scale, 4, 1, f) != 1 || fread(ref, 2, NX, f) != NX) return 6;
        const int exact = hvx_scale_f16_exact_params(scale, 0.0f);
        n_exact_scales += exact;
        {
            uint32_t us;
            memcpy(&us, &scale, 4);
            const uint32_t es = (us >> 23) & 0xff;
            if (exact != (es >= 25 && es <= 237) || hvx_scale_f16_exact_params(scale, -0.0f) ||
                hvx_scale_f16_exact_params(scale, 1.0f)) {
                printf("FAIL predicate case=%u scale=%a es=%u exact=%d\n", c, (double) scale, es, exact);
                return 1;
            }
        }

        // 1. kernel
        if (exact) {
            struct hvx_scale_f16_k k;
            hvx_scale_f16_exact_init(scale, &k);
            for (uint32_t v = 0; v < NX / 64; ++v) {
                ((HVX_Vector *) got)[v] = hvx_scale_f16_exact_v(((const HVX_Vector *) x)[v], &k);
            }
            for (uint32_t j = 0; j < NX; ++j) {
                if (got[j] != ref[j]) {
                    printf("FAIL kernel case=%u scale=%a x=0x%04x ref=0x%04x got=0x%04x\n", c, (double) scale, j,
                           ref[j], got[j]);
                    return 1;
                }
            }
        }

        // 2. rows: aligned, unaligned via the dispatcher
        for (size_t li = 0; li < sizeof(row_lens) / sizeof(row_lens[0]); ++li) {
            const int n    = row_lens[li];
            const int step = n < 64 ? 4093 : n;   // short rows: sampled windows
            for (uint32_t start = 0;; start += step) {
                if (start + n > NX) {
                    start = NX - n;   // the last window ends at the last input
                }
                // mode 0: aligned variant; 1..5: dispatcher with dst/src byte misalignment
                // (src, dst) = uu (2, 2), au (2, 0), ua (0, 2), uu (126, 66), ua (0, 126): with 66 and
                // 126 the tail store of 32+ (66) or 2+ (126) elements spans two vectors
                static const int mis[6][2] = { { 0, 0 }, { 2, 2 }, { 2, 0 }, { 0, 2 }, { 126, 66 }, { 0, 126 } };
                for (int mode = 0; mode < 6; ++mode) {
                    const int  smis = mis[mode][0];
                    const int  dmis = mis[mode][1];
                    uint16_t * src  = (uint16_t *) (srcb + smis);
                    memcpy(src, x + start, n * 2);
                    for (int j = n; j < n + 128; ++j) src[j] = (j & 1) ? 0x7e01 : 0xfc00;   // poison
                    uint8_t *  dstb = (uint8_t *) got + 128 + dmis;
                    uint16_t * dst  = (uint16_t *) dstb;
                    memset(dstb - 128, 0xa5, 128 + n * 2 + 256);
                    if (mode == 0) {
                        hvx_scale_offset_f16_aa((uint8_t *) dst, (const uint8_t *) src, n, scale, 0.0f);
                    } else {
                        hvx_scale_offset_f16((uint8_t *) dst, (const uint8_t *) src, n, scale, 0.0f);
                    }
                    n_rows++;
                    for (int j = 0; j < n; ++j) {
                        const uint16_t r = ref[start + j], g = dst[j];
                        if (g == r) continue;
                        const double p = (double) scale * (double) hvx_scale_f16_to_f32(x[start + j]);
                        if (!exact && r == 0x0000 && g == 0x8000 && p < 0 && -p < 0x1p-126) {
                            n_known++;
                            continue;
                        }
                        if (!exact && (r & 0x7c00) == 0x7c00 && (r & 0x3ff) && (g & 0x7c00) == 0x7c00 && (g & 0x3ff)) {
                            n_known_nan++;   // the scalar loop returns Hexagon's default NaN, not x made quiet
                            continue;
                        }
                        printf("FAIL row case=%u scale=%a n=%d mode=%d x=0x%04x ref=0x%04x got=0x%04x\n", c,
                               (double) scale, n, mode, start + j, r, g);
                        return 1;
                    }
                    for (int j = -64; j < n + 128; ++j) {
                        if (j == 0) j = n;
                        if (dst[j] != 0xa5a5) {
                            printf("FAIL guard case=%u n=%d mode=%d at %d\n", c, n, mode, j);
                            return 1;
                        }
                    }
                }
                if (n == 0 || start + n == NX) break;
            }
        }

        // 3. routing to the scalar loop: offset -0.0f and 1.0f
        static const float offs[] = { -0.0f, 1.0f };
        uint16_t * rx = (uint16_t *) srcb;   // +0..0x07ff and -0..0x87ff (includes -0)
        for (int j = 0; j < 2048; ++j) {
            rx[j]        = (uint16_t) j;
            rx[2048 + j] = (uint16_t) (0x8000 + j);
        }
        for (int o = 0; o < 2; ++o) {
            hvx_scale_offset_f16_aa((uint8_t *) got, (const uint8_t *) rx, 4096, scale, offs[o]);
            scalar_ref((uint8_t *) got2, (const uint8_t *) rx, 4096, scale, offs[o]);
            if (memcmp(got, got2, 4096 * 2) != 0) {
                printf("FAIL routing case=%u scale=%a offset=%a\n", c, (double) scale, (double) offs[o]);
                return 1;
            }
        }
    }
    printf("PASS %u scales (%llu on the exact path), %llu rows, known scalar-loop diffs: %llu (-0 for +0), %llu (NaN payload)\n",
           count, (unsigned long long) n_exact_scales, (unsigned long long) n_rows, (unsigned long long) n_known,
           (unsigned long long) n_known_nan);
    return 0;
}
