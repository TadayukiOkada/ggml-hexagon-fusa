// F32 small-tensor exact SCALE on v73 (htp-v73-scale.h).
// Verifies threshold routing, zero-length sentinel safety, signed-zero preservation
// (matching ggml-cpu when bias == +-0.0f), nonfinite values, subnormals, non-contraction
// (separate rounding vs FMA), and exact integer rollback ramps up to 512 elements.
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "htp-v73-scale.h"

// Prevent -O2 from constant-folding fixed test operands into htp_v73_scale_f32_exact;
// calling through a volatile function pointer forces every case to run on the simulated ISA.
static __attribute__((noinline)) void run_scale_f32_exact(
    float * restrict       dst,
    const float * restrict src,
    uint32_t               n,
    float                  scale,
    float                  bias
) {
    htp_v73_scale_f32_exact(dst, src, n, scale, bias);
}

static void (*volatile scale_fn)(float * restrict, const float * restrict, uint32_t, float, float) =
    run_scale_f32_exact;

static uint32_t f2u(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    return u;
}

static float u2f(uint32_t u) {
    float x;
    memcpy(&x, &u, sizeof(x));
    return x;
}

static int check_bits(const char * tag, int idx, float got, uint32_t want_u) {
    const uint32_t got_u = f2u(got);
    if (got_u != want_u) {
        printf("FAIL %s[%d]: got 0x%08x (%a) want 0x%08x (%a)\n",
               tag, idx, got_u, (double) got, want_u, (double) u2f(want_u));
        return 1;
    }
    return 0;
}

static int check_nan(const char * tag, int idx, float got) {
    if (!isnan(got)) {
        printf("FAIL %s[%d]: got 0x%08x (%a) want NaN\n", tag, idx, f2u(got), (double) got);
        return 1;
    }
    return 0;
}

int main(void) {
    int fails = 0;

    // 1. Routing threshold on pre-v79
    if (!htp_v73_scale_f32_use_exact(0) ||
        !htp_v73_scale_f32_use_exact(1) ||
        !htp_v73_scale_f32_use_exact(512) ||
        htp_v73_scale_f32_use_exact(513)) {
        printf("FAIL threshold: exact(0)=%d exact(1)=%d exact(512)=%d exact(513)=%d\n",
               htp_v73_scale_f32_use_exact(0), htp_v73_scale_f32_use_exact(1),
               htp_v73_scale_f32_use_exact(512), htp_v73_scale_f32_use_exact(513));
        return 1;
    }

    // 2. Zero-length execution leaves surrounding guard bytes untouched
    uint32_t guard_buf[16];
    for (int i = 0; i < 16; ++i) {
        guard_buf[i] = 0xa5a50000u | (uint32_t) i;
    }
    float dummy_src = 42.0f;
    scale_fn((float *) &guard_buf[8], &dummy_src, 0, -1.0f, 15.0f);
    for (int i = 0; i < 16; ++i) {
        if (guard_buf[i] != (0xa5a50000u | (uint32_t) i)) {
            printf("FAIL zero_len guard[%d]: got 0x%08x\n", i, guard_buf[i]);
            return 1;
        }
    }

    // 3. Signed-zero preservation (bias == +0.0f and bias == -0.0f skip the add, matching ggml-cpu)
    const uint32_t sz_in_u[4] = { 0x00000000u, 0x80000000u, 0x3f800000u, 0xbf800000u };
    float sz_in[4], sz_out[4];
    for (int i = 0; i < 4; ++i) sz_in[i] = u2f(sz_in_u[i]);

    const float biases[2] = { 0.0f, -0.0f };
    for (int b = 0; b < 2; ++b) {
        scale_fn(sz_out, sz_in, 4, 1.0f, biases[b]);
        fails += check_bits("sz_pos_scale", 0, sz_out[0], 0x00000000u);
        fails += check_bits("sz_pos_scale", 1, sz_out[1], 0x80000000u);
        fails += check_bits("sz_pos_scale", 2, sz_out[2], 0x3f800000u);
        fails += check_bits("sz_pos_scale", 3, sz_out[3], 0xbf800000u);

        scale_fn(sz_out, sz_in, 4, -1.0f, biases[b]);
        fails += check_bits("sz_neg_scale", 0, sz_out[0], 0x80000000u);
        fails += check_bits("sz_neg_scale", 1, sz_out[1], 0x00000000u);
        fails += check_bits("sz_neg_scale", 2, sz_out[2], 0xbf800000u);
        fails += check_bits("sz_neg_scale", 3, sz_out[3], 0x3f800000u);
    }

    // 4. Nonfinite inputs (+inf, -inf, qNaN)
    const uint32_t nf_in_u[4] = { 0x7f800000u, 0xff800000u, 0x7fc00000u, 0x00000000u };
    float nf_in[4], nf_out[4];
    for (int i = 0; i < 4; ++i) nf_in[i] = u2f(nf_in_u[i]);

    scale_fn(nf_out, nf_in, 4, 2.0f, 1.0f);
    fails += check_bits("nf_2x_p1", 0, nf_out[0], 0x7f800000u);
    fails += check_bits("nf_2x_p1", 1, nf_out[1], 0xff800000u);
    fails += check_nan("nf_2x_p1", 2, nf_out[2]);
    fails += check_bits("nf_2x_p1", 3, nf_out[3], 0x3f800000u);

    scale_fn(nf_out, nf_in, 4, 0.0f, 0.0f);
    fails += check_nan("nf_0x", 0, nf_out[0]);
    fails += check_nan("nf_0x", 1, nf_out[1]);
    fails += check_nan("nf_0x", 2, nf_out[2]);
    fails += check_bits("nf_0x", 3, nf_out[3], 0x00000000u);

    scale_fn(nf_out, nf_in, 4, 1.0f, u2f(0xff800000u));
    fails += check_nan("nf_inf_minus_inf", 0, nf_out[0]);
    fails += check_bits("nf_inf_minus_inf", 1, nf_out[1], 0xff800000u);
    fails += check_nan("nf_inf_minus_inf", 2, nf_out[2]);
    fails += check_bits("nf_inf_minus_inf", 3, nf_out[3], 0xff800000u);

    // 5. Subnormals (exact IEEE multiply/add without flush-to-zero)
    const uint32_t sub_in_u[4] = { 0x00000001u, 0x80000001u, 0x007fffffu, 0x807fffffu };
    float sub_in[4], sub_out[4];
    for (int i = 0; i < 4; ++i) sub_in[i] = u2f(sub_in_u[i]);

    scale_fn(sub_out, sub_in, 4, 2.0f, 0.0f);
    fails += check_bits("sub_2x", 0, sub_out[0], 0x00000002u);
    fails += check_bits("sub_2x", 1, sub_out[1], 0x80000002u);
    fails += check_bits("sub_2x", 2, sub_out[2], 0x00fffffeu);
    fails += check_bits("sub_2x", 3, sub_out[3], 0x80fffffeu);

    scale_fn(sub_out, sub_in, 4, 0.5f, 0.0f);
    fails += check_bits("sub_half", 0, sub_out[0], 0x00000000u);
    fails += check_bits("sub_half", 1, sub_out[1], 0x80000000u);
    fails += check_bits("sub_half", 2, sub_out[2], 0x00400000u);
    fails += check_bits("sub_half", 3, sub_out[3], 0x80400000u);

    scale_fn(sub_out, sub_in, 4, 1.0f, u2f(0x00000001u));
    fails += check_bits("sub_add", 0, sub_out[0], 0x00000002u);
    fails += check_bits("sub_add", 1, sub_out[1], 0x00000000u);
    fails += check_bits("sub_add", 2, sub_out[2], 0x00800000u);
    fails += check_bits("sub_add", 3, sub_out[3], 0x807ffffeu);

    // 6. Non-contraction check: separate rounding vs FMA
    // a = s = 1 + 2^-23 (0x3f800001), b = -(1 + 2^-22) (0xbf800002).
    // Exact product is 1 + 2^-22 + 2^-46; separate fmul rounds to 1 + 2^-22, + b = +0.0f (0x00000000).
    // Contracted FMA would return 2^-46 (0x28800000).
    float fma_in[1] = { u2f(0x3f800001u) };
    float fma_out[1] = { -1.0f };
    scale_fn(fma_out, fma_in, 1, u2f(0x3f800001u), u2f(0xbf800002u));
    fails += check_bits("no_fma", 0, fma_out[0], 0x00000000u);

    // 7. Exact integer rollback ramps up to 512 elements
    static float ramp_in[512];
    static float ramp_out[512];
    const int lens[4] = { 1, 16, 33, 512 };
    for (int l = 0; l < 4; ++l) {
        const int n = lens[l];
        for (int i = 0; i < n; ++i) ramp_in[i] = (float) i;
        scale_fn(ramp_out, ramp_in, n, -1.0f, (float) (n - 1));
        for (int i = 0; i < n; ++i) {
            // When n == 1, bias == 0.0f is skipped (matching ggml-cpu), so 0.0f * -1.0f == -0.0f.
            const uint32_t want_u = (n == 1 && i == 0) ? 0x80000000u : f2u((float) (n - 1 - i));
            fails += check_bits("rollback", i, ramp_out[i], want_u);
            if ((int32_t) ramp_out[i] != (int32_t) (n - 1 - i)) {
                printf("FAIL rollback_i32 n=%d i=%d got=%d want=%d\n", n, i, (int32_t) ramp_out[i], n - 1 - i);
                fails++;
            }
        }
    }

    if (fails) {
        printf("FAIL scale-f32: %d mismatches\n", fails);
        return 1;
    }
    printf("PASS scale-f32: threshold zero_len signed_zero nonfinite subnormal no_fma rollback(1..512)\n");
    return 0;
}
