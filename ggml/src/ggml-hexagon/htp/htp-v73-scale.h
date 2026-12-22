#ifndef HTP_V73_SCALE_H
#define HTP_V73_SCALE_H

#include <stdbool.h>
#include <stdint.h>

// fork: F32 SCALE of small tensors in IEEE arithmetic below v79.
// HVX qf32 below v79 can land one F32 step below the exact value: 0 * -1 + 15 gives 14.999999.
// A cast to I32 truncates that to 14. llama.cpp computes recurrent rollback slots
// (ARANGE -> SCALE(-1, K - 1) -> I32) and backend sampler indices this way, producing off-by-one
// indices. Small tensors (<= 512 elements, below LLM hidden sizes) take the scalar loop (~45
// cycles/elem), while larger tensors keep the HVX loop. (On v79+, HVX qf32 is exact on integers.)
#define HTP_V73_SCALE_EXACT_MAX_ELEMS 512u

static inline bool htp_v73_scale_f32_use_exact(uint64_t n_elems) {
#if __HVX_ARCH__ < 79
    return n_elems <= HTP_V73_SCALE_EXACT_MAX_ELEMS;
#else
    (void) n_elems;
    return false;
#endif
}

// Separate IEEE F32 multiply and add (no FMA contraction; vectorizing would bring qf32 back).
// Skips the addition when bias == 0.0f so signed zero matches ggml-cpu's b == 0.0f branch.
static inline void htp_v73_scale_f32_exact(float * restrict dst, const float * restrict src, uint32_t n, float scale, float bias) {
#pragma clang fp contract(off)
    if (bias == 0.0f) {
#pragma clang loop vectorize(disable) interleave(disable)
        for (uint32_t i = 0; i < n; ++i) {
            dst[i] = src[i] * scale;
        }
        return;
    }
#pragma clang loop vectorize(disable) interleave(disable)
    for (uint32_t i = 0; i < n; ++i) {
        const float m = src[i] * scale;
        dst[i] = m + bias;
    }
}

#endif // HTP_V73_SCALE_H
