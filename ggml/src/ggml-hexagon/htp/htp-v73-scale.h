#ifndef HTP_V73_SCALE_H
#define HTP_V73_SCALE_H

#include <stdbool.h>
#include <stdint.h>

// fork: F32 SCALE of small tensors in IEEE arithmetic below v79.
// HVX has only qf32 there, and its result can be one F32 step below the exact one: 0 * -1 + 15 gives
// 14.999999. A cast to I32 truncates that to 14. llama.cpp computes the rollback slots of the
// recurrent state this way (ARANGE -> SCALE(-1, K - 1) -> I32), so every slot index is one too low.
// Tensors of indices are small (at most one per token of a ubatch), so they take the scalar loop. It costs
// about 45 cycles per element, so larger tensors, such as one row of activations, keep the HVX loop.
#define HTP_V73_SCALE_EXACT_MAX_ELEMS 512u

static inline bool htp_v73_scale_f32_use_exact(uint64_t n_elems) {
#if __HVX_ARCH__ < 79
    return n_elems <= HTP_V73_SCALE_EXACT_MAX_ELEMS;
#else
    (void) n_elems;
    return false;
#endif
}

// Rounds twice (product, then sum) like the CPU backend. Vectorizing or contracting the loop would
// bring qf32 or a fused multiply-add back.
static inline void htp_v73_scale_f32_exact(float * restrict dst, const float * restrict src, uint32_t n, float scale, float bias) {
#pragma clang fp contract(off)
#pragma clang loop vectorize(disable) interleave(disable)
    for (uint32_t i = 0; i < n; ++i) {
        const float m = src[i] * scale;
        dst[i] = m + bias;
    }
}

#endif // HTP_V73_SCALE_H
