#pragma once

// Zero keeps the full destination. All workers finish their writes before
// the next round reuses the same scratch. Keep the host and DSP in sync.
static inline uint32_t htp_fusa_mv_round_cols(int arch, uint32_t n_hvx, int64_t cols, int type) {
#if defined(GGML_HEXAGON_HTP_YIELD_IN_OPS) || defined(HTP_YIELD_IN_OPS)
    if (arch != 73 || (type != HTP_TYPE_Q6_K && type != HTP_TYPE_Q8_0)) {
        return 0;
    }
    const uint32_t limit = n_hvx * 16384u;
    if (cols <= limit) {
        return 0;
    }
    // Smaller worker pools can select a deeper weight prefetch if the
    // output shrinks. Keep their existing scratch and handover intervals.
    if (n_hvx != 4 || cols > UINT32_MAX) {
        return limit;
    }
    // Spread the tail across the same number of rounds, in whole tiles per worker.
    const uint32_t stripe = n_hvx * 32u;
    const uint32_t last   = (uint32_t) cols - 1;
    const uint32_t rounds = last / limit + 1;
    return (last / stripe / rounds + 1) * stripe;
#else
    (void) arch; (void) n_hvx; (void) cols; (void) type;
    return 0;
#endif
}
