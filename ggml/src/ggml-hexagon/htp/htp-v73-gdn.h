#ifndef HTP_V73_GDN_H
#define HTP_V73_GDN_H

// Not in upstream: the F16 result of GATED_DELTA_NET on HMX, scale * (inter + intra), for HTP generations below v79.
//
// Upstream adds and scales in qf16, which flushes results below 2^-14 to zero and loses precision when the two terms
// cancel. The norm that usually reads the result scales such heads up again; this cost Qwen3.5-0.8B 1 to 3 % of
// perplexity on v73. The products and their sum are exact enough in qf32, so the only rounding that matters is the one
// to F16 (tests/htp/run-scale-sim.py --gdn-out).

#include "hvx-utils.h"
#include "hmx-utils.h"

static inline HVX_Vector htp_v73_gdn_scale_add_f16(HVX_Vector a, HVX_Vector b, HVX_Vector vscale_hf) {
    const HVX_VectorPair pa = Q6_Wqf32_vmpy_VhfVhf(a, vscale_hf);
    const HVX_VectorPair pb = Q6_Wqf32_vmpy_VhfVhf(b, vscale_hf);
    return Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(pa), Q6_V_hi_W(pb)),
                                                Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(pa), Q6_V_lo_W(pb))));
}

// The F16 branch of gdn_hvx_phase5: two tile rows (64 tokens) of inter + intra to 64 rows of S_v values.
static inline void htp_v73_gdn_store_out_f16(__fp16 * restrict       o_out,
                                             const __fp16 * restrict o_inter,
                                             const __fp16 * restrict o_intra,
                                             uint32_t                S_v,
                                             HVX_Vector              vscale_hf) {
    const uint32_t n_col_tiles = S_v >> 5;
    for (uint32_t r0 = 0; r0 < 2; ++r0) {
        for (uint32_t d = 0; d < (S_v >> 6); ++d) {
            const uint32_t              t0   = (r0 * n_col_tiles + 2 * d) * HMX_FP16_TILE_N_ELMS;
            const HVX_Vector * restrict ti0  = (const HVX_Vector *) (o_inter + t0);
            const HVX_Vector * restrict ti1  = (const HVX_Vector *) (o_inter + t0 + HMX_FP16_TILE_N_ELMS);
            const HVX_Vector * restrict ta0  = (const HVX_Vector *) (o_intra + t0);
            const HVX_Vector * restrict ta1  = (const HVX_Vector *) (o_intra + t0 + HMX_FP16_TILE_N_ELMS);
            __fp16 * restrict           out0 = o_out + (r0 * 32u) * S_v + d * 64u;

            for (uint32_t r = 0; r < 16u; ++r) {
                const HVX_Vector     o0 = htp_v73_gdn_scale_add_f16(ti0[r], ta0[r], vscale_hf);
                const HVX_Vector     o1 = htp_v73_gdn_scale_add_f16(ti1[r], ta1[r], vscale_hf);
                const HVX_VectorPair w  = Q6_W_vdeal_VVR(o1, o0, -2);
                hvx_vmem(out0)          = Q6_V_lo_W(w);
                hvx_vmem(out0 + S_v)    = Q6_V_hi_W(w);
                out0 += 2u * S_v;
            }
        }
    }
}

#endif /* HTP_V73_GDN_H */
