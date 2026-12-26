#pragma once

#include "matmul-ops.h"

// v73 W8A8 can serialize its output DMA to fit a wider column tile.
// The activation scratch overlaps the output arena before the first job.
static inline bool htp_v73_w8a8_share_output(struct htp_mm_hmx_vtcm_layout * L, size_t k, int act_hvx) {
    const size_t end = L->off_res_out[1];
    if (!L->can_preissue_weight || L->off_res_out[0] >= end || end + L->res_out_bytes != L->total_bytes ||
        end < L->off_act_f32 + (size_t) act_hvx * 8 * k * sizeof(float)) {
        return false;
    }
    L->act_f32_bytes  = hex_smin(L->act_f32_bytes, end - L->off_act_f32);
    L->off_res_out[1] = L->off_res_out[0];
    L->total_bytes    = end;
    return true;
}
