#pragma once

#include "htp/flash-attn-ops.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>

// fork: v73 decode/verify flash-attention Bc policy.
// Keep Bc constant across neq1 <= HTP_FA_FEW_ROWS (for decode and speculative verify
// rounding consistency across KV cache growth), while on v73 capping Bc at 256 (up to
// 256 * FA_MAX_KV_BLOCKS, rising above 256 for larger contexts) so that padded KV lengths
// >= 768 (actual > 512) form >= FA_MIN_KV_BLOCKS (3) blocks, keeping multi-HVX prep,
// HMX pipelining (when n_hvx >= 2 and mask is broadcast-compatible), and the pipelined
// k_rows path (subject to its own kernel constraints in flash-attn-ops.c) active.
// Note: fa_mh_run (neq1 <= FA_MH_MAX_ROWS = 4) independently chooses its own Bc; non-v73
// generations preserve the uncapped kv_cap solve.
static constexpr uint32_t HTP_V73_FA_DECODE_BC_CAP = 256;

static inline size_t htp_v73_fa_decode_bc_fixed(
    int arch,
    const struct hmx_fa_layout_params * lp,
    uint32_t neq1,
    uint32_t kv_cap,
    size_t vtcm_size,
    uint32_t fa_team_size) {
    if (neq1 > HTP_FA_FEW_ROWS) {
        return 0;
    }
    if (arch != 73) {
        struct hmx_fa_layout_params lp_cap = *lp;
        if (hmx_fa_find_chunk_size(&lp_cap, HTP_FA_FEW_ROWS, kv_cap, vtcm_size, fa_team_size, 0) == 0) {
            return lp_cap.Bc;
        }
        return 0;
    }

    // Ensure kv_cap / Bc <= FA_MAX_KV_BLOCKS so very large contexts remain feasible.
    const uint32_t min_bc         = (kv_cap + FA_MAX_KV_BLOCKS - 1) / FA_MAX_KV_BLOCKS;
    const uint32_t min_bc_aligned = (uint32_t) hex_round_up(min_bc, 64);
    const uint32_t cap            = (std::max)(HTP_V73_FA_DECODE_BC_CAP, min_bc_aligned);
    const uint32_t eff_kv         = (cap <= HTP_V73_FA_DECODE_BC_CAP && kv_cap > 2048) ? 2048 : kv_cap;

    struct hmx_fa_layout_params lp_cap = *lp;
    if (hmx_fa_find_chunk_size(&lp_cap, HTP_FA_FEW_ROWS, eff_kv, vtcm_size, fa_team_size, 0) != 0) {
        return 0;
    }
    const size_t bc          = hex_align_down((std::min)((size_t) lp_cap.Bc, (size_t) cap), 64);
    const bool   w8a8_min_ok = (lp->kernel_type != HTP_FA_KERNEL_HMX_W8A8) || (min_bc_aligned <= 2048);
    if (min_bc_aligned > 0 && bc < (size_t) min_bc_aligned && w8a8_min_ok) {
        // The cost-based search may prefer larger Br with smaller Bc (e.g. tight VTCM +
        // very large kv_cap), which would exceed FA_MAX_KV_BLOCKS at full capacity; try
        // the minimum feasible Bc explicitly with a smaller Br before giving up.
        struct hmx_fa_layout_params lp_min = *lp;
        if (hmx_fa_find_chunk_size(&lp_min, HTP_FA_FEW_ROWS, eff_kv, vtcm_size, fa_team_size, min_bc_aligned) == 0) {
            return lp_min.Bc;
        }
    }
    return bc;
}
