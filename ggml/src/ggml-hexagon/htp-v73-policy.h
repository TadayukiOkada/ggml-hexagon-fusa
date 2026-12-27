#pragma once

#include "htp/flash-attn-ops.h"
#include "htp/matmul-ops.h"
#include "htp/htp-v73-w8a8-layout.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>

// fork: v73 decode/verify flash-attention Bc policy.
// Keep Bc constant across neq1 <= HTP_FA_FEW_ROWS (for decode and speculative verify
// rounding consistency across KV cache growth), while on v73 capping Bc at 256 (up to
// 256 * FA_MAX_KV_BLOCKS, rising above 256 for larger contexts) so that when Bc <= 256,
// padded KV lengths >= 768 (actual > 512) form >= FA_MIN_KV_BLOCKS (3) blocks (for larger
// kv_cap where Bc > 256, e.g. Bc = 512 at kv_cap = 524288, 768 rows form fewer than 3 blocks),
// keeping multi-HVX prep, HMX pipelining (when n_hvx >= 2 and mask is broadcast-compatible),
// and the pipelined k_rows path (subject to its own kernel constraints in flash-attn-ops.c) active.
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

// fork: v73 FP16 HMX prefill S=P tile aliasing eligibility (keeps O double-buffered).
static inline bool htp_v73_fa_alias_sp_eligible(int arch, int kernel_type, uint32_t neq1, bool has_mask, bool mask_broadcast) {
    return arch == 73 && kernel_type == HTP_FA_KERNEL_HMX_F16 && neq1 > HTP_FA_FEW_ROWS && has_mask && mask_broadcast;
}

// fork: whether the double buffers of the pipelined kernel fit in VTCM. The upstream search sizes the
// buffers before it knows the block count, so with 129 to 191 KV rows it can return a (Br, Bc) that only
// fits without the pipeline.
static inline bool htp_fa_pipeline_fits(struct hmx_fa_layout_params lp, size_t vtcm_size) {
    lp.pipeline = true;
    return hmx_fa_compute_vtcm_usage(&lp) <= vtcm_size;
}

// fork: v73 prefill flash-attention costs of one KV head, relative within one model only.
// The fitted model covers the KV lengths it was measured and tested at. Its step times are far off at
// 64K rows, so longer KV keeps the earlier weights (tuned on Gemma 4) and their choices.
static constexpr size_t HTP_V73_FA_FIT_MAX_KV = 16384;

struct htp_v73_fa_geom {
    size_t G, DK, DV;
    size_t q, kv;
    size_t Br, Bc;
    size_t threads;
    bool   cmask;  // the kernel uses the tile cmask and its scratch fits
    bool   g4;     // the 4-row softmax kernel runs
};

// In ps on an IQ-9075 at 1.46 GHz, fitted to FLASH_ATTN_EXT times of G = 2, 4, 8 with DK = 64..512,
// causal masks and 256 or 512 query rows:
//   - per Q block, per KV block, K/V load and tiling (kv_rows)
//   - HMX products per row tile and KV column of the blocks a Q block needs (area). The kernel skips masked
//     tiles, but the softmax threads split the rows in order, so the last rows (the longest KV prefix) set
//     the time of a causal block. The fit puts that in this term: one large Q block costs more than two
//     when the KV length is close to the Q length
//   - each Q block starts and drains the pipeline once (bubble)
//   - softmax hands 64-row vectors to the HVX threads: a count that does not divide leaves threads idle.
//     The 4-row kernel is faster, but its row buffers leave L1 above Bc = 256
static inline uint64_t htp_v73_fa_cost_fit(const struct htp_v73_fa_geom & g) {
    const uint64_t dkv       = g.DK + g.DV;
    const uint64_t c_sfm_blk = g.g4 ? 2500000ull : 7200000ull;                         // per 64-row vector and KV block
    const uint64_t c_sfm_col = g.g4 ? (g.Bc > 256 ? 28400ull : 27600ull) : 47800ull;  // per 64-row vector and KV column

    uint64_t cost = 0;
    for (size_t b = 0; b < g.q; b += g.Br) {
        const size_t   q_rows  = (std::min)(g.Br, g.q - b);
        const uint64_t n_rt    = hmx_ceil_div(q_rows * g.G, HMX_FP16_TILE_N_ROWS);
        const size_t   n_vec   = hmx_ceil_div(q_rows * g.G, 2 * HMX_FP16_TILE_N_ROWS);
        const uint64_t n_sfm   = hmx_ceil_div(n_vec, g.threads);  // vectors of the busiest thread
        const size_t   past    = (g.kv >= g.q) ? (g.kv - g.q + b) : g.kv;
        const size_t   last    = (std::min)(g.kv, past + q_rows);
        const uint64_t need    = hmx_ceil_div(last, g.Bc);
        const uint64_t kv_rows = need * g.Bc;
        const uint64_t cols    = g.cmask ? (past + last) / 2 : kv_rows;  // mean columns per row
        cost += 7700000ull + need * 2500000ull + kv_rows * dkv * 23ull +
                kv_rows * n_rt * (dkv * 565ull / 100ull + 690ull) + g.Bc * n_rt * (dkv * 5ull + 160ull) +
                n_sfm * (need * c_sfm_blk + cols * c_sfm_col);
    }
    return cost;
}

// Active row-tile/block model with the L1 threshold of the 4-row softmax at Bc = 256.
static inline uint64_t htp_v73_fa_cost_long(const struct htp_v73_fa_geom & g, size_t qs) {
    uint64_t q_blocks = 0, kv_iters = 0, kv_rows = 0, rt_blks = 0;
    for (size_t b = 0; b < g.q; b += g.Br) {
        const size_t   q_rows = (std::min)(g.Br, g.q - b);
        const size_t   last   = (g.kv >= g.q) ? (g.kv - g.q + b + q_rows) : g.kv;
        const uint64_t need   = hmx_ceil_div(last, g.Bc);
        q_blocks += 1;
        kv_iters += need;
        kv_rows  += need * g.Bc;
        rt_blks  += need * hmx_ceil_div(q_rows * g.G, HMX_FP16_TILE_N_ROWS);
    }
    const uint64_t rt_nsp = hmx_ceil_div(rt_blks, qs);
    return hmx_ceil_div(q_blocks, qs) * 15000ull + hmx_ceil_div(kv_iters, qs) * 6000ull +
           hmx_ceil_div(kv_rows, qs) * (g.DK + g.DV) * 18ull / 100ull + rt_nsp * g.DV / 4ull +
           ((g.G % 4 == 0 && g.Bc > 256) ? rt_nsp * g.Bc / 2ull : 0ull) + (g.cmask ? 0ull : rt_nsp * g.DV);
}

// fork: v73 prefill flash-attention (Br, Bc) policy.
// Balances Q-blocks and takes the cheapest of the Bc values up to a cap per Br.
// plain_softmax: neither soft cap nor ALiBi (these and indexed bias do not use the 4-row kernel).
static inline int htp_v73_fa_prefill_find_chunk_size(
    int arch,
    struct hmx_fa_layout_params * lp,
    size_t qo_len,
    size_t kv_len,
    size_t vtcm_budget,
    size_t q_split,
    bool plain_softmax) {
    if (arch != 73 || qo_len <= HTP_FA_FEW_ROWS || lp->kernel_type != HTP_FA_KERNEL_HMX_F16 ||
        !lp->has_mask || !lp->mask_broadcast) {
        return -1;
    }

    const size_t gqa_factor   = lp->gqa_factor;
    const size_t n_hvx        = lp->n_hvx;
    const size_t T            = HMX_FP16_TILE_N_ROWS;  // 32
    const size_t br_unit      = hmx_ceil_div(T, gqa_factor);
    const size_t bc_unit      = HMX_FP16_TILE_N_COLS * 2;  // 64
    const bool   can_pipeline = (kv_len >= FA_MIN_KV_BLOCKS * bc_unit && n_hvx >= 2);
    const bool   g4           = ((gqa_factor & 3u) == 0u) && plain_softmax && !lp->has_bias;

    const size_t br_cmask_max = hex_align_down((FA_MAX_ROW_TILES * T) / gqa_factor, br_unit);
    size_t Br_max = qo_len >= br_unit ? hex_round_up(qo_len, br_unit) : br_unit;
    if (br_cmask_max >= br_unit && Br_max > br_cmask_max) {
        Br_max = br_cmask_max;
    }

    const size_t cmask_row_stride  = hex_round_up(kv_len * 2u, 128);
    const bool   g_pow2_tile       = (gqa_factor <= T && (gqa_factor & (gqa_factor - 1u)) == 0u);
    const size_t rows_per_rtile    = g_pow2_tile ? (T / gqa_factor) : 1u;
    const size_t cmask_scratch_min = rows_per_rtile * cmask_row_stride;
    const bool   cmask_possible    = (cmask_scratch_min < vtcm_budget);

    const size_t min_bc       = hex_round_up((kv_len + FA_MAX_KV_BLOCKS - 1) / FA_MAX_KV_BLOCKS, bc_unit);
    const size_t min_bc_cmask = hex_round_up((kv_len + FA_MAX_KV_BLOCKS_CMASK - 1) / FA_MAX_KV_BLOCKS_CMASK, bc_unit);
    const size_t bc_cap       = (std::max)((size_t) 512, (cmask_possible && min_bc_cmask <= 1024) ? min_bc_cmask : min_bc);
    size_t Bc_limit = can_pipeline ? hex_align_down(kv_len / FA_MIN_KV_BLOCKS, bc_unit) :
                                     (kv_len >= bc_unit ? hex_align_down(kv_len, bc_unit) : bc_unit);
    if (Bc_limit > bc_cap) {
        Bc_limit = bc_cap;
    }
    if (Bc_limit < bc_unit) {
        Bc_limit = bc_unit;
    }

    uint64_t best_cost       = UINT64_MAX;
    size_t   best_Br         = 0;
    size_t   best_Bc         = 0;
    bool     best_cmask_fits = false;

    struct hmx_fa_layout_params cand = *lp;

    const size_t max_qb = (qo_len + br_unit - 1) / br_unit;
    const size_t qs     = q_split ? q_split : 1;
    size_t prev_Br      = 0;
    for (size_t qb = 1; qb <= max_qb; ++qb) {
        const size_t Br = hex_round_up((qo_len + qb - 1) / qb, br_unit);
        if (Br > Br_max || Br == prev_Br) {
            continue;
        }
        prev_Br = Br;
        cand.Br = Br;
        const size_t q_blocks = (qo_len + Br - 1) / Br;
        for (size_t Bc = Bc_limit; Bc >= bc_unit; Bc -= bc_unit) {
            cand.Bc = Bc;
            const size_t kv_blocks = (kv_len + Bc - 1) / Bc;
            if (kv_blocks > FA_MAX_KV_BLOCKS) {
                break;
            }
            // the caller pipelines on the block count of the chosen Bc, so size the buffers the same way
            cand.pipeline = kv_blocks >= FA_MIN_KV_BLOCKS && n_hvx >= 2;
            struct hmx_fa_vtcm_layout L;
            hmx_fa_vtcm_layout_build(&L, &cand);
            if (L.total_bytes <= vtcm_budget) {
                const bool cmask_fits = (kv_blocks <= FA_MAX_KV_BLOCKS_CMASK && Bc <= 1024 &&
                                         cmask_scratch_min <= L.group_b_bytes);
                const struct htp_v73_fa_geom g = { gqa_factor, lp->DK, lp->DV, qo_len, kv_len, Br, Bc,
                                                   cand.pipeline ? n_hvx : 1, cmask_fits, g4 };
                // q_split members share the Q blocks
                const uint64_t cost = (kv_len <= HTP_V73_FA_FIT_MAX_KV) ?
                    htp_v73_fa_cost_fit(g) / q_blocks * hmx_ceil_div(q_blocks, qs) : htp_v73_fa_cost_long(g, qs);
                if (cost < best_cost || (cost == best_cost && Bc > best_Bc)) {
                    best_cost       = cost;
                    best_Br         = Br;
                    best_Bc         = Bc;
                    best_cmask_fits = cmask_fits;
                }
            }
            if (Bc == bc_unit) {
                break;
            }
        }
    }

    if (best_Br == 0 || best_Bc == 0) {
        return -1;
    }
    if (!best_cmask_fits && best_Bc <= 1024 && ((kv_len + best_Bc - 1) / best_Bc) <= FA_MAX_KV_BLOCKS_CMASK) {
        return -1;
    }
    lp->Br = best_Br;
    lp->Bc = best_Bc;
    return 0;
}

// Wide one-row projections already stream tens of KiB per weight tile.
// Bound the prefetch footprint independently of the number of output columns.
static inline uint32_t htp_v73_mv_prefetch(int arch, uint32_t n_hvx, int rows, int k, int64_t cols,
                                           int type, bool plain) {
    if (arch == 73 && n_hvx == 4 && rows == 1 && cols > 65536 && plain && k <= 2048) {
        if (k >= 1024 && (type == HTP_TYPE_Q6_K || type == HTP_TYPE_Q8_0)) {
            return 2;
        }
        // At K=768, four Q8_0 tiles match the throughput of eight and save 408 KiB.
        if (k >= 768 && type == HTP_TYPE_Q8_0) {
            return 4;
        }
    }
    return rows > HTP_MM_HMX_MIN_NROWS ? 2 : HTP_MM_MAX_PREFETCH;
}

// Packed Q4_0 gate/up tiles of this width already move 18-36 KiB per DMA.
// Two buffers let the next transfer overlap the dot product without reserving 16 tiles.
static inline uint32_t htp_v73_mm_nx_prefetch(int arch, uint32_t n_hvx, int rows, int k, bool q4_pair) {
    const bool compact = arch == 73 && n_hvx == 4 && rows == 1 && q4_pair && k >= 1024 && k <= 2048 && k % 64 == 0;
    return rows > HTP_MM_HMX_MIN_NROWS || compact ? 2 : HTP_MM_MAX_PREFETCH;
}

// fork: v73 HMX 2D matmul small-M pipeline policy.
// Returns true when v73 overrides upstream's m > 32 gate to enable HMX 2D pipelining
// for 5 <= m <= 32 (HTP_MM_HMX_MIN_NROWS < m <= 32). Non-v73 generations return false.
static inline bool htp_v73_mm_hmx_small_m_pipeline(int arch, uint32_t m) {
    return arch == 73 && m > HTP_MM_HMX_MIN_NROWS && !htp_mm_hmx_pipeline(m);
}

struct htp_v73_mm_hmx_solve_in {
    int      arch;
    bool     is_matmul_id;
    bool     is_glu;
    bool     is_nx;
    bool     is_batched;
    bool     is_tiled;
    bool     has_norm;
    bool     bias_is_2d;
    bool     bias_batched;
    bool     allow_f16_fallback;
    uint8_t  init_kernel_type;
    uint8_t  f16_kernel_type;
    int      wtype;
    int      ne00_padded;
    int      ne01;        // output width of the weight, before padding to whole tiles
    int      ne01_padded;
    int      ne11;
    int      ne11_padded;
    int      group_size;
    uint32_t mdev_count;
    int      n_hvx;
    int      m_id_rows;
    int      aligned_tile_size;
    size_t   bias_size;
    size_t   bias_elem_size;
    size_t   scale_size;
    size_t   norm_size;
    size_t   res_out_elem_size;
    size_t   vtcm_budget;
};

struct htp_v73_mm_hmx_solve_out {
    uint8_t kernel_type;
    bool    pipeline;
    bool    use_grouped;
    size_t  m_chunk;
    size_t  n_chunk;
    int     act_hvx_selected;
    size_t  vtcm_size;
    size_t  vtcm_bias_size;
};

// On v73, amortize the weight conversion and output dispatches over wider
// chunks for full prefill blocks. Keep at least two chunks and whole HVX
// teams. NX shares the width across potentially very different projections:
// the first weight alone is not enough to cost the others.
static inline void htp_v73_mm_widen_q4(const htp_v73_mm_hmx_solve_in * in,
                                       htp_v73_mm_hmx_solve_out * out, size_t res_in) {
    if (in->arch != 73 || !out->pipeline || out->kernel_type != HTP_MM_KERNEL_HMX_W8A8_2D ||
        in->wtype != HTP_TYPE_Q4_0 || !in->is_tiled || in->n_hvx != 4 || in->mdev_count > 1 ||
        in->is_nx || in->is_matmul_id || in->is_batched || in->res_out_elem_size != 2 ||
        (in->ne11 != 256 && in->ne11 != 512) || out->m_chunk != (size_t) in->ne11 ||
        in->ne00_padded % 256 != 0 || in->ne01_padded % 256 != 0) {
        return;
    }

    if (in->ne00_padded > 4096) {
        // Replace 21 full tiles and a tail with 16 full tiles, only if one
        // output staging buffer and the activation scratch both fit. The DSP shares the
        // buffer on the same condition, with the width before padding.
        if (in->ne00_padded == 7680 && in->ne01 == 2048 && in->ne11 == 512 &&
            out->n_chunk == 96 && out->act_hvx_selected == 4 && !in->is_glu &&
            !out->vtcm_bias_size && !res_in && !in->scale_size && !in->norm_size) {
            struct htp_mm_hmx_vtcm_layout L;
            htp_mm_hmx_vtcm_layout_build_ex_scaled(&L, out->kernel_type, in->wtype, in->ne00_padded,
                    out->m_chunk, 128, 1, true, out->act_hvx_selected, in->aligned_tile_size,
                    0, 0, 0, in->res_out_elem_size, 0);
            if (htp_v73_w8a8_share_output(&L, in->ne00_padded, out->act_hvx_selected) &&
                L.total_bytes <= in->vtcm_budget) {
                out->n_chunk   = 128;
                out->vtcm_size = L.total_bytes;
            }
        }
        return;
    }

    const size_t team = in->n_hvx * HTP_MM_HMX_TILE_N_COLS;
    const size_t cols = in->ne01_padded;
    for (size_t nc = (std::min)(size_t(512), cols / 2); nc >= team && nc > out->n_chunk; nc -= team) {
        if (cols % nc != 0) {
            continue;
        }
        const size_t bytes = htp_mm_hmx_get_2d_vtcm_size_core(
            out->kernel_type, in->wtype, in->ne00_padded, out->m_chunk, nc, true, out->act_hvx_selected,
            in->aligned_tile_size, out->vtcm_bias_size, res_in, in->res_out_elem_size, in->is_glu,
            in->scale_size, in->norm_size);
        if (bytes <= in->vtcm_budget) {
            out->n_chunk = nc;
            out->vtcm_size = bytes;
            break;
        }
    }
}

// fork: shared production HMX solve selector used by htp-kparams.cpp and host tests.
// Preserves upstream_pipeline for grouped F16 batched solves, and on v73 small-M
// (5 <= m_for_solver <= 32) tries pipelined solve before unpipelined within the same
// kernel family before falling back from W8A8 to FP16.
static inline bool htp_v73_mm_hmx_solve(
    const struct htp_v73_mm_hmx_solve_in * in,
    struct htp_v73_mm_hmx_solve_out * out) {
    out->kernel_type      = in->init_kernel_type;
    out->pipeline         = false;
    out->use_grouped      = false;
    out->m_chunk          = 0;
    out->n_chunk          = 0;
    out->act_hvx_selected = 0;
    out->vtcm_size        = 0;
    out->vtcm_bias_size   = in->bias_size;

    int m_for_solver        = in->ne11;
    int m_for_solver_padded = in->ne11_padded;
    if (!in->is_matmul_id && in->mdev_count > 1 && (uint32_t) in->ne11 >= in->mdev_count) {
        const uint32_t m_dev0 = ((uint32_t) in->ne11 + in->mdev_count - 1) / in->mdev_count;
        const uint32_t m_last = (uint32_t) in->ne11 > (in->mdev_count - 1) * m_dev0
                                ? (uint32_t) in->ne11 - (in->mdev_count - 1) * m_dev0 : 0;
        m_for_solver          = (int) (std::max)(m_dev0, m_last);
        m_for_solver_padded   = hex_round_up((std::max)(m_for_solver, 32), 32);
    }

    const bool upstream_pipeline = in->is_matmul_id ? false : htp_mm_hmx_pipeline(m_for_solver);
    const bool v73_small_m_pipe  = !in->is_matmul_id && htp_v73_mm_hmx_small_m_pipeline(in->arch, (uint32_t) m_for_solver);
    const bool is_batched_val    = in->is_matmul_id ? false : in->is_batched;

    if (!in->is_glu && !in->has_norm && is_batched_val && in->wtype == HTP_TYPE_F16 &&
        !in->is_tiled && in->group_size > 1 && !in->bias_batched) {
        if (htp_mm_hmx_solve_batched_params(
                in->wtype, in->ne00_padded, in->ne01_padded, m_for_solver, in->group_size,
                in->n_hvx, upstream_pipeline, in->bias_size, in->res_out_elem_size,
                in->vtcm_budget, &out->m_chunk, &out->n_chunk, &out->act_hvx_selected,
                &out->vtcm_size)) {
            out->use_grouped    = true;
            out->pipeline       = upstream_pipeline;
            out->kernel_type    = in->init_kernel_type;
            out->vtcm_bias_size = in->bias_size;
            return true;
        }
    }

    const uint32_t cost_m = in->is_matmul_id ? (uint32_t) in->m_id_rows : (uint32_t) m_for_solver;
    auto solve_2d = [&](uint8_t ktype, bool try_pipe) -> bool {
        const size_t eff_res_in    = (try_pipe && !in->is_matmul_id && in->bias_is_2d) ? in->bias_elem_size : 0;
        const size_t eff_bias_size = (eff_res_in > 0) ? 0 : in->bias_size;
        // Non-grouped HMX_F16_BATCHED dispatches to hmx_f16_mm_2d (full 2D layout, not grouped-batched layout).
        const uint8_t solve_ktype = htp_mm_kernel_is_hmx_w8a8(ktype) ? ktype : HTP_MM_KERNEL_HMX_F16_2D;
        const bool ok = in->is_glu
            ? htp_mm_hmx_solve_2d_params_glu(
                solve_ktype, in->wtype, in->ne00_padded, in->ne01_padded,
                m_for_solver_padded, cost_m, in->n_hvx, try_pipe, in->aligned_tile_size,
                in->res_out_elem_size, in->scale_size, in->norm_size, in->vtcm_budget,
                &out->m_chunk, &out->n_chunk, &out->act_hvx_selected, &out->vtcm_size)
            : htp_mm_hmx_solve_2d_params_ex_scaled(
                solve_ktype, in->wtype, in->ne00_padded, in->m_id_rows, in->ne01_padded,
                m_for_solver_padded, cost_m, in->n_hvx, try_pipe, in->is_matmul_id,
                in->aligned_tile_size, eff_bias_size, in->scale_size, in->norm_size,
                eff_res_in, in->res_out_elem_size, in->vtcm_budget,
                &out->m_chunk, &out->n_chunk, &out->act_hvx_selected, &out->vtcm_size);
        if (ok) {
            out->kernel_type    = ktype;
            out->pipeline       = try_pipe;
            out->vtcm_bias_size = eff_bias_size;
            htp_v73_mm_widen_q4(in, out, eff_res_in);
        }
        return ok;
    };

    uint8_t    kernel_type = in->init_kernel_type;
    const bool want_pipe   = upstream_pipeline || v73_small_m_pipe;
    bool       solved      = solve_2d(kernel_type, want_pipe);
    if (!solved && v73_small_m_pipe) {
        solved = solve_2d(kernel_type, false);
    }
    if (!solved && htp_mm_kernel_is_hmx_w8a8(kernel_type) && in->allow_f16_fallback) {
        kernel_type = in->is_glu ? HTP_MM_KERNEL_HMX_F16_2D : in->f16_kernel_type;
        solved      = solve_2d(kernel_type, want_pipe);
        if (!solved && v73_small_m_pipe) {
            solved = solve_2d(kernel_type, false);
        }
    }
    return solved;
}
