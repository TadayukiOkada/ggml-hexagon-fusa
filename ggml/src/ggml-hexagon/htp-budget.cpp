#include "htp-budget.h"
#include "htp-kparams.h"
#include "ggml-impl.h"

#include <algorithm>

double opt_op_budget_ms = GGML_HEXAGON_OP_BUDGET_MS_DEFAULT;

static bool htp_budget_check(const struct ggml_hexagon_session * sess, const struct ggml_tensor * op, double est) {
    if (est > opt_op_budget_ms) {
        HEX_VERBOSE("ggml-hex: %s %s %s estimated %.1f ms > budget %.1f ms, left to the CPU\n", htp_session_name(sess),
                    ggml_op_desc(op), op->name, est, opt_op_budget_ms);
        return false;
    }
    return true;
}

// Conservative op time estimates (ms) for sorts. A single row cannot release VTCM; several rows
// release it between rounds when the skel is built with yield inside ops.
// Fitted to v73 (QCS9075, 4 HVX threads): a single row is sorted by all threads, several rows
// one per thread; ARGSORT rows above 512 and TOP_K rows that are not a multiple of 128 or take
// a large k go through much slower paths. With llama.cpp caa8191df a 151936-wide TOP_K row takes
// 27 ms on one thread, a 524288-wide single row 15 ms and an 8193-wide row about 1.3 ms.
static double htp_estimate_sort_ms(const struct ggml_tensor * src0, const struct ggml_tensor * dst, int64_t k, uint32_t n_threads) {
    const double n      = (double) src0->ne[0];
    const int64_t nrows = ggml_nrows(src0);
#ifdef GGML_HEXAGON_HTP_YIELD_IN_OPS
    // Several rows run in rounds with a yield point between them. A thread takes whole cache lines
    // of dst rows in a round, so a round holds that many rows, or all of them if there are fewer.
    const uint32_t dst_row_bytes = (uint32_t) (dst->ne[0] * sizeof(int32_t));
    uint32_t a = dst_row_bytes, b = 128;
    while (b) { const uint32_t t = a % b; a = b; b = t; }
    const double rounds = (double) (std::min)((int64_t) (128 / a), nrows);
    GGML_UNUSED(n_threads);
#else
    GGML_UNUSED(dst);
    const double rounds = (double) ((nrows + n_threads - 1) / n_threads);
#endif

    if (k < 0) { // ARGSORT
        if (nrows == 1) {
            double npow2 = 1;
            while (npow2 < n) {
                npow2 *= 2;
            }
            return 0.4e-3 * npow2;
        }
        return (src0->ne[0] <= 512 ? 0.05e-3 : 1.1e-3) * n * rounds;
    }

    if (src0->ne[0] % 128 == 0 && k <= 128) {
        return nrows == 1 ? 0.15e-3 * n / n_threads : 0.2e-3 * n * rounds;
    }
    // 8193-wide rows with k <= 32 take about 0.16 us per element
    return (k <= 128 ? 0.3e-3 : 0.8e-3) * n * rounds;
}

// Matmul FLOP per ms for the op budget when src0 is not a weight (attention keys and values), or
// is a weight on the HVX kernels over many rows, about 0.7 of what the slowest shapes reach on v73
// (QCS9075, GGML_HEXAGON_PROFILE): batched F16 HMX 0.86-1.5 TFLOP/s (0.86 for KQV with head 64),
// F16 and F32 HVX 29-94 GFLOP/s (29 for attention scores with head 128), the HVX tiled (quantized
// row) kernels 115 GFLOP/s (F16 weight 128x3072 x 8 broadcast to 16 batches of 512 rows, 56 ms).
static double htp_mm_flop_per_ms(int kernel_type, ggml_type weight_type) {
    switch (kernel_type) {
        case HTP_MM_KERNEL_HMX_F16_BATCHED:
        case HTP_MM_KERNEL_HMX_W8A8_BATCHED:  // not selected yet; taken at the F16 rate
            return 0.6e9;
        case HTP_MM_KERNEL_HVX_F16_F16_VTCM:
        case HTP_MM_KERNEL_HVX_F32_F32_VTCM:
        case HTP_MM_KERNEL_HVX_BF16_F32_VTCM:
        case HTP_MM_KERNEL_HVX_SMALLK:
            return 20.0e6;
        case HTP_MM_KERNEL_HVX_QUANT_ROW:
        case HTP_MM_KERNEL_HVX_QUANT_BLOCK:
            // Batched F8_E4M3 reaches ~50 GFLOP/s on v73 (2048x640x3 x 512: 80.7 ms).
            // Use 0.7 of that for both regular and expert matmuls on these kernels.
            return weight_type == GGML_TYPE_F8_E4M3 ? 35.0e6 : 80.0e6;
        default:
            return 5.0e9;
    }
}

// The long matmuls are output projections over many tokens (perplexity, embeddings) and
// attention without flash attention. The HMX 2D kernel releases VTCM between weight chunks
// when the skel is built with yield inside ops; the other kernels have no such point.
// Estimate from v73 (QCS9075), the FLOP rate or 45 GB/s of src0, whichever bounds it: about
// 5 TFLOP/s for weights (lm_head 262144x1536 x 512 tokens: 71 ms; a few decode rows on the HVX
// kernels are bounded by the bytes), the kernel's rate for other src0.
// Weights only with data: llama.cpp places weights by asking about a 512-token matmul with a
// zero-size placeholder buffer, and a refusal there would keep the weight, and every decode
// step, off the HTP. In a real graph a refused matmul runs on the CPU with the weight copied
// over. A src0 computed in the graph (keys or values of attention) is asked about before it is
// allocated, so it is estimated without data. test-backend-ops asks before allocating its
// inputs, so it does not see this check.
static bool htp_mul_mat_within_budget(const struct ggml_hexagon_session * sess, const struct ggml_tensor * op,
                                      const struct htp_mm_kernel_params * mm) {
    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * src1 = op->src[1];

    const struct ggml_tensor * src0_base = src0->view_src ? src0->view_src : src0;
    const bool src0_computed = src0_base->op != GGML_OP_NONE;
    const bool src0_weight   = src0_base->buffer &&
                               ggml_backend_buffer_get_usage(src0_base->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
    if (src0->data == nullptr && !src0_computed) {
        return true;
    }

    // The kernel the op runs with: as at graph compute, after its rows are collapsed. A Hadamard
    // MUL_MAT is another op.
    int kernel_type = HTP_MM_KERNEL_UNSUPPORTED;
    if (mm) {
        kernel_type = mm->kernel_type;
    } else if (htp_op_remap(op) == HTP_OP_MUL_MAT) {
        htp_opnode node(HTP_OP_MUL_MAT, op);
        if (htp_kparams_solve(sess, node)) {
            kernel_type = node.kparams<htp_mm_kernel_params>()->kernel_type;
        }
    }
#ifdef GGML_HEXAGON_HTP_YIELD_IN_OPS
    if (htp_mm_kernel_is_hmx_2d(kernel_type)) {
        return true;
    }
#endif

    // Weights take the HMX rate: on HMX, and for a few rows (decode) on HVX, where the bytes bound
    // the time. F16/F32/BF16 weights that HMX does not take over many rows (K not a multiple of 32,
    // such as the SigLIP FFN down projection with K = 4304: 107 ms for 1024 tokens) run at the HVX rate.
    // Weights that HMX does not take over many rows on the tiled kernels (a batched F16 weight
    // broadcast over more batches) run at their HVX rate as well.
    const bool hvx_float = (kernel_type == HTP_MM_KERNEL_HVX_F16_F16_VTCM || kernel_type == HTP_MM_KERNEL_HVX_F32_F32_VTCM ||
                            kernel_type == HTP_MM_KERNEL_HVX_BF16_F32_VTCM) && ggml_nrows(src1) > 32;
    const bool hvx_smallk = kernel_type == HTP_MM_KERNEL_HVX_SMALLK;
    const bool hvx_tiled = (kernel_type == HTP_MM_KERNEL_HVX_QUANT_ROW || kernel_type == HTP_MM_KERNEL_HVX_QUANT_BLOCK) &&
                           ggml_nrows(src1) > 32;
    const double flops = 2.0 * src0->ne[0] * src0->ne[1] * ggml_nrows(src1);
    const double hvx_rate = htp_mm_flop_per_ms(kernel_type, src0->type);
    const double rate  = src0_weight && !hvx_float && !hvx_smallk && !hvx_tiled ? 5.0e9 : hvx_rate;
    double       est   = (std::max)(flops / rate, (double) ggml_nbytes(src0) / 45.0e6);
    // With a short K the HVX float kernels are bound by the number of dot products, not by FLOP:
    // the depthwise 3x3 convolution of NeMo's offline pre-encoder (K = 9, one weight row x 49533 x
    // 256 activation rows) took 1171 ms, about 92 ns per dot (31 ns with 751 weight rows per
    // activation row). Count at least 0.1 us per dot.
    if (hvx_float) {
        est = (std::max)(est, 0.1e-3 * (double) src0->ne[1] * ggml_nrows(src1));
    }
    return htp_budget_check(sess, op, est);
}

// Count each active expert at most once for weight traffic. Dense NX weights
// are matrices, so the same estimate counts the entire matrix once.
static double htp_mm_weight_ms(int kernel_type, const ggml_tensor * w, int64_t rows) {
    const int64_t experts = (std::max)(int64_t(1), w->ne[2]);
    const double bytes = (double) ggml_nbytes(w) / experts * (std::min)(rows, experts);
    const double flops = 2.0 * w->ne[0] * w->ne[1] * rows;
    return (std::max)(flops / htp_mm_flop_per_ms(kernel_type, w->type), bytes / 45.0e6);
}

// A non-yielding NX dispatch holds VTCM across all its weights. Use the
// selected fused kernel, including when it differs from the individual ones.
bool htp_mm_nx_within_budget(int kernel_type, const ggml_tensor * const * weights, size_t n_weights,
                             const ggml_tensor * act, const ggml_tensor * ids) {
    if (opt_op_budget_ms <= 0) {
        return true;
    }
#ifdef GGML_HEXAGON_HTP_YIELD_IN_OPS
    if (htp_mm_kernel_is_hmx_2d(kernel_type)) {
        return true;
    }
#endif
    const int64_t rows = ids ? ids->ne[0] * ids->ne[1] : ggml_nrows(act);
    double total = 0;
    for (size_t i = 0; i < n_weights; ++i) {
        total += htp_mm_weight_ms(kernel_type, weights[i], rows);
    }
    return total <= opt_op_budget_ms;
}

static bool htp_mul_mat_id_within_budget(const struct ggml_hexagon_session * sess, const struct ggml_tensor * op) {
    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * ids  = op->src[2];

    const struct ggml_tensor * src0_base     = src0->view_src ? src0->view_src : src0;
    const bool                 src0_computed = src0_base->op != GGML_OP_NONE;
    if (src0->data == nullptr && !src0_computed) {
        return true;
    }

    int kernel_type = HTP_MM_KERNEL_UNSUPPORTED;
    if (htp_op_remap(op) == HTP_OP_MUL_MAT_ID) {
        htp_opnode node(HTP_OP_MUL_MAT_ID, op);
        if (htp_kparams_solve(sess, node)) {
            kernel_type = node.kparams<htp_mm_kernel_params>()->kernel_type;
        }
    }
#ifdef GGML_HEXAGON_HTP_YIELD_IN_OPS
    if (htp_mm_kernel_is_hmx_2d(kernel_type)) {
        return true;
    }
#endif

    const int64_t rows = ids ? ids->ne[0] * ids->ne[1] : 1;
    return htp_budget_check(sess, op, htp_mm_weight_ms(kernel_type, src0, rows));
}

// GATED_DELTA_NET has no point where VTCM could be released. On v73 (QCS9075) it takes about
// 0.27-0.32 us per token and V head with 128x128 states (0.64 us with few tokens per sequence):
// 2047 tokens x 2 sequences x 48 heads, 53 ms. Estimate at 0.7 us, scaled by the state size.
// With replay (src[6] != nullptr && src[7] != nullptr), each kept pending token runs recurrent
// HVX steps before the main tokens; add a conservative 2x weight per static n_pend upper bound.
static double htp_estimate_gdn_ms(const struct ggml_tensor * op) {
    const struct ggml_tensor * v = op->src[2];
    const double s = (double) v->ne[0] / 128.0;
    double tokens = (double) v->ne[2];
    if (op->src[6] != nullptr && op->src[7] != nullptr) {
        const int32_t n_pend = ggml_get_op_params_i32(op, 1);
        if (n_pend > 0) {
            tokens += 2.0 * (double) n_pend;
        }
    }
    return 0.7e-3 * (double) v->ne[1] * tokens * (double) v->ne[3] * s * s;
}

// Ops added with llama.cpp v0.9.0. On v73 (QCS9075, one shape each, GGML_HEXAGON_PROFILE): UPSCALE
// 512x512x64 -> 1024x1024 bilinear 7.7 ms (42 GB/s of src and dst), TOP_K_MASK over 32768 keys x
// 512 rows 1.3 ms (53 GB/s), CONV_2D 3x3 256 -> 256 channels at 128x128 6.2 ms (3.1 TFLOP/s),
// LIGHTNING_INDEXER 64 heads x 512 rows x 16384 keys 38 ms (3.6 TFLOP/s). Estimate the data
// movement at 20 GB/s and the HMX ops at the batched HMX matmul rate above (a fifth of what the
// one shape reached); the DSV4 hyper-connection ops are not timed yet, at 5 GB/s.
static double htp_estimate_bytes_ms(const struct ggml_tensor * op, double bytes_per_ms) {
    double bytes = (double) ggml_nbytes(op);
    for (int i = 0; i < GGML_MAX_SRC && op->src[i]; i++) {
        bytes += (double) ggml_nbytes(op->src[i]);
    }
    return bytes / bytes_per_ms;
}

// UPSCALE runs in chunks of output rows of one plane, one HVX thread per chunk, from the kernel's
// time per chunk (htp_upscale_chunk_ms). With yield inside ops VTCM/HMX can be released between
// rounds of chunks, so the longest hold is one round; otherwise it is the whole op. The estimate
// used to be the bytes at 20 GB/s, which let the old scalar antialiased kernel
// hold VTCM for 86 ms (SigLIP2 position embeddings 16x16 -> 38x26 x 1152 channels).
static double htp_estimate_upscale_ms(const struct ggml_hexagon_session * sess, const struct ggml_tensor * op) {
    struct htp_upscale_kernel_params kp;
    if (!htp_kparams_solve_upscale(sess, op, &kp) || kp.n_hvx == 0) {
        return 0.0; // not supported: supports_op refuses it anyway
    }
    const double chunk_ms = htp_upscale_chunk_ms(&kp, op->src[0], op);
#ifdef GGML_HEXAGON_HTP_YIELD_IN_OPS
    const uint32_t chunks = kp.chunks_per_round ? kp.chunks_per_round : kp.total_chunks;
#else
    const uint32_t chunks = kp.total_chunks;
#endif
    return chunk_ms * (double) ((chunks + kp.n_hvx - 1) / kp.n_hvx);
}

// CONV_2D: kernel [KW, KH, IC, OC], dst [OW, OH, OC, N]
static double htp_estimate_conv_2d_ms(const struct ggml_tensor * op) {
    const struct ggml_tensor * w = op->src[0];
    const double flops = 2.0 * w->ne[0] * w->ne[1] * w->ne[2] * (double) ggml_nelements(op);
    return (std::max)(flops / 0.6e9, htp_estimate_bytes_ms(op, 20.0e6));
}

// CONV_3D (llama.cpp v1.0.0): kernel [KW, KH, KD, IC * OC], dst [OW, OH, OD, OC * N], IC in the op
// params. It runs on the CONV_2D kernel (KD and KH folded into one kernel row), so the same rate;
// not timed on v73 yet.
static double htp_estimate_conv_3d_ms(const struct ggml_tensor * op) {
    const struct ggml_tensor * w = op->src[0];
    const double ic    = (double) (std::max)(1, ggml_get_op_params_i32(op, 9));
    const double flops = 2.0 * w->ne[0] * w->ne[1] * w->ne[2] * ic * (double) ggml_nelements(op);
    return (std::max)(flops / 0.6e9, htp_estimate_bytes_ms(op, 20.0e6));
}

// LIGHTNING_INDEXER: q [D, H, n_batch, ne3], k [D, 1, n_kv, ne3]: a score per head, key and row
static double htp_estimate_lightning_indexer_ms(const struct ggml_tensor * op) {
    const struct ggml_tensor * q = op->src[0];
    const struct ggml_tensor * k = op->src[1];
    const double flops = 2.0 * q->ne[0] * q->ne[1] * q->ne[2] * q->ne[3] * (double) k->ne[2];
    return (std::max)(flops / 0.6e9, htp_estimate_bytes_ms(op, 20.0e6));
}

#ifndef GGML_HEXAGON_HTP_YIELD_IN_OPS
// CONV_2D_DW: kernel [KW, KH, 1, C]; releases VTCM between task rounds with yield inside ops
static double htp_estimate_conv_2d_dw_ms(const struct ggml_tensor * op) {
    const struct ggml_tensor * w = op->src[0];
    const double flops = 2.0 * w->ne[0] * w->ne[1] * (double) ggml_nelements(op);
    return (std::max)(flops / 5.0e6, htp_estimate_bytes_ms(op, 45.0e6));
}
#endif

// CONCAT has no VTCM yield point. On v73 (QCS9075), transposed concat (src0 or src1 transposed)
// takes ~0.63 us/plane (4:8:70000:1 transpose_of_b: 44 ms), regular concat ~0.25 us/plane
// (4:2:1:70000: 17.5 ms). Estimate at 0.8 us/plane transposed, 0.3 us/plane regular, or bytes at 20 GB/s.
static double htp_estimate_concat_ms(const struct ggml_tensor * op) {
    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * src1 = op->src[1];
    const bool   transposed   = ggml_is_transposed(src0) || ggml_is_transposed(src1);
    const double planes       = (double) op->ne[2] * (double) op->ne[3];
    const double per_plane_ms = transposed ? 0.8e-3 : 0.3e-3;
    return (std::max)(planes * per_plane_ms, htp_estimate_bytes_ms(op, 20.0e6));
}

// DSV4_HC_COMB runs n_iter Sinkhorn row/col normalization iterations per 32-token block across
// the solver's effective n_hvx workers (clamped by VTCM) without a yield point. Measured on v73
// (QCS9075): ~0.26 us/iter/block; estimate conservatively at 5 us (0.005 ms) per iter per worker
// block, or bytes at 5 GB/s.
static double htp_estimate_dsv4_hc_comb_ms(const struct ggml_hexagon_session * sess, const struct ggml_tensor * op) {
    htp_opnode node(HTP_OP_DSV4_HC_COMB, op);
    if (!htp_kparams_solve(sess, node)) {
        return 0.0; // not supported: supports_op refuses it anyway
    }
    const auto *  kp      = node.kparams<htp_dsv4_hc_comb_kernel_params>();
    const int32_t n_iter  = (std::max)(1, ggml_get_op_params_i32(op, 1));
    const double  iter_ms = 0.005 * (double) kp->blocks_per_hvx * (double) n_iter;
    return (std::max)(iter_ms, htp_estimate_bytes_ms(op, 5.0e6));
}

static double htp_estimate_ssm_conv_node_ms(const struct htp_opnode & node) {
    const auto *   kp           = node.kparams<htp_ssm_conv_kernel_params>();
    const uint32_t n_hvx        = (std::max)(1u, kp->n_hvx);
    const uint32_t d_inner_tile = (std::max)(1u, kp->d_inner_tile);
    const uint32_t n_t_blocks   = (std::max)(1u, kp->n_t_blocks);

    double worker_flops = 0.0;
    double block_ms     = 0.0;

    auto add_seg = [&](uint32_t n_ch, uint32_t ch_align, bool seg_l2) {
        if (n_ch == 0) {
            return;
        }
        const uint32_t total_chunks = (n_ch + ch_align - 1u) / ch_align;
        const uint32_t max_chunks   = (total_chunks + n_hvx - 1u) / n_hvx;
        const uint32_t seg_c        = (std::min)(max_chunks * ch_align, n_ch);
        uint32_t vec_c = 0;
        uint32_t tiles = 0;
        for (uint32_t off = 0; off < seg_c; off += d_inner_tile) {
            const uint32_t cur_c = (std::min)(d_inner_tile, seg_c - off);
            vec_c += hex_round_up(cur_c, 64u);
            tiles++;
        }
        worker_flops += (2.0 * (double) kp->d_conv + (seg_l2 ? 4.0 : 0.0)) *
                        (double) vec_c * (double) kp->n_t * (double) kp->n_s;
        block_ms += 0.002 * (double) kp->n_s * (double) tiles * (double) n_t_blocks;
    };

    if ((kp->flags & HTP_SSM_CONV_FLAG_L2_NORM) && node.outputs.size() >= 3) {
        const struct ggml_tensor * dst_q = node.outputs[node.outputs.size() - 2];
        const struct ggml_tensor * dst_k = node.outputs[node.outputs.size() - 1];
        const uint32_t head_dim = (uint32_t) dst_q->ne[0];
        const uint32_t q_ch     = head_dim * (uint32_t) dst_q->ne[1];
        const uint32_t k_ch     = head_dim * (uint32_t) dst_k->ne[1];
        add_seg(q_ch, head_dim, true);
        add_seg(k_ch, head_dim, true);
        if (q_ch + k_ch < kp->d_inner) {
            add_seg(kp->d_inner - (q_ch + k_ch), 32u, false);
        }
    } else {
        add_seg(kp->d_inner, 32u, false);
    }

    double bytes = 0.0;
    for (const struct ggml_tensor * t : node.inputs) {
        if (t) {
            bytes += (double) ggml_nbytes(t);
        }
    }
    for (const struct ggml_tensor * t : node.outputs) {
        if (t) {
            bytes += (double) ggml_nbytes(t);
        }
    }

    return (std::max)({ worker_flops / 1.25e6, block_ms, bytes / 5.0e6 });
}

// SSM_CONV (including fused L2 norm) processes all sequences, channels and token blocks without
// a yield point. Route through htp_kparams_solve so both unfused and fused paths use the
// solver's effective n_hvx, d_inner_tile, and n_t_blocks.
static double htp_estimate_ssm_conv_ms(const struct ggml_hexagon_session * sess, const struct ggml_tensor * op) {
    htp_opnode node(HTP_OP_SSM_CONV, op);
    if (!htp_kparams_solve(sess, node)) {
        return 0.0; // not supported: supports_op refuses it anyway
    }
    return htp_estimate_ssm_conv_node_ms(node);
}

bool htp_ssm_conv_fused_within_budget(const struct ggml_hexagon_session * sess, const struct htp_opnode & node) {
    if (opt_op_budget_ms <= 0) {
        return true;
    }

    const double est = htp_estimate_ssm_conv_node_ms(node);
    if (est > opt_op_budget_ms) {
        const auto * kp = node.kparams<htp_ssm_conv_kernel_params>();
        HEX_VERBOSE("ggml-hex: %s SSM_CONV%s %s estimated %.1f ms > budget %.1f ms, skipping fusion\n",
                    htp_session_name(sess),
                    (kp->flags & HTP_SSM_CONV_FLAG_L2_NORM) ? "+L2_NORM" : " (token-major)",
                    node.outputs.empty() || !node.outputs[0] ? "" : node.outputs[0]->name,
                    est, opt_op_budget_ms);
        return false;
    }
    return true;
}

static bool htp_op_within_budget(const struct ggml_hexagon_session * sess, const struct ggml_tensor * op,
                                 const struct htp_mm_kernel_params * mm) {
    if (opt_op_budget_ms <= 0) {
        return true;
    }

    const uint32_t n_threads = htp_session_n_hvx(sess) > 0 ? htp_session_n_hvx(sess) : 4;

    switch (op->op) {
        case GGML_OP_ARGSORT:
            return htp_budget_check(sess, op, htp_estimate_sort_ms(op->src[0], op, -1, n_threads));
        case GGML_OP_TOP_K:
            return htp_budget_check(sess, op, htp_estimate_sort_ms(op->src[0], op, op->ne[0], n_threads));
        case GGML_OP_MUL_MAT:
            return htp_mul_mat_within_budget(sess, op, mm);
        case GGML_OP_MUL_MAT_ID:
            return htp_mul_mat_id_within_budget(sess, op);
        case GGML_OP_GATED_DELTA_NET:
            return htp_budget_check(sess, op, htp_estimate_gdn_ms(op));
        case GGML_OP_CONV_2D:
            return htp_budget_check(sess, op, htp_estimate_conv_2d_ms(op));
        case GGML_OP_CONV_3D:
            return htp_budget_check(sess, op, htp_estimate_conv_3d_ms(op));
        case GGML_OP_LIGHTNING_INDEXER:
            return htp_budget_check(sess, op, htp_estimate_lightning_indexer_ms(op));
        case GGML_OP_SSM_SCAN:
            // These HTP ops have no measured v73 bound or VTCM yield point yet.
            HEX_VERBOSE("ggml-hex: %s %s %s has no time estimate, left to the CPU\n", htp_session_name(sess),
                        ggml_op_desc(op), op->name);
            return false;
        case GGML_OP_TIMESTEP_EMBEDDING:
            return htp_budget_check(sess, op, htp_estimate_bytes_ms(op, 5.0e6));
        case GGML_OP_UPSCALE:
            return htp_budget_check(sess, op, htp_estimate_upscale_ms(sess, op));
        case GGML_OP_TOP_K_MASK:
            return htp_budget_check(sess, op, htp_estimate_bytes_ms(op, 20.0e6));
        case GGML_OP_DSV4_HC_PRE:
        case GGML_OP_DSV4_HC_POST:
            return htp_budget_check(sess, op, htp_estimate_bytes_ms(op, 5.0e6));
        case GGML_OP_DSV4_HC_COMB:
            return htp_budget_check(sess, op, htp_estimate_dsv4_hc_comb_ms(sess, op));
        case GGML_OP_SSM_CONV:
            return htp_budget_check(sess, op, htp_estimate_ssm_conv_ms(sess, op));
        case GGML_OP_CONCAT:
            return htp_budget_check(sess, op, htp_estimate_concat_ms(op));
#ifndef GGML_HEXAGON_HTP_YIELD_IN_OPS
        case GGML_OP_CONV_2D_DW:
            return htp_budget_check(sess, op, htp_estimate_conv_2d_dw_ms(op));
#endif
#ifndef GGML_HEXAGON_HTP_YIELD_IN_OPS
        case GGML_OP_ARANGE:
            // Without rounds the whole op holds VTCM; scalar path is ~45 cycles/elem (~0.05 us/elem).
            return htp_budget_check(sess, op, 0.05e-3 * (double) ggml_nelements(op) / (double) n_threads);
#endif
#ifndef GGML_HEXAGON_HTP_YIELD_IN_OPS
        case GGML_OP_SOFT_MAX:
            // Without rounds the whole op holds VTCM: about 1.7 G elements/s on v73 (attention scores
            // without flash attention, 12288 keys x 512 rows x 16 heads, take 58 ms).
            return htp_budget_check(sess, op, (double) ggml_nelements(op->src[0]) / 1.2e6);
#endif
        default:
            return true;
    }
}

const char * htp_kparams_reject_reason(const struct ggml_hexagon_session * sess, const struct ggml_tensor * op) {
    const htp_op_code opcode = htp_op_remap(op);
    if (opcode == HTP_OP_INVALID) {
        return "unsupported_op";
    }
    htp_mm_kernel_params params;
    auto * mm = opt_op_budget_ms > 0 && htp_mm_can_reuse_kernel(opcode, op) ? &params : nullptr;
    if (!htp_kparams_solve(sess, op, mm)) {
        return "unknown";
    }
    return htp_op_within_budget(sess, op, mm) ? nullptr : "op_budget";
}
