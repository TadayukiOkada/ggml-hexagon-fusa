#pragma once

#include "ggml-backend-impl.h"
#include "ggml-impl.h"
#include "htp-fusion.h"

#include <algorithm>

// The QKV projection often follows its normalized input in the compute buffer.
// If both are released before SSM_CONV, the allocator can merge their slots and
// start the convolution output part way across QKV. The fused kernel accepts
// exact in-place reuse or disjoint ranges only. Keep the smaller activation live
// so the allocator can reuse the QKV slot intact. Fusion still checks all aliases.
static inline void htp_v73_ssm_alloc_deps(ggml_cgraph * graph, ggml_backend_graph_optimize_params * params) {
    if (opt_arch != 73 || !params || !params->add_alloc_dep ||
        !htp_fusion_enabled(HTP_FUSE_CONCAT_SSM_CONV)) {
        return;
    }

    for (int i = 0; i < graph->n_nodes; ++i) {
        ggml_tensor * conv = graph->nodes[i];
        if (conv->op != GGML_OP_SSM_CONV || conv->ne[1] <= 0 || conv->ne[2] <= 0) {
            continue;
        }
        const ggml_tensor * cat = conv->src[0];
        if (cat->op != GGML_OP_CONCAT || ggml_get_op_params_i32(cat, 0) != 0 ||
            cat->src[1]->op != GGML_OP_TRANSPOSE || cat->src[1]->view_offs != 0) {
            continue;
        }
        const ggml_tensor * qkv = cat->src[1]->view_src;
        if (!qkv || qkv->op != GGML_OP_MUL_MAT || qkv->type != conv->type) {
            continue;
        }
        // Multi-sequence reserve uses a flat projection followed by a reshape.
        // Keep the same dependency as decode only for this contiguous layout.
        if (conv->ne[2] == 1) {
            if (!ggml_are_same_shape(qkv, conv) || !ggml_are_same_stride(qkv, conv)) {
                continue;
            }
        } else if (!ggml_is_matrix(qkv) || !ggml_is_3d(conv) ||
                   qkv->ne[0] != conv->ne[0] || qkv->ne[1] != ggml_nrows(conv) ||
                   !ggml_is_contiguous(qkv) || !ggml_is_contiguous(conv) ||
                   ggml_nbytes(qkv) != ggml_nbytes(conv)) {
            continue;
        }
        ggml_tensor * input = qkv->src[1];
        if (input->view_src || input->data || ggml_nbytes(input) >= ggml_nbytes(qkv) ||
            (input->op != GGML_OP_RMS_NORM &&
             !(input->op == GGML_OP_MUL && input->src[0]->op == GGML_OP_RMS_NORM))) {
            continue;
        }

        // Only extend a local producer in this scheduler split. Limit the search
        // to the same neighborhood used for stacking independent projections.
        auto first = graph->nodes + std::max(0, i - 128);
        auto last  = graph->nodes + i;
        if (std::find(first, last, input) != last) {
            params->add_alloc_dep(params->user_data, input, conv);
        }
    }
}
