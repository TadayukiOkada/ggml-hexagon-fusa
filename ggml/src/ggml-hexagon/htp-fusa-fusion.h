#pragma once

#include "htp-common.h"
#include "ggml-impl.h"

// A producer's only edge can feed a view with several readers. The
// scheduler retains the original use counts even across graph splits.
// Record the flattened roots without touching tensors on other backends.
static htp_ptr_map htp_shared_view_roots(const ggml_cgraph * graph) {
    htp_ptr_map roots;
    for (int i = 0; i < graph->n_nodes; ++i) {
        const ggml_tensor * view = graph->nodes[i];
        if (view->view_src && ggml_node_get_use_count(graph, i) != 1) {
            roots.add(htp_tensor_root(view), 1);
        }
    }
    return roots;
}

static bool htp_view_within_prefix(const ggml_tensor * t, size_t limit) {
    if (ggml_is_empty(t)) {
        return t->view_offs <= limit;
    }
    if (t->view_offs >= limit) {
        return false;
    }
    size_t rem = limit - t->view_offs;
    const size_t ts = ggml_type_size(t->type);
    const size_t bs = ggml_blck_size(t->type);
    if (ts > rem || bs == 0 || t->ne[0] % (int64_t) bs != 0) {
        return false;
    }
    rem -= ts;
    const size_t n0 = (size_t) (t->ne[0] / (int64_t) bs) - 1;
    if (n0 > 0 && t->nb[0] > rem / n0) {
        return false;
    }
    rem -= n0 * t->nb[0];
    for (int d = 1; d < GGML_MAX_DIMS; ++d) {
        const size_t nd = (size_t) (t->ne[d] - 1);
        if (nd > 0 && t->nb[d] > rem / nd) {
            return false;
        }
        rem -= nd * t->nb[d];
    }
    return true;
}

// fork: GDN+CPY writes the state to the cell instead of the result tail.
// Allow one private tail view plus derived views proven to stay within the
// scores prefix; any unseen reader of out or a derived view in a later graph
// view could derive a view into the state tail.
static bool htp_gdn_private_tail(const ggml_cgraph * graph, int idx) {
    const ggml_tensor * out = graph->nodes[idx];
    if (!out->src[2] || out->view_src || (out->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }
    const size_t scores = ggml_nelements(out->src[2]) * sizeof(float);
    int remaining = ggml_node_get_use_count(graph, idx);
    if (remaining <= 0) {
        return false;
    }
    bool tail = false;
    htp_ptr_map derived;
    int unresolved = 0;
    for (int i = idx + 1; i < graph->n_nodes; ++i) {
        const ggml_tensor * node = graph->nodes[i];
        int direct_out_uses = 0;
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * src = node->src[s];
            if (!src) {
                continue;
            }
            if (src == out) {
                ++direct_out_uses;
            } else {
                const int rem = derived.find(src);
                if (rem >= 0) {
                    if (rem == 0) {
                        return false;
                    }
                    derived.add(src, -1);
                    --unresolved;
                }
            }
        }
        if (direct_out_uses > 0) {
            if (direct_out_uses > 1 || node->src[0] != out || node->op != GGML_OP_VIEW) {
                return false;
            }
            remaining -= direct_out_uses;
        }
        if (node->view_src == out) {
            if (node->src[0] == out && node->op == GGML_OP_VIEW &&
                !htp_view_within_prefix(node, scores)) {
                if (tail || node->view_offs != scores || (node->flags & GGML_TENSOR_FLAG_OUTPUT) ||
                    ggml_node_get_use_count(graph, i) != 1) {
                    return false;
                }
                tail = true;
            } else {
                if (!htp_view_within_prefix(node, scores)) {
                    return false;
                }
                const int uses = ggml_node_get_use_count(graph, i);
                if (uses > 0) {
                    derived.add(node, uses);
                    unresolved += uses;
                }
            }
        }
    }
    return tail && remaining == 0 && unresolved == 0;
}

// fork: view_src can skip intermediate views. Follow the actual graph
// edges and keep the producer if a later graph view needs any of them.
static bool htp_single_view_path(const htp_ptr_map & uses, const ggml_tensor * t,
                                 const ggml_tensor * base, int readers = 1) {
    for (; t != base; t = t->src[0]) {
        if (!t || (t->op != GGML_OP_VIEW && t->op != GGML_OP_RESHAPE) ||
            (t->flags & GGML_TENSOR_FLAG_OUTPUT) || uses.get(t, 0) != readers) {
            return false;
        }
        readers = 1;
    }
    return true;
}

// Count original edges accounted for by this consumer. A private view
// chain represents one edge from the producer even after graph lowering.
static int htp_private_reads(const htp_ptr_map & uses, const ggml_tensor * node, const ggml_tensor * producer) {
    int reads = 0;
    if (node) {
        for (const ggml_tensor * src : node->src) {
            if (htp_single_view_path(uses, src, producer)) {
                ++reads;
            }
        }
    }
    return reads;
}

// fork: initialize per-node use counts from the scheduler's original counts so
// consumers in later graph views remain visible, while pruning dead empty nodes
// (e.g. llama.cpp build_rs's 0-row extra-state view/copy) whose consumers are
// all dead empty nodes within this graph view and skipped by ggml-hexagon.
static void htp_fusion_build_graph_uses(const ggml_cgraph * graph, htp_ptr_map & graph_uses) {
    graph_uses.init(std::max<size_t>((size_t) graph->n_nodes * 2, 64));
    for (int i = 0; i < graph->n_nodes; ++i) {
        graph_uses.add(graph->nodes[i], ggml_node_get_use_count(graph, i));
    }
    for (int i = graph->n_nodes - 1; i >= 0; --i) {
        const ggml_tensor * n = graph->nodes[i];
        if (!ggml_is_empty(n) || (n->flags & GGML_TENSOR_FLAG_OUTPUT) || graph_uses.get(n, 0) != 0) {
            continue;
        }
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            const ggml_tensor * s = n->src[j];
            if (s && graph_uses.find(s) > 0) {
                graph_uses.add(s, -1);
            }
        }
    }
}

// fork: MUL_MAT_NX / MUL_MAT_ID_NX run prev and cur as independent parallel matmuls.
// Reject fusion if cur reads any output of prev (e.g. gate output used as up scale)
// or if cur's output aliases any input or output of prev.
static bool htp_mm_nx_conflicts(const htp_opnode & prev, const htp_opnode & cur) {
    auto aliases = [](const ggml_tensor * a, const ggml_tensor * b) {
        if (!a || !b) {
            return false;
        }
        for (const ggml_tensor * t = a; t != nullptr; t = t->view_src) {
            if (t == b) {
                return true;
            }
        }
        for (const ggml_tensor * t = b; t != nullptr; t = t->view_src) {
            if (t == a) {
                return true;
            }
        }
        return htp_tensors_overlap(a, b);
    };
    for (const ggml_tensor * out : prev.outputs) {
        for (const ggml_tensor * in : cur.inputs) {
            if (aliases(in, out)) {
                return true;
            }
        }
        for (const ggml_tensor * cur_out : cur.outputs) {
            if (aliases(cur_out, out)) {
                return true;
            }
        }
    }
    for (const ggml_tensor * in : prev.inputs) {
        for (const ggml_tensor * cur_out : cur.outputs) {
            if (aliases(cur_out, in)) {
                return true;
            }
        }
    }
    return false;
}
