#pragma once

#include "htp-common.h"
#include "htp-opnode.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <unordered_set>
#include <vector>

// fork: prevent F32 -> F16 lowering on integer-derived F32 tensors (e.g. token IDs packed into
// F32 via ggml_cast(I32 -> F32) -> CONCAT -> PAD in DFlash2, or ARANGE -> SCALE -> I32 in
// recurrent rollback). F16 cannot represent integers above 2048 exactly and clamps above 65504,
// so mixed-type CONCAT(F32, F16) -> F16 silently corrupts packed token IDs.
static inline bool htp_v73_lower_is_int_type(enum ggml_type t) {
    return t == GGML_TYPE_I32 || t == GGML_TYPE_I64;
}

// A graph split can hide both ARANGE and the final cast. Protect rollback
// vectors on every target, and integer translations/reflections on QF32.
static inline bool htp_v73_split_index_scale(const htp_opnode & node, bool pre_v79) {
    float scale, bias;
    memcpy(&scale, &node.params[0], sizeof(scale));
    memcpy(&bias, &node.params[1], sizeof(bias));
    const ggml_tensor * x = node.src0();
    if (!std::isfinite(scale) || !std::isfinite(bias) || scale == 0 || std::trunc(scale) != scale ||
        std::trunc(bias) != bias) {
        return false;
    }
    const bool vec = x->ne[1] == 1 && x->ne[2] == 1 && x->ne[3] == 1;
    // A copied split input is a leaf. Only broaden the QF32 fallback to
    // non-unit strides for index lists there: not on arbitrary intermediate
    // activations, nor on images (2x - 1 on pixels), where it runs in scalar code.
    const bool index_leaf = htp_tensor_root(x)->op == GGML_OP_NONE &&
                            (vec || x->ne[0] * x->ne[1] * x->ne[2] * x->ne[3] <= 16384);
    if (pre_v79 && bias != 0 && (std::abs(scale) == 1 || index_leaf)) {
        return true;
    }
    // A reverse ramp with an integer stride must also survive F16 lowering.
    return vec && scale < 0 && bias == -scale * (float) (x->ne[0] - 1);
}

static inline bool htp_v73_lower_propagates_int(uint32_t opcode, size_t inp_idx) {
    switch (opcode) {
        case HTP_OP_CPY:
        case HTP_OP_DIAG:
        case HTP_OP_PAD:
        case HTP_OP_REPEAT:
        case HTP_OP_ROLL:
        case HTP_OP_SCALE:
        case HTP_OP_CLAMP:
        case HTP_OP_CUMSUM:
        case HTP_OP_UNARY_ABS:
        case HTP_OP_UNARY_NEG:
            return inp_idx == 0;
        case HTP_OP_CONCAT:
            return inp_idx <= 1;
        case HTP_OP_GET_ROWS:
        case HTP_OP_SET_ROWS:
            // Only data input (src0); src1 is the index tensor for normal float embeddings/KV writes.
            return inp_idx == 0;
        default:
            return false;
    }
}

static inline bool htp_v73_lower_propagates_all_int(uint32_t opcode) {
    return opcode == HTP_OP_ADD || opcode == HTP_OP_SUB || opcode == HTP_OP_MUL;
}

static inline bool htp_v73_integer_source(const ggml_tensor * root) {
    return root->op == GGML_OP_ARANGE ||
           (root->op == GGML_OP_CPY && root->src[0] && htp_v73_lower_is_int_type(root->src[0]->type));
}

// Backward tracing from an integer cast must follow BOTH arithmetic
// inputs. Forward propagation needs proof for every operand instead.
template <typename IsInteger>
static inline bool htp_v73_all_integer_inputs(const htp_opnode & node, IsInteger is_integer) {
    if (!htp_v73_lower_propagates_all_int(node.opcode)) return false;
    bool any = false;
    for (const ggml_tensor * input : node.inputs) {
        if (!input) continue;
        any = true;
        if (htp_v73_lower_is_int_type(input->type)) continue;
        if (input->type != GGML_TYPE_F32 || !is_integer(htp_tensor_root(input))) return false;
    }
    return any;
}

// Trace casts backwards through copies and index-preserving inputs, including
// views. Then trace integer sources forwards for casts in a later graph split.
// Both walks run on topologically ordered nodes before batches are formed.
static inline void htp_v73_mark_index_scales(std::vector<htp_opnode> & nodes, bool pre_v79 = false) {
    if (std::none_of(nodes.begin(), nodes.end(), [](const htp_opnode & n) { return n.opcode == HTP_OP_SCALE; })) {
        return;
    }
    std::unordered_set<const ggml_tensor *> roots;
    for (auto it = nodes.rbegin(); it != nodes.rend(); ++it) {
        htp_opnode & node = *it;
        const ggml_tensor * dst = node.outputs.empty() ? nullptr : node.dst();
        const bool cast = node.opcode == HTP_OP_CPY && dst && htp_v73_lower_is_int_type(dst->type);
        const bool index = !roots.empty() && dst && roots.count(htp_tensor_root(dst));
        if (node.opcode == HTP_OP_SCALE) {
            const bool f32 = node.src0()->type == GGML_TYPE_F32;
            node.params[HTP_SCALE_PARAM_INDEX] = f32 && (index || htp_v73_split_index_scale(node, pre_v79));
        }
        if (cast || index) {
            for (size_t i = 0; i < node.inputs.size(); ++i) {
                const ggml_tensor * input = node.inputs[i];
                if (input && input->type == GGML_TYPE_F32 &&
                    (htp_v73_lower_propagates_int(node.opcode, i) || htp_v73_lower_propagates_all_int(node.opcode))) {
                    roots.insert(htp_tensor_root(input));
                }
            }
        }
    }

    roots.clear();
    const auto integer = [&](const ggml_tensor * root) {
        return htp_v73_integer_source(root) || roots.count(root);
    };
    for (htp_opnode & node : nodes) {
        if (node.outputs.empty() || !node.dst() || node.dst()->type != GGML_TYPE_F32) {
            continue;
        }
        bool derived = node.opcode == HTP_OP_ARANGE ||
                       (node.opcode == HTP_OP_CPY && htp_v73_lower_is_int_type(node.src0()->type));
        for (size_t i = 0; !derived && i < node.inputs.size(); ++i) {
            const ggml_tensor * input = node.inputs[i];
            if (input && input->type == GGML_TYPE_F32 && htp_v73_lower_propagates_int(node.opcode, i)) {
                derived = integer(htp_tensor_root(input));
            }
        }
        derived = derived || htp_v73_all_integer_inputs(node, integer);
        if (node.opcode == HTP_OP_SCALE) {
            derived = derived || node.params[HTP_SCALE_PARAM_INDEX];
            node.params[HTP_SCALE_PARAM_INDEX] = derived;
        }
        if (derived) {
            roots.insert(htp_tensor_root(node.dst()));
        }
    }
}

template <typename RootMap>
static inline void htp_v73_lower_block_int_roots(
    const std::vector<const ggml_tensor *> & roots,
    const RootMap & root_map,
    const std::vector<htp_opnode> & nodes,
    std::vector<uint8_t> & root_safe_class
) {
    const size_t n_roots = roots.size();
    std::vector<uint8_t> int_root(n_roots, 0);

    // Seed from roots whose ggml op produces integer values in F32 (in-graph ops; note that
    // CPU-produced tensors copied into a separate split materialize as GGML_OP_NONE leaves
    // when HOSTBUF=0).
    for (size_t rid = 0; rid < n_roots; ++rid) {
        const ggml_tensor * r = roots[rid];
        if (!r || r->type != GGML_TYPE_F32) {
            continue;
        }
        if (htp_v73_integer_source(r)) {
            int_root[rid] = 1;
        }
    }

    // Every F32 tensor on the way to an integer cast must keep its integers, even if the original
    // producer was in a different scheduler split. Only block these tensors: they can also feed
    // unrelated float branches. An index SCALE hides its cast in a later split, so trace back from
    // it too, but only through ops that move data: its input can also be a float activation.
    std::unordered_set<const ggml_tensor *> to_cast, to_scale;
    for (auto it = nodes.rbegin(); it != nodes.rend(); ++it) {
        const htp_opnode & node = *it;
        const ggml_tensor * dst = node.outputs.empty() ? nullptr : node.dst();
        if (!dst) {
            continue;
        }
        const ggml_tensor * out = htp_tensor_root(dst);
        const bool scale = node.opcode == HTP_OP_SCALE && node.params[HTP_SCALE_PARAM_INDEX];
        const bool cast  = (node.opcode == HTP_OP_CPY && htp_v73_lower_is_int_type(dst->type)) ||
                           (!to_cast.empty() && to_cast.count(out));
        const bool moved = scale || (!to_scale.empty() && to_scale.count(out));
        for (size_t i = 0; (cast || moved) && i < node.inputs.size(); ++i) {
            const ggml_tensor * input = node.inputs[i];
            if (!input || input->type != GGML_TYPE_F32) {
                continue;
            }
            const bool moves = htp_v73_lower_propagates_int(node.opcode, i);
            const ggml_tensor * root = htp_tensor_root(input);
            if (cast && (moves || htp_v73_lower_propagates_all_int(node.opcode))) to_cast.insert(root);
            if (moved && moves) to_scale.insert(root);
        }
        if (scale) {
            const int rid = root_map.find(out);
            if (rid >= 0) int_root[(size_t) rid] = 1;
        }
    }
    for (const auto * traced : {&to_cast, &to_scale}) {
        for (const ggml_tensor * root : *traced) {
            const int rid = root_map.find(root);
            if (rid >= 0) root_safe_class[(size_t) rid] = 0;
        }
    }

    // Seed from HTP opnodes in case the root tensor is a view or alias, then propagate
    // transitively through data-packing/index-preserving ops and all-integer arithmetic
    // (stopping at activations like LOG / MUL_MAT or mixed int+float ops so float streams stay
    // F16-lowerable).
    bool changed = true;
    while (changed) {
        changed = false;
        for (const htp_opnode & node : nodes) {
            bool tainted = (node.opcode == HTP_OP_ARANGE);
            if (!tainted && node.opcode == HTP_OP_CPY && !node.inputs.empty() && node.inputs[0] &&
                htp_v73_lower_is_int_type(node.inputs[0]->type)) {
                tainted = true;
            }
            if (!tainted) {
                for (size_t i = 0; i < node.inputs.size(); ++i) {
                    const ggml_tensor * inp = node.inputs[i];
                    if (!inp || !htp_v73_lower_propagates_int(node.opcode, i)) {
                        continue;
                    }
                    const int in_rid = root_map.find(htp_tensor_root(inp));
                    if (in_rid >= 0 && int_root[(size_t) in_rid]) {
                        tainted = true;
                        break;
                    }
                }
            }
            tainted = tainted || htp_v73_all_integer_inputs(node, [&](const ggml_tensor * root) {
                const int rid = root_map.find(root);
                return rid >= 0 && int_root[(size_t) rid];
            });
            if (!tainted) {
                continue;
            }
            for (const ggml_tensor * out : node.outputs) {
                if (!out || out->type != GGML_TYPE_F32) {
                    continue;
                }
                const int out_rid = root_map.find(htp_tensor_root(out));
                if (out_rid >= 0 && !int_root[(size_t) out_rid]) {
                    int_root[(size_t) out_rid] = 1;
                    changed = true;
                }
            }
        }
    }

    for (size_t rid = 0; rid < n_roots; ++rid) {
        if (int_root[rid]) {
            root_safe_class[rid] = 0;
        }
    }
}
