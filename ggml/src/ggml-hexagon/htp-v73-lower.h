#pragma once

#include "htp-common.h"
#include "htp-opnode.h"

#include <cstdint>
#include <vector>

// fork: prevent F32 -> F16 lowering on integer-derived F32 tensors (e.g. token IDs packed into
// F32 via ggml_cast(I32 -> F32) -> CONCAT -> PAD in DFlash2, or ARANGE -> SCALE -> I32 in
// recurrent rollback). F16 cannot represent integers above 2048 exactly and clamps above 65504,
// so mixed-type CONCAT(F32, F16) -> F16 silently corrupts packed token IDs.
static inline bool htp_v73_lower_is_int_type(enum ggml_type t) {
    return t == GGML_TYPE_I32 || t == GGML_TYPE_I64;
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
        if (r->op == GGML_OP_ARANGE ||
            (r->op == GGML_OP_CPY && r->src[0] && htp_v73_lower_is_int_type(r->src[0]->type))) {
            int_root[rid] = 1;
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
            if (!tainted && htp_v73_lower_propagates_all_int(node.opcode)) {
                bool has_input = false;
                bool all_int   = true;
                for (const ggml_tensor * inp : node.inputs) {
                    if (!inp) {
                        continue;
                    }
                    has_input = true;
                    if (htp_v73_lower_is_int_type(inp->type)) {
                        continue;
                    }
                    if (inp->type != GGML_TYPE_F32) {
                        all_int = false;
                        break;
                    }
                    const int in_rid = root_map.find(htp_tensor_root(inp));
                    if (in_rid < 0 || !int_root[(size_t) in_rid]) {
                        all_int = false;
                        break;
                    }
                }
                if (has_input && all_int) {
                    tainted = true;
                }
            }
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
