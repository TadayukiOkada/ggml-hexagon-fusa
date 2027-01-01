#ifndef HTP_BUDGET_H
#define HTP_BUDGET_H

#include "htp-common.h"

#ifndef GGML_HEXAGON_OP_BUDGET_MS_DEFAULT
#define GGML_HEXAGON_OP_BUDGET_MS_DEFAULT 0
#endif

// Ops estimated to hold the DSP longer than this (ms) without a yield point are left to the CPU.
// Functional-safety firmware stops the DSP when its self-test cannot get VTCM/HMX in time. 0 = off.
// GGML_HEXAGON_OP_BUDGET_MS overrides the default at run time.
extern double opt_op_budget_ms;

struct htp_opnode;

// A fresh 2D MUL_MAT node has the same solver inputs as the tensor when lowering
// cannot change its types, collapse rows or fuse a scale. Keep the node solve for
// other cases, including computed inputs without storage and weight placement.
static inline bool htp_mm_can_reuse_kernel(htp_op_code opcode, const struct ggml_tensor * op) {
    if (opcode != HTP_OP_MUL_MAT) {
        return false;
    }
    const auto unchanged = [](const ggml_tensor * t) {
        return t->ne[2] == 1 && t->ne[3] == 1 && !htp_tensor_is_stored_f16(t);
    };
    const ggml_tensor * w = op->src[0];
    return w->data && !ggml_get_src_scale(op, 0) && !ggml_get_src_scale(op, 1) &&
           unchanged(w) && unchanged(op->src[1]) && unchanged(op);
}

// Null if the op has a supported kernel and fits the time budget.
const char * htp_kparams_reject_reason(const struct ggml_hexagon_session * sess, const struct ggml_tensor * op);
bool htp_mm_nx_within_budget(int kernel_type, const ggml_tensor * const * weights, size_t n_weights,
                             const ggml_tensor * act, const ggml_tensor * ids);
bool htp_ssm_conv_fused_within_budget(const struct ggml_hexagon_session * sess, const struct htp_opnode & node);

#endif // HTP_BUDGET_H
