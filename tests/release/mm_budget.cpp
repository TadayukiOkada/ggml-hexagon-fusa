// The tensor and fresh node solvers must see identical inputs to share a kernel.
#include "htp-budget.h"

#include <cassert>

int main() {
    ggml_tensor w{}, x{}, dst{}, root{}, scale{};
    for (auto * t : { &w, &x, &dst, &root }) {
        t->type = GGML_TYPE_F32;
        t->ne[2] = t->ne[3] = 1;
    }
    dst.op = GGML_OP_MUL_MAT;
    dst.src[0] = &w;
    dst.src[1] = &x;
    const auto reuse = [&]() { return htp_mm_can_reuse_kernel(HTP_OP_MUL_MAT, &dst); };

    assert(!reuse());  // placeholder for weight placement
    w.op = GGML_OP_CPY;
    assert(!reuse());  // computed input before allocation
    w.op = GGML_OP_NONE;
    w.data = &w;
    assert(reuse());
    assert(!htp_mm_can_reuse_kernel(HTP_OP_HADAMARD, &dst));
    assert(!htp_mm_can_reuse_kernel(HTP_OP_MUL_MAT_ID, &dst));

    for (auto * t : { &w, &x, &dst }) {
        for (int dim : { 2, 3 }) {
            t->ne[dim] = 4;
            assert(!reuse());
            t->ne[dim] = 1;
        }
        ggml_hexagon_tensor_set_flags(t, HTP_TENSOR_LOWERED_F16);
        assert(!reuse());
        ggml_hexagon_tensor_clear_lowered(t);
        t->view_src = &root;
        ggml_hexagon_tensor_set_flags(&root, HTP_TENSOR_LOWERED_F16);
        assert(!reuse());
        ggml_hexagon_tensor_clear_lowered(t);
        t->view_src = nullptr;
        assert(reuse());
    }

    w.type = GGML_TYPE_Q4_0;
    x.type = GGML_TYPE_F16;
    assert(reuse());
    for (int i : { 2, 3 }) {
        dst.src[i] = &scale;
        assert(!reuse());
        dst.src[i] = nullptr;
        assert(reuse());
    }
    w.data = nullptr;
    assert(!reuse());
}
