#include "htp-v73-lower.h"
#include <algorithm>
#include <cassert>
#include <cstdlib>
#include <limits>

// Only the bounds checks in htp_opvec need a symbol from libggml.
void ggml_abort(const char *, int, const char *, ...) { std::abort(); }

struct TestRoots {
    std::vector<const ggml_tensor *> tensors;
    int find(const ggml_tensor * t) const {
        auto it = std::find(tensors.begin(), tensors.end(), t);
        return it == tensors.end() ? -1 : int(it - tensors.begin());
    }
};

static ggml_tensor node(ggml_op op, ggml_type type, ggml_tensor * a, ggml_tensor * b = nullptr) {
    ggml_tensor t{};
    t.op = op;
    t.type = type;
    t.src[0] = a;
    t.src[1] = b;
    t.ne[0] = 4096;
    t.ne[1] = 2;
    t.ne[2] = t.ne[3] = 1;
    return t;
}

// leaf -> REPEAT -> CONT or ABS -> SCALE -> CAST(I32): F16 must not store any tensor on the way, also
// without the SCALE, or when a graph split hides the cast. Float branches can still use F16.
static void test_index_path() {
    const float params[] = {-1.f, 4095.f};
    for (auto op : {HTP_OP_CPY, HTP_OP_UNARY_ABS, HTP_OP_UNARY_NEG})
    for (bool with_scale : {true, false}) {
        for (bool split : {false, true}) {
            ggml_tensor leaf = node(GGML_OP_NONE, GGML_TYPE_F32, nullptr);
            ggml_tensor rep  = node(GGML_OP_REPEAT, GGML_TYPE_F32, &leaf);
            ggml_tensor copy = node(op == HTP_OP_CPY ? GGML_OP_CONT : GGML_OP_UNARY, GGML_TYPE_F32, &rep);
            ggml_tensor rev  = node(GGML_OP_SCALE, GGML_TYPE_F32, &copy);
            ggml_tensor ids  = node(GGML_OP_CPY, GGML_TYPE_I32, with_scale ? &rev : &copy);
            ggml_tensor act  = node(GGML_OP_REPEAT, GGML_TYPE_F32, &leaf);
            ggml_tensor exp  = node(GGML_OP_UNARY, GGML_TYPE_F32, &act);
            memcpy(rev.op_params, params, sizeof(params));
            std::vector<htp_opnode> nodes;
            nodes.emplace_back(HTP_OP_REPEAT, &rep);
            nodes.emplace_back(op, &copy);
            if (with_scale) nodes.emplace_back(HTP_OP_SCALE, &rev);
            if (!split) nodes.emplace_back(HTP_OP_CPY, &ids);
            nodes.emplace_back(HTP_OP_REPEAT, &act);
            nodes.emplace_back(HTP_OP_UNARY_EXP, &exp);
            htp_v73_mark_index_scales(nodes, true);
            TestRoots roots{{&leaf, &rep, &copy, &rev, &act, &exp}};
            std::vector<uint8_t> safe(roots.tensors.size(), 1);
            htp_v73_lower_block_int_roots(roots.tensors, roots, nodes, safe);
            const bool traced = with_scale || !split;
            assert(safe[1] == !traced && safe[2] == !traced && safe[3] == !with_scale);
            assert(safe[4] && safe[5]);
        }
    }

    // An index SCALE of an activation: block its input, not the operands of the sum before it.
    ggml_tensor a = node(GGML_OP_MUL_MAT, GGML_TYPE_F32, nullptr), b = a;
    ggml_tensor sum = node(GGML_OP_ADD, GGML_TYPE_F32, &a, &b);
    ggml_tensor inv = node(GGML_OP_SCALE, GGML_TYPE_F32, &sum);
    const float one_minus[] = {-1.f, 1.f};
    memcpy(inv.op_params, one_minus, sizeof(one_minus));
    std::vector<htp_opnode> nodes;
    nodes.emplace_back(HTP_OP_ADD, &sum);
    nodes.emplace_back(HTP_OP_SCALE, &inv);
    htp_v73_mark_index_scales(nodes, true);
    TestRoots roots{{&a, &b, &sum, &inv}};
    std::vector<uint8_t> safe(roots.tensors.size(), 1);
    htp_v73_lower_block_int_roots(roots.tensors, roots, nodes, safe);
    assert(safe[0] && safe[1] && !safe[2] && !safe[3]);
}

int main() {
    ggml_tensor x{}, y{}, v{}, cast{}, other{}, ramp{}, order{}, i{};
    x.type = y.type = v.type = other.type = ramp.type = order.type = GGML_TYPE_F32;
    i.type = cast.type = GGML_TYPE_I32;
    y.src[0] = &x;
    y.op = GGML_OP_SCALE;
    other = y;
    v.view_src = &y;
    v.op = GGML_OP_VIEW;
    cast.src[0] = &v;
    cast.op = GGML_OP_CPY;
    ramp.op = GGML_OP_ARANGE;
    order = y;
    order.src[0] = &ramp;
    std::vector<htp_opnode> nodes;
    nodes.emplace_back(HTP_OP_SCALE, &y);
    nodes.emplace_back(HTP_OP_SCALE, &other);
    nodes.emplace_back(HTP_OP_CPY, &cast);
    nodes.emplace_back(HTP_OP_SCALE, &order);
    htp_v73_mark_index_scales(nodes);
    assert(nodes[0].params[HTP_SCALE_PARAM_INDEX]);
    assert(!nodes[1].params[HTP_SCALE_PARAM_INDEX]);
    assert(nodes[3].params[HTP_SCALE_PARAM_INDEX]);
    assert(!y.op_params[HTP_SCALE_PARAM_INDEX]);
    // Protect both sides of the index SCALE. The other float branch can still lower.
    TestRoots roots{{&x, &y, &other, &ramp, &order}};
    std::vector<uint8_t> safe(roots.tensors.size(), 1);
    htp_v73_lower_block_int_roots(roots.tensors, roots, nodes, safe);
    assert(!safe[0] && !safe[1] && safe[2] && !safe[3] && !safe[4]);

    cast.type = GGML_TYPE_F16;
    htp_v73_mark_index_scales(nodes);
    assert(!nodes[0].params[HTP_SCALE_PARAM_INDEX]);

    // Both neighbouring ops are on the CPU. No producer or cast is visible.
    x.ne[0] = 513;
    x.ne[1] = x.ne[2] = x.ne[3] = 1;
    const float params[] = {-1.f, 512.f};
    memcpy(nodes[0].params, params, sizeof(params));
    htp_v73_mark_index_scales(nodes);
    assert(nodes[0].params[HTP_SCALE_PARAM_INDEX]);
    assert(!nodes[1].params[HTP_SCALE_PARAM_INDEX]);
    x.ne[1] = 3;
    htp_v73_mark_index_scales(nodes);
    assert(!nodes[0].params[HTP_SCALE_PARAM_INDEX]);

    x.op = GGML_OP_CPY;
    x.src[0] = &i;
    htp_v73_mark_index_scales(nodes);
    assert(nodes[0].params[HTP_SCALE_PARAM_INDEX]);

    // The ordinary F32 input and non-rollback parameters leave the indirect
    // cast as the only reason to use exact SCALE.
    x.op = GGML_OP_NONE;
    x.src[0] = nullptr;
    x.ne[0] = 4097;
    x.ne[1] = 1;
    const float off_by_one[] = {-1.f, 4097.f};
    memcpy(y.op_params, off_by_one, sizeof(off_by_one));
    ggml_tensor copy = x;
    copy.op = GGML_OP_CONT;
    copy.src[0] = &y;
    cast.type = GGML_TYPE_I32;
    cast.src[0] = &copy;
    nodes.clear();
    nodes.emplace_back(HTP_OP_SCALE, &y);
    nodes.emplace_back(HTP_OP_CPY, &copy);
    nodes.emplace_back(HTP_OP_CPY, &cast);
    htp_v73_mark_index_scales(nodes);
    assert(nodes[0].params[HTP_SCALE_PARAM_INDEX]);
    cast.type = GGML_TYPE_F32;
    htp_v73_mark_index_scales(nodes);
    assert(!nodes[0].params[HTP_SCALE_PARAM_INDEX]);

    // Per-op comparison and graph splits both hide the integer consumer.
    // The QF32 fallback must also protect a two-row translation.
    htp_v73_mark_index_scales(nodes, true);
    assert(nodes.front().params[HTP_SCALE_PARAM_INDEX]);
    x.ne[0] = 257;
    x.ne[1] = 2;
    const auto marked = [&](float a, float b, bool pre_v79) {
        const float sb[] = {a, b};
        memcpy(nodes.front().params, sb, sizeof(sb));
        htp_v73_mark_index_scales(nodes, pre_v79);
        return nodes.front().params[HTP_SCALE_PARAM_INDEX] != 0;
    };
    assert(marked(1.f, 7.f, true) && marked(-1.f, -7.f, true));
    assert(!marked(1.f, 7.f, false) && !marked(1.f, -0.f, true));
    assert(!marked(1.f, 0.5f, true) && !marked(0.5f, 7.f, true));
    assert(!marked(-1.f, std::numeric_limits<float>::infinity(), true));
    assert(!marked(1.f, std::numeric_limits<float>::quiet_NaN(), true));
    x.ne[0] = 4097;
    x.ne[1] = 1;
    // Split leaf, non-unit integer stride. Reject fractional and nonfinite parameters.
    assert(marked(-2.f, 8192.f, true) && marked(-2.f, 8192.f, false));
    assert(marked(3.f, -7.f, true) && !marked(3.f, -7.f, false));
    assert(!marked(2.f, 0.5f, true) && !marked(0.f, 1.f, true));
    assert(!marked(std::numeric_limits<float>::infinity(), 7.f, true));
    x.op = GGML_OP_UNARY;
    assert(!marked(3.f, -7.f, true));
    x.op = GGML_OP_NONE;
    // 2x - 1 on the pixels of an image (Gemma 4 vision) must keep the vector SCALE.
    x.ne[0] = 624;
    x.ne[1] = 432;
    x.ne[2] = 3;
    assert(!marked(2.f, -1.f, true) && !marked(2.f, -1.f, false));
    // Several short rows of indices from another split keep the exact SCALE.
    x.ne[0] = 257;
    x.ne[1] = 2;
    x.ne[2] = 1;
    assert(marked(-2.f, 15.f, true) && !marked(-2.f, 15.f, false));
    x.ne[0] = 4097;
    x.ne[1] = 1;
    {
        ggml_tensor input = x, sum = x, c = x, z = x;
        c.type = GGML_TYPE_I32;
        c.op = GGML_OP_CPY;
        c.src[0] = &sum;
        sum.src[0] = &input;
        sum.src[1] = &y;
        z.src[0] = &sum;
        z.op = GGML_OP_SCALE;
        for (auto op : {HTP_OP_ADD, HTP_OP_SUB, HTP_OP_MUL}) {
            std::vector<htp_opnode> path;
            path.emplace_back(HTP_OP_SCALE, &y);
            path.emplace_back(op, &sum);
            path.emplace_back(HTP_OP_CPY, &c);
            htp_v73_mark_index_scales(path);
            assert(path.front().params[HTP_SCALE_PARAM_INDEX]);
            path.back() = htp_opnode(HTP_OP_SCALE, &z);
            x.op = GGML_OP_ARANGE;
            htp_v73_mark_index_scales(path);
            assert(!path.back().params[HTP_SCALE_PARAM_INDEX]); // mixed input
            input.op = GGML_OP_ARANGE;
            htp_v73_mark_index_scales(path);
            assert(path.back().params[HTP_SCALE_PARAM_INDEX]);
            x.op = input.op = GGML_OP_NONE;
        }
    }
    memcpy(nodes.front().params, off_by_one, sizeof(off_by_one));

    // The cast is on another backend. Trace through two scales and a copy.
    x.op = GGML_OP_ARANGE;
    cast.op = GGML_OP_SCALE;
    nodes.back() = htp_opnode(HTP_OP_SCALE, &cast);
    htp_v73_mark_index_scales(nodes);
    assert(nodes.front().params[HTP_SCALE_PARAM_INDEX] && nodes.back().params[HTP_SCALE_PARAM_INDEX]);

    // Split rollback with a downstream mixed-type CONCAT and PAD. F16
    // lowering must be blocked for both outputs, even on v79+.
    x.op = GGML_OP_NONE;
    const float rollback[] = {-1.f, 4096.f};
    memcpy(nodes[0].params, rollback, sizeof(rollback));
    ggml_tensor half{}, joined = x, padded = x;
    half.type = GGML_TYPE_F16;
    joined.op = GGML_OP_CONCAT;
    joined.src[0] = &half;
    joined.src[1] = &y;
    padded.op = GGML_OP_PAD;
    padded.src[0] = &joined;
    nodes.erase(nodes.begin() + 1, nodes.end());
    nodes.emplace_back(HTP_OP_CONCAT, &joined);
    nodes.emplace_back(HTP_OP_PAD, &padded);
    htp_v73_mark_index_scales(nodes);
    TestRoots split{{&x, &y, &joined, &padded}};
    safe.assign(4, 1);
    htp_v73_lower_block_int_roots(split.tensors, split, nodes, safe);
    assert(!safe[0] && !safe[1] && !safe[2] && !safe[3]);
    test_index_path();
    return 0;
}
