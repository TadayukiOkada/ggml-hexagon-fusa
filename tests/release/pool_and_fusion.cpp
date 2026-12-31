// Offline unit tests for POOL_2D fractional-padding solver guard, MUL_MAT_NX alias guard,
// and F8_E4M3 HVX-tiled op-budget rate.
#include <cassert>
#include <cstdlib>
#include <cstring>

#if defined(__x86_64__) && !defined(__clang__)
typedef short __fp16;
#endif
#define HEX_VERBOSE(...) ((void) 0)

#ifdef TEST_POOL
#include "htp-kparams.cpp"

struct ggml_hexagon_session { size_t budget; };
uint32_t htp_session_n_hvx(const ggml_hexagon_session *) { return 4; }
size_t htp_session_vtcm_size(const ggml_hexagon_session * s) { return s->budget; }
bool ggml_is_contiguous(const ggml_tensor *) { return true; }
size_t ggml_nbytes(const ggml_tensor * t) {
    return (size_t) t->ne[0] * t->ne[1] * t->ne[2] * t->ne[3] * sizeof(float);
}

static ggml_tensor make_f32(int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3) {
    ggml_tensor t{};
    t.type = GGML_TYPE_F32;
    t.ne[0] = ne0; t.ne[1] = ne1; t.ne[2] = ne2; t.ne[3] = ne3;
    t.nb[0] = 4; t.nb[1] = 4 * ne0; t.nb[2] = t.nb[1] * ne1; t.nb[3] = t.nb[2] * ne2;
    return t;
}

int main() {
    ggml_hexagon_session sess{ 8u * 1024u * 1024u };
    auto run_pool = [&](int64_t sx, int64_t sy, int64_t dx, int64_t dy) {
        ggml_tensor src = make_f32(sx, sy, 2, 2);
        ggml_tensor dst = make_f32(dx, dy, 2, 2);
        dst.op = GGML_OP_POOL_2D;
        dst.src[0] = &src;
        int32_t params[7] = { GGML_OP_POOL_MAX, 1, 1, 1, 1, 0, 0 };
        memcpy(dst.op_params, params, sizeof(params));
        htp_pool_2d_kernel_params kp{};
        assert(htp_kparams_solve_pool_2d(&sess, &dst, &kp));
        return kp.kernel_type;
    };
    // Fractional padding (p1=0.5 / p0=0.5) truncates pad to 0 while enlarging dst beyond src.
    assert(run_pool(256, 3, 256, 4) == HTP_POOL_KERNEL_GENERAL);
    assert(run_pool(255, 3, 256, 4) == HTP_POOL_KERNEL_GENERAL);
    // Exact in-bounds tiling still takes the fast HVX path.
    assert(run_pool(256, 4, 256, 4) == HTP_POOL_KERNEL_HVX);
    return 0;
}
#else
#include "htp-fusa-fusion.h"
#include "htp-budget.cpp"

struct ggml_hexagon_session { size_t budget; };
const char * htp_session_name(const ggml_hexagon_session *) { return "HTP0"; }
uint32_t htp_session_n_hvx(const ggml_hexagon_session *) { return 4; }
htp_op_code htp_op_remap(const ggml_tensor *) { return HTP_OP_MUL_MAT; }
bool htp_kparams_solve(const ggml_hexagon_session *, htp_opnode &) { std::abort(); }
bool htp_kparams_solve(const ggml_hexagon_session *, const ggml_tensor *, htp_mm_kernel_params *) { std::abort(); }
bool htp_kparams_solve_upscale(const ggml_hexagon_session *, const ggml_tensor *, const ggml_tensor *, htp_upscale_kernel_params *) { std::abort(); }
double htp_upscale_chunk_ms(const htp_upscale_kernel_params *, const ggml_tensor *, const ggml_tensor *) { std::abort(); }
size_t ggml_type_size(ggml_type type) { return type == GGML_TYPE_F8_E4M3 ? 1 : 4; }
int64_t ggml_blck_size(ggml_type) { return 1; }
size_t ggml_nbytes(const ggml_tensor * t) {
    return (size_t) t->ne[0] * t->ne[1] * t->ne[2] * t->ne[3] * ggml_type_size(t->type);
}
int64_t ggml_nrows(const ggml_tensor * t) { return t->ne[1] * t->ne[2] * t->ne[3]; }
int64_t ggml_nelements(const ggml_tensor * t) { return t->ne[0] * t->ne[1] * t->ne[2] * t->ne[3]; }
bool ggml_is_transposed(const ggml_tensor *) { return false; }
const char * ggml_op_desc(const ggml_tensor *) { return "MUL_MAT"; }
ggml_backend_buffer_usage ggml_backend_buffer_get_usage(ggml_backend_buffer_t) { return GGML_BACKEND_BUFFER_USAGE_ANY; }
size_t ggml_backend_hexagon_buffer_type_get_alignment(ggml_backend_buffer_type_t) { std::abort(); }
void ggml_abort(const char *, int, const char *, ...) { std::abort(); }

static ggml_tensor make_tensor(ggml_type type, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3, void * data = nullptr) {
    ggml_tensor t{};
    t.type = type;
    t.ne[0] = ne0; t.ne[1] = ne1; t.ne[2] = ne2; t.ne[3] = ne3;
    t.nb[0] = ggml_type_size(type);
    t.nb[1] = t.nb[0] * ne0;
    t.nb[2] = t.nb[1] * ne1;
    t.nb[3] = t.nb[2] * ne2;
    t.data = data;
    return t;
}

int main() {
    // 1) MUL_MAT_ID_NX alias guard (variant=5 GATE_AS_SCALE)
    char buf[32768];
    ggml_tensor w0   = make_tensor(GGML_TYPE_F32, 64, 16, 1, 1, buf + 0);
    ggml_tensor w1   = make_tensor(GGML_TYPE_F32, 64, 16, 1, 1, buf + 4096);
    ggml_tensor x    = make_tensor(GGML_TYPE_F32, 64,  1, 1, 1, buf + 8192);
    ggml_tensor ids  = make_tensor(GGML_TYPE_I32,  4,  1, 1, 1, buf + 12288);
    ggml_tensor gate = make_tensor(GGML_TYPE_F32, 16,  1, 1, 1, buf + 16384);
    ggml_tensor up   = make_tensor(GGML_TYPE_F32, 16,  1, 1, 1, buf + 20480);
    ggml_tensor s0   = make_tensor(GGML_TYPE_F32, 16,  1, 1, 1, buf + 24576);

    htp_opnode prev{};
    prev.opcode = HTP_OP_MUL_MAT_ID;
    prev.inputs = { &w0, &x, &ids, &s0 };
    prev.outputs = { &gate };

    htp_opnode cur_alias{};
    cur_alias.opcode = HTP_OP_MUL_MAT_ID;
    cur_alias.inputs = { &w1, &x, &ids, &gate };
    cur_alias.outputs = { &up };
    assert(htp_mm_nx_conflicts(prev, cur_alias));

    ggml_tensor gate_view = make_tensor(GGML_TYPE_F32, 16, 1, 1, 1, buf + 16384);
    gate_view.view_src = &gate;
    cur_alias.inputs[3] = &gate_view;
    assert(htp_mm_nx_conflicts(prev, cur_alias));

    htp_opnode cur_ok{};
    cur_ok.opcode = HTP_OP_MUL_MAT_ID;
    cur_ok.inputs = { &w1, &x, &ids, &s0 };
    cur_ok.outputs = { &up };
    assert(!htp_mm_nx_conflicts(prev, cur_ok));

    // 2) F8_E4M3 HVX-tiled op-budget rate (35 GFLOP/s)
    ggml_hexagon_session sess{ 8u * 1024u * 1024u };
    ggml_tensor a   = make_tensor(GGML_TYPE_F8_E4M3, 2048, 640, 3, 1, buf);
    ggml_tensor b   = make_tensor(GGML_TYPE_F32,     2048, 512, 3, 1, buf);
    ggml_tensor s   = make_tensor(GGML_TYPE_F32,      640,   1, 1, 1, buf);
    ggml_tensor dst = make_tensor(GGML_TYPE_F32,      640, 512, 3, 1, buf);
    dst.op = GGML_OP_MUL_MAT;
    dst.src[0] = &a;
    dst.src[1] = &b;
    dst.src[2] = &s;

    htp_mm_kernel_params mm{};
    mm.kernel_type = HTP_MM_KERNEL_HVX_QUANT_ROW;
    assert(!htp_mul_mat_within_budget(&sess, &dst, &mm));
    // Also rejects a 1.0 GFLOP shape (est 28.6 ms > 25 ms) that the old 80 GFLOP/s rate (12.5 ms) allowed.
    a.ne[1] = 160; dst.ne[0] = 160;
    assert(!htp_mul_mat_within_budget(&sess, &dst, &mm));
    // Placeholder weight query (src0->data == nullptr) stays allowed for weight placement.
    a.data = nullptr;
    assert(htp_mul_mat_within_budget(&sess, &dst, &mm));
    return 0;
}
#endif
