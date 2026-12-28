// Exercise the file-local host solvers with a four-worker HVX session.
// Only the solver paths used here are linked. All weights are already tiled.
#include <cassert>
#include <cstdlib>

#if defined(__x86_64__) && !defined(__clang__)
typedef short __fp16;
#endif
#define HEX_VERBOSE(...) ((void) 0)
#include "htp-kparams.cpp"

struct ggml_hexagon_session { size_t budget; };
int opt_arch = 73;
int opt_mm_select = 1;
int opt_rt_repack = 0;
uint32_t htp_session_n_hvx(const ggml_hexagon_session *) { return 4; }
uint32_t htp_session_n_hmx(const ggml_hexagon_session *) { return 0; }
uint32_t htp_session_mdev_count(const ggml_hexagon_session *) { return 1; }
size_t htp_session_vtcm_size(const ggml_hexagon_session * s) { return s->budget; }

size_t ggml_type_size(ggml_type type) {
    assert(type == GGML_TYPE_F16 || type == GGML_TYPE_F32);
    return type == GGML_TYPE_F16 ? 2 : 4;
}

// A pre-tiled weight never needs buffer classification or repacking.
size_t ggml_backend_hexagon_buffer_type_get_alignment(ggml_backend_buffer_type_t) { std::abort(); }
bool ggml_backend_buft_is_host(ggml_backend_buffer_type_t) { std::abort(); }
ggml_backend_buffer_usage ggml_backend_buffer_get_usage(ggml_backend_buffer_t) { std::abort(); }
bool ggml_is_contiguous(const ggml_tensor *) { std::abort(); }
bool ggml_is_view(const ggml_tensor *) { std::abort(); }
bool ggml_is_quantized(ggml_type) { std::abort(); }

static ggml_tensor tensor(ggml_type type, int cols, int rows) {
    ggml_tensor t{};
    t.type = type;
    t.ne[0] = cols;
    t.ne[1] = rows;
    t.ne[2] = t.ne[3] = 1;
    switch (type) {
        case GGML_TYPE_Q4_0: t.nb[0] = 18;  t.nb[1] = 18 * (cols / 32);   break;
        case GGML_TYPE_Q8_0: t.nb[0] = 34;  t.nb[1] = 34 * (cols / 32);   break;
        case GGML_TYPE_Q6_K: t.nb[0] = 210; t.nb[1] = 210 * (cols / 256); break;
        default: t.nb[0] = ggml_type_size(type); t.nb[1] = cols * t.nb[0]; break;
    }
    t.nb[2] = t.nb[3] = rows * t.nb[1];
    return t;
}

static void check(ggml_type type, unsigned k, unsigned n) {
    const bool nx = type == GGML_TYPE_Q4_0;
    auto w = tensor(type, k, n);
    ggml_hexagon_tensor_set_flags(&w, HTP_TENSOR_TILED);
    auto x = tensor(nx ? GGML_TYPE_F16 : GGML_TYPE_F32, k, 1);
    auto dst = tensor(x.type, n, 1);
    dst.op = GGML_OP_MUL_MAT;
    dst.src[0] = &w;
    dst.src[1] = &x;

    const unsigned limit = nx ? 0 : htp_fusa_mv_round_cols(73, 4, n, type);
    // Reconstruct the DSP layout independently of the host's depth selection.
    auto required = [&](unsigned depth) {
        htp_mm_hvx_vtcm_layout layout{};
        htp_mm_hvx_vtcm_layout_build_ex(&layout, HTP_MM_KERNEL_HVX_QUANT_BLOCK, type, k, 1, 4,
                (limit ? limit : n) * sizeof(float), w.nb[1], x.nb[0], 0, 0,
                nx ? htp_mm_fused_norm_vtcm_bytes(k) : 0, 0, depth, false, nx, 0);
        return layout.total_bytes;
    };
    auto solve = [&](size_t budget, unsigned expected) {
        const ggml_hexagon_session session{budget};
        htp_mm_kernel_params p{};
        const bool ok = nx
            ? htp_kparams_solve_mmnx(&session, &w, &x, &dst, 2, &p, 0, 0, k, 0)
            : htp_kparams_solve_matmul_impl(&session, &w, &x, nullptr, &dst, &p);
        assert(ok == (expected != 0));
        if (!ok) return;
        assert(p.kernel_type == HTP_MM_KERNEL_HVX_QUANT_BLOCK && p.n_hvx == 4);
        assert(p.n_prefetch == expected);
        assert(size_t(p.vtcm_size) == required(expected) && size_t(p.vtcm_size) <= budget);
    };

    // At each transition, a single byte less must halve the depth or reject the op.
    const unsigned maximum = nx ? 16 : 8;
    solve(htp_vtcm_usable_size(8u << 20), maximum);
    for (unsigned depth = maximum; depth >= 2; depth /= 2) {
        const size_t exact = required(depth);
        solve(exact, depth);
        solve(exact - 1, depth == 2 ? 0 : depth / 2);
    }
}

int main() {
    for (unsigned k = 1024; k <= 2048; k += 32) {
        if (k % 64 == 0) {
            for (unsigned n : {128u, 384u, 2048u, 3584u, 6144u, 7680u, 12288u}) check(GGML_TYPE_Q4_0, k, n);
        }
        for (unsigned n : {65537u, 131072u, 248320u, 262144u}) {
            check(GGML_TYPE_Q8_0, k, n);
            if (k % 256 == 0) check(GGML_TYPE_Q6_K, k, n);
        }
    }
}
