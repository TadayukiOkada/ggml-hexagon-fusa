// Exercise the v73 Q4_0 decode and prefill policies with the host layout solver.
#include <algorithm>
#include <cassert>
#include <cstdint>

#if defined(__x86_64__) && !defined(__clang__)
typedef short __fp16;
#endif

#include "htp-v73-policy.h"
#include "htp/htp-vtcm.h"

static htp_v73_mm_hmx_solve_in shape(int m, int k, int n) {
    htp_v73_mm_hmx_solve_in in = {};
    in.arch = 73;
    in.mdev_count = 1;
    in.is_tiled = true;
    in.init_kernel_type = HTP_MM_KERNEL_HMX_W8A8_2D;
    in.wtype = HTP_TYPE_Q4_0;
    in.ne00_padded = k;
    in.ne01 = n;
    in.ne01_padded = (n + 31) / 32 * 32;
    in.ne11 = in.ne11_padded = m;
    in.n_hvx = 4;
    in.aligned_tile_size = htp_tensor_get_tile_padded_size(in.wtype);
    in.res_out_elem_size = 2;
    in.vtcm_budget = htp_vtcm_usable_size(8u << 20);
    return in;
}

static htp_v73_mm_hmx_solve_out solve_any(const htp_v73_mm_hmx_solve_in & in) {
    htp_v73_mm_hmx_solve_out out = {};
    const bool solved = htp_v73_mm_hmx_solve(&in, &out);
    assert(solved);
    return out;
}

static htp_v73_mm_hmx_solve_out solve(const htp_v73_mm_hmx_solve_in & in) {
    const htp_v73_mm_hmx_solve_out out = solve_any(in);
    assert(out.pipeline && out.m_chunk == (size_t) in.ne11);
    assert(out.vtcm_size <= in.vtcm_budget);
    const size_t res_in = in.bias_is_2d ? in.bias_elem_size : 0;
    assert(out.vtcm_size == htp_mm_hmx_get_2d_vtcm_size_core(
        out.kernel_type, in.wtype, in.ne00_padded, out.m_chunk, out.n_chunk, true,
        out.act_hvx_selected, in.aligned_tile_size, out.vtcm_bias_size, res_in, in.res_out_elem_size,
        in.is_glu, in.scale_size, in.norm_size));
    return out;
}

static void test_decode_prefetch() {
    for (int k : {1024, 1536, 2048}) {
        const uint32_t depth = htp_v73_mm_nx_prefetch(73, 4, 1, k, true);
        assert(depth == 2);
        htp_mm_hvx_vtcm_layout layout = {};
        htp_mm_hvx_vtcm_layout_build_ex(&layout, HTP_MM_KERNEL_HVX_QUANT_BLOCK, HTP_TYPE_Q4_0, k, 1, 4,
                6144 * sizeof(float), k * 18 / 32, sizeof(__fp16), 0, 0, htp_mm_fused_norm_vtcm_bytes(k),
                0, depth, false, true, 0);
        assert(layout.src0_bytes == 4 * depth * htp_mm_hvx_tiled_raw_bytes_per_col_tile(HTP_TYPE_Q4_0, k));
        assert(htp_v73_mm_nx_prefetch(73, 4, 1, k, false) == 16);
        assert(htp_v73_mm_nx_prefetch(75, 4, 1, k, true) == 16);
        assert(htp_v73_mm_nx_prefetch(73, 2, 1, k, true) == 16);
        assert(htp_v73_mm_nx_prefetch(73, 4, 2, k, true) == 16);
        assert(htp_v73_mm_nx_prefetch(73, 4, 5, k, true) == 2);
    }
    for (int k : {960, 1056, 2112}) {
        assert(htp_v73_mm_nx_prefetch(73, 4, 1, k, true) == 16);
    }
}

static void test_mv_prefetch() {
    for (int k = 768; k < 1024; k += 32) {
        assert(htp_v73_mv_prefetch(73, 4, 1, k, 65537, HTP_TYPE_Q8_0, true) == 4);
        assert(htp_v73_mv_prefetch(73, 4, 1, k, 65536, HTP_TYPE_Q8_0, true) == 16);
        assert(htp_v73_mv_prefetch(73, 4, 1, k, 131076, HTP_TYPE_Q8_0, false) == 16);
        assert(htp_v73_mv_prefetch(73, 4, 1, k, 131076, HTP_TYPE_Q6_K, true) == 16);
    }
    assert(htp_v73_mv_prefetch(73, 4, 1, 736, 131076, HTP_TYPE_Q8_0, true) == 16);
    assert(htp_v73_mv_prefetch(73, 4, 1, 2080, 131076, HTP_TYPE_Q8_0, true) == 16);
    for (int type : {HTP_TYPE_Q6_K, HTP_TYPE_Q8_0}) {
        assert(htp_v73_mv_prefetch(73, 4, 1, 1024, 65537, type, true) == 2);
        assert(htp_v73_mv_prefetch(73, 4, 1, 2048, 128000, type, true) == 2);
        assert(htp_v73_mv_prefetch(73, 4, 1, 1536, 65536, type, true) == 16);
        assert(htp_v73_mv_prefetch(73, 4, 1, 1536, 262144, type, false) == 16);
        assert(htp_v73_mv_prefetch(73, 4, 2, 1536, 262144, type, true) == 16);
        assert(htp_v73_mv_prefetch(73, 4, 5, 1536, 262144, type, true) == 2);
        assert(htp_v73_mv_prefetch(73, 3, 1, 1536, 262144, type, true) == 16);
        assert(htp_v73_mv_prefetch(75, 4, 1, 1536, 262144, type, true) == 16);
        assert(htp_v73_mv_prefetch(73, 4, 1, 256, 262144, type, true) == 16);
    }
    assert(htp_v73_mv_prefetch(73, 4, 1, 1536, 262144, HTP_TYPE_Q4_0, true) == 16);
}

// The wider tile must use one output slot. Check both the host's accounting
// and the DSP's reconstruction with the exact budget and one byte less.
static void test_shared_down_output() {
    // Widths that only reach 2048 after padding must fit without the shared slot, because the
    // DSP (htp/matmul-hmx-w8a8.c) shares it for the unpadded width 2048 alone.
    for (int n : {2016, 2017, 2047, 2048, 2049}) {
        const auto s = shape(512, 7680, n);
        const auto o = solve_any(s);
        assert(o.n_chunk == (n == 2048 ? 128u : 96u));
        htp_mm_hmx_vtcm_layout dsp = {};
        htp_mm_hmx_vtcm_layout_build_ex_scaled(&dsp, o.kernel_type, s.wtype, s.ne00_padded, o.m_chunk, o.n_chunk,
                1, o.pipeline, o.act_hvx_selected, s.aligned_tile_size, 0, 0, 0, s.res_out_elem_size, 0);
        if (n == 2048 && dsp.off_res_out[1] == o.vtcm_size) {
            const bool shared = htp_v73_w8a8_share_output(&dsp, s.ne00_padded, o.act_hvx_selected);
            assert(shared);
        }
        assert(dsp.total_bytes == o.vtcm_size && dsp.total_bytes <= s.vtcm_budget);
    }

    auto in = shape(512, 7680, 2048);
    htp_v73_mm_hmx_solve_out wide = {};
    const bool wide_ok = htp_v73_mm_hmx_solve(&in, &wide);
    assert(wide_ok);
    assert(wide.pipeline && wide.m_chunk == 512 && wide.n_chunk == 128 && wide.act_hvx_selected == 4);

    htp_mm_hmx_vtcm_layout layout = {};
    htp_mm_hmx_vtcm_layout_build_ex_scaled(&layout, wide.kernel_type, in.wtype, in.ne00_padded,
            wide.m_chunk, wide.n_chunk, 1, true, wide.act_hvx_selected, in.aligned_tile_size,
            0, 0, 0, in.res_out_elem_size, 0);
    assert(layout.total_bytes > in.vtcm_budget && layout.off_res_out[1] == wide.vtcm_size);
    const size_t first = layout.off_res_out[0];
    const bool shared_ok = htp_v73_w8a8_share_output(&layout, in.ne00_padded, wide.act_hvx_selected);
    assert(shared_ok);
    assert(layout.total_bytes == wide.vtcm_size);
    assert(layout.off_res_out[0] == first && layout.off_res_out[1] == first);
    assert(layout.off_act_f32 + layout.act_f32_bytes <= layout.total_bytes);
    const bool shared_again = htp_v73_w8a8_share_output(&layout, in.ne00_padded, wide.act_hvx_selected);
    assert(!shared_again);

    in.vtcm_budget = wide.vtcm_size;
    htp_v73_mm_hmx_solve_out exact = {};
    const bool exact_ok = htp_v73_mm_hmx_solve(&in, &exact);
    assert(exact_ok && exact.n_chunk == 128);
    --in.vtcm_budget;
    assert(solve(in).n_chunk == 96);
    in.vtcm_budget = htp_vtcm_usable_size(8u << 20);
    in.arch = 75;
    assert(solve(in).n_chunk == 96);
}

int main() {
    test_shared_down_output();
    test_decode_prefetch();
    test_mv_prefetch();
    auto in = shape(512, 2048, 2048);
    const auto wide = solve(in);
    assert(wide.n_chunk == 512);
    in.is_nx = true;
    const auto nx = solve(in);
    assert(nx.n_chunk == 256);
    in.is_nx = false;
    in.arch = 75;
    assert(solve(in).n_chunk == nx.n_chunk);

    in.arch = 73;
    in.vtcm_budget = wide.vtcm_size;
    assert(solve(in).n_chunk == wide.n_chunk);
    --in.vtcm_budget;
    assert(solve(in).n_chunk == nx.n_chunk);
    assert(solve(in).vtcm_size == nx.vtcm_size);

    auto residual = shape(512, 3584, 1024);
    residual.bias_is_2d = true;
    residual.bias_elem_size = 2;
    residual.bias_size = 512 * 1024 * 2;
    assert(solve(residual).n_chunk == 256);

    auto glu = shape(256, 1536, 6144);
    glu.is_glu = glu.has_norm = true;
    glu.norm_size = 1536 * sizeof(float);
    assert(solve(glu).n_chunk == 512);
    assert(solve(shape(256, 1536, 256)).n_chunk == 128);

    // Changing an unrelated layout or a ragged shape must leave the solve intact.
    auto unchanged = [&](htp_v73_mm_hmx_solve_in s) {
        auto out = nx;
        htp_v73_mm_widen_q4(&s, &out, 0);
        assert(out.n_chunk == nx.n_chunk && out.vtcm_size == nx.vtcm_size);
    };
    in = shape(512, 2048, 2048);
    for (int i = 0; i < 10; ++i) {
        auto s = in;
        switch (i) {
            case 0: s.is_matmul_id = true; break;
            case 1: s.is_batched = true; break;
            case 2: s.is_tiled = false; break;
            case 3: s.wtype = HTP_TYPE_Q8_0; break;
            case 4: s.n_hvx = 2; break;
            case 5: s.mdev_count = 2; break;
            case 6: s.res_out_elem_size = 4; break;
            case 7: s.ne11 = 511; break;
            case 8: s.ne00_padded = 2016; break;
            case 9: s.ne01 = s.ne01_padded = 2016; break;
        }
        unchanged(s);
    }
    return 0;
}
