// Extra OTHER test cases for ggml-hexagon-fusa (included after test-backend-ops/other.cpp).

#include "scale-i32.h"

// small inputs, where 2 * sigmoid(2x) - 1 in F16 loses most digits of tanh
struct test_unary_tanh_small : public test_unary {
    test_unary_tanh_small() : test_unary(GGML_UNARY_OP_TANH, GGML_TYPE_F16, { 133, 7, 1, 1 }) {}

    std::string vars() override {
        return test_unary::vars() + ",small";
    }

    double max_nmse_err(ggml_backend_t backend) override {
        GGML_UNUSED(backend);
        return 1e-6;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, -0.25f, 0.25f);
        }
    }
};

// SET_ROWS on recurrent-state rollback views: many short channel rows per slot where dst has
// contiguous channels (nb2 == row) and src is a strided sliding-window view (nb02 >= row),
// covering both same-type (F32/F16) and mixed F16<->F32 (produced by F16 lowering).
struct test_set_rows_gather : public test_case {
    const ggml_type type_dst;
    const ggml_type type_src;
    const ggml_type type_idx;
    const int64_t n_cols, K, channels, n_src;

    test_set_rows_gather(ggml_type type_dst, ggml_type type_src, ggml_type type_idx,
            int64_t n_cols, int64_t K, int64_t channels, int64_t n_src)
        : type_dst(type_dst), type_src(type_src), type_idx(type_idx),
          n_cols(n_cols), K(K), channels(channels), n_src(n_src) {}

    std::string vars() override {
        return "gather," + VARS_TO_STR7(type_dst, type_src, type_idx, n_cols, K, channels, n_src);
    }

    double max_nmse_err() override {
        return (type_dst != type_src) ? 1e-6 : 0.0;
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * dst_buf = ggml_new_tensor_3d(ctx, type_dst, n_cols, channels, K);
        ggml_set_name(dst_buf, "dst_buf");
        ggml_tensor * dst = ggml_view_4d(ctx, dst_buf, n_cols, K, channels, 1,
                dst_buf->nb[2], dst_buf->nb[1], dst_buf->nb[2] * K, 0);

        ggml_tensor * src_buf = ggml_new_tensor_3d(ctx, type_src, n_cols + n_src - 1, channels, 1);
        ggml_set_name(src_buf, "src_buf");
        ggml_tensor * src = ggml_view_4d(ctx, src_buf, n_cols, n_src, channels, 1,
                ggml_element_size(src_buf), src_buf->nb[1], src_buf->nb[2], 0);

        ggml_tensor * row_idxs = ggml_new_tensor_1d(ctx, type_idx, n_src);
        ggml_set_name(row_idxs, "row_idxs");

        return ggml_set_rows(ctx, dst, src, row_idxs);
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (ggml_is_view_op(t->op)) { continue; }
            if (t->type == GGML_TYPE_I64 || t->type == GGML_TYPE_I32) {
                init_set_rows_row_ids(t, K);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// Exercise half division across vector boundaries, scalar/row broadcasts,
// and halfword-offset views. IEEE exceptional values are tested by the ISA harness.
struct test_f16_div_precision : public test_case {
    const int64_t n;
    const int mode;
    const int offset;
    test_f16_div_precision(int64_t n, int mode, int offset) : n(n), mode(mode), offset(offset) {}
    std::string op_desc(ggml_tensor *) override { return "F16_DIV_PRECISION"; }
    std::string vars() override { return VARS_TO_STR3(n, mode, offset); }
    ggml_tensor * build_graph(ggml_context * ctx) override {
        auto input = [&](const char * name, int64_t x, int64_t y, int64_t z) {
            ggml_tensor * storage = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, x*y*z + 64);
            ggml_set_name(storage, name);
            return ggml_view_3d(ctx, storage, x, y, z, x*2, x*y*2, offset*2);
        };
        ggml_tensor * a = input("div_a", n, 3, 2);
        ggml_tensor * b = input("div_b", mode == 1 ? 1 : n, mode == 2 ? 1 : 3, mode == 2 ? 1 : 2);
        return ggml_div(ctx, a, b);
    }
    void initialize_tensors(ggml_context * ctx) override {
        static const uint16_t numerators[] = {0x0001, 0x03ff, 0x0400, 0x3555, 0x3c00, 0x3c01, 0x7400, 0xbc01};
        static const uint16_t denominators[] = {0x3c01, 0x3d55, 0x4000, 0x4200, 0xbc01, 0xc001};
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
            if (ggml_is_view_op(t->op)) { continue; }
            if (!strcmp(t->name, "div_a") || !strcmp(t->name, "div_b")) {
                const bool a = !strcmp(t->name, "div_a");
                std::vector<uint16_t> data(ggml_nelements(t));
                for (size_t i = 0; i < data.size(); ++i) {
                    data[i] = a ? numerators[i % 8] : denominators[i % 6];
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(uint16_t));
            } else { init_tensor_uniform(t, 1.0f, 1.0f); }
        }
    }
};

// ne[1] == 1 leaves nb[1] unconstrained even for a contiguous view.
struct test_cumsum_singleton : public test_case {
    const int64_t planes;
    explicit test_cumsum_singleton(int64_t planes) : planes(planes) {}
    std::string vars() override { return "singleton=1,planes=" + std::to_string(planes); }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 96*planes);
        ggml_set_name(a, "rows");
        const size_t stride = (planes == 1 ? 1 : 64)*sizeof(float);
        auto * x = ggml_view_4d(ctx, a, 32, 1, 3, planes, stride, 32*sizeof(float), 96*sizeof(float), 0);
        GGML_ASSERT(ggml_is_contiguous(x));
        return ggml_cumsum(ctx, x);
    }

    void initialize_tensors(ggml_context * ctx) override {
        test_case::initialize_tensors(ctx);
        std::vector<float> a(96*planes);
        for (size_t i = 0; i < a.size(); ++i) {
            a[i] = float(1 + i/32);
        }
        ggml_backend_tensor_set(ggml_get_tensor(ctx, "rows"), a.data(), 0, a.size()*sizeof(float));
    }
};

struct test_set_kv_types : test_set_rows {
    using test_set_rows::test_set_rows;
    std::string vars() override { return test_set_rows::vars() + ",kv_types=1"; }
};

// Exact cache writes (-p kv_grid): multiples of 1/8 with a block maximum of 2 put half of the codes exactly
// on a rounding point of the reference quantizers, and no difference is accepted.
struct test_set_kv_grid : test_set_rows {
    using test_set_rows::test_set_rows;
    std::string vars() override { return test_set_rows::vars() + ",kv_grid=1"; }
    void initialize_tensors(ggml_context * ctx) override {
        test_set_rows::initialize_tensors(ctx);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type != GGML_TYPE_F32 || ggml_is_view_op(t->op) || t->op != GGML_OP_NONE || t->ne[1] == ne[1]) {
                continue;
            }
            std::vector<float> v(ggml_nelements(t));
            for (size_t i = 0; i < v.size(); ++i) {
                v[i] = (float) ((int) ((i * 7) % 33) - 16) / 8.0f;
            }
            ggml_backend_tensor_set(t, v.data(), 0, v.size() * sizeof(float));
        }
    }
    double max_nmse_err() override { return 0.0; }
};

static void add_hexagon_long_ops_other(test_cases_t & test_cases) {
    // transposed copies: SigLIP2 patch transpose and position-embedding resize (n_embd 768, 1152),
    // and the transposed V view without flash attention (head 128, 8 KV heads)
    for (int64_t n_embd : { 768, 1152 }) {
        test_cases.emplace_back(new test_cont(GGML_TYPE_F32, { 1024, n_embd, 1, 1 }));
        test_cases.emplace_back(new test_cont(GGML_TYPE_F32, { 32, 32, n_embd, 1 }, false, { 1, 2, 0, 3 }));
    }
    test_cases.emplace_back(new test_cont(GGML_TYPE_F16, { 128, 8, 512, 4 }, false, { 1, 2, 0, 3 }));
    test_cases.emplace_back(new test_cont(GGML_TYPE_F16, { 128, 8, 4096, 1 }, false, { 1, 2, 0, 3 }));

    // the transposed V cache without flash attention: one-element rows (a 512-token ubatch with
    // 8 heads of 128), and rows broadcast over dim 2
    test_cases.emplace_back(new test_set_rows(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_I64, { 1, 1048576, 1, 1 }, { 1, 1 }, 524288, false));
    test_cases.emplace_back(new test_set_rows(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_I64, { 1, 65536, 4, 1 }, { 1, 1 }, 32768, false));

    // element-wise ops over 32 MiB (the CTC bias of a long speech segment): row broadcast,
    // same shape and a scalar
    test_cases.emplace_back(new test_bin_bcast(ggml_add, GGML_TYPE_F32, { 4096, 1, 1, 1 }, { 1, 4096, 1, 1 }));
    test_cases.emplace_back(new test_bin_bcast(ggml_mul, GGML_TYPE_F32, { 4096, 4096, 1, 1 }, { 1, 1, 1, 1 }));
    test_cases.emplace_back(new test_bin_bcast(ggml_add, GGML_TYPE_F16, { 4096, 4096, 1, 1 }, { 1, 1, 1, 1 }));
    test_cases.emplace_back(new test_bin_bcast(ggml_mul, GGML_TYPE_F32, { 1, 1, 1, 1 }, { 4096, 4096, 1, 1 }));

    // concat outside the DMA paths, element-wise copy
    for (ggml_type type : { GGML_TYPE_F32, GGML_TYPE_F16 }) {
        test_cases.emplace_back(new test_concat(type, { 1024, 768, 1, 1 }, 1024, 0, 0));
        test_cases.emplace_back(new test_concat(type, { 128, 16, 512, 1 }, 512, 2, 0));
        test_cases.emplace_back(new test_concat(type, { 1024, 768, 1, 1 }, 768, 1, 1));
    }

    // pad of a permuted source, element-wise copy
    test_cases.emplace_back(new test_pad_ext(GGML_TYPE_F32, { 64, 512, 64, 1 }, 1, 1, 1, 1, 1, 1, 0, 0, 2, false));

    // repeat with short rows (one copy call per element) and with long rows
    test_cases.emplace_back(new test_repeat(GGML_TYPE_F32, { 1, 4096, 1, 1 }, { 1024, 1, 1, 1 }));
    test_cases.emplace_back(new test_repeat(GGML_TYPE_F32, { 128, 16, 512, 1 }, { 1, 2, 1, 1 }));

    // sort over a whole vocabulary (backend sampling)
    for (int64_t n_vocab : { 151936, 262144 }) {
        test_cases.emplace_back(new test_argsort(GGML_TYPE_F32, { n_vocab, 1, 1, 1 }, GGML_SORT_ORDER_DESC));
        test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, { n_vocab, 1, 1, 1 }, 40));
    }

    // 2x upscale of a 64-channel 512x512 map
    test_cases.emplace_back(new test_upscale(GGML_TYPE_F32, { 512, 512, 64, 1 }, 2, GGML_SCALE_MODE_BILINEAR));
    // tiled transposed copies of a long KV cache
    test_cases.emplace_back(new test_cont(GGML_TYPE_F16, { 128, 8, 16384, 1 }, false, { 1, 2, 0, 3 }));
    // separable upscales over many outputs (14M): SigLIP2 position embeddings (1152 channels,
    // 16x16) resized to a 128x96 image grid, antialiased bilinear and bicubic
    test_cases.emplace_back(new test_interpolate(GGML_TYPE_F32, { 1152, 16, 16, 1 }, { 128, 96, 1152, 1 },
                                                 ggml_scale_mode(GGML_SCALE_MODE_BILINEAR | GGML_SCALE_FLAG_ANTIALIAS), { 2, 0, 1, 3 }));
    test_cases.emplace_back(new test_interpolate(GGML_TYPE_F32, { 1152, 16, 16, 1 }, { 128, 96, 1152, 1 },
                                                 GGML_SCALE_MODE_BICUBIC, { 2, 0, 1, 3 }));
}

void add_hexagon_eval_cases_other(test_cases_t & test_cases) {
    for (ggml_type t : {GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1, GGML_TYPE_IQ4_NL, GGML_TYPE_F8_E4M3}) {
        test_cases.emplace_back(new test_set_kv_grid(GGML_TYPE_F32, t, GGML_TYPE_I64, {256, 11, 2, 1}, {1, 1}, 8, false));
    }
    for (ggml_type t : {GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1, GGML_TYPE_IQ4_NL, GGML_TYPE_F8_E4M3}) {
        for (ggml_type idx : {GGML_TYPE_I32, GGML_TYPE_I64}) for (bool view : {false, true}) {
            test_cases.emplace_back(new test_set_kv_types(GGML_TYPE_F32, t, idx, {96, 11, 2, 1}, {2, 1}, 8, view));
            test_cases.emplace_back(new test_set_kv_types(GGML_TYPE_F32, t, idx, {256, 11, 1, 2}, {1, 2}, 8, view));
        }
    }

    test_cases.emplace_back(new test_unary_tanh_small());

    // one-element rows in more than one round (32768 rows each with GGML_HEXAGON_HTP_YIELD_IN_OPS)
    test_cases.emplace_back(new test_set_rows(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_I64, { 1, 81920, 1, 1 }, { 1, 1 }, 40000, false));
    for (ggml_type type_dst : {GGML_TYPE_F32, GGML_TYPE_F16}) {
        for (ggml_type type_src : {GGML_TYPE_F32, GGML_TYPE_F16}) {
            for (ggml_type idx_type : {GGML_TYPE_I32, GGML_TYPE_I64}) {
                test_cases.emplace_back(new test_set_rows_gather(type_dst, type_src, idx_type, 3,  8,   64,  4));
                test_cases.emplace_back(new test_set_rows_gather(type_dst, type_src, idx_type, 6, 16,  256, 16));
                test_cases.emplace_back(new test_set_rows_gather(type_dst, type_src, idx_type, 6, 16, 2048, 16));
            }
        }
    }
    test_cases.emplace_back(new test_set_rows_gather(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_I32, 6, 16, 2048, 1));
    // Non-multiple-of-64 element count (3 * 17 = 51) to exercise HVX conversion remainder tails.
    test_cases.emplace_back(new test_set_rows_gather(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_I32, 3,  8,   17, 4));
    test_cases.emplace_back(new test_set_rows_gather(GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_I32, 3,  8,   17, 4));
    // Multi-round gather (8192 slots x 16 channels = 4 rounds at 32768/ne02 = 2048 slots/round).
    test_cases.emplace_back(new test_set_rows_gather(GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_I32, 1, 8192, 16, 8192));
    test_cases.emplace_back(new test_set_rows_gather(GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_I32, 1, 8192, 16, 8192));

    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
        for (int64_t width : {1, 3, 5, 8, 31, 32, 33, 63, 64, 65, 127, 129, 4097, 16385}) {
            test_cases.emplace_back(new test_repeat(type, {width, 3, 2, 1}, {5, 2, 1, 2}, true, true));
        }
        test_cases.emplace_back(new test_repeat(type, {1, 4096, 1, 1}, {1024, 1, 1, 1}, false, true));
        test_cases.emplace_back(new test_repeat(type, {1, 4096, 1, 1}, {1024, 1, 1, 1}, true));
    }

    for (ggml_type type : { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_I32 }) {
        for (std::array<int64_t, 4> ne : std::initializer_list<std::array<int64_t, 4>>{
                {1024, 768, 1, 1}, {1023, 33, 1, 1}, {1023, 65, 1, 1} }) {
            test_cases.emplace_back(new test_cont(type, ne));
        }
        test_cases.emplace_back(new test_cont(type, {32, 32, 768, 1}, false, {1, 2, 0, 3}));
    }

    // separable upscale filters (antialiased bilinear, bicubic): SigLIP2 position embeddings
    // resized from 16x16 to an image grid (LFM2.5-VL, a permuted 1152-channel source) up and down,
    // strong downscales with many taps, widths over several 32-output chunks, and the same size
    for (ggml_scale_mode mode : {ggml_scale_mode(GGML_SCALE_MODE_BILINEAR | GGML_SCALE_FLAG_ANTIALIAS), GGML_SCALE_MODE_BICUBIC}) {
        test_cases.emplace_back(new test_interpolate(GGML_TYPE_F32, {1152, 16, 16, 1}, {38, 26, 1152, 1}, mode, {2, 0, 1, 3}));
        test_cases.emplace_back(new test_interpolate(GGML_TYPE_F32, {1152, 16, 16, 1}, {12, 9, 1152, 1}, mode, {2, 0, 1, 3}));
        test_cases.emplace_back(new test_interpolate(GGML_TYPE_F32, {64, 48, 8, 1}, {20, 13, 8, 1}, mode));
        test_cases.emplace_back(new test_interpolate(GGML_TYPE_F32, {256, 200, 3, 1}, {37, 29, 3, 1}, mode));
        test_cases.emplace_back(new test_interpolate(GGML_TYPE_F32, {100, 70, 3, 2}, {133, 51, 3, 2}, mode));
        test_cases.emplace_back(new test_interpolate(GGML_TYPE_F32, {33, 17, 2, 1}, {33, 17, 2, 1}, mode));
    }

    // Multi-threaded scalar path across multiple HTP_YIELD_IN_OPS 64K-element rounds.
    test_cases.emplace_back(new test_arange(GGML_TYPE_F32, -1.0f, -1.0f + 200000.0f * 0.25f, 0.25f));

    test_cases.emplace_back(new test_cumsum_singleton(1));
    test_cases.emplace_back(new test_cumsum_singleton(2));

    for (int64_t n : {1, 2, 4, 16, 33, 64, 170}) {
        test_cases.emplace_back(new test_scale_i32(n, 1, -1.0f, (float) (n - 1)));
        test_cases.emplace_back(new test_scale_i32(n, 3,  1.0f, 7.0f));
        test_cases.emplace_back(new test_scale_i32(n, 1,  3.0f, 0.0f));
        test_cases.emplace_back(new test_scale_i32(n, 2, -5.0f, 0.0f));
    }
    for (int64_t n : {511, 512, 513, 1024, 2048}) {
        test_cases.emplace_back(new test_scale_i32(n, 1, -1.f, (float) (n - 1)));
    }
    test_cases.emplace_back(new test_scale_i32(257, 2, 1.f, 7.f));
    test_cases.emplace_back(new test_scale_i32(513, 1, -2.f, 1024.f));

    for (int64_t n : {63, 64, 65, 129}) {
        for (int mode : {0, 1, 2}) {
            for (int offset : {0, 1}) {
                test_cases.emplace_back(new test_f16_div_precision(n, mode, offset));
            }
        }
    }

    if (getenv("GGML_TEST_LONG_OPS")) {
        add_hexagon_long_ops_other(test_cases);
    }
}

void add_hexagon_perf_cases_other(test_cases_t & test_cases) {
    // Flat cache formats, selectable with -p kv_types: a 512-token cache write.
    for (ggml_type t : {GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1,
                        GGML_TYPE_IQ4_NL, GGML_TYPE_F8_E4M3}) {
        test_cases.emplace_back(new test_set_kv_types(GGML_TYPE_F32, t, GGML_TYPE_I64, {1024, 12288, 1, 1}, {1, 1}, 512, false));
    }

    // Vector, row broadcast, and scalar-per-row half division.
    for (int rows : {1, 64}) {
        test_cases.emplace_back(new test_bin_bcast(ggml_div, GGML_TYPE_F16, {4096, rows, 1, 1}, {1, 1, 1, 1}));
        test_cases.emplace_back(new test_bin_bcast(ggml_div, GGML_TYPE_F16, {4096, 1, 1, 1}, {1, rows, 1, 1}));
        test_cases.emplace_back(new test_bin_bcast(ggml_div, GGML_TYPE_F16, {1, rows, 1, 1}, {4096, 1, 1, 1}));
    }

    add_hexagon_long_ops_other(test_cases);
}
