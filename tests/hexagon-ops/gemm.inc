// Extra GEMM test cases for ggml-hexagon-fusa (included after test-backend-ops/gemm.cpp).

// MUL_MAT whose src0 is computed in the graph, as in attention without flash attention
// (keys and values are activations, not weights): src0 is a converted to type.
struct test_mul_mat_act : public test_case {
    const ggml_type type;
    const int64_t m;
    const int64_t n;
    const int64_t k;
    const int64_t bs;

    std::string vars() override {
        return VARS_TO_STR5(type, m, n, k, bs);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    uint64_t op_flops(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return 2 * m * n * k * bs;
    }

    test_mul_mat_act(ggml_type type = GGML_TYPE_F32, int64_t m = 64, int64_t n = 64, int64_t k = 128, int64_t bs = 4)
        : type(type), m(m), n(n), k(k), bs(bs) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, m, bs);
        ggml_tensor * b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, n, bs);
        ggml_set_name(a, "a");
        ggml_set_name(b, "b");
        ggml_tensor * a_act = ggml_cast(ctx, a, type);
        ggml_set_name(a_act, "a_act");
        ggml_tensor * out = ggml_mul_mat(ctx, a_act, b);
        ggml_set_name(out, "out");
        return out;
    }
};

static void add_hexagon_long_ops_gemm(test_cases_t & test_cases) {
    // output projection over a whole ubatch (perplexity, embeddings) and single-token vocab decode (MV round split)
    for (int64_t n_tokens : { 256, 512 }) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q6_K, GGML_TYPE_F32, 151936, n_tokens, 1024, { 1, 1 }, { 1, 1 }));
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q6_K, GGML_TYPE_F32, 151936, n_tokens, 2048, { 1, 1 }, { 1, 1 }));
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q6_K, GGML_TYPE_F32, 262144, n_tokens, 1536, { 1, 1 }, { 1, 1 }));
    }
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q6_K, GGML_TYPE_F32, 262144, 1, 1536, { 1, 1 }, { 1, 1 }));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 262144, 1, 1536, { 1, 1 }, { 1, 1 }));
    // W8A8 quantized prefill (input prep + HMX rounds yield points)
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_0, GGML_TYPE_F32, 4096, 512, 4096, { 1, 1 }, { 1, 1 }));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 4096, 512, 4096, { 1, 1 }, { 1, 1 }));

    // attention without flash attention: KQ and KQV
    for (int64_t kv : { 4096, 8192 }) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, kv, 512, 128, { 8, 1 }, { 2, 1 }));
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 128, 512, kv, { 8, 1 }, { 2, 1 }));
    }

    // F32 attention of a speech encoder (SenseVoice: head 128, 4 heads), the keys padded to a
    // multiple of 32: KQ and KQV with stored src0, and KQ with src0 computed in the graph, which
    // the backend has to estimate as well
    for (int64_t frames : { 504, 1004 }) {
        const int64_t keys = (frames + 31) / 32 * 32;
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, keys, frames, 128, { 4, 1 }, { 1, 1 }));
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 128, frames, keys, { 4, 1 }, { 1, 1 }));
        test_cases.emplace_back(new test_mul_mat_act(GGML_TYPE_F32, keys, frames, 128, 4));
    }
}

void add_hexagon_eval_cases_gemm(test_cases_t & test_cases) {
    // weights whose row count is not a multiple of 32, so the last weight tile is partial: MoE mat-muls
    for (ggml_type type_a : {GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K}) {
        for (int64_t n : {1, 2, 4}) {
            test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 4, 4, false, 1000, n, 1024));
        }
    }

    // two to four activation rows against many weight rows (4096 and more): plain mat-mul
    for (ggml_type type_a : {GGML_TYPE_Q4_0, GGML_TYPE_Q6_K}) {
        for (int64_t n : {2, 3, 4}) {
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 4100, n, 1536, {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 8192, n, 256, {1, 1}, {1, 1}));
        }
    }

    // W8A8 HMX matmul (128 activation rows) with an odd number of 32-column weight tiles and K of 2048
    // or more: the odd last tile goes through one deep load of up to 64 activation tiles, where the
    // flash attention path splits the load at 32 tiles
    for (ggml_type type_a : {GGML_TYPE_Q4_0, GGML_TYPE_Q8_0}) {
        for (int64_t k : {2048, 4096, 8192}) {
            for (int64_t m : {96, 1056}) {
                test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, m, 128, k, {1, 1}, {1, 1}));
            }
        }
    }

    // GQA broadcast with more than one weight chunk (hexagon)
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 3072, 512, 128, { 8,  1}, {2, 1}));
    // K not a multiple of 32 (hexagon pads K for HMX), e.g. SigLIP so400m FFN down with K = 4304
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32,   64,   64,  100, { 1,  1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32,   64,   64,  100, { 1,  1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32,  128,  129, 4304, { 1,  1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 1152, 1024, 4304, { 1,  1}, {1, 1}));
    // 3D/4D activations x 2D weights are collapsed to a flat 2D matmul before the K padding
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32,   64,   45,  100, { 1,  1}, {4, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32,   64,   33,  100, { 1,  1}, {2, 2}));

    // MUL_MAT with src0 computed in the graph (attention without flash attention)
    for (ggml_type type : { GGML_TYPE_F32, GGML_TYPE_F16 }) {
        test_cases.emplace_back(new test_mul_mat_act(type, 64, 70, 128, 4));
    }

    if (getenv("GGML_TEST_LONG_OPS")) {
        add_hexagon_long_ops_gemm(test_cases);
    }
}

void add_hexagon_perf_cases_gemm(test_cases_t & test_cases) {
    add_hexagon_long_ops_gemm(test_cases);
}
