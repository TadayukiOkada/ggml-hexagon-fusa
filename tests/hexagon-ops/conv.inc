// Extra CONV test cases for ggml-hexagon-fusa (included after test-backend-ops/conv.cpp).

static void add_hexagon_long_ops_conv(test_cases_t & test_cases) {
    // depthwise convolutions: NeMo conformer conv module over a long offline input (channels
    // inner, kernel 9, 1024 channels) and a 2D stride-2 3x3 pre-encoder stage (256 channels)
    test_cases.emplace_back(new test_conv_2d_dw({ 4096, 1, 1024, 1 }, { 9, 1, 1, 1024 }, GGML_TYPE_F32, 1, 0, 1, true));
    test_cases.emplace_back(new test_conv_2d_dw({ 64, 3000, 256, 1 }, { 3, 3, 1, 256 }, GGML_TYPE_F32, 2, 1, 1, false));
    // direct 3x3 convolution, 256 -> 256 channels at 128x128
    test_cases.emplace_back(new test_conv_2d({ 128, 128, 256, 1 }, { 3, 3, 256, 256 }, GGML_TYPE_F16, 1, 1, 1, 1, 1, 1, false));
}

void add_hexagon_eval_cases_conv(test_cases_t & test_cases) {
    // Long 1D audio rows must use patch rounds on FuSa, including stride/pad edges.
    for (ggml_type dst_type : {GGML_TYPE_F16, GGML_TYPE_F32}) {
        for (int64_t channels : {128, 1280}) {
            test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, dst_type,
                {3000, channels, 1, 1}, {3, channels, 1280, 1}, 1, 0, 1, 0, 1, 0, false));
            test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, dst_type,
                {3000, channels, 2, 1}, {3, channels, 1280, 1}, 2, 0, 1, 0, 1, 0, false));
        }
    }

    // Fewer output rows than HTP threads take the pure-DDR kernel instead of one thread per row:
    // 1D convs of 1-3 batches (strided/padded and exact tiling) and short 2D images. With several
    // devices all must pick the same kernel: 5 rows split 3 + 2, and exact-tiling rows that fit
    // VTCM for one thread but not two.
    for (int64_t n : {1, 2, 3, 5}) {
        test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_F16,
            {3000, 80, n, 1}, {3, 80, 384, 1}, 1, 0, 1, 0, 1, 0, false));
        test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_F16,
            {3000, 128, n, 1}, {2, 128, 128, 1}, 2, 0, 0, 0, 1, 0, false));
        test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_F16,
            {600, 128, n, 1}, {2, 128, 128, 1}, 2, 0, 0, 0, 1, 0, false));
    }
    test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_F32,
        {3000, 80, 1, 1}, {3, 80, 384, 1}, 1, 0, 1, 0, 1, 0, false));
    for (int64_t ih : {3, 5}) {
        test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_F16,
            {256, ih, 64, 1}, {3, 3, 64, 64}, 1, 1, 0, 0, 1, 1, true));
    }

    if (getenv("GGML_TEST_LONG_OPS")) {
        add_hexagon_long_ops_conv(test_cases);
    }
}

void add_hexagon_perf_cases_conv(test_cases_t & test_cases) {
    add_hexagon_long_ops_conv(test_cases);
}
