// Extra ATTENTION test cases for ggml-hexagon-fusa (included after test-backend-ops/attention.cpp).

// Visible ALiBi distances and finite additive masks at the old -16 cutoff.
// With Q=K=0, dropping the first three blocks of the distance mask loses all of V.
struct test_flash_attn_ext_finite : public test_flash_attn_ext {
    test_flash_attn_ext_finite(int64_t g, int64_t rows, float bias)
        : test_flash_attn_ext(128, 128, 1, {g, 1}, 1024, rows, true, false, bias, 0,
                              GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, false) {}

    std::string vars() override { return test_flash_attn_ext::vars() + ",finite_mask=1"; }

    void initialize_tensors(ggml_context * ctx) override {
        test_flash_attn_ext::initialize_tensors(ctx);
        init_tensor_uniform(ggml_get_tensor(ctx, "q"), 0.f, 0.f);
        init_tensor_uniform(ggml_get_tensor(ctx, "k"), 0.f, 0.f);
        std::vector<ggml_fp16_t> m(kv*nb);
        std::vector<ggml_fp16_t> v(kv*hsv);
        const float additive[] = {-16.015625f, -16.f, -15.9921875f, -INFINITY};
        for (int64_t i = 0; i < kv; ++i) {
            for (int64_t j = 0; j < nb; ++j) {
                m[j*kv + i] = ggml_fp32_to_fp16(max_bias ? float(i + 1 - kv) : additive[i/256]);
            }
            const float value = max_bias ? (i < 768) : (i < 512 || i >= 768);
            std::fill_n(v.data() + i*hsv, hsv, ggml_fp32_to_fp16(value));
        }
        ggml_backend_tensor_set(ggml_get_tensor(ctx, "m"), m.data(), 0, m.size()*sizeof(m[0]));
        ggml_backend_tensor_set(ggml_get_tensor(ctx, "v"), v.data(), 0, v.size()*sizeof(v[0]));
    }
};

// Keep random Q, K and V so dealing transposed scores as halfword lanes
// instead of word lanes would change the result. Mix clear and masked blocks.
struct test_flash_attn_ext_zero_row : public test_flash_attn_ext {
    test_flash_attn_ext_zero_row(int64_t d, int64_t length, bool use_mask)
        : test_flash_attn_ext(d, d, 1, {8, 1}, length, 1, use_mask, false, 0, 0,
                              GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, false) {}
    std::string vars() override { return test_flash_attn_ext::vars() + ",zero_row=1"; }
    void initialize_tensors(ggml_context * ctx) override {
        test_flash_attn_ext::initialize_tensors(ctx);
        if (!mask) return;
        std::vector<ggml_fp16_t> m(kv, ggml_fp32_to_fp16(0.f));
        if (kv != 512) std::fill_n(m.begin() + 128, 64, ggml_fp32_to_fp16(-INFINITY));
        ggml_backend_tensor_set(ggml_get_tensor(ctx, "m"), m.data(), 0, m.size()*sizeof(m[0]));
    }
};

// Exercise a negative QK below the old online maximum and a mask
// difference that fits in half only after applying the ALiBi slope.
struct test_flash_attn_ext_range : public test_flash_attn_ext {
    test_flash_attn_ext_range(int64_t rows, float bias)
        : test_flash_attn_ext(128, 128, 1, {8, 1}, 512, rows, true, false, bias, 0,
                              GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, false) {}
    std::string vars() override { return test_flash_attn_ext::vars() + ",range_mask=1"; }
    void initialize_tensors(ggml_context * ctx) override {
        test_flash_attn_ext::initialize_tensors(ctx);
        const float q = max_bias ? 0.f : -20.f;
        init_tensor_uniform(ggml_get_tensor(ctx, "q"), q, q);
        init_tensor_uniform(ggml_get_tensor(ctx, "k"), 15.f, 15.f);
        std::vector<ggml_fp16_t> m(kv*nb), v(kv*hsv);
        for (int64_t i = 0; i < kv; ++i) {
            const float x = max_bias ? ((i & 1) ? 65504.f : -65504.f) : -4094.f;
            for (int64_t j = 0; j < nb; ++j) m[j*kv + i] = ggml_fp32_to_fp16(x);
            std::fill_n(v.data() + i*hsv, hsv, ggml_fp32_to_fp16((i & 1) ? 0.f : 1.f));
        }
        ggml_backend_tensor_set(ggml_get_tensor(ctx, "m"), m.data(), 0, m.size()*sizeof(m[0]));
        ggml_backend_tensor_set(ggml_get_tensor(ctx, "v"), v.data(), 0, v.size()*sizeof(v[0]));
    }
};

// Large common offsets must not erase a row or unmask hidden keys.
struct test_flash_attn_ext_offset : public test_flash_attn_ext {
    test_flash_attn_ext_offset(ggml_type type, float bias, bool sink)
        : test_flash_attn_ext(128, 128, 1, {4, 1}, 1024, 5, true, sink, bias, 0,
                              GGML_PREC_F32, type, type, {0, 1, 2, 3}, false) {}
    std::string vars() override { return test_flash_attn_ext::vars() + ",offset_mask=1"; }
    void initialize_tensors(ggml_context * ctx) override {
        test_flash_attn_ext::initialize_tensors(ctx);
        init_tensor_uniform(ggml_get_tensor(ctx, "q"), 0.f, 0.f);
        init_tensor_uniform(ggml_get_tensor(ctx, "k"), 0.f, 0.f);
        if (sinks) init_tensor_uniform(ggml_get_tensor(ctx, "s"), 0.f, 0.f);
        const float offset[] = {-7000.f, -50000.f, -65504.f, 50000.f, -20.f};
        std::vector<ggml_fp16_t> m(kv*nb);
        std::vector<float> v(kv*hsv);
        for (int64_t i = 0; i < kv; ++i) {
            for (int64_t j = 0; j < nb; ++j) {
                float x = (i >= 768) ? -INFINITY : offset[j];
                if (j == 1 && i < 512) x -= 64.f;
                if (j == 3 && i < 512) x = 0.f;
                m[j*kv + i] = ggml_fp32_to_fp16(x);
            }
            std::fill_n(v.data() + i*hsv, hsv, i >= 512 && i < 768 ? 1.f : 0.f);
        }
        ggml_backend_tensor_set(ggml_get_tensor(ctx, "m"), m.data(), 0, m.size()*sizeof(m[0]));
        ggml_tensor * out = ggml_get_tensor(ctx, "v");
        std::vector<uint8_t> packed(ggml_nbytes(out));
        ggml_quantize_chunk(type_V, v.data(), packed.data(), 0, kv, hsv, nullptr);
        ggml_backend_tensor_set(out, packed.data(), 0, packed.size());
    }
};

// Unshifted rows (row_max == 0) with finite masks below -32768 must not be
// clamped to -32768 or erased to -inf before adding to log2-scaled scores.
// With pos_mask, the row maximum moves the other key below the F16 range before QK is added.
struct test_flash_attn_ext_wide_finite : public test_flash_attn_ext {
    const float neg_mask;
    const float pos_mask;
    test_flash_attn_ext_wide_finite(int64_t g, float neg_mask, float pos_mask = 0.f, ggml_type type_KV = GGML_TYPE_F16)
        : test_flash_attn_ext(128, 128, 1, {g, 1}, 512, 32, true, false, 0.f, 0.f,
                              GGML_PREC_F32, type_KV, type_KV, {0, 1, 2, 3}, false),
          neg_mask(neg_mask), pos_mask(pos_mask) {}
    std::string vars() override {
        return test_flash_attn_ext::vars() + ",wide_finite=1,neg_mask=" + std::to_string((int) neg_mask) +
               ",pos_mask=" + std::to_string((int) pos_mask);
    }
    void initialize_tensors(ggml_context * ctx) override {
        test_flash_attn_ext::initialize_tensors(ctx);
        // Q=64 (even rows) gives Q*K_1*scale ~= 36204 (below 40000 and 60000, above 32768).
        // Q=74 (odd rows) gives Q*K_1*scale ~= 41861 (above 40000, below 60000; log2 ~= 60392 <= 65504).
        ggml_tensor * qt = ggml_get_tensor(ctx, "q");
        std::vector<float> q(ggml_nelements(qt));
        for (int64_t h = 0; h < nr23[0]; ++h) {
            for (int64_t r = 0; r < nb; ++r) {
                const float qv = (r & 1) ? 74.f : 64.f;
                std::fill_n(q.data() + (h*nb + r)*hsk, hsk, qv);
            }
        }
        ggml_backend_tensor_set(qt, q.data(), 0, q.size()*sizeof(q[0]));
        std::vector<float> k(kv*hsk), v(kv*hsv);
        std::vector<ggml_fp16_t> m(kv*nb);
        for (int64_t i = 0; i < kv; ++i) {
            const bool hi = i >= 256;
            std::fill_n(k.data() + i*hsk, hsk, hi ? 50.f : pos_mask > 0 ? -50.f : 0.f);
            std::fill_n(v.data() + i*hsv, hsv, hi ? 1.f : 0.25f);
            const bool hidden = pos_mask > 0 && i >= 449;
            const ggml_fp16_t mv = ggml_fp32_to_fp16(hidden ? -INFINITY : hi ? neg_mask : pos_mask);
            for (int64_t j = 0; j < nb; ++j) {
                m[j*kv + i] = mv;
            }
        }
        for (auto & kv_data : {std::make_pair("k", &k), std::make_pair("v", &v)}) {
            ggml_tensor * t = ggml_get_tensor(ctx, kv_data.first);
            std::vector<uint8_t> packed(ggml_nbytes(t));
            ggml_quantize_chunk(t->type, kv_data.second->data(), packed.data(), 0, kv, t->ne[0], nullptr);
            ggml_backend_tensor_set(t, packed.data(), 0, packed.size());
        }
        ggml_backend_tensor_set(ggml_get_tensor(ctx, "m"), m.data(), 0, m.size()*sizeof(m[0]));
    }
};

// Unaligned KV lengths (e.g. 65, 513) with wide finite masks (|mask| > 32768).
struct test_flash_attn_ext_wide_finite_nk : public test_flash_attn_ext {
    const float neg_mask;
    const float pos_mask;
    test_flash_attn_ext_wide_finite_nk(int64_t g, int64_t kv_len, float neg_mask, float pos_mask = 0.f, ggml_type type_KV = GGML_TYPE_F16)
        : test_flash_attn_ext(128, 128, 1, {g, 1}, kv_len, 4, true, false, 0.f, 0.f,
                              GGML_PREC_F32, type_KV, type_KV, {0, 1, 2, 3}, false),
          neg_mask(neg_mask), pos_mask(pos_mask) {}
    std::string vars() override {
        return test_flash_attn_ext::vars() + ",wide_finite_nk=1,neg_mask=" + std::to_string((int) neg_mask) +
               ",pos_mask=" + std::to_string((int) pos_mask);
    }
    void initialize_tensors(ggml_context * ctx) override {
        test_flash_attn_ext::initialize_tensors(ctx);
        ggml_tensor * qt = ggml_get_tensor(ctx, "q");
        std::vector<float> q(ggml_nelements(qt));
        for (int64_t h = 0; h < nr23[0]; ++h) {
            for (int64_t r = 0; r < nb; ++r) {
                const float qv = (r & 1) ? 74.f : 64.f;
                std::fill_n(q.data() + (h*nb + r)*hsk, hsk, qv);
            }
        }
        ggml_backend_tensor_set(qt, q.data(), 0, q.size()*sizeof(q[0]));
        std::vector<float> k(kv*hsk), v(kv*hsv);
        std::vector<ggml_fp16_t> m(kv*nb);
        const int64_t mid = kv / 2;
        for (int64_t i = 0; i < kv; ++i) {
            const bool hi = i >= mid;
            std::fill_n(k.data() + i*hsk, hsk, hi ? 50.f : pos_mask > 0 ? -50.f : 0.f);
            std::fill_n(v.data() + i*hsv, hsv, i == kv - 1 ? -1.f : hi ? 1.f : 0.25f);
            const bool hidden = pos_mask > 0 && i >= kv - 13;
            const ggml_fp16_t mv = ggml_fp32_to_fp16(hidden ? -INFINITY : hi ? neg_mask : pos_mask);
            for (int64_t j = 0; j < nb; ++j) {
                // Keep two masked tails. In the other rows the lone final key must win.
                m[j*kv + i] = j >= 2 && i == kv - 1 ? ggml_fp32_to_fp16(0.f) : mv;
            }
        }
        for (auto & kv_data : {std::make_pair("k", &k), std::make_pair("v", &v)}) {
            ggml_tensor * t = ggml_get_tensor(ctx, kv_data.first);
            std::vector<uint8_t> packed(ggml_nbytes(t));
            ggml_quantize_chunk(t->type, kv_data.second->data(), packed.data(), 0, kv, t->ne[0], nullptr);
            ggml_backend_tensor_set(t, packed.data(), 0, packed.size());
        }
        ggml_backend_tensor_set(ggml_get_tensor(ctx, "m"), m.data(), 0, m.size()*sizeof(m[0]));
    }
};

// Non-wide mask (-19776) with an F16-exact non-power-of-two ALiBi slope (n_head=2 -> head 0 slope 7/8 = 0.875,
// head 1 slope 49/64 = 0.765625): QK1 = 17312 (exact in F16, Q8_0, and HMX log2e F16 = 24976), QK0 = 4.
// Rounding mask*slope (-17304) to F16 (-17312) before adding QK turns true score +8.0 (+4 over QK0)
// into 0.0 (-4 below QK0) and reverses the winning key on HVX.
struct test_flash_attn_ext_alibi_nonwide : public test_flash_attn_ext {
    explicit test_flash_attn_ext_alibi_nonwide(ggml_type type_KV = GGML_TYPE_F16)
        : test_flash_attn_ext(64, 64, 1, {2, 1}, 128, 4, true, false, -2.0f * log2f(0.875f), 0.f,
                              GGML_PREC_F32, type_KV, type_KV, {0, 1, 2, 3}, false) {}
    std::string vars() override { return test_flash_attn_ext::vars() + ",alibi_nonwide=1"; }
    void initialize_tensors(ggml_context * ctx) override {
        test_flash_attn_ext::initialize_tensors(ctx);
        init_tensor_uniform(ggml_get_tensor(ctx, "q"), 16.f, 16.f);
        std::vector<float> k(kv*hsk, 0.f), v(kv*hsv);
        std::vector<ggml_fp16_t> m(kv*nb);
        for (int64_t i = 0; i < kv; ++i) {
            const bool hi = i >= 64;
            float * kr = k.data() + i*hsk;
            for (int blk = 0; blk < 2; ++blk) {
                float * b = kr + blk * 32;
                if (hi) {
                    // d=2.0, qs=[127, 66*22, 65*9] -> block sum 4328, row sum 8656 -> QK1 = 17312.0 exact
                    b[0] = 254.f;
                    std::fill_n(b + 1, 22, 132.f);
                    std::fill_n(b + 23, 9, 130.f);
                } else {
                    // d=1/128, qs=[127, 1, 0*30] -> block sum 1.0, row sum 2.0 -> QK0 = 4.0 exact
                    b[0] = 127.f / 128.f;
                    b[1] = 1.f / 128.f;
                }
            }
            std::fill_n(v.data() + i*hsv, hsv, hi ? 1.f : 0.f);
            const ggml_fp16_t mv = ggml_fp32_to_fp16(hi ? -19776.f : 0.f);
            for (int64_t j = 0; j < nb; ++j) {
                m[j*kv + i] = mv;
            }
        }
        for (auto & kv_data : {std::make_pair("k", &k), std::make_pair("v", &v)}) {
            ggml_tensor * t = ggml_get_tensor(ctx, kv_data.first);
            std::vector<uint8_t> packed(ggml_nbytes(t));
            ggml_quantize_chunk(t->type, kv_data.second->data(), packed.data(), 0, kv, t->ne[0], nullptr);
            ggml_backend_tensor_set(t, packed.data(), 0, packed.size());
        }
        ggml_backend_tensor_set(ggml_get_tensor(ctx, "m"), m.data(), 0, m.size()*sizeof(m[0]));
    }
};

// With Q/K = 0 and V = 1, attention has an analytic result. Choose sinks
// near log(KV) so their contribution is large, and vary it across GQA heads.
struct test_fa_sink_normalization : public test_flash_attn_ext {
    ggml_tensor * out = nullptr;
    test_fa_sink_normalization(int64_t kv, int64_t nb, int64_t g, bool mask)
        : test_flash_attn_ext(256, 256, 4, {g, 1}, kv, nb, mask, true) {}
    std::string op_desc(ggml_tensor *) override { return "FA_SINK_NORMALIZATION"; }
    // Match the upstream FA bound, including the HVX f16 row-sum error.
    double max_nmse_err() override { return 5e-4; }
    ggml_tensor * build_graph(ggml_context * ctx) override {
        out = test_flash_attn_ext::build_graph(ctx);
        return out;
    }
    void initialize_tensors(ggml_context * ctx) override {
        ggml_tensor * vbase = out->src[2];
        while (vbase->view_src) { vbase = vbase->view_src; }
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
            if (ggml_is_view_op(t->op)) { continue; }
            if (!strcmp(t->name, "s")) {
                std::vector<float> data(ggml_nelements(t));
                for (size_t h = 0; h < data.size(); ++h) {
                    data[h] = logf(float(kv)) + 0.2137f + float(h % 4) * 0.5131f;
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size() * sizeof(float));
            } else {
                const float value = t == vbase ? 1.0f : 0.0f;
                init_tensor_uniform(t, value, value);
            }
        }
    }
};

// Extreme F32 indexed bias cases:
// mode 0: F32 bias 40044.0 cancelling F16 mask -40032.0 (narrowing bias to F16 reverses the winner).
// mode 1: floor saturation (< -65472 in log2 domain) across single and multi-KV blocks.
// mode 2: ceiling saturation (> +65504 in log2 domain) across single and multi-KV blocks.
// modes 3/4: a large common offset erases an 8-point gap in F16 without saturating.
struct test_flash_attn_ext_bias_extreme : public test_flash_attn_ext_bias_indexed {
    const int mode;
    test_flash_attn_ext_bias_extreme(int mode, int64_t gqa, ggml_type type_KV, bool sinks = false)
        : test_flash_attn_ext_bias_indexed(128, 1, gqa, mode == 0 ? 512 : 1024, 4, 1, mode == 0 ? 2 : 3,
                                           false, sinks, type_KV, 0.0f, false, false, 0),
          mode(mode) {}
    std::string vars() override {
        return test_flash_attn_ext_bias_indexed::vars() + ",extreme_bias=" + std::to_string(mode);
    }
    void initialize_tensors(ggml_context * ctx) override {
        test_flash_attn_ext_bias_indexed::initialize_tensors(ctx);
        std::vector<float> k(kv*hs, 0.f), v(kv*hs, 0.f);
        std::vector<ggml_fp16_t> m(kv*nb);
        std::vector<int32_t> idx(kv*nb, 0);
        std::vector<float> bias(n_bins*nh*gqa*nb, 0.f);

        if (mode == 0) {
            init_tensor_uniform(ggml_get_tensor(ctx, "q"), 1.f, 1.f);
            const float k0 = 4.0f / sqrtf((float) hs);
            for (int64_t i = 0; i < kv; ++i) {
                const bool hi = i >= kv / 2;
                std::fill_n(k.data() + i*hs, hs, hi ? 0.f : k0);
                std::fill_n(v.data() + i*hs, hs, hi ? 1.f : 0.f);
                for (int64_t j = 0; j < nb; ++j) {
                    m[j*kv + i]   = ggml_fp32_to_fp16(hi ? -40032.f : 0.f);
                    idx[j*kv + i] = hi ? 1 : 0;
                }
            }
            for (int64_t j = 0; j < nb; ++j) {
                for (int64_t h = 0; h < nh*gqa; ++h) {
                    bias[(j*nh*gqa + h)*n_bins + 0] = 0.f;
                    bias[(j*nh*gqa + h)*n_bins + 1] = 40044.f;
                }
            }
        } else {
            init_tensor_uniform(ggml_get_tensor(ctx, "q"), 0.f, 0.f);
            const float base = mode == 1 ? -50000.f : mode == 2 ? 50000.f : mode == 3 ? 40017.f : -40009.f;
            for (int64_t i = 0; i < kv; ++i) {
                const bool v_hi = (i < 256) || (i >= 512 && i < 768);
                std::fill_n(v.data() + i*hs, hs, v_hi ? 1.f : 0.f);
                // j=0: single-block saturation; j=1: block 1 beats block 0;
                // j=2: block 0 beats block 1; j=3: hidden block 0 then saturated block 1.
                for (int64_t j = 0; j < nb; ++j) {
                    float mv = -INFINITY;
                    int32_t bi = 0;
                    if (j == 0 && i < 512) {
                        mv = 0.f; bi = i < 256 ? 0 : 1;
                    } else if (j == 1 && i >= 256 && i < 768) {
                        mv = 0.f; bi = i < 512 ? 2 : 0;
                    } else if (j == 2 && (i < 256 || i >= 768)) {
                        mv = 0.f; bi = i < 256 ? 0 : 2;
                    } else if (j == 3 && i >= 512) {
                        mv = 0.f; bi = i < 768 ? 0 : 1;
                    }
                    m[j*kv + i]   = ggml_fp32_to_fp16(mv);
                    idx[j*kv + i] = bi;
                }
            }
            for (int64_t j = 0; j < nb; ++j) {
                for (int64_t h = 0; h < nh*gqa; ++h) {
                    bias[(j*nh*gqa + h)*n_bins + 0] = base;
                    bias[(j*nh*gqa + h)*n_bins + 1] = base - 8.f;
                    bias[(j*nh*gqa + h)*n_bins + 2] = base - 4.f;
                }
            }
            if (sinks) {
                std::vector<float> sd(nh*gqa, base + std::log(256.f));
                ggml_backend_tensor_set(ggml_get_tensor(ctx, "s"), sd.data(), 0, sd.size()*sizeof(float));
            }
        }
        for (auto & kv_data : {std::make_pair("k", &k), std::make_pair("v", &v)}) {
            ggml_tensor * t = ggml_get_tensor(ctx, kv_data.first);
            std::vector<uint8_t> packed(ggml_nbytes(t));
            ggml_quantize_chunk(t->type, kv_data.second->data(), packed.data(), 0, kv, t->ne[0], nullptr);
            ggml_backend_tensor_set(t, packed.data(), 0, packed.size());
        }
        ggml_backend_tensor_set(ggml_get_tensor(ctx, "m"), m.data(), 0, m.size()*sizeof(m[0]));
        ggml_backend_tensor_set(ggml_get_tensor(ctx, "bias_idxs"), idx.data(), 0, idx.size()*sizeof(idx[0]));
        ggml_backend_tensor_set(ggml_get_tensor(ctx, "bias"), bias.data(), 0, bias.size()*sizeof(bias[0]));
    }
};

// Explicit matrix for flat cache formats, selectable with -p kv_types.
struct test_fa_kv_types : test_flash_attn_ext {
    using test_flash_attn_ext::test_flash_attn_ext;
    std::string vars() override { return test_flash_attn_ext::vars() + ",kv_types=1"; }
};

static void add_hexagon_long_ops_attention(test_cases_t & test_cases) {
    // prefill attention against a long KV cache: head 128 with 16/8 heads, head 64 with 32/8 heads
    for (int64_t kv : { 512, 4096, 8192, 16384 }) {
        test_cases.emplace_back(new test_flash_attn_ext(128, 128, 8, { 2, 1 }, kv, 512, true, false, 0.0f, 0.0f, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    }
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 8, { 4, 1 }, 4096, 512, true, false, 0.0f, 0.0f, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    // single-token decode against a long KV cache
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 8, { 2, 1 }, 32768, 1, true, false, 0.0f, 0.0f, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));

    // attention without flash attention: soft_max
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, { 512, 128, 16, 4 }, true, false, GGML_TYPE_F32, { 1, 1 }, 0.1f));
    for (int64_t kv : { 4096, 8192 }) {
        test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, { kv, 512, 16, 1 }, true, false, GGML_TYPE_F32, { 1, 1 }, 0.1f));
    }

    // sparse attention mask over a long KV cache, lightning indexer against it
    test_cases.emplace_back(new test_top_k_mask(GGML_TYPE_F16, 32768, 4, 2048, 512, 3, true, 512));
    test_cases.emplace_back(new test_lightning_indexer(128, 64, 16384, 512));
}

void add_hexagon_eval_cases_attention(test_cases_t & test_cases) {
    const std::vector<ggml_type> kv_types = { GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_Q4_1,
        GGML_TYPE_Q5_0, GGML_TYPE_Q5_1, GGML_TYPE_IQ4_NL, GGML_TYPE_F8_E4M3 };
    for (ggml_type k : kv_types) for (ggml_type v : kv_types) {
        // Single-row multi-head decode, prefill, tail tile (96 cols / 113 tokens),
        // and short single-head HVX fallback. Mixed types in both directions.
        test_cases.emplace_back(new test_fa_kv_types(64, 64, 2, {4, 1}, 512, 1, true, false, 0, 0, GGML_PREC_F32, k, v));
        test_cases.emplace_back(new test_fa_kv_types(128, 128, 2, {4, 1}, 1024, 32, true, false, 0, 0, GGML_PREC_F32, k, v));
        test_cases.emplace_back(new test_fa_kv_types(96, 96, 2, {2, 1}, 113, 3, true, true, 0, 2, GGML_PREC_F32, k, v));
        test_cases.emplace_back(new test_fa_kv_types(128, 64, 1, {4, 1}, 96, 1, true, false, 8, 0, GGML_PREC_F32, k, v));
    }

    // Dims and freq_base whose angle powers a chain of qf32 products gets wrong on Hexagon v73
    for (auto [n, freq_base] : std::vector<std::pair<int, float>>{ {64, 2e6f}, {72, 5e6f}, {160, 1.5e5f}, {192, 1e6f}, {384, 3e6f}, {512, 5e5f}, {768, 1e4f} }) {
        for (int mode : {GGML_ROPE_TYPE_NORMAL, GGML_ROPE_TYPE_NEOX}) {
            test_cases.emplace_back(new test_rope(GGML_TYPE_F32, {n, 4, 16, 1}, n, mode, 512, 1.0f, 0.0f, 1.0f, false, 0, true, false, 0, 0, freq_base));
        }
        test_cases.emplace_back(new test_rope(GGML_TYPE_F16, {n, 4, 16, 1}, n, GGML_ROPE_TYPE_NEOX,   512, 1.0f, 0.0f, 1.0f, false, 0, true, false, 0, 0, freq_base));
        test_cases.emplace_back(new test_rope(GGML_TYPE_F32, {n, 4, 16, 1}, n, GGML_ROPE_TYPE_IMROPE, 512, 1.0f, 0.0f, 1.0f, false, 0, true, false, 0, 0, freq_base));
    }

    // 129 to 191 KV rows: three blocks of 64 pipeline, and wide heads with many query rows then need the
    // double buffers next to a Q block that fills VTCM (with and without a mask)
    for (int64_t kv : { 130, 160, 190 }) {
        test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, {8, 1}, kv, 384, true,  false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
        test_cases.emplace_back(new test_flash_attn_ext(256, 256, 1, {8, 1}, kv, 512, false, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    }

    // attention logit softcap of Gemma 2 (50), decode and prefill: the cap multiplies the error of tanh
    for (ggml_type type_KV : { GGML_TYPE_F16, GGML_TYPE_Q8_0 }) {
        test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, {2, 1}, 512,  1, true, false, 0, 50, GGML_PREC_F32, type_KV, type_KV));
        test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, {2, 1}, 512, 75, true, false, 0, 50, GGML_PREC_F32, type_KV, type_KV));
    }
    // a small softcap puts one score in eight at |x| >= 1 before tanh (none with 30 or 50); KV tail, odd rows
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {1, 1}, 113,  1, true, false, 0, 0.5f, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {1, 1}, 113, 75, true, false, 0, 0.5f, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));

    for (ggml_type type : {GGML_TYPE_F16, GGML_TYPE_Q8_0}) {
        test_cases.emplace_back(new test_flash_attn_ext_offset(type, 0.f, false));
        test_cases.emplace_back(new test_flash_attn_ext_offset(type, 8.f, false));
        test_cases.emplace_back(new test_flash_attn_ext_offset(type, 0.f, true));
    }
    for (int64_t d : {256, 512}) {
        test_cases.emplace_back(new test_flash_attn_ext_zero_row(d, 512, false));
        for (int64_t length : {510, 512, 514}) {
            test_cases.emplace_back(new test_flash_attn_ext_zero_row(d, length, true));
        }
    }
    for (int64_t rows : {1, 32, 128}) {
        test_cases.emplace_back(new test_flash_attn_ext_range(rows, 0.f));
        test_cases.emplace_back(new test_flash_attn_ext_range(rows, 14.f));
    }
    for (int64_t g : {1, 4}) {
        for (int64_t rows : {1, 2}) {
            test_cases.emplace_back(new test_flash_attn_ext_finite(g, rows, 8.f));
            test_cases.emplace_back(new test_flash_attn_ext_finite(g, rows, 0.f));
        }
    }
    for (int64_t g : {1, 4}) {
        test_cases.emplace_back(new test_flash_attn_ext_wide_finite(g, -40000.f));
        test_cases.emplace_back(new test_flash_attn_ext_wide_finite(g, -60000.f));
        for (ggml_type type_KV : {GGML_TYPE_F16, GGML_TYPE_Q8_0}) {
            test_cases.emplace_back(new test_flash_attn_ext_wide_finite(g, -40000.f, 40000.f, type_KV));
            for (int64_t kv_len : {65, 513}) {
                test_cases.emplace_back(new test_flash_attn_ext_wide_finite_nk(g, kv_len, -40000.f, 40000.f, type_KV));
            }
            for (int mode : {0, 1, 2, 3, 4}) {
                test_cases.emplace_back(new test_flash_attn_ext_bias_extreme(mode, g, type_KV, false));
            }
        }
    }
    test_cases.emplace_back(new test_flash_attn_ext_bias_extreme(1, 4, GGML_TYPE_F16, true));
    test_cases.emplace_back(new test_flash_attn_ext_bias_extreme(3, 4, GGML_TYPE_F16, true));
    test_cases.emplace_back(new test_flash_attn_ext_alibi_nonwide(GGML_TYPE_F16));

    for (int64_t kv : {256, 512, 513, 2048}) {
        for (int64_t nb : {1, 3, 33}) {
            for (int64_t g : {1, 4}) {
                for (bool mask : {false, true}) {
                    test_cases.emplace_back(new test_fa_sink_normalization(kv, nb, g, mask));
                }
            }
        }
    }

    if (getenv("GGML_TEST_LONG_OPS")) {
        add_hexagon_long_ops_attention(test_cases);
    }
}

void add_hexagon_perf_cases_attention(test_cases_t & test_cases) {
    // Flat cache formats, selectable with -p kv_types: decode at 12k (D 128 with 2 query heads per KV head,
    // D 64 with 4), and a pp512 step at 4k.
    for (auto kv : std::vector<std::pair<ggml_type, ggml_type>>{
             {GGML_TYPE_F16, GGML_TYPE_F16}, {GGML_TYPE_Q8_0, GGML_TYPE_Q8_0}, {GGML_TYPE_Q8_0, GGML_TYPE_Q4_0},
             {GGML_TYPE_Q4_0, GGML_TYPE_Q5_0}, {GGML_TYPE_Q5_0, GGML_TYPE_Q5_1}, {GGML_TYPE_Q5_1, GGML_TYPE_Q5_1},
             {GGML_TYPE_Q8_0, GGML_TYPE_IQ4_NL}, {GGML_TYPE_F8_E4M3, GGML_TYPE_F8_E4M3}}) {
        test_cases.emplace_back(new test_fa_kv_types(128, 128, 8, {2, 1}, 12288, 1, true, false, 0, 0, GGML_PREC_F32, kv.first, kv.second));
        test_cases.emplace_back(new test_fa_kv_types(64, 64, 8, {4, 1}, 12288, 1, true, false, 0, 0, GGML_PREC_F32, kv.first, kv.second));
        test_cases.emplace_back(new test_fa_kv_types(128, 128, 8, {2, 1}, 4608, 512, true, false, 0, 0, GGML_PREC_F32, kv.first, kv.second));
    }

    add_hexagon_long_ops_attention(test_cases);
}
