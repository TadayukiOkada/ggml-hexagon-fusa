// Extra FUSION (run_whole_graph) test cases for ggml-hexagon-fusa (included after test-backend-ops/fusion.cpp).

#include "scale-i32.h"

// No ARANGE, no K-1 bias, non-leaf input, and non-unit scale. Only a cast
// downstream of a materialized copy and a view identifies the producer.
struct test_scale_i32_copy : public test_scale_i32 {
    test_scale_i32_copy() : test_scale_i32(4097, 1, -2.f, 8195.f) {}
    std::string vars() override { return test_scale_i32::vars() + ",copy=1"; }
    bool run_whole_graph() override { return true; }
    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
        ggml_set_name(a, "a");
        ggml_tensor * src = ggml_cont(ctx, a);
        ggml_tensor * b = ggml_cont(ctx, ggml_scale_bias(ctx, src, scale, bias));
        return ggml_cast(ctx, ggml_view_1d(ctx, b, n-1, sizeof(float)), GGML_TYPE_I32);
    }
};

// Cast a view of the rollback ramp to exercise the producer through an alias.
struct test_scale_i32_tail : public test_scale_i32 {
    test_scale_i32_tail() : test_scale_i32(2049, 1, -1.f, 2048.f) {}
    std::string vars() override { return test_scale_i32::vars() + ",tail=17"; }
    bool run_whole_graph() override { return true; }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_arange(ctx, 0.f, (float) n, 1.f);
        ggml_tensor * b = ggml_scale_bias(ctx, a, scale, bias);
        return ggml_cast(ctx, ggml_view_1d(ctx, b, 17, (n - 17)*sizeof(float)), GGML_TYPE_I32);
    }
};

// FFN gate/up matmuls feeding a split GLU, run as one graph: backends may fuse the GLU into the matmul
struct test_mul_mat_glu : public test_case {
    const ggml_type type;
    const ggml_glu_op op;
    const int64_t k;        // model width
    const int64_t m;        // FFN width
    const int64_t n;        // tokens
    const bool up_first;    // the graph computes the up matmul first

    std::string vars() override { return VARS_TO_STR6(type, op, k, m, n, up_first); }
    std::string op_desc(ggml_tensor *) override { return "MUL_MAT_GLU"; }
    bool run_whole_graph() override { return true; }
    double max_nmse_err() override { return 5e-4; }

    test_mul_mat_glu(ggml_type type, ggml_glu_op op, int64_t k, int64_t m, int64_t n, bool up_first)
        : type(type), op(op), k(k), m(m), n(n), up_first(up_first) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * x    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
        ggml_tensor * gate = ggml_new_tensor_2d(ctx, type, k, m);
        ggml_tensor * up   = ggml_new_tensor_2d(ctx, type, k, m);
        ggml_set_name(x, "x");
        ggml_set_name(gate, "gate");
        ggml_set_name(up, "up");
        ggml_tensor * g;
        ggml_tensor * u;
        if (up_first) {
            u = ggml_mul_mat(ctx, up, x);
            g = ggml_mul_mat(ctx, gate, x);
        } else {
            g = ggml_mul_mat(ctx, gate, x);
            u = ggml_mul_mat(ctx, up, x);
        }
        ggml_tensor * out = ggml_glu_split(ctx, g, u, op);
        ggml_set_name(out, "out");
        return out;
    }
};

// matmul with the residual added to its output (o / down projection), run as one graph: backends may
// add the residual in the matmul store
struct test_mul_mat_add_residual : public test_case {
    const ggml_type type;
    const int64_t k;
    const int64_t m;
    const int64_t n;
    const bool residual_first;  // add(residual, mm) instead of add(mm, residual)

    std::string vars() override { return VARS_TO_STR5(type, k, m, n, residual_first); }
    std::string op_desc(ggml_tensor *) override { return "MUL_MAT_ADD_RESIDUAL"; }
    bool run_whole_graph() override { return true; }
    double max_nmse_err() override { return 5e-4; }

    test_mul_mat_add_residual(ggml_type type, int64_t k, int64_t m, int64_t n, bool residual_first)
        : type(type), k(k), m(m), n(n), residual_first(residual_first) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
        ggml_tensor * w = ggml_new_tensor_2d(ctx, type, k, m);
        ggml_tensor * r = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, m, n);
        ggml_set_name(x, "x");
        ggml_set_name(w, "w");
        ggml_set_name(r, "r");
        ggml_tensor * mm  = ggml_mul_mat(ctx, w, x);
        ggml_tensor * out = residual_first ? ggml_add(ctx, r, mm) : ggml_add(ctx, mm, r);
        ggml_set_name(out, "out");
        return out;
    }
};

// final logit softcap on a matrix-vector product (scale, tanh, scale), run as one graph: backends may
// apply it in the matmul store. n_post = 1, 2 or 3 of its steps.
struct test_mul_mat_softcap : public test_case {
    const ggml_type type;
    const int64_t k;
    const int64_t m;
    const int n_post;

    std::string vars() override { return VARS_TO_STR4(type, k, m, n_post); }
    std::string op_desc(ggml_tensor *) override { return "MUL_MAT_SOFTCAP"; }
    bool run_whole_graph() override { return true; }
    double max_nmse_err() override { return 5e-4; }

    test_mul_mat_softcap(ggml_type type, int64_t k, int64_t m, int n_post)
        : type(type), k(k), m(m), n_post(n_post) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, 1);
        ggml_tensor * w = ggml_new_tensor_2d(ctx, type, k, m);
        ggml_set_name(x, "x");
        ggml_set_name(w, "w");
        ggml_tensor * out = ggml_mul_mat(ctx, w, x);
        out = ggml_scale(ctx, out, 1.0f / 3.0f);
        if (n_post >= 2) {
            out = ggml_tanh(ctx, out);
        }
        if (n_post >= 3) {
            out = ggml_scale(ctx, out, 3.0f);
        }
        ggml_set_name(out, "out");
        return out;
    }
};

// final logit softcap (scale, tanh, scale) on a matmul with a few activation rows, run as one graph:
// backends may apply it in the matmul store for the rows of a speculative verify batch
struct test_mul_mat_softcap_rows : public test_case {
    const ggml_type type;
    const int64_t k;
    const int64_t m;
    const int64_t n;

    std::string vars() override { return VARS_TO_STR4(type, k, m, n); }
    std::string op_desc(ggml_tensor *) override { return "MUL_MAT_SOFTCAP"; }
    bool run_whole_graph() override { return true; }
    double max_nmse_err() override { return 5e-4; }

    test_mul_mat_softcap_rows(ggml_type type, int64_t k, int64_t m, int64_t n)
        : type(type), k(k), m(m), n(n) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
        ggml_tensor * w = ggml_new_tensor_2d(ctx, type, k, m);
        ggml_set_name(x, "x");
        ggml_set_name(w, "w");
        ggml_tensor * out = ggml_mul_mat(ctx, w, x);
        out = ggml_scale(ctx, out, 1.0f / 3.0f);
        out = ggml_tanh(ctx, out);
        out = ggml_scale(ctx, out, 3.0f);
        ggml_set_name(out, "out");
        return out;
    }
};

// RMS norm (times a weight) feeding the matmuls of a layer (Q/K/V, or gate/up and a GLU), run as one
// graph: backends may normalize the activation rows inside the matmul
struct test_norm_mul_mat : public test_case {
    const ggml_type type;
    const int64_t k;
    const int64_t m;
    const int64_t n;
    const int n_mm;     // matmuls on the normalized activation (summed into the output)
    const bool glu;     // 2 matmuls into a GEGLU instead

    std::string vars() override { return VARS_TO_STR6(type, k, m, n, n_mm, glu); }
    std::string op_desc(ggml_tensor *) override { return "NORM_MUL_MAT"; }
    bool run_whole_graph() override { return true; }
    double max_nmse_err() override { return 5e-4; }

    test_norm_mul_mat(ggml_type type, int64_t k, int64_t m, int64_t n, int n_mm, bool glu)
        : type(type), k(k), m(m), n(n), n_mm(n_mm), glu(glu) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * x  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
        ggml_tensor * wn = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, k);
        ggml_set_name(x, "x");
        ggml_set_name(wn, "wn");
        ggml_tensor * t = ggml_mul(ctx, ggml_rms_norm(ctx, x, 1e-6f), wn);
        ggml_tensor * out = nullptr;
        if (glu) {
            ggml_tensor * g = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, type, k, m), t);
            ggml_tensor * u = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, type, k, m), t);
            out = ggml_glu_split(ctx, g, u, GGML_GLU_OP_GEGLU);
        } else {
            std::vector<ggml_tensor *> mm;
            for (int i = 0; i < n_mm; i++) {
                mm.push_back(ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, type, k, m), t));
            }
            // add(mm0, add(mm1, mm2)): the graph lists the matmuls next to each other
            out = mm[n_mm - 1];
            for (int i = n_mm - 2; i >= 0; i--) {
                out = ggml_add(ctx, mm[i], out);
            }
        }
        ggml_set_name(out, "out");
        return out;
    }
};

// Large K quantized matmul feeding RMS_NORM so backend F16-output lowering is exercised
// across the v73 VTCM tiling threshold (e.g. K=7680, M=512, N=2017 vs N=2048).
struct test_mul_mat_norm_f16_out : public test_case {
    const ggml_type type;
    const int64_t k;
    const int64_t m;
    const int64_t n;

    std::string vars() override { return VARS_TO_STR4(type, k, m, n) + ",f16_out=1"; }
    std::string op_desc(ggml_tensor *) override { return "MUL_MAT_FUSION"; }
    bool run_whole_graph() override { return true; }
    double max_nmse_err() override { return 5e-4; }

    test_mul_mat_norm_f16_out(ggml_type type, int64_t k, int64_t m, int64_t n)
        : type(type), k(k), m(m), n(n) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * w = ggml_new_tensor_2d(ctx, type, k, m);
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
        ggml_set_name(w, "w");
        ggml_set_name(x, "x");
        ggml_tensor * mm = ggml_mul_mat(ctx, w, x);
        ggml_tensor * out = ggml_rms_norm(ctx, mm, 1e-6f);
        ggml_set_name(out, "out");
        return out;
    }
};

// post-norm with the residual added and the rows scaled by one value (gemma's per-layer output scale),
// run as one graph: backends may fuse the chain
struct test_rms_norm_add_scale : public test_case {
    const int64_t n;
    const int64_t rows;
    const bool    residual_first;  // add(residual, norm) instead of add(norm, residual)

    std::string vars() override { return VARS_TO_STR3(n, rows, residual_first); }
    std::string op_desc(ggml_tensor *) override { return "RMS_NORM_ADD_SCALE"; }
    bool run_whole_graph() override { return true; }

    test_rms_norm_add_scale(int64_t n, int64_t rows, bool residual_first)
        : n(n), rows(rows), residual_first(residual_first) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, rows);
        ggml_tensor * w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
        ggml_tensor * r = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, rows);
        ggml_tensor * s = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
        ggml_set_name(x, "x");
        ggml_set_name(w, "w");
        ggml_set_name(r, "r");
        ggml_set_name(s, "s");
        ggml_tensor * out = ggml_mul(ctx, ggml_rms_norm(ctx, x, 1e-6f), w);
        out = residual_first ? ggml_add(ctx, r, out) : ggml_add(ctx, out, r);
        out = ggml_mul(ctx, out, s);
        ggml_set_name(out, "out");
        return out;
    }
};

// RMS_NORM+MUL feeding ROPE (the Q/K norms before RoPE), run as one graph: backends may fuse the chain
struct test_rms_norm_rope : public test_case {
    const int64_t hd;
    const int64_t nh;
    const int64_t nt;
    const int     mode;
    const bool    ff;

    std::string vars() override { return VARS_TO_STR5(hd, nh, nt, mode, ff); }
    std::string op_desc(ggml_tensor *) override { return "RMS_NORM_ROPE"; }
    bool run_whole_graph() override { return true; }
    double max_maa_err() override { return 1e-3; }
    // the backend's sin/cos: head dim 512 with frequency factors comes near 1e-7 with or without the fusion
    double max_nmse_err() override { return 1e-6; }

    test_rms_norm_rope(int64_t hd, int64_t nh, int64_t nt, int mode, bool ff)
        : hd(hd), nh(nh), nt(nt), mode(mode), ff(ff) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * x    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hd, nh, nt);
        ggml_tensor * w    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hd);
        ggml_tensor * pos  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, nt);
        ggml_tensor * freq = ff ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hd / 2) : nullptr;
        ggml_set_name(x, "x");
        ggml_set_name(w, "w");
        ggml_set_name(pos, "pos");
        if (freq) {
            ggml_set_name(freq, "freq");
        }
        ggml_tensor * out = ggml_mul(ctx, ggml_rms_norm(ctx, x, 1e-6f), w);
        out = ggml_rope_ext(ctx, out, pos, freq, hd, mode, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        ggml_set_name(out, "out");
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_I32) {
                std::vector<int> data(nt);
                for (int i = 0; i < nt; i++) {
                    data[i] = rand() % 4096;
                }
                ggml_backend_tensor_set(t, data.data(), 0, nt * sizeof(int));
            } else if (strcmp(t->name, "freq") == 0) {
                init_tensor_uniform(t, 0.9f, 1.1f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// LoRA adapters on matmuls, Q/K/V norm-matmul groups, FFN gate/up GLU chains, and standalone LORA_ADD fallbacks
struct test_lora_fusion : public test_case {
    const int       kind;       // 0 = single mm (+ stacked LoRA), 1 = Q/K/V norm+mm+LoRA, 2 = FFN norm+gate/up+LoRA+GLU
    const ggml_type type_w;     // base weight type
    const ggml_type type_l;     // LoRA A/B weight type
    const int64_t   k;          // input width
    const int64_t   m;          // output width
    const int64_t   n;          // token count
    const int64_t   r;          // LoRA rank
    const int       n_lora;     // stacked LoRA adapters per matmul
    const float     scale;      // LoRA scale for adapter 0
    const bool      with_norm;  // prepend RMS_NORM + MUL
    const int       glu_mode;   // 0 = none, 1 = GEGLU split, 2 = SWIGLU split, 3 = GELU+MUL, 4 = SILU+MUL
    const bool      up_first;   // emit up projection before gate projection
    const int       qkv_mask;   // bitmask of Q/K/V projections receiving LoRA (kind == 1)
    const bool      separate_x; // feed LoRA from a distinct activation tensor (forces LORA_ADD)

    std::string vars() override {
        return VARS_TO_STR14(kind, type_w, type_l, k, m, n, r, n_lora, scale, with_norm, glu_mode, up_first, qkv_mask, separate_x);
    }
    std::string op_desc(ggml_tensor *) override { return "LORA_FUSION"; }
    bool run_whole_graph() override { return true; }
    bool use_weight_context() override { return true; }
    double max_nmse_err() override { return 5e-4; }

    test_lora_fusion(int kind, ggml_type type_w, ggml_type type_l,
            int64_t k, int64_t m, int64_t n, int64_t r, int n_lora, float scale,
            bool with_norm = false, int glu_mode = 0, bool up_first = false,
            int qkv_mask = 0, bool separate_x = false)
        : kind(kind), type_w(type_w), type_l(type_l),
          k(k), m(m), n(n), r(r), n_lora(n_lora), scale(scale),
          with_norm(with_norm), glu_mode(glu_mode), up_first(up_first),
          qkv_mask(qkv_mask), separate_x(separate_x) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        return build_graph(ctx, ctx);
    }

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_context * ctx_w = ctx_weights ? ctx_weights : ctx;

        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
        ggml_set_name(x, "x");

        ggml_tensor * cur = x;
        if (with_norm) {
            ggml_tensor * wn = ggml_new_tensor_1d(ctx_w, GGML_TYPE_F32, k);
            ggml_set_name(wn, "wn");
            cur = ggml_mul(ctx, ggml_rms_norm(ctx, cur, 1e-6f), wn);
        }

        ggml_tensor * x_lora = cur;
        if (separate_x) {
            x_lora = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
            ggml_set_name(x_lora, "x_lora");
        }

        auto add_lora = [&](ggml_tensor * res, ggml_tensor * lx, int64_t out_dim, const char * tag) -> ggml_tensor * {
            for (int a = 0; a < n_lora; a++) {
                ggml_tensor * la = ggml_new_tensor_2d(ctx_w, type_l, k, r);
                ggml_tensor * lb = ggml_new_tensor_2d(ctx_w, type_l, r, out_dim);
                ggml_format_name(la, "%s_la%d", tag, a);
                ggml_format_name(lb, "%s_lb%d", tag, a);
                const float s = (a == 0) ? scale : (scale == 0.0f ? 0.5f : -0.5f * scale);
                ggml_tensor * ab = ggml_mul_mat(ctx, lb, ggml_mul_mat(ctx, la, lx));
                ab = ggml_scale(ctx, ab, s);
                res = ggml_add(ctx, res, ab);
            }
            return res;
        };

        ggml_tensor * out = nullptr;
        if (kind == 0) {
            ggml_tensor * w = ggml_new_tensor_2d(ctx_w, type_w, k, m);
            ggml_set_name(w, "w");
            out = ggml_mul_mat(ctx, w, cur);
            out = add_lora(out, x_lora, m, "w");
        } else if (kind == 1) {
            const char * tags[3] = { "q", "k", "v" };
            ggml_tensor * mm[3];
            for (int i = 0; i < 3; i++) {
                ggml_tensor * w = ggml_new_tensor_2d(ctx_w, type_w, k, m);
                ggml_set_name(w, tags[i]);
                mm[i] = ggml_mul_mat(ctx, w, cur);
                if ((qkv_mask >> i) & 1) {
                    mm[i] = add_lora(mm[i], x_lora, m, tags[i]);
                }
            }
            out = ggml_add(ctx, mm[0], ggml_add(ctx, mm[1], mm[2]));
        } else {
            ggml_tensor * w_gate = ggml_new_tensor_2d(ctx_w, type_w, k, m);
            ggml_tensor * w_up   = ggml_new_tensor_2d(ctx_w, type_w, k, m);
            ggml_set_name(w_gate, "w_gate");
            ggml_set_name(w_up, "w_up");
            ggml_tensor * g = nullptr;
            ggml_tensor * u = nullptr;
            if (up_first) {
                u = ggml_mul_mat(ctx, w_up, cur);
                u = add_lora(u, x_lora, m, "up");
                g = ggml_mul_mat(ctx, w_gate, cur);
                g = add_lora(g, x_lora, m, "gate");
            } else {
                g = ggml_mul_mat(ctx, w_gate, cur);
                g = add_lora(g, x_lora, m, "gate");
                u = ggml_mul_mat(ctx, w_up, cur);
                u = add_lora(u, x_lora, m, "up");
            }
            if (glu_mode == 1) {
                out = ggml_glu_split(ctx, g, u, GGML_GLU_OP_GEGLU);
            } else if (glu_mode == 2) {
                out = ggml_glu_split(ctx, g, u, GGML_GLU_OP_SWIGLU);
            } else if (glu_mode == 3) {
                out = ggml_mul(ctx, ggml_gelu(ctx, g), u);
            } else {
                out = ggml_mul(ctx, ggml_silu(ctx, g), u);
            }
        }

        ggml_set_name(out, "out");
        return out;
    }
};

// Within one graph overwrite the same mask via DMA, then reuse it. The
// outputs should alternate between 0.5 and 1 in pairs, ending at 0.5.
// A 1-row mask view whose nb[1] < ne[0]*sizeof(fp16) is still contiguous; a
// partial copy into its second half must invalidate cached mask metadata.
struct test_fa_mask_partial_short_stride : public test_case {
    static constexpr int64_t d = 128, kv = 4096;
    const int64_t n_kv_heads;
    ggml_tensor * q, * k, * v, * root, * zeros_half, * neg_inf_half;
    std::vector<ggml_tensor *> outputs;

    explicit test_fa_mask_partial_short_stride(int64_t n_kv_heads) : n_kv_heads(n_kv_heads) {}
    std::string op_desc(ggml_tensor *) override { return "FA_MASK_REUSE"; }
    std::string vars() override { return "short_nb1=1," + VARS_TO_STR1(n_kv_heads); }
    bool run_whole_graph() override { return true; }
    std::vector<ggml_tensor *> fusion_test_nodes() override { return outputs; }
    double max_nmse_err() override { return 5e-4; }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        outputs.clear();
        q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d, 1, 4*n_kv_heads);
        k = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, d, kv, n_kv_heads);
        v = ggml_dup_tensor(ctx, k);
        root = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, kv);
        zeros_half = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, kv/2);
        neg_inf_half = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, kv/2);
        const float scale = 1.f/sqrtf(float(d));

        auto add_fa = [&]() {
            ggml_tensor * mask = ggml_view_2d(ctx, root, kv, 1, sizeof(ggml_fp16_t), 0);
            ggml_tensor * out = ggml_flash_attn_ext(ctx, q, k, v, mask, scale, 0.f, 0.f);
            ggml_prec_set_acc(out, GGML_PREC_F32);
            ggml_set_output(out);
            outputs.push_back(out);
            return out;
        };
        auto add_tail_cpy = [&](ggml_tensor * src_half) {
            ggml_tensor * dst_half = ggml_view_1d(ctx, root, kv/2, (kv/2)*sizeof(ggml_fp16_t));
            ggml_tensor * cpy = ggml_cpy(ctx, src_half, dst_half);
            if (gf) ggml_build_forward_expand(gf, cpy);
        };

        ggml_tensor * o0 = add_fa();
        if (gf) ggml_build_forward_expand(gf, o0);
        add_tail_cpy(zeros_half);
        ggml_tensor * o1 = add_fa();
        if (gf) ggml_build_forward_expand(gf, o1);
        add_tail_cpy(neg_inf_half);
        return add_fa();
    }

    void initialize_tensors(ggml_context * ctx) override {
        test_case::initialize_tensors(ctx);
        for (auto * t : {q, k}) init_tensor_uniform(t, 0.f, 0.f);
        std::vector<ggml_fp16_t> vals(kv*d*n_kv_heads, ggml_fp32_to_fp16(0.f));
        for (int64_t h = 0; h < n_kv_heads; ++h) {
            std::fill_n(vals.data() + (h*kv + kv/2)*d, (kv/2)*d, ggml_fp32_to_fp16(1.f));
        }
        ggml_backend_tensor_set(v, vals.data(), 0, ggml_nbytes(v));
        std::vector<ggml_fp16_t> m(kv, ggml_fp32_to_fp16(0.f));
        std::fill(m.begin() + kv/2, m.end(), ggml_fp32_to_fp16(-INFINITY));
        ggml_backend_tensor_set(root, m.data(), 0, ggml_nbytes(root));
        std::vector<ggml_fp16_t> zh(kv/2, ggml_fp32_to_fp16(0.f));
        std::vector<ggml_fp16_t> nh(kv/2, ggml_fp32_to_fp16(-INFINITY));
        ggml_backend_tensor_set(zeros_half, zh.data(), 0, ggml_nbytes(zeros_half));
        ggml_backend_tensor_set(neg_inf_half, nh.data(), 0, ggml_nbytes(neg_inf_half));
    }
};

struct test_fa_mask_reuse : public test_case {
    static constexpr int64_t d = 128;
    const int64_t rows, kv;
    const bool shifted;
    ggml_tensor * q, * k, * v, * all, * half;
    std::vector<ggml_tensor *> outputs;

    test_fa_mask_reuse(int64_t rows, bool shifted) : rows(rows), kv(rows == 512 ? 6144 : 4096), shifted(shifted) {}
    std::string op_desc(ggml_tensor *) override { return "FA_MASK_REUSE"; }
    std::string vars() override { return VARS_TO_STR2(rows, shifted); }
    bool run_whole_graph() override { return true; }
    std::vector<ggml_tensor *> fusion_test_nodes() override { return outputs; }
    double max_nmse_err() override { return 5e-4; }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        outputs.clear();
        q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d, rows, 4);
        k = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, d, kv);
        v = ggml_dup_tensor(ctx, k);
        ggml_tensor * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, kv, rows);
        all = ggml_dup_tensor(ctx, mask);
        half = ggml_dup_tensor(ctx, mask);
        for (int i = 0; i < 6; ++i) {
            if (i % 2 == 0) mask = ggml_cpy(ctx, i == 2 ? half : all, mask);
            auto * out = ggml_flash_attn_ext(ctx, q, k, v, mask, 1.f/sqrtf(float(d)), 0.f, 0.f);
            ggml_prec_set_acc(out, GGML_PREC_F32);
            ggml_set_output(out);
            if (gf && i != 5) ggml_build_forward_expand(gf, out);
            outputs.push_back(out);
        }
        return outputs.back();
    }

    void initialize_tensors(ggml_context * ctx) override {
        test_case::initialize_tensors(ctx);
        for (auto * t : {q, k, all}) init_tensor_uniform(t, 0.f, 0.f);
        std::vector<ggml_fp16_t> vals(kv*d, ggml_fp32_to_fp16(0.f));
        std::fill(vals.begin() + kv*d/2, vals.end(), ggml_fp32_to_fp16(1.f));
        ggml_backend_tensor_set(v, vals.data(), 0, ggml_nbytes(v));
        std::vector<ggml_fp16_t> m(kv*rows, ggml_fp32_to_fp16(0.f));
        for (int64_t r = 0; r < rows; ++r) {
            std::fill_n(m.data() + r*kv, kv/2, ggml_fp32_to_fp16(-INFINITY));
            // Alternate binary and shifted groups in the long prefill.
            const bool offset = shifted && (rows < 256 || (r >= rows/4 && r < 3*rows/4));
            if (offset) std::fill_n(m.data() + r*kv + kv/2, kv/2, ggml_fp32_to_fp16(-7000.f));
        }
        ggml_backend_tensor_set(half, m.data(), 0, ggml_nbytes(half));
    }
};

void add_hexagon_eval_cases_fusion(test_cases_t & test_cases) {
    for (ggml_type type : {GGML_TYPE_F16, GGML_TYPE_F32}) {
        test_cases.emplace_back(new test_unary_scale_fusion(GGML_UNARY_OP_TANH, type, { 133, 7, 1, 1 }, 1.0f / 30.0f, 0.0f, 30.0f, 0.0f, "pre_post"));
    }

    // MUL_MAT_ADD_COL: broadcast along ne0, which a row-wise fusion must leave alone
    for (int64_t n : {1, 2, 4, 8, 64}) {
        for (ggml_type type_a : {GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q5_K, GGML_TYPE_F16}) {
            test_cases.emplace_back(new test_mul_mat_add(type_a, 1000, n, 1024, MUL_MAT_ADD_COL));
        }
    }

    // weights whose row count is not a multiple of 32, so the last weight tile is partial: two mat-muls
    // sharing src1 (fused into one op) and a gate/up pair with GLU
    for (ggml_type type_a : {GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K}) {
        for (int64_t n : {1, 2, 4}) {
            test_cases.emplace_back(new test_mul_mat_add(type_a, 1000, n, 1024, MUL_MAT_ADD_MM_MM));
            test_cases.emplace_back(new test_mul_mat_fusion(type_a, GGML_GLU_OP_SWIGLU, n, 1000, 1024));
        }
        test_cases.emplace_back(new test_mul_mat_fusion(type_a, GGML_GLU_OP_SWIGLU, 1, 1000, 1024, true, 4, 2));
    }

    // two to four activation rows against many weight rows (4096 and more): a pair sharing src1
    // (fused into one op), a gate/up pair with GLU, and a partial last weight tile (4100 rows)
    for (ggml_type type_a : {GGML_TYPE_Q4_0, GGML_TYPE_Q6_K}) {
        for (int64_t n : {2, 3, 4}) {
            test_cases.emplace_back(new test_mul_mat_add(type_a, 4100, n, 1536, MUL_MAT_ADD_MM_MM));
            test_cases.emplace_back(new test_mul_mat_fusion(type_a, GGML_GLU_OP_GEGLU, n, 4100, 1536, false, 1, 1, false,
                                                            false, true, false, {1, 1}));
        }
    }

    // the logit softcap fused into a matmul with one to four rows: the compact-activation kernels (Q4_0,
    // Q6_K with 4096 weight rows or more), the other few-row kernels (fewer weight rows, other types,
    // and K 2560, whose 4-row compact copy does not fit in L1)
    for (int64_t n : {1, 2, 3, 4}) {
        for (ggml_type type_a : {GGML_TYPE_Q4_0, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K}) {
            test_cases.emplace_back(new test_mul_mat_softcap_rows(type_a, 1536, 8200, n));
        }
        test_cases.emplace_back(new test_mul_mat_softcap_rows(GGML_TYPE_Q6_K, 1536, 1536, n));
        test_cases.emplace_back(new test_mul_mat_softcap_rows(GGML_TYPE_Q6_K, 2560, 8200, n));
    }

    // Two IQ2_XXS weights on one activation (one MUL_MAT_NX on Hexagon: no SWIGLU_CLAMP in the fused matmul),
    // with enough rows for the HMX kernel, which decodes the weights with a table in VTCM
    for (int64_t m : {5, 33, 64}) {
        test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_IQ2_XXS, GGML_GLU_OP_SWIGLU_CLAMP, m, 64, 512, false, 1, 1, false, false, true, false, {1, 1}));
    }

    for (int64_t rows : {1, 32, 256, 512}) {
        for (bool shifted : {false, true}) {
            test_cases.emplace_back(new test_fa_mask_reuse(rows, shifted));
        }
    }
    for (int64_t n_kv_heads : {1, 2}) {
        test_cases.emplace_back(new test_fa_mask_partial_short_stride(n_kv_heads));
    }

    test_cases.emplace_back(new test_scale_i32_tail());
    test_cases.emplace_back(new test_scale_i32_copy());

    // the GDN result in F16 on the HTP backend, down to values that are subnormal there
    for (float mag : { 1.0f, 1e-1f, 1e-2f }) {
        test_cases.emplace_back(new test_gated_delta_net_cache_fusion(GGML_TYPE_F32, 4, 128,  64, 1, false, 4, mag));
        test_cases.emplace_back(new test_gated_delta_net_cache_fusion(GGML_TYPE_F32, 4, 128, 100, 1, false, 4, mag));
        test_cases.emplace_back(new test_gated_delta_net_cache_fusion(GGML_TYPE_F32, 4, 128,  64, 2, false, 4, mag));
        test_cases.emplace_back(new test_gated_delta_net_cache_fusion(GGML_TYPE_F32, 4,  64,  64, 1, false, 4, mag));
    }

    // FFN gate/up + GLU (fusable into the matmul): HMX row counts, a partial last chunk, both graph orders
    for (ggml_type type : {GGML_TYPE_Q4_0, GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K}) {
        for (ggml_glu_op op : {GGML_GLU_OP_GEGLU, GGML_GLU_OP_SWIGLU}) {
            for (int64_t n : {1, 70, 512}) {
                test_cases.emplace_back(new test_mul_mat_glu(type, op, 256, 1056, n, false));
            }
            test_cases.emplace_back(new test_mul_mat_glu(type, op, 512, 2048, 256, true));
        }
    }

    // RMS norm + the matmuls on its output (the norm fusable into the matmul): one token (HVX), a few
    // and many tokens (HMX)
    for (ggml_type type : {GGML_TYPE_Q4_0, GGML_TYPE_Q8_0}) {
        for (int64_t n : {1, 70, 512}) {
            test_cases.emplace_back(new test_norm_mul_mat(type, 1024, 1056, n, 3, false));
            test_cases.emplace_back(new test_norm_mul_mat(type, 1024, 1056, n, 2, true));
        }
    }
    test_cases.emplace_back(new test_norm_mul_mat(GGML_TYPE_IQ2_XXS, 1024, 1056, 70, 3, false)); // the norm and the IQ2_XXS table in VTCM
    // Two-projection norm+matmul pairs with 128-multiple M (mm_pair_worker) and non-128-multiple M guard
    for (ggml_type type : {GGML_TYPE_Q4_0, GGML_TYPE_Q8_0}) {
        for (int64_t n : {1, 70}) {
            test_cases.emplace_back(new test_norm_mul_mat(type, 1536, 1024, n, 2, false));
        }
    }
    test_cases.emplace_back(new test_norm_mul_mat(GGML_TYPE_Q4_0, 1536, 1056, 1, 2, false));
    // Large-K Q4_0 matmul feeding RMS_NORM across v73 F16-output VTCM tiling boundary
    for (int64_t m : {2017, 2048}) {
        test_cases.emplace_back(new test_mul_mat_norm_f16_out(GGML_TYPE_Q4_0, 7680, m, 512));
    }

    // LoRA fusion: single MUL_MAT+LoRA across base/LoRA dtypes, ranks, batch sizes, outputs, scales
    for (ggml_type type_w : {GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_F16}) {
        for (ggml_type type_l : {GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_BF16}) {
            for (int64_t n : {1, 128}) {
                test_cases.emplace_back(new test_lora_fusion(0, type_w, type_l, 256, 256, n, 16, 1, 2.0f));
            }
        }
    }
    for (int64_t r : {4, 8, 16, 24, 32, 64}) {
        for (int64_t n : {2, 33}) {
            test_cases.emplace_back(new test_lora_fusion(0, GGML_TYPE_Q4_0, GGML_TYPE_F16, 256, 256, n, r, 1, 1.5f));
        }
    }
    for (int64_t n : {1, 2, 4, 33, 128, 512}) {
        test_cases.emplace_back(new test_lora_fusion(0, GGML_TYPE_Q4_0, GGML_TYPE_F16, 256, 1056, n, 32, 1, 1.25f));
    }
    for (int64_t m : {256, 1056, 100}) {
        for (int64_t n : {1, 128}) {
            test_cases.emplace_back(new test_lora_fusion(0, GGML_TYPE_F16, GGML_TYPE_F16, 256, m, n, 16, 1, -1.5f));
        }
    }
    for (int64_t n : {1, 128}) {
        test_cases.emplace_back(new test_lora_fusion(0, GGML_TYPE_Q4_0, GGML_TYPE_F16, 256, 100, n, 16, 1, -1.5f));
    }
    for (float s : {2.0f, -1.5f, 0.0f, 1e-3f}) {
        test_cases.emplace_back(new test_lora_fusion(0, GGML_TYPE_Q8_0, GGML_TYPE_F32, 256, 256, 4, 8, 1, s));
        test_cases.emplace_back(new test_lora_fusion(0, GGML_TYPE_Q4_K, GGML_TYPE_F16, 256, 256, 128, 24, 1, s));
    }

    // Stacked multi-LoRA (2 adapters on same base)
    for (int64_t n : {1, 2, 128}) {
        test_cases.emplace_back(new test_lora_fusion(0, GGML_TYPE_Q4_0, GGML_TYPE_F16, 256, 256, n, 16, 2, 2.0f));
        test_cases.emplace_back(new test_lora_fusion(0, GGML_TYPE_Q4_K, GGML_TYPE_F32, 256, 256, n, 16, 2, 2.0f));
        test_cases.emplace_back(new test_lora_fusion(0, GGML_TYPE_F16, GGML_TYPE_BF16, 256, 256, n, 16, 2, 2.0f));
    }

    // RMS_NORM+MUL + Q/K/V MUL_MAT_NX + LoRA (all 3 LoRA'd and partial Q/V-only LoRA'd)
    for (int qkv_mask : {7, 5}) {
        for (int64_t n : {1, 2, 128}) {
            test_cases.emplace_back(new test_lora_fusion(1, GGML_TYPE_Q4_0, GGML_TYPE_F16, 256, 256, n, 16, 1, 1.5f, true, 0, false, qkv_mask));
            test_cases.emplace_back(new test_lora_fusion(1, GGML_TYPE_Q8_0, GGML_TYPE_F32, 256, 256, n, 16, 1, 1.5f, true, 0, false, qkv_mask));
        }
    }

    // RMS_NORM+MUL + gate/up MUL_MAT_NX + LoRA + GEGLU/SWIGLU (split and unfused act+mul, gate-first and up-first, 1 and 2 adapters)
    for (int glu_mode : {1, 2, 3, 4}) {
        for (int64_t n : {1, 2, 70, 512}) {
            const bool up_first = (n == 2 || n == 512);
            const int n_lora = (n == 2 || n == 70) ? 2 : 1;
            test_cases.emplace_back(new test_lora_fusion(2, GGML_TYPE_Q4_0, GGML_TYPE_F16, 256, 512, n, 16, n_lora, 1.5f, true, glu_mode, up_first));
        }
        test_cases.emplace_back(new test_lora_fusion(2, GGML_TYPE_Q4_K, GGML_TYPE_F16, 256, 1056, 70, 16, 1, 1.5f, true, glu_mode, true));
        test_cases.emplace_back(new test_lora_fusion(2, GGML_TYPE_Q4_K, GGML_TYPE_F16, 256, 1056, 1, 16, 2, 1.5f, true, glu_mode, false));
    }

    // Standalone LORA_ADD fallback (x_lora != x_base and K = 48 non-multiple of 32)
    for (int64_t n : {1, 2, 64}) {
        test_cases.emplace_back(new test_lora_fusion(0, GGML_TYPE_Q4_0, GGML_TYPE_F16, 256, 256, n, 16, 1, 1.5f, false, 0, false, 0, true));
        test_cases.emplace_back(new test_lora_fusion(0, GGML_TYPE_F16, GGML_TYPE_F16, 48, 256, n, 8, 1, 1.5f, false, 0, false, 0, false));
    }

    // Model-sized shapes (Gemma 4 E2B: hidden 1536, FFN 6144): several K and N chunks, HMX row chunks
    for (int64_t n : {1, 4, 128, 512}) {
        test_cases.emplace_back(new test_lora_fusion(0, GGML_TYPE_Q4_0, GGML_TYPE_F16, 1536, 1536, n, 16, 1, 2.0f));
        test_cases.emplace_back(new test_lora_fusion(0, GGML_TYPE_F16,  GGML_TYPE_F16, 1536, 1536, n, 16, 1, 2.0f));
    }
    for (int64_t n : {1, 128}) {
        test_cases.emplace_back(new test_lora_fusion(1, GGML_TYPE_Q4_0, GGML_TYPE_F16, 1536, 1536, n, 16, 1, 1.5f, true, 0, false, 7));
        test_cases.emplace_back(new test_lora_fusion(2, GGML_TYPE_Q4_0, GGML_TYPE_F16, 1536, 6144, n, 16, 1, 1.5f, true, 1, false));
    }

    // Ranks up to the limit the fusion takes (256)
    for (int64_t r : {128, 256}) {
        for (int64_t n : {1, 128}) {
            test_cases.emplace_back(new test_lora_fusion(0, GGML_TYPE_Q4_0, GGML_TYPE_F16, 1536, 1536, n, r, 1, 1.5f));
        }
    }

    // 3 and 4 stacked adapters on one matmul (4 is the limit)
    for (int n_lora : {3, 4}) {
        for (int64_t n : {1, 128}) {
            test_cases.emplace_back(new test_lora_fusion(0, GGML_TYPE_Q4_0, GGML_TYPE_F16, 256, 256, n, 16, n_lora, 1.5f));
        }
    }

    // Other repacked base weight types
    for (ggml_type type_w : {GGML_TYPE_Q5_0, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ4_NL, GGML_TYPE_BF16}) {
        for (int64_t n : {1, 128}) {
            test_cases.emplace_back(new test_lora_fusion(0, type_w, GGML_TYPE_F16, 256, 256, n, 16, 1, 1.5f));
        }
    }

    // matmul + residual (fusable into the HMX store) and matvec + logit softcap (fusable into the
    // repacked matvec)
    for (ggml_type type : {GGML_TYPE_Q4_0, GGML_TYPE_F16, GGML_TYPE_Q6_K}) {
        for (int64_t n : {1, 5, 70, 512}) {
            test_cases.emplace_back(new test_mul_mat_add_residual(type, 512, 1056, n, false));
        }
        test_cases.emplace_back(new test_mul_mat_add_residual(type, 1024, 2048, 256, true));
    }
    for (ggml_type type : {GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q6_K}) {
        for (int n_post : {1, 2, 3}) {
            test_cases.emplace_back(new test_mul_mat_softcap(type, 512, 1056, n_post));
        }
        test_cases.emplace_back(new test_mul_mat_softcap(type, 1536, 32768, 3));
    }

    for (int64_t rows : {1, 7, 512}) {
        test_cases.emplace_back(new test_rms_norm_add_scale(1536, rows, true));
    }
    test_cases.emplace_back(new test_rms_norm_add_scale(2048, 33, false));

    for (int mode : {GGML_ROPE_TYPE_NEOX, GGML_ROPE_TYPE_NORMAL}) {
        for (int64_t nt : {1, 7, 64}) {
            test_cases.emplace_back(new test_rms_norm_rope(256, 8, nt, mode, false));
            test_cases.emplace_back(new test_rms_norm_rope(128, 16, nt, mode, false));
        }
        test_cases.emplace_back(new test_rms_norm_rope(256, 1, 33, mode, false));
        test_cases.emplace_back(new test_rms_norm_rope(512, 8, 7, mode, true));
    }
    test_cases.emplace_back(new test_rms_norm_rope(128, 16, 512, GGML_ROPE_TYPE_NEOX, false));
    test_cases.emplace_back(new test_rms_norm_rope(128, 4, 512, GGML_ROPE_TYPE_NEOX, false));
}

void add_hexagon_perf_cases_fusion(test_cases_t & test_cases) {
    GGML_UNUSED(test_cases);
}
