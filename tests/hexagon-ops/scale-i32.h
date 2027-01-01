#pragma once

// F32 SCALE of integers followed by a cast to I32, as llama.cpp computes the rollback slots of the
// recurrent state: a result just below an integer is truncated to the one before.
struct test_scale_i32 : public test_case {
    const int64_t n, rows;
    const float scale, bias;
    test_scale_i32(int64_t n, int64_t rows, float scale, float bias) : n(n), rows(rows), scale(scale), bias(bias) {}
    std::string op_desc(ggml_tensor *) override { return "SCALE_I32"; }
    std::string vars() override { return VARS_TO_STR4(n, rows, scale, bias); }
    double max_nmse_err() override { return 0.0; }
    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, rows);
        ggml_set_name(a, "a");
        return ggml_cast(ctx, ggml_scale_bias(ctx, a, scale, bias), GGML_TYPE_I32);
    }
    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "a") == 0) {
                std::vector<float> data(ggml_nelements(t));
                for (size_t i = 0; i < data.size(); ++i) { data[i] = (float) i; }
                ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(float));
            } else {
                init_tensor_uniform(t, 1.0f, 1.0f);
            }
        }
    }
};
