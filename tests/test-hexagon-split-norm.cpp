// A callback ends a graph view after the first projection. The remaining
// projections must still see the scaled RMS norm shared across that boundary.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "hexagon-split-profile.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {
struct boundary {
    const ggml_tensor * after;
    int visits = 0;
};

static bool split_after(ggml_tensor * t, bool ask, void * data) {
    auto & b = *static_cast<boundary *>(data);
    if (ask) {
        return t == b.after;
    }
    ++b.visits;
    return true;
}

static bool check(ggml_backend_t htp, ggml_backend_t cpu, ggml_type type, int count, int split,
                  bool nested, profile_capture & cap, bool check_fusion, int fusion, bool plan_only) {
    constexpr int k = 256, m = 512, n = 70;
    ggml_init_params ip = { 32 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * cw = ggml_init(ip);
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * gain = ggml_new_tensor_1d(cw, GGML_TYPE_F32, k);
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
    ggml_tensor * shared = ggml_mul(ctx, ggml_rms_norm(ctx, x, 1e-6f), gain);
    ggml_set_name(shared, "shared_norm");
    if (nested) {
        // The two projections have different input tensors, but both
        // reshape the same view of the gated normalization result.
        shared = ggml_reshape_3d(ctx, ggml_swiglu_split(ctx, x, shared), k / 2, 2, n);
    }
    ggml_cgraph * graph = ggml_new_graph(ctx);
    std::vector<ggml_tensor *> weights(count), outputs(count);
    for (int i = 0; i < count; ++i) {
        weights[i] = ggml_new_tensor_2d(cw, type, k, m);
        auto * act = nested ? ggml_reshape_2d(ctx, shared, k, n) : shared;
        outputs[i] = ggml_mul_mat(ctx, weights[i], act);
        ggml_set_output(outputs[i]);
        ggml_build_forward_expand(graph, outputs[i]);
    }

    ggml_backend_buffer_t bw = ggml_backend_alloc_ctx_tensors(cw, htp);
    ggml_backend_buffer_set_usage(bw, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_buffer_t ba = ggml_backend_alloc_ctx_tensors(ctx, htp);
    ggml_backend_buffer_clear(ba, 0);
    std::vector<float> a(k*n, 1.0f), g(k, 2.0f), w(k*m, 1.0f/k);
    ggml_backend_tensor_set(x, a.data(), 0, ggml_nbytes(x));
    ggml_backend_tensor_set(gain, g.data(), 0, ggml_nbytes(gain));
    std::vector<uint8_t> data(ggml_nbytes(weights[0]));
    ggml_quantize_chunk(type, w.data(), data.data(), 0, m, k, nullptr);
    for (auto * t : weights) {
        ggml_backend_tensor_set(t, data.data(), 0, data.size());
    }

    ggml_backend_t devices[] = { htp, cpu };
    ggml_backend_sched_t sched = ggml_backend_sched_new(devices, nullptr, 2, GGML_DEFAULT_GRAPH_SIZE, false, false);
    boundary b = { split ? outputs[split - 1] : nullptr };
    if (split) {
        ggml_backend_sched_set_eval_callback(sched, split_after, &b);
    }
    cap.clear();
    bool ok = ggml_backend_sched_alloc_graph(sched, graph);
    for (auto * t : outputs) {
        ok = ok && ggml_backend_sched_get_tensor_backend(sched, t) == htp;
    }
    ok = ok && ggml_backend_sched_graph_compute(sched, graph) == GGML_STATUS_SUCCESS;
    ggml_backend_sched_synchronize(sched);
    bool fusion_ok = true;
    if (ok && check_fusion) {
        const bool norm = split_enabled(fusion, HTP_FUSE_RMS_NORM_MUL);
        const bool glu = nested && norm && split_enabled(fusion, HTP_FUSE_RMS_NORM_MUL_GLU);
        const bool mm = norm && (!nested || glu) && split_enabled(fusion, HTP_FUSE_RMS_NORM_MUL_MM);
        const bool nx = !nested && count > 1 && (split == 0 || split == count) &&
                        split_enabled(fusion, HTP_FUSE_MUL_MAT_NX);
        if (mm && count == 1) {
            fusion_ok = cap.has(nested ? "MUL_MAT+RMS_NORM+MUL+SWIGLU" : "MUL_MAT+RMS_NORM+MUL");
        } else if (nx && mm) {
            fusion_ok = cap.has("MUL_MAT_NX") && !cap.has("RMS_NORM+MUL");
        } else {
            const char * expected = !norm ? "RMS_NORM" : glu ? "RMS_NORM+MUL+SWIGLU" : "RMS_NORM+MUL";
            fusion_ok = cap.has(expected) && cap.has(nx ? "MUL_MAT_NX" : "MUL_MAT") &&
                        !cap.has("MUL_MAT+RMS_NORM+MUL") && !cap.has("MUL_MAT+RMS_NORM+MUL+SWIGLU");
        }
        // Three projections can produce NX and a standalone MUL_MAT together.
        if (!split_enabled(fusion, HTP_FUSE_MUL_MAT_NX) && cap.has("MUL_MAT_NX")) {
            fusion_ok = false;
        }
        if (!fusion_ok) {
            std::fprintf(stderr, "FUSION_MISMATCH type=%s projections=%d split=%d nested=%d opfusion=%d ops=[%s]\n",
                         ggml_type_name(type), count, split, nested, fusion, cap.summary().c_str());
        }
    }
    std::vector<float> y(m*n);
    int wrong = 0;
    if (ok && !plan_only) {
        // Each row projects 2 (optionally gated by SiLU(1)) onto weights summing to 1.
        const float expected = nested ? 2.0f / (1.0f + std::exp(-1.0f)) : 2.0f;
        for (auto * t : outputs) {
            ggml_backend_tensor_get(t, y.data(), 0, ggml_nbytes(t));
            for (float f : y) {
                wrong += !std::isfinite(f) || std::fabs(f - expected) > 0.05f;
            }
        }
    }
    printf("type=%s projections=%d split=%d nested=%d computed=%d callbacks=%d fusion=%d wrong=%d\n",
           ggml_type_name(type), count, split, nested, ok, b.visits, fusion_ok, wrong);
    ggml_backend_sched_free(sched);
    ggml_backend_buffer_free(ba);
    ggml_backend_buffer_free(bw);
    ggml_free(ctx);
    ggml_free(cw);
    return ok && b.visits == (split != 0) && fusion_ok && wrong == 0;
}
} // namespace

int main(int argc, char ** argv) {
    const char * dev_name = "HTP0";
    bool plan_only = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--plan-only") == 0) {
            plan_only = true;
        } else {
            dev_name = argv[i];
        }
    }
    const bool check_fusion = configure_split_profile(plan_only);
    const int fusion = split_fusion_mask();

    ggml_backend_load_all();
    profile_capture cap;
    if (check_fusion) {
        ggml_log_get(&cap.prev, &cap.prev_data);
        ggml_log_set(profile_capture::callback, &cap);
    }
    ggml_backend_t htp = ggml_backend_init_by_name(dev_name, nullptr);
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    int rc = 77;
    if (htp && cpu) {
        rc = 0;
        for (auto type : { GGML_TYPE_F16, GGML_TYPE_Q8_0 }) {
            for (int count : { 1, 2, 3 }) {
                for (int split = 0; split <= count; ++split) {
                    if (!check(htp, cpu, type, count, split, false, cap, check_fusion, fusion, plan_only)) {
                        rc = 1;
                    }
                    if (count <= 2 && !check(htp, cpu, type, count, split, true, cap, check_fusion, fusion, plan_only)) {
                        rc = 1;
                    }
                }
            }
        }
    }
    if (check_fusion) {
        ggml_log_set(cap.prev, cap.prev_data);
    }
    if (htp) ggml_backend_free(htp);
    if (cpu) ggml_backend_free(cpu);
    return rc;
}
