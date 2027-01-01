// A shared value can have a reader after an evaluation callback, outside
// the current graph view. Check the later reader as well as the fused op.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "hexagon-split-profile.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <string>
#include <vector>

namespace {
enum class path { concat, tail, shared_tail, qk, gather, state, private_tail, private_qk, qk_v_view, qk_v_split_2stage };

struct run_opts {
    profile_capture * cap = nullptr;
    bool check_fusion = false;
    int fusion = 1;
    bool plan_only = false;
};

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

static ggml_backend_sched_t make_scheduler(ggml_backend_t htp, ggml_backend_t cpu, bool split, boundary & b) {
    ggml_backend_t backends[] = {htp, cpu};
    auto sched = ggml_backend_sched_new(backends, nullptr, 2, GGML_DEFAULT_GRAPH_SIZE, false, false);
    if (split) {
        ggml_backend_sched_set_eval_callback(sched, split_after, &b);
    }
    return sched;
}

static bool run(ggml_backend_sched_t sched, ggml_backend_t htp, ggml_cgraph * graph,
                std::initializer_list<ggml_tensor *> tensors) {
    if (!ggml_backend_sched_alloc_graph(sched, graph)) return false;
    for (auto * t : tensors) {
        if (t && ggml_backend_sched_get_tensor_backend(sched, t) != htp) return false;
    }
    const bool ok = ggml_backend_sched_graph_compute(sched, graph) == GGML_STATUS_SUCCESS;
    ggml_backend_sched_synchronize(sched);
    return ok;
}

// The normalized activation and QKV projection occupy adjacent allocations.
// Freeing both before SSM_CONV can put the result part way into the QKV input.
// Use a real scheduler allocation here, including the other live projections.
static bool check_ssm_alloc(ggml_backend_t htp, ggml_backend_t cpu, const run_opts & opts, int tokens,
                            ggml_backend_sched_t reuse = nullptr, int seqs = 1, bool reserve = false) {
    constexpr int width = 1024, channels = 6144;
    ggml_init_params ip = { 48 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    auto * cw = ggml_init(ip);
    auto * ctx = ggml_init(ip);
    auto * x = ggml_new_tensor_2d(cw, GGML_TYPE_F32, width, tokens);
    auto * state = ggml_new_tensor_3d(cw, GGML_TYPE_F32, 3, channels, seqs);
    auto * kernel = ggml_new_tensor_2d(cw, GGML_TYPE_F32, 4, channels);
    auto * norm = ggml_rms_norm(ctx, x, 1e-6f);
    auto projection = [&](int rows) {
        return ggml_mul_mat(ctx, ggml_new_tensor_2d(cw, GGML_TYPE_Q4_0, width, rows), norm);
    };
    auto * qkv = projection(channels);
    auto * alpha = projection(16);
    auto * beta = projection(16);
    auto * gate = projection(2048);
    auto * qkv3 = ggml_reshape_3d(ctx, qkv, channels, tokens / seqs, seqs);
    auto * cat = ggml_concat(ctx, state, ggml_transpose(ctx, qkv3), 0);
    auto * conv = ggml_ssm_conv(ctx, cat, kernel);
    auto * graph = ggml_new_graph(ctx);
    for (auto * out : {conv, alpha, beta, gate}) {
        ggml_set_output(out);
        ggml_build_forward_expand(graph, out);
    }
    auto * weights = ggml_backend_alloc_ctx_tensors(cw, htp);
    GGML_ASSERT(weights);
    ggml_backend_buffer_set_usage(weights, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_buffer_clear(weights, 0);
    if (reuse) {
        const bool ok = reserve ? ggml_backend_sched_reserve(reuse, graph) :
            ggml_backend_sched_alloc_graph(reuse, graph) && ggml_backend_sched_get_tensor_backend(reuse, conv) == htp;
        ggml_backend_sched_reset(reuse);
        ggml_backend_buffer_free(weights);
        ggml_free(ctx);
        ggml_free(cw);
        return ok;
    }
    boundary b {conv};
    auto sched = make_scheduler(htp, cpu, false, b);
    opts.cap->clear();
    const bool ok = run(sched, htp, graph, {norm, qkv, alpha, beta, gate, cat, conv});
    const bool fused = opts.cap->has("SSM_CONV+CONCAT");
    const bool pass = ok && opts.cap->has("MUL_MAT_NX") &&
                      (split_enabled(opts.fusion, HTP_FUSE_CONCAT_SSM_CONV) ? fused :
                       (!fused && opts.cap->has("CONCAT") && opts.cap->has("SSM_CONV")));
    if (!pass) {
        std::fprintf(stderr, "SSM allocation failed: computed=%d ops=[%s]\n", ok, opts.cap->summary().c_str());
    }
    ggml_backend_sched_free(sched);
    ggml_backend_buffer_free(weights);
    ggml_free(ctx);
    ggml_free(cw);
    return pass;
}

// Keep total token count fixed. Switching slots alone should not force a sync and re-reserve.
static bool check_ssm_slots(ggml_backend_t htp, ggml_backend_t cpu, const run_opts & opts) {
    boundary b {nullptr};
    auto sched = make_scheduler(htp, cpu, false, b);
    bool ok = check_ssm_alloc(htp, cpu, opts, 512, sched, 2, true);
    unsigned replans = 0;
    ggml_backend_sched_set_realloc_callback(sched, [](ggml_backend_sched_t, ggml_cgraph *, bool, bool, void * data) {
        ++*static_cast<unsigned *>(data);
    }, &replans);
    for (int seqs : {2, 1, 2, 1}) {
        ok = ok && check_ssm_alloc(htp, cpu, opts, 512, sched, seqs);
    }
    ggml_backend_sched_free(sched);
    if (!ok || replans) {
        std::fprintf(stderr, "SSM slot switch: allocated=%d replans=%u\n", ok, replans);
    }
    return ok && !replans;
}

#ifdef GGML_HEXAGON_STUB
// Exercise selection, lowering and fusion on the v73 STUB. Four expert ids
// per token give the same number of rows as the dense case.
static bool check_mm_budget(ggml_backend_t htp, ggml_backend_t cpu, const run_opts & opts,
                            bool expert, int rows, int count, int width, const char * expected,
                            ggml_type type = GGML_TYPE_F8_E4M3) {
    ggml_init_params ip = { 32 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    auto * cw = ggml_init(ip);
    auto * ctx = ggml_init(ip);
    auto * graph = ggml_new_graph(ctx);
    auto * x = expert ? ggml_new_tensor_3d(cw, GGML_TYPE_F32, 256, 1, rows / 4) :
                        ggml_new_tensor_2d(cw, GGML_TYPE_F32, 256, rows);
    auto * ids = expert ? ggml_new_tensor_2d(cw, GGML_TYPE_I32, 4, rows / 4) : nullptr;
    ggml_tensor * outputs[3] = {};
    for (int i = 0; i < count; ++i) {
        auto * w = ggml_new_tensor_3d(cw, type, 256, width, expert ? 4 : 1);
        auto * scale = type == GGML_TYPE_F8_E4M3 ? ggml_new_tensor_1d(cw, GGML_TYPE_F32, expert ? 4 : 1) : nullptr;
        outputs[i] = expert ? ggml_mul_mat_id_ext(ctx, w, x, ids, scale, nullptr) :
                              ggml_mul_mat_ext(ctx, w, x, scale, nullptr);
        ggml_set_output(outputs[i]);
        ggml_build_forward_expand(graph, outputs[i]);
    }
    auto * weights = ggml_backend_alloc_ctx_tensors(cw, htp);
    GGML_ASSERT(weights);
    ggml_backend_buffer_set_usage(weights, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_buffer_clear(weights, 0);
    boundary b {nullptr};
    auto sched = make_scheduler(htp, cpu, false, b);
    opts.cap->clear();
    const bool ok = run(sched, htp, graph, {outputs[0], outputs[1], outputs[2]});
    const auto ops = opts.cap->summary();
    const bool pass = ok && ops == expected;
    if (!pass) {
        std::fprintf(stderr, "NX budget: expert=%d rows=%d count=%d width=%d computed=%d ops=[%s] expected=[%s]\n",
                     expert, rows, count, width, ok, ops.c_str(), expected);
    }
    ggml_backend_sched_free(sched);
    ggml_backend_buffer_free(weights);
    ggml_free(ctx);
    ggml_free(cw);
    return pass;
}

static bool check_mm_budgets(ggml_backend_t htp, ggml_backend_t cpu, const run_opts & opts) {
    const char * limit = std::getenv("GGML_HEXAGON_OP_BUDGET_MS");
    const char * mode = std::getenv("GGML_HEXAGON_MM_SELECT");
    if (!opts.cap || !limit || !mode) return false;
    const bool enabled = std::atoi(limit) > 0;
    if (std::atoi(mode) == 3) {
        // At this width only the expert case falls back to HVX (2 x 19.18 ms).
        return check_mm_budget(htp, cpu, opts, true, 256, 2, 5121, "MUL_MAT_ID,MUL_MAT_ID") &&
               check_mm_budget(htp, cpu, opts, true, 256, 2, 5120, "MUL_MAT_ID_NX") &&
               check_mm_budget(htp, cpu, opts, false, 256, 2, 5121, "MUL_MAT_NX");
    }
    bool ok = true;
    for (bool id : {false, true}) {
        const char * nx = id ? "MUL_MAT_ID_NX" : "MUL_MAT_NX";
        const char * pair = id ? "MUL_MAT_ID,MUL_MAT_ID" : "MUL_MAT,MUL_MAT";
        const char * tail = id ? "MUL_MAT_ID_NX,MUL_MAT_ID" : "MUL_MAT_NX,MUL_MAT";
        // HVX only. At 9.59 ms each the third weight would cross 25 ms.
        ok &= check_mm_budget(htp, cpu, opts, id, 128, 2, 5121, nx);
        ok &= check_mm_budget(htp, cpu, opts, id, 128, 3, 5121, enabled ? tail : nx);
        ok &= check_mm_budget(htp, cpu, opts, id, 256, 2, 5121, enabled ? pair : nx);
        // No scale storage growth, so the third weight reuses the solved kernel.
        ok &= check_mm_budget(htp, cpu, opts, id, 288, 3, 5120, enabled ? tail : nx, GGML_TYPE_Q4_0);
    }
    return ok;
}
#endif

static void fill(ggml_tensor * t, float value) {
    std::vector<float> x(ggml_nelements(t), value);
    ggml_backend_tensor_set(t, x.data(), 0, ggml_nbytes(t));
}

template<class Expected>
static int mismatches(ggml_tensor * t, Expected expected) {
    std::vector<float> x(ggml_nelements(t));
    ggml_backend_tensor_get(t, x.data(), 0, ggml_nbytes(t));
    int count = 0;
    for (size_t i = 0; i < x.size(); ++i) {
        count += !std::isfinite(x[i]) || std::fabs(x[i] - expected(i)) > 1e-4f;
    }
    return count;
}

// A same-layout view can hide a second reader even without a scheduler split.
// Leave the producer's storage poisoned so a skipped store is visible.
static bool check_view(ggml_backend_t htp, ggml_backend_t cpu, bool mm, bool split, int reader, const run_opts & opts) {
    constexpr int k = 256, n = 64;
    ggml_init_params ip = { 32 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    auto * cw = ggml_init(ip);
    auto * ctx = ggml_init(ip);
    auto * w = ggml_new_tensor_2d(cw, GGML_TYPE_F16, k, k);
    auto * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
    auto * gain = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, k);
    auto * y = mm ? ggml_mul_mat(ctx, w, x) : ggml_rms_norm(ctx, x, 1e-6f);
    auto * middle = ggml_reshape_3d(ctx, y, k / 2, 2, n);
    auto * view = ggml_view_2d(ctx, middle, k, n, y->nb[1], 0);
    auto * first = mm ? ggml_add(ctx, view, gain) : ggml_mul(ctx, view, gain);
    auto * graph = ggml_new_graph(ctx);
    if (reader == 3) {
        ggml_set_output(view);
    }
    ggml_set_output(first);
    ggml_build_forward_expand(graph, first);
    ggml_tensor * late = nullptr;
    if (reader == 1 || reader == 2) {
        late = ggml_scale(ctx, reader == 1 ? view : middle, 2.0f);
        ggml_set_output(late);
        ggml_build_forward_expand(graph, late);
    }

    auto * bw = ggml_backend_alloc_ctx_tensors(cw, htp);
    ggml_backend_buffer_set_usage(bw, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    auto * buf = ggml_backend_alloc_ctx_tensors(ctx, htp);
    std::vector<ggml_fp16_t> weights(k * k, ggml_fp32_to_fp16(1.0f / k));
    ggml_backend_tensor_set(w, weights.data(), 0, ggml_nbytes(w));
    fill(x, 1.0f);
    fill(gain, 2.0f);
    fill(y, -3.0f);
    boundary b {first};
    auto sched = make_scheduler(htp, cpu, split, b);
    std::fprintf(stderr, "CASE_BEGIN view mm=%d reader=%d split=%d\n", mm, reader, split);
    std::fflush(stderr);
    if (opts.cap) opts.cap->clear();
    const bool ok = run(sched, htp, graph, {y, first, late});
    std::fprintf(stderr, "CASE_END view mm=%d reader=%d split=%d\n", mm, reader, split);
    std::fflush(stderr);
    bool fusion_ok = true;
    if (ok && opts.check_fusion && opts.cap) {
        if (!split_enabled(opts.fusion, mm ? HTP_FUSE_MUL_MAT_ADD : HTP_FUSE_RMS_NORM_MUL) || reader != 0) {
            fusion_ok = opts.cap->has_unfused(mm ? "MUL_MAT" : "RMS_NORM");
        } else {
            fusion_ok = opts.cap->has(mm ? "MUL_MAT+ADD" : "RMS_NORM+MUL");
        }
        if (!fusion_ok) {
            std::fprintf(stderr, "FUSION_MISMATCH view mm=%d reader=%d split=%d opfusion=%d ops=[%s]\n",
                         mm, reader, split, opts.fusion, opts.cap->summary().c_str());
        }
    }
    int wrong = !ok ? -1 : opts.plan_only ? 0 : mismatches(first, [mm](size_t) { return mm ? 3.0f : 2.0f; });
    if (ok && !opts.plan_only && late) {
        wrong += mismatches(late, [](size_t) { return 2.0f; });
    }
    if (ok && !opts.plan_only && reader == 3) {
        wrong += mismatches(view, [](size_t) { return 1.0f; });
    }
    std::printf("view mm=%d reader=%d split=%d computed=%d callbacks=%d fusion=%d wrong=%d\n",
                mm, reader, split, ok, b.visits, fusion_ok, wrong);
    std::fflush(stdout);
    ggml_backend_sched_free(sched);
    ggml_backend_buffer_free(buf);
    ggml_backend_buffer_free(bw);
    ggml_free(ctx);
    ggml_free(cw);
    return ok && b.visits == int(split) && fusion_ok && wrong == 0;
}

// After CONCAT the allocator can give x's slot to mid. Moving mid ahead
// of x would overwrite it before the final scale in the next graph view.
enum class move_path { direct, copied, shared };

static bool check_move(ggml_backend_t htp, ggml_backend_t cpu, bool split, bool fixed, move_path path, const run_opts & opts) {
    if (path != move_path::direct && path != move_path::copied && path != move_path::shared) {
        std::printf("move=%d fixed=%d reused=0 split=%d computed=0 callbacks=0 wrong=-1\n",
                    int(path), fixed, split);
        std::fflush(stdout);
        return false;
    }
    constexpr int d = 512, n = 64;
    ggml_init_params ip = { 32 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    auto * ci = ggml_init(ip);
    auto * ctx = ggml_init(ip);
    auto * raw = ggml_new_tensor_3d(ci, GGML_TYPE_F32, d, n, 1);
    auto * other = ggml_dup_tensor(ci, raw);
    auto * cell = ggml_dup_tensor(ci, raw);
    auto * state = ggml_new_tensor_3d(ci, GGML_TYPE_F32, 3, d, 1);
    auto * w = ggml_new_tensor_2d(ci, GGML_TYPE_F32, 4, d);
    auto * buf = ggml_backend_alloc_ctx_tensors(ci, htp);
    ggml_tensor * const init[] = {raw, other, state, w};
    for (size_t ii = 0; ii < sizeof(init) / sizeof(init[0]); ++ii) {
        fill(init[ii], 1.0f);
    }
    fill(cell, -3.0f);
    auto * x = ggml_scale(ctx, raw, 2.0f);
    auto * cat = ggml_concat(ctx, state, ggml_transpose(ctx, x), 0);
    auto * mid = ggml_scale(ctx, other, 3.0f);
    auto * conv = ggml_ssm_conv(ctx, cat, w);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, cat);
    ggml_build_forward_expand(graph, mid);
    // A view consumed entirely by the copy can move. If it has another
    // reader after the split, the original value must remain available.
    auto * src = mid;
    if (path != move_path::direct) {
        auto * view = ggml_reshape_2d(ctx, mid, d, n);
        ggml_build_forward_expand(graph, ggml_cpy(ctx, view, cell));
        src = path == move_path::copied ? cell : view;
    }
    auto * late = ggml_scale(ctx, src, 2.0f);
    ggml_set_output(conv);
    ggml_set_output(late);
    ggml_build_forward_expand(graph, conv);
    ggml_build_forward_expand(graph, late);
    auto * scratch = fixed ? ggml_backend_alloc_ctx_tensors(ctx, htp) : nullptr;
    boundary b {conv};
    auto sched = make_scheduler(htp, cpu, split, b);
    std::fprintf(stderr, "CASE_BEGIN move=%d fixed=%d split=%d\n", int(path), fixed, split);
    std::fflush(stderr);
    if (opts.cap) opts.cap->clear();
    const bool ok = run(sched, htp, graph, {x, cat, mid, conv, late});
    const bool reused = mid->data == x->data;
    std::fprintf(stderr, "CASE_END move=%d fixed=%d reused=%d split=%d\n", int(path), fixed, reused, split);
    std::fflush(stderr);
    bool fusion_ok = true;
    if (ok && opts.check_fusion && opts.cap) {
        const bool expect_fuse = split_enabled(opts.fusion, HTP_FUSE_CONCAT_SSM_CONV) && (fixed || path == move_path::copied);
        fusion_ok = expect_fuse ? opts.cap->has("SSM_CONV+CONCAT") : opts.cap->has_unfused("SSM_CONV");
        if (!fusion_ok) {
            std::fprintf(stderr, "FUSION_MISMATCH move=%d fixed=%d reused=%d split=%d opfusion=%d ops=[%s]\n",
                         int(path), fixed, reused, split, opts.fusion, opts.cap->summary().c_str());
        }
    }
    int wrong = !ok ? -1 : opts.plan_only ? 0 : mismatches(conv, [](size_t i) { return 5 + std::min<size_t>(3, i / d); });
    if (ok && !opts.plan_only) {
        wrong += mismatches(late, [](size_t) { return 6.0f; });
        if (path != move_path::direct) {
            wrong += mismatches(cell, [](size_t) { return 3.0f; });
        }
    }
    std::printf("move=%d fixed=%d reused=%d split=%d computed=%d callbacks=%d fusion=%d wrong=%d\n",
                int(path), fixed, reused, split, ok, b.visits, fusion_ok, wrong);
    std::fflush(stdout);
    ggml_backend_sched_free(sched);
    if (scratch) ggml_backend_buffer_free(scratch);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_free(ci);
    return ok && reused != fixed && b.visits == int(split) && fusion_ok && wrong == 0;
}

static bool check(ggml_backend_t htp, ggml_backend_t cpu, path test, bool split, bool mark, const run_opts & opts) {
    constexpr int dims = 512, tokens = 64, history = 3;
    constexpr int hd = 64, heads = 4;
    const bool gdn = test == path::gather || test == path::state;
    auto * ctx = ggml_init({64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
    auto * graph = ggml_new_graph(ctx);
    ggml_tensor * shared;
    ggml_tensor * result;
    ggml_tensor * late;
    ggml_tensor * other = nullptr;
    ggml_tensor * input;
    ggml_tensor * state = nullptr;
    ggml_tensor * weight = nullptr;
    ggml_tensor * copy = nullptr;
    ggml_tensor * pre_v = nullptr;
    if (gdn) {
        input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hd * hd * heads, 2);
        auto * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
        shared = ggml_get_rows(ctx, input, ids);
        auto * view = ggml_reshape_4d(ctx, shared, hd, hd, heads, 1);
        auto * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hd, heads, 1);
        auto * k = ggml_dup_tensor(ctx, q);
        auto * v = ggml_dup_tensor(ctx, q);
        auto * g = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, heads, 1);
        auto * beta = ggml_dup_tensor(ctx, g);
        result = ggml_gated_delta_net_ext(ctx, q, k, v, g, beta, view, nullptr, nullptr, nullptr, nullptr, false);
        late = ggml_scale(ctx, test == path::state ? view : shared, 2.0f);
    } else {
        state = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, history, dims, 1);
        input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, dims, tokens, 1);
        weight = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, history + 1, dims);
        shared = ggml_concat(ctx, state, ggml_transpose(ctx, input), 0);
        result = ggml_ssm_conv(ctx, shared, weight);
        if (test == path::qk || test == path::private_qk ||
            test == path::qk_v_view || test == path::qk_v_split_2stage) {
            shared = result;
            auto norm = [&](size_t offset) {
                auto * view = ggml_view_3d(ctx, shared, hd, 2, tokens, hd * sizeof(float), shared->nb[1], offset);
                return ggml_rms_norm(ctx, view, 1e-6f);
            };
            other = norm(0);
            result = norm(2 * hd * sizeof(float));
            ggml_set_output(other);
            ggml_build_forward_expand(graph, other);
            if (test == path::qk_v_view || test == path::qk_v_split_2stage) {
                auto * v_view = ggml_view_2d(ctx, shared, dims - 4 * hd, tokens, shared->nb[1], 4 * hd * sizeof(float));
                pre_v = ggml_scale(ctx, v_view, 1.0f);
                ggml_set_output(pre_v);
                ggml_build_forward_expand(graph, pre_v);
                if (test == path::qk_v_split_2stage) {
                    // Two-stage view derived from v_view: starts at token 0's V [256..512)
                    // and crosses into token 1's Q/K [0..256), which fused L2 norm omits.
                    auto * cross = ggml_view_1d(ctx, v_view, dims, 0);
                    late = ggml_scale(ctx, cross, 2.0f);
                } else {
                    late = ggml_scale(ctx, pre_v, 2.0f);
                }
            } else {
                late = ggml_scale(ctx, test == path::private_qk ? result : shared, 2.0f);
            }
        } else if (test == path::concat) {
            late = ggml_scale(ctx, shared, 2.0f);
        } else {
            auto * dst = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, history * dims, 1);
            auto * tail = ggml_view_2d(ctx, shared, history, dims, shared->nb[1], tokens * sizeof(float));
            copy = ggml_cpy(ctx, tail, dst);
            late = test == path::tail ? copy : ggml_scale(ctx, test == path::private_tail ? dst : tail, 2.0f);
        }
    }

    if (mark) {
        ggml_set_output(shared);
    }
    ggml_set_output(result);
    ggml_set_output(late);
    ggml_build_forward_expand(graph, result);
    const bool separate_copy = test == path::shared_tail || test == path::private_tail;
    if (separate_copy) {
        ggml_build_forward_expand(graph, copy);
    }
    ggml_build_forward_expand(graph, late);
    auto buf = ggml_backend_alloc_ctx_tensors(ctx, htp);
    GGML_ASSERT(buf);
    ggml_backend_buffer_clear(buf, 0);
    fill(input, 2.0f);
    if (!gdn) {
        fill(state, 1.0f);
        fill(weight, 1.0f);
    }
    fill(shared, -3.0f);
    // After the K norm, so that both norms and the V view are in the first segment and the
    // fusion has to decide on the readers it cannot see.
    boundary b {separate_copy ? copy : result};
    auto sched = make_scheduler(htp, cpu, split, b);
    std::fprintf(stderr, "CASE_BEGIN path=%d split=%d mark=%d\n", int(test), split, mark);
    std::fflush(stderr);
    if (opts.cap) opts.cap->clear();
    const bool ok = run(sched, htp, graph, {shared, result, pre_v, late});
    std::fprintf(stderr, "CASE_END path=%d split=%d mark=%d\n", int(test), split, mark);
    std::fflush(stderr);
    bool fusion_ok = true;
    if (ok && opts.check_fusion && opts.cap) {
        const char * unfused_op = test == path::gather || test == path::state ? "GATED_DELTA_NET" : "SSM_CONV";
        if (!split_enabled(opts.fusion, HTP_FUSE_CONCAT_SSM_CONV)) {
            fusion_ok = opts.cap->has_unfused(unfused_op);
        } else {
            switch (test) {
                case path::concat:
                case path::tail:
                case path::shared_tail:
                case path::gather:
                case path::state:
                    fusion_ok = opts.cap->has_unfused(unfused_op);
                    break;
                case path::private_tail:
                    fusion_ok = mark ? opts.cap->has_unfused("SSM_CONV") : opts.cap->has("SSM_CONV+CONCAT+CPY");
                    break;
                case path::qk:
                case path::qk_v_split_2stage:
                    fusion_ok = opts.cap->has("SSM_CONV+CONCAT") && !opts.cap->has("SSM_CONV+CONCAT+RMS_NORM+RMS_NORM");
                    break;
                case path::private_qk:
                case path::qk_v_view:
                    fusion_ok = mark || !split_enabled(opts.fusion, HTP_FUSE_SSM_CONV_L2_NORM)
                        ? (opts.cap->has("SSM_CONV+CONCAT") && !opts.cap->has("SSM_CONV+CONCAT+RMS_NORM+RMS_NORM"))
                        : opts.cap->has("SSM_CONV+CONCAT+RMS_NORM+RMS_NORM");
                    break;
            }
        }
        if (!fusion_ok) {
            std::fprintf(stderr, "FUSION_MISMATCH path=%d split=%d mark=%d opfusion=%d ops=[%s]\n",
                         int(test), split, mark, opts.fusion, opts.cap->summary().c_str());
        }
    }
    int wrong = 0;
    if (ok && !opts.plan_only) {
        auto conv = [](size_t i) { return 5.0f + std::min<int>(3, i / dims); };
        auto joined = [](size_t i) { return i % (history + tokens) < history ? 1.0f : 2.0f; };
        if (gdn) {
            wrong += mismatches(result, [](size_t i) { return i < hd * heads ? 0.0f : 2.0f; });
        } else if (other) {
            ggml_tensor * const outs[] = {other, result};
            for (size_t oi = 0; oi < 2; ++oi) {
                wrong += mismatches(outs[oi], [](size_t) { return 1.0f; });
            }
        } else {
            wrong += mismatches(result, conv);
        }
        if (copy) {
            wrong += mismatches(copy, [](size_t) { return 2.0f; });
        }
        if (pre_v) {
            const size_t v_w = (size_t) (dims - 4 * hd);
            wrong += mismatches(pre_v, [&](size_t i) { return conv((i / v_w) * dims + 4 * hd + (i % v_w)); });
        }
        if (copy != late) {
            wrong += mismatches(late, [&](size_t i) {
                if (test == path::qk) return 2 * conv(i);
                if (test == path::qk_v_view) {
                    const size_t v_w = (size_t) (dims - 4 * hd);
                    return 2 * conv((i / v_w) * dims + 4 * hd + (i % v_w));
                }
                if (test == path::qk_v_split_2stage) return 2 * conv(4 * hd + i);
                if (test == path::private_qk) return 2.0f;
                if (test == path::concat) return 2 * joined(i);
                return 4.0f;
            });
        }
        if (mark) {
            wrong += mismatches(shared, [&](size_t i) {
                return gdn ? 2.0f : other ? conv(i) : joined(i);
            });
        }
    }
    std::printf("path=%d split=%d mark=%d computed=%d callbacks=%d fusion=%d wrong=%d\n",
                int(test), split, mark, ok, b.visits, fusion_ok, wrong);
    std::fflush(stdout);
    ggml_backend_sched_free(sched);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ok && b.visits == int(split) && fusion_ok && wrong == 0;
}

// GDN returns scores and a state tail. Sending the tail straight to the cell
// is safe only when no other reader needs the state in the original result,
// including via a two-stage view derived from a scores view (before or across a split).
static bool check_store(ggml_backend_t htp, ggml_backend_t cpu, int reader, bool split, const run_opts & opts) {
    constexpr int hd = 64, heads = 4, scores = hd * heads, size = hd * scores;
    auto * ctx = ggml_init({64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
    auto * graph = ggml_new_graph(ctx);
    auto * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, size, 2);
    auto * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
    auto * gather = ggml_get_rows(ctx, input, ids);
    auto * view = ggml_reshape_4d(ctx, gather, hd, hd, heads, 1);
    auto * cell = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, size, 1);
    auto * move = ggml_cpy(ctx, view, cell);
    ggml_build_forward_expand(graph, move);
    if (reader == 9) {
        // Match llama.cpp build_rs when n_rs == n_seqs: a dead 0-row extra-state
        // view and copy referencing gather must not block moved-state fusion.
        auto * extra_src = ggml_view_2d(ctx, gather, size, 0, gather->nb[1], gather->nb[1]);
        auto * extra_dst = ggml_view_2d(ctx, input,  size, 0, input->nb[1],  input->nb[1]);
        ggml_build_forward_expand(graph, ggml_cpy(ctx, extra_src, extra_dst));
    }
    auto * state = ggml_reshape_4d(ctx, cell, hd, hd, heads, 1);
    auto * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hd, heads, 1);
    auto * g = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, heads, 1);
    auto * out = ggml_gated_delta_net_ext(ctx, q, ggml_dup_tensor(ctx, q), ggml_dup_tensor(ctx, q),
                                          g, ggml_dup_tensor(ctx, g), state, nullptr, nullptr, nullptr, nullptr, false);
    auto * tail = ggml_view_1d(ctx, out, size, scores * sizeof(float));
    auto * store = ggml_cpy(ctx, tail, cell);
    ggml_build_forward_expand(graph, store);
    ggml_tensor * pre_scores = nullptr;
    ggml_tensor * pre_keep = nullptr;
    if (reader == 8) {
        // Keep GDN and store adjacent in the pre-split graph view alongside
        // the first-stage scores view, while the second-stage state view lives
        // after the eval callback split at pre_keep.
        pre_scores = ggml_view_1d(ctx, out, scores, 0);
        pre_keep = ggml_scale(ctx, pre_scores, 1.0f);
        ggml_set_output(pre_keep);
        ggml_build_forward_expand(graph, pre_keep);
    }
    ggml_tensor * src = nullptr;
    switch (reader) {
        case 0: src = ggml_view_1d(ctx, out, scores, 0); break;
        case 1: src = gather; break;
        case 2: src = view; break;
        case 3: src = tail; break;
        case 4: src = ggml_view_1d(ctx, out, size, scores * sizeof(float)); break;
        case 5: src = cell; ggml_set_output(tail); break;
        case 6: {
            auto * s = ggml_view_1d(ctx, out, scores, 0);
            src = ggml_view_1d(ctx, s, scores, 0);
            break;
        }
        case 7: {
            auto * s = ggml_view_1d(ctx, out, scores, 0);
            src = ggml_view_1d(ctx, s, size, scores * sizeof(float));
            break;
        }
        case 8: src = ggml_view_1d(ctx, pre_scores, size, scores * sizeof(float)); break;
        case 9: src = ggml_view_1d(ctx, out, scores, 0); break;
        default:
            ggml_free(ctx);
            return false;
    }
    auto * late = ggml_scale(ctx, src, 2.0f);
    ggml_set_output(late);
    ggml_build_forward_expand(graph, late);
    auto buf = ggml_backend_alloc_ctx_tensors(ctx, htp);
    GGML_ASSERT(buf);
    ggml_backend_buffer_clear(buf, 0);
    fill(input, 2.0f);
    fill(gather, -3.0f);
    fill(out, -5.0f);
    boundary b {pre_keep ? pre_keep : store};
    auto sched = make_scheduler(htp, cpu, split, b);
    std::fprintf(stderr, "CASE_BEGIN store=%d split=%d\n", reader, split);
    std::fflush(stderr);
    if (opts.cap) opts.cap->clear();
    const bool ok = run(sched, htp, graph, {gather, move, out, store, pre_keep, late});
    std::fprintf(stderr, "CASE_END store=%d split=%d\n", reader, split);
    std::fflush(stderr);
    bool fusion_ok = true;
    if (ok && opts.check_fusion && opts.cap) {
        if (!split_enabled(opts.fusion, HTP_FUSE_GDN_CPY)) {
            fusion_ok = opts.cap->has_unfused("GATED_DELTA_NET");
        } else if ((reader == 0 || reader == 6 || reader == 9) && split_enabled(opts.fusion, HTP_FUSE_GDN_STATE)) {
            fusion_ok = split ? opts.cap->has_unfused("GATED_DELTA_NET") : opts.cap->has("GATED_DELTA_NET+GET_ROWS+CPY+CPY");
        } else if (reader == 1 || reader == 2 || (!split && (reader == 0 || reader == 6 || reader == 9))) {
            fusion_ok = opts.cap->has("GATED_DELTA_NET+CPY") && !opts.cap->has("GATED_DELTA_NET+GET_ROWS+CPY+CPY");
        } else {
            fusion_ok = opts.cap->has_unfused("GATED_DELTA_NET");
        }
        if (!fusion_ok) {
            std::fprintf(stderr, "FUSION_MISMATCH store=%d split=%d opfusion=%d ops=[%s]\n",
                         reader, split, opts.fusion, opts.cap->summary().c_str());
        }
    }
    int wrong = 0;
    if (ok && !opts.plan_only) {
        const bool reads_scores = reader == 0 || reader == 6 || reader == 9;
        wrong += mismatches(cell, [](size_t) { return 2.0f; });
        wrong += mismatches(late, [reads_scores](size_t) { return reads_scores ? 0.0f : 4.0f; });
        if (reader == 5) {
            wrong += mismatches(tail, [](size_t) { return 2.0f; });
        }
        if (pre_keep) {
            wrong += mismatches(pre_keep, [](size_t) { return 0.0f; });
        }
    }
    std::printf("store=%d split=%d computed=%d callbacks=%d fusion=%d wrong=%d\n",
                reader, split, ok, b.visits, fusion_ok, wrong);
    std::fflush(stdout);
    ggml_backend_sched_free(sched);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ok && b.visits == int(split) && fusion_ok && wrong == 0;
}
} // namespace

int main(int argc, char ** argv) {
    const char * dev_name = "HTP0";
    run_opts opts;
    bool ssm_alloc = false;
#ifdef GGML_HEXAGON_STUB
    bool mm_budget = false;
#endif
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--plan-only") == 0) {
            opts.plan_only = true;
#ifdef GGML_HEXAGON_STUB
        } else if (std::strcmp(argv[i], "--mm-budget") == 0) {
            opts.plan_only = mm_budget = true;
#endif
        } else if (std::strcmp(argv[i], "--ssm-alloc") == 0) {
            opts.plan_only = ssm_alloc = true;
        } else {
            dev_name = argv[i];
        }
    }
    opts.check_fusion = configure_split_profile(opts.plan_only);
    opts.fusion = split_fusion_mask();

    ggml_backend_load_all();
    profile_capture cap;
    if (opts.check_fusion) {
        opts.cap = &cap;
        ggml_log_get(&cap.prev, &cap.prev_data);
        ggml_log_set(profile_capture::callback, &cap);
    }
    auto htp = ggml_backend_init_by_name(dev_name, nullptr);
    auto cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    int rc = 77;
#ifdef GGML_HEXAGON_STUB
    if (htp && cpu && mm_budget) {
        rc = check_mm_budgets(htp, cpu, opts) ? 0 : 1;
    } else
#endif
    if (htp && cpu && ssm_alloc) {
        rc = check_ssm_alloc(htp, cpu, opts, 1) && check_ssm_alloc(htp, cpu, opts, 512) &&
             check_ssm_slots(htp, cpu, opts) ? 0 : 1;
    } else if (htp && cpu) {
        rc = 0;
        static constexpr move_path move_paths[] = {
            move_path::direct, move_path::copied, move_path::shared
        };
        static constexpr path state_paths[] = {
            path::concat, path::tail, path::shared_tail, path::qk,
            path::gather, path::state, path::private_tail, path::private_qk,
            path::qk_v_view, path::qk_v_split_2stage
        };
        for (int si = 0; si < 2; ++si) {
            const bool split = si != 0;
            for (int mi = 0; mi < 2; ++mi) {
                const bool mm = mi != 0;
                for (int reader = 0; reader < 4; ++reader) {
                    if (!check_view(htp, cpu, mm, split, reader, opts)) rc = 1;
                }
            }
            for (int fi = 0; fi < 2; ++fi) {
                const bool fixed = fi != 0;
                unsigned seen = 0;
                for (size_t pi = 0; pi < sizeof(move_paths) / sizeof(move_paths[0]); ++pi) {
                    const move_path p = move_paths[pi];
                    const int idx = int(p);
                    if (idx < 0 || idx >= 3 || (seen & (1u << idx)) != 0) {
                        std::fprintf(stderr, "ERROR invalid or duplicate move_path=%d fixed=%d split=%d\n",
                                     idx, fixed, split);
                        rc = 1;
                        continue;
                    }
                    seen |= (1u << idx);
                    if (!check_move(htp, cpu, split, fixed, p, opts)) rc = 1;
                }
                if (seen != 0x7u) {
                    std::fprintf(stderr, "ERROR incomplete move_path mask=0x%x fixed=%d split=%d\n",
                                 seen, fixed, split);
                    rc = 1;
                }
            }
        }
        for (int i = 0; i < 10; ++i) {
            for (int si = 0; si < 2; ++si) {
                if (!check_store(htp, cpu, i, si != 0, opts)) {
                    rc = 1;
                }
            }
        }
        unsigned seen_paths = 0;
        for (size_t pi = 0; pi < sizeof(state_paths) / sizeof(state_paths[0]); ++pi) {
            const path p = state_paths[pi];
            const int idx = int(p);
            if (idx < 0 || idx >= 10 || (seen_paths & (1u << idx)) != 0) {
                std::fprintf(stderr, "ERROR invalid or duplicate path=%d\n", idx);
                rc = 1;
                continue;
            }
            seen_paths |= (1u << idx);
            for (int si = 0; si < 2; ++si) {
                for (int mi = 0; mi < 2; ++mi) {
                    if (!check(htp, cpu, p, si != 0, mi != 0, opts)) {
                        rc = 1;
                    }
                }
            }
        }
        if (seen_paths != 0x3ffu) {
            std::fprintf(stderr, "ERROR incomplete path mask=0x%x\n", seen_paths);
            rc = 1;
        }
    }
    if (opts.check_fusion) {
        ggml_log_set(cap.prev, cap.prev_data);
    }
    if (htp) ggml_backend_free(htp);
    if (cpu) ggml_backend_free(cpu);
    return rc;
}
