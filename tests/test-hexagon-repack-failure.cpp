// Native Linux only. Fail scratch allocation (single or later weight,
// including backend graph_optimize and graph_compute) or one thread launch.
#include "htp-fusa-repack.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <new>
#include <pthread.h>
#include <vector>

static std::atomic<int> fail_at{-1}, fail_array_nth{0}, launches{0}, arrays{0}, worker_arrays{0};
static std::atomic<bool> count_arrays{false};
static const auto owner = std::this_thread::get_id();

extern "C" int pthread_create(pthread_t * tid, const pthread_attr_t * attr, void * (*entry)(void *), void * arg) {
    static auto create = reinterpret_cast<decltype(&pthread_create)>(dlsym(RTLD_NEXT, "pthread_create"));
    GGML_ASSERT(create);
    if (fail_at > 0 && ++launches == fail_at) {
        return EAGAIN;
    }
    return create(tid, attr, entry, arg);
}

void * operator new[](std::size_t n) {
    if (fail_at >= 0 || count_arrays.load(std::memory_order_relaxed)) {
        const int idx = ++arrays;
        if (std::this_thread::get_id() != owner) ++worker_arrays;
        const int nth = fail_array_nth.load(std::memory_order_relaxed);
        if (fail_at == 0 || (nth > 0 && idx == nth)) {
            throw std::bad_alloc();
        }
    }
    if (void * p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}

void operator delete[](void * p) noexcept { std::free(p); }
void operator delete[](void * p, std::size_t) noexcept { std::free(p); }

namespace {

struct weight_spec {
    ggml_type type;
    int cols;
    int rows;
    htp_repack_path expected_path;
};

struct weight_fixture {
    weight_spec spec;
    size_t flat_bytes;
    size_t tiled_bytes;
    std::vector<uint8_t> src;
    std::vector<uint8_t> ref;
};

static weight_fixture make_fixture(const weight_spec & spec, uint8_t seed) {
    auto * ctx = ggml_init({1024 * 1024, nullptr, true});
    auto * t = ggml_new_tensor_2d(ctx, spec.type, spec.cols, spec.rows);
    const size_t n = ggml_nbytes(t);
    const size_t cap = htp_tiled_row_size(spec.type, spec.cols) * ((spec.rows + 31) / 32 * 32);
    std::vector<uint8_t> src(cap, 0x89), ref(cap, 0x89);
    for (size_t i = 0; i < n; ++i) {
        src[i] = uint8_t((i * 7 + (i >> 11) + seed * 31) & 0xff);
    }
    t->data = ref.data();
    htp_repack_tensor_tiled(t, src.data(), n);
    ggml_free(ctx);
    return { spec, n, cap, std::move(src), std::move(ref) };
}

static void check_single_tensor() {
    auto * ctx = ggml_init({1024 * 1024, nullptr, true});
    for (auto type : {GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q6_K, GGML_TYPE_F16}) {
        const int rows = type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q8_0 ? 129 : 8195;
        auto * t = ggml_new_tensor_2d(ctx, type, 2048, rows);
        const size_t n = ggml_nbytes(t);
        const size_t cap = htp_tiled_row_size(type, 2048) * ((rows + 31) / 32 * 32);
        std::vector<uint8_t> src(cap, 0x89), ref(cap, 0x89);
        for (size_t i = 0; i < n; ++i) src[i] = uint8_t(i * 7 + (i >> 11));
        t->data = ref.data();
        htp_repack_tensor_tiled(t, src.data(), n);
        for (int at = 0; at <= 3; ++at) {
            auto got = src;
            t->data = got.data();
            const auto before = *t;
            bool oom = false;
            launches = arrays = worker_arrays = 0;
            fail_array_nth = 0;
            fail_at = at;
            try {
                htp_repack_in_place(t);
            } catch (const std::bad_alloc &) {
                oom = true;
            }
            fail_at = -1;
            GGML_ASSERT(arrays == 1 && worker_arrays == 0 && oom == (at == 0));
            GGML_ASSERT(at ? launches >= at : launches == 0);
            GGML_ASSERT(got == (at ? ref : src) && t->data == got.data());
            GGML_ASSERT(t->flags == before.flags && t->extra == before.extra);
            std::printf("PASS %s failure=%d launches=%d\n", ggml_type_name(type), at, int(launches));
        }
    }
    ggml_free(ctx);
}

// Fail on the 2nd or 3rd weight's scratch allocation in a multi-weight sequence,
// keep already-converted weights intact, and verify retry converts only the rest.
static void check_multi_tensor_sequence() {
    static constexpr weight_spec specs[] = {
        { GGML_TYPE_Q4_0, 2048,  129, htp_repack_path::tiles  },
        { GGML_TYPE_F16,  2048, 2049, htp_repack_path::chunks },
        { GGML_TYPE_Q8_0, 2048,   33, htp_repack_path::whole  },
        { GGML_TYPE_Q6_K, 2048, 8195, htp_repack_path::chunks },
    };
    constexpr int N = int(sizeof(specs) / sizeof(specs[0]));
    std::vector<weight_fixture> fx;
    fx.reserve(N);
    for (int i = 0; i < N; ++i) {
        fx.push_back(make_fixture(specs[i], uint8_t(i + 1)));
    }

    auto * ctx = ggml_init({1024 * 1024, nullptr, true});
    for (int fail_nth = 2; fail_nth <= N; ++fail_nth) {
        std::vector<std::vector<uint8_t>> bufs(N);
        std::vector<ggml_tensor *> tensors(N);
        std::vector<bool> tiled(N, false);
        for (int i = 0; i < N; ++i) {
            bufs[i] = fx[i].src;
            tensors[i] = ggml_new_tensor_2d(ctx, specs[i].type, specs[i].cols, specs[i].rows);
            tensors[i]->data = bufs[i].data();
        }

        auto run_pass = [&]() -> bool {
            try {
                for (int i = 0; i < N; ++i) {
                    if (tiled[i]) continue;
                    const auto path = htp_repack_in_place(tensors[i]);
                    GGML_ASSERT(path == specs[i].expected_path);
                    tiled[i] = true;
                }
            } catch (const std::bad_alloc &) {
                return false;
            }
            return true;
        };

        arrays = worker_arrays = 0;
        fail_array_nth = fail_nth;
        count_arrays = true;
        const bool first_ok = run_pass();
        count_arrays = false;
        fail_array_nth = 0;

        GGML_ASSERT(!first_ok && arrays == fail_nth && worker_arrays == 0);
        for (int i = 0; i < N; ++i) {
            const bool done = i < fail_nth - 1;
            GGML_ASSERT(tiled[i] == done);
            GGML_ASSERT(bufs[i] == (done ? fx[i].ref : fx[i].src));
        }

        arrays = worker_arrays = 0;
        count_arrays = true;
        const bool retry_ok = run_pass();
        count_arrays = false;

        GGML_ASSERT(retry_ok && arrays == (N - (fail_nth - 1)) && worker_arrays == 0);
        for (int i = 0; i < N; ++i) {
            GGML_ASSERT(tiled[i] && bufs[i] == fx[i].ref);
        }
        std::printf("PASS multi-sequence fail_nth=%d retry_allocs=%d\n", fail_nth, int(arrays));
    }
    ggml_free(ctx);
}

static bool backend_bytes_match(const ggml_tensor * t, const std::vector<uint8_t> & expected, size_t nbytes) {
    return t->data && std::memcmp(t->data, expected.data(), nbytes) == 0;
}

static void check_backend_graph_repack_oom(ggml_backend_t htp, ggml_backend_t cpu) {
    static constexpr weight_spec specs[] = {
        { GGML_TYPE_Q4_0, 2048,  129, htp_repack_path::tiles  },
        { GGML_TYPE_F16,  2048, 2049, htp_repack_path::chunks },
        { GGML_TYPE_Q8_0, 2048,   33, htp_repack_path::whole  },
    };
    constexpr int N = int(sizeof(specs) / sizeof(specs[0]));
    std::vector<weight_fixture> fx;
    fx.reserve(N);
    for (int i = 0; i < N; ++i) {
        fx.push_back(make_fixture(specs[i], uint8_t(i + 11)));
    }

    auto verify_weights = [&](const std::vector<ggml_tensor *> & ws, int tiled_count) {
        for (int i = 0; i < N; ++i) {
            const bool done = i < tiled_count;
            if (done) {
                GGML_ASSERT(backend_bytes_match(ws[i], fx[i].ref, fx[i].tiled_bytes));
            } else {
                GGML_ASSERT(backend_bytes_match(ws[i], fx[i].src, fx[i].flat_bytes));
            }
            std::vector<uint8_t> readback(fx[i].flat_bytes, 0xaa);
            ggml_backend_tensor_get(ws[i], readback.data(), 0, fx[i].flat_bytes);
            GGML_ASSERT(std::memcmp(readback.data(), fx[i].src.data(), fx[i].flat_bytes) == 0);
        }
    };

    // Build a graph with 3 distinct tileable weights plus a repeated reference to w[0]
    // to verify an already-tiled weight is never converted twice.
    auto build_case = [&](ggml_context *& cw, ggml_context *& cg, ggml_backend_buffer_t & bw,
                          std::vector<ggml_tensor *> & ws, ggml_tensor *& x, ggml_cgraph *& graph) {
        const size_t overhead = 32 * ggml_tensor_overhead() + ggml_graph_overhead();
        cw = ggml_init({overhead, nullptr, true});
        cg = ggml_init({overhead, nullptr, true});
        ws.resize(N);
        for (int i = 0; i < N; ++i) {
            ws[i] = ggml_new_tensor_2d(cw, specs[i].type, specs[i].cols, specs[i].rows);
        }
        bw = ggml_backend_alloc_ctx_tensors(cw, htp);
        GGML_ASSERT(bw);
        ggml_backend_buffer_set_usage(bw, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        for (int i = 0; i < N; ++i) {
            ggml_backend_tensor_set(ws[i], fx[i].src.data(), 0, fx[i].flat_bytes);
        }

        x = ggml_new_tensor_2d(cg, GGML_TYPE_F32, 2048, 1);
        graph = ggml_new_graph(cg);
        for (int i = 0; i < N; ++i) {
            auto * y = ggml_mul_mat(cg, ws[i], x);
            ggml_set_output(y);
            ggml_build_forward_expand(graph, y);
        }
        auto * y_dup = ggml_mul_mat(cg, ws[0], x);
        ggml_set_output(y_dup);
        ggml_build_forward_expand(graph, y_dup);
    };

    // 1. Direct ggml_backend_graph_compute path: fail on 1st, 2nd, 3rd weight.
    for (int fail_nth = 1; fail_nth <= N; ++fail_nth) {
        ggml_context * cw = nullptr;
        ggml_context * cg = nullptr;
        ggml_backend_buffer_t bw = nullptr;
        std::vector<ggml_tensor *> ws;
        ggml_tensor * x = nullptr;
        ggml_cgraph * graph = nullptr;
        build_case(cw, cg, bw, ws, x, graph);

        auto * bc = ggml_backend_alloc_ctx_tensors(cg, htp);
        GGML_ASSERT(bc);
        ggml_backend_buffer_set_usage(bc, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
        std::vector<float> xv(2048, 1.0f);
        ggml_backend_tensor_set(x, xv.data(), 0, ggml_nbytes(x));

        // First compute fails at fail_nth weight -> GGML_STATUS_ALLOC_FAILED, no exception.
        arrays = worker_arrays = 0;
        fail_array_nth = fail_nth;
        count_arrays = true;
        ggml_status st = ggml_backend_graph_compute(htp, graph);
        count_arrays = false;
        fail_array_nth = 0;
        GGML_ASSERT(st == GGML_STATUS_ALLOC_FAILED && arrays == fail_nth && worker_arrays == 0);
        verify_weights(ws, fail_nth - 1);

        // Repeat OOM on the next remaining weight -> already-tiled weights are skipped (1 alloc).
        arrays = worker_arrays = 0;
        fail_array_nth = 1;
        count_arrays = true;
        st = ggml_backend_graph_compute(htp, graph);
        count_arrays = false;
        fail_array_nth = 0;
        GGML_ASSERT(st == GGML_STATUS_ALLOC_FAILED && arrays == 1 && worker_arrays == 0);
        verify_weights(ws, fail_nth - 1);

        // Retry with allocation enabled -> only remaining weights repack, compute succeeds.
        arrays = worker_arrays = 0;
        count_arrays = true;
        st = ggml_backend_graph_compute(htp, graph);
        count_arrays = false;
        GGML_ASSERT(st == GGML_STATUS_SUCCESS && arrays == (N - (fail_nth - 1)) && worker_arrays == 0);
        verify_weights(ws, N);

        // Second successful compute skips already-tiled weights -> 0 repack allocations.
        arrays = worker_arrays = 0;
        count_arrays = true;
        st = ggml_backend_graph_compute(htp, graph);
        count_arrays = false;
        GGML_ASSERT(st == GGML_STATUS_SUCCESS && arrays == 0 && worker_arrays == 0);
        verify_weights(ws, N);

        ggml_backend_buffer_free(bc);
        ggml_backend_buffer_free(bw);
        ggml_free(cg);
        ggml_free(cw);
        std::printf("PASS backend-compute fail_nth=%d\n", fail_nth);
    }

    // 2. ggml_backend_sched_alloc_graph (triggers graph_optimize) + graph_compute path.
    for (int fail_nth = 1; fail_nth <= N; ++fail_nth) {
        ggml_context * cw = nullptr;
        ggml_context * cg = nullptr;
        ggml_backend_buffer_t bw = nullptr;
        std::vector<ggml_tensor *> ws;
        ggml_tensor * x = nullptr;
        ggml_cgraph * graph = nullptr;
        build_case(cw, cg, bw, ws, x, graph);

        ggml_backend_t backends[] = { htp, cpu };
        auto sched = ggml_backend_sched_new(backends, nullptr, 2, GGML_DEFAULT_GRAPH_SIZE, false, false);
        GGML_ASSERT(sched);

        // graph_optimize catches bad_alloc and stops safely without throwing.
        arrays = worker_arrays = 0;
        fail_array_nth = fail_nth;
        count_arrays = true;
        const bool alloc_ok = ggml_backend_sched_alloc_graph(sched, graph);
        count_arrays = false;
        fail_array_nth = 0;
        GGML_ASSERT(alloc_ok && arrays == fail_nth && worker_arrays == 0);
        verify_weights(ws, fail_nth - 1);

        std::vector<float> xv(2048, 1.0f);
        ggml_backend_tensor_set(x, xv.data(), 0, ggml_nbytes(x));

        // If OOM persists into graph_compute, return GGML_STATUS_ALLOC_FAILED without re-tiling done weights.
        arrays = worker_arrays = 0;
        fail_array_nth = 1;
        count_arrays = true;
        ggml_status st = ggml_backend_sched_graph_compute(sched, graph);
        count_arrays = false;
        fail_array_nth = 0;
        GGML_ASSERT(st == GGML_STATUS_ALLOC_FAILED && arrays == 1 && worker_arrays == 0);
        verify_weights(ws, fail_nth - 1);

        // Once memory is available, graph_compute converts only remaining weights and succeeds.
        arrays = worker_arrays = 0;
        count_arrays = true;
        st = ggml_backend_sched_graph_compute(sched, graph);
        count_arrays = false;
        GGML_ASSERT(st == GGML_STATUS_SUCCESS && arrays == (N - (fail_nth - 1)) && worker_arrays == 0);
        verify_weights(ws, N);

        // Subsequent compute makes 0 repack allocations.
        arrays = worker_arrays = 0;
        count_arrays = true;
        st = ggml_backend_sched_graph_compute(sched, graph);
        count_arrays = false;
        GGML_ASSERT(st == GGML_STATUS_SUCCESS && arrays == 0 && worker_arrays == 0);
        verify_weights(ws, N);

        ggml_backend_sched_free(sched);
        ggml_backend_buffer_free(bw);
        ggml_free(cg);
        ggml_free(cw);
        std::printf("PASS backend-optimize-then-compute fail_nth=%d\n", fail_nth);
    }

    // 3. Failed graph_optimize followed by a retried graph_optimize + compute.
    for (int fail_nth = 1; fail_nth <= N; ++fail_nth) {
        ggml_context * cw = nullptr;
        ggml_context * cg = nullptr;
        ggml_backend_buffer_t bw = nullptr;
        std::vector<ggml_tensor *> ws;
        ggml_tensor * x = nullptr;
        ggml_cgraph * graph = nullptr;
        build_case(cw, cg, bw, ws, x, graph);

        ggml_backend_t backends[] = { htp, cpu };
        auto sched = ggml_backend_sched_new(backends, nullptr, 2, GGML_DEFAULT_GRAPH_SIZE, false, false);
        GGML_ASSERT(sched);

        arrays = worker_arrays = 0;
        fail_array_nth = fail_nth;
        count_arrays = true;
        GGML_ASSERT(ggml_backend_sched_alloc_graph(sched, graph));
        count_arrays = false;
        fail_array_nth = 0;
        GGML_ASSERT(arrays == fail_nth && worker_arrays == 0);
        verify_weights(ws, fail_nth - 1);

        // Retry graph_optimize via sched reset + alloc_graph: converts only remaining weights.
        ggml_backend_sched_reset(sched);
        arrays = worker_arrays = 0;
        count_arrays = true;
        GGML_ASSERT(ggml_backend_sched_alloc_graph(sched, graph));
        count_arrays = false;
        GGML_ASSERT(arrays == (N - (fail_nth - 1)) && worker_arrays == 0);
        verify_weights(ws, N);

        std::vector<float> xv(2048, 1.0f);
        ggml_backend_tensor_set(x, xv.data(), 0, ggml_nbytes(x));

        arrays = worker_arrays = 0;
        count_arrays = true;
        const ggml_status st = ggml_backend_sched_graph_compute(sched, graph);
        count_arrays = false;
        GGML_ASSERT(st == GGML_STATUS_SUCCESS && arrays == 0 && worker_arrays == 0);
        verify_weights(ws, N);

        ggml_backend_sched_free(sched);
        ggml_backend_buffer_free(bw);
        ggml_free(cg);
        ggml_free(cw);
        std::printf("PASS backend-optimize-retry fail_nth=%d\n", fail_nth);
    }
}

} // namespace

int main() {
    check_single_tensor();
    check_multi_tensor_sequence();

    ggml_backend_load_all();
    auto htp = ggml_backend_init_by_name("HTP0", nullptr);
    auto cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
#ifdef GGML_HEXAGON_STUB
    GGML_ASSERT(htp && cpu);
#endif
    if (htp && cpu) {
        check_backend_graph_repack_oom(htp, cpu);
    } else {
        std::printf("SKIP backend-repack-oom (no HTP0 backend)\n");
    }
    if (htp) ggml_backend_free(htp);
    if (cpu) ggml_backend_free(cpu);
    return 0;
}
