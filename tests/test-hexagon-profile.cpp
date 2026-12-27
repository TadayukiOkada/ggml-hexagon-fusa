// Run with GGML_HEXAGON_PROFILE=1. Also try GGML_HEXAGON_OPBATCH=1 to
// exercise queue-slot reuse instead of collecting the graphs in one batch.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

struct profile_log {
    std::mutex lock;
    std::vector<std::string> lines;

    static void capture(ggml_log_level level, const char * text, void * user) {
        if (std::strstr(text, "profile-op FLASH_ATTN_EXT|")) {
            auto & log = *static_cast<profile_log *>(user);
            std::lock_guard<std::mutex> guard(log.lock);
            log.lines.emplace_back(text);
        } else if (level == GGML_LOG_LEVEL_ERROR || level == GGML_LOG_LEVEL_WARN) {
            std::fputs(text, stderr);
        }
    }
};

static void reshape(ggml_tensor * t, int columns, int rows) {
    t->ne[0] = columns;
    t->ne[1] = rows;
    t->nb[1] = columns * t->nb[0];
    t->nb[2] = t->nb[3] = rows * t->nb[1];
}

static int run(ggml_backend_t backend) {
    ggml_context * ctx = ggml_init({16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
    ggml_tensor * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 128, 64, 4);
    ggml_tensor * k = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 128, 1024);
    ggml_tensor * v = ggml_dup_tensor(ctx, k);
    ggml_tensor * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 1024, 64);
    ggml_tensor * out = ggml_flash_attn_ext(ctx, q, k, v, mask, 1.0f, 0.0f, 0.0f);
    ggml_set_output(out);
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    if (!ggml_backend_supports_op(backend, out)) {
        ggml_free(ctx);
        return 77;
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) {
        ggml_free(ctx);
        return 1;
    }
    ggml_backend_buffer_clear(buf, 0);

    profile_log log;
    ggml_log_callback previous;
    void * previous_data;
    ggml_log_get(&previous, &previous_data);
    ggml_log_set(profile_log::capture, &log);
    constexpr int runs = 12;
    int rc = 0;
    for (int i = 0; i < runs; ++i) {
        // Reuse metadata as the next microbatch is built. Storage stays
        // allocated at maximum capacity and the input bytes never change.
        const int n = 256 * (1 + i % 4);
        reshape(k, 128, n);
        reshape(v, 128, n);
        reshape(mask, n, 64);
        ggml_format_name(k, "key-%d", i);
        if (ggml_backend_graph_compute_async(backend, graph) != GGML_STATUS_SUCCESS) {
            rc = 1;
            break;
        }
    }
    ggml_backend_synchronize(backend);
    ggml_log_set(previous, previous_data);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);

    if (log.lines.size() != runs) {
        std::fprintf(stderr, "Expected %d FA profiles, got %zu. Set GGML_HEXAGON_PROFILE=1.\n", runs, log.lines.size());
        return 1;
    }
    for (int i = 0; i < runs; ++i) {
        const auto & line = log.lines[i];
        const int length = 256 * (1 + i % 4);
        const auto n = std::to_string(length);
        if (line.find(" x key-" + std::to_string(i) + " x ") == std::string::npos ||
            line.find(" x 128:" + n + " x 128:" + n + " x " + n + ":64 -> ") == std::string::npos ||
            line.find(" x 2:" + std::to_string(2 * length) + " -> ") == std::string::npos) {
            std::fprintf(stderr, "Profile %d expected KV %s, got %s\n", i, n.c_str(), line.c_str());
            return 1;
        }
    }
    if (!rc) std::printf("PASS %d asynchronous FA profiles\n", runs);
    return rc;
}

int main(int argc, char ** argv) {
    ggml_backend_load_all();
    ggml_backend_dev_t dev = ggml_backend_dev_by_name(argc > 1 ? argv[1] : "HTP0");
    if (!dev) return 77;
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    if (!backend) return 1;
    const int rc = run(backend);
    ggml_backend_free(backend);
    return rc;
}
