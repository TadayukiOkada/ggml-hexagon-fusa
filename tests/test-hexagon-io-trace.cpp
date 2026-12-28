// Verify host I/O trace captures op descriptions at sync_op_desc time,
// both with opt_profile=0 (save_op=false) and when a graph's ggml_context
// is freed before an asynchronous batch is flushed.
#include "ggml.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <unistd.h>

static int check_trace(const char * trace_path) {
    ggml_backend_load_all();
    ggml_backend_dev_t dev = ggml_backend_dev_by_name("HTP0");
    if (!dev) {
        return 77;
    }
    ggml_backend_t htp = ggml_backend_dev_init(dev, nullptr);
    if (!htp) {
        return 1;
    }

    // Batch 1: synchronous non-fusable op (save_op=false when opt_profile=0).
    {
        ggml_context * ctx = ggml_init({16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 4);
        ggml_tensor * y = ggml_scale(ctx, x, 2.0f);
        ggml_set_output(y);
        ggml_cgraph * g = ggml_new_graph(ctx);
        ggml_build_forward_expand(g, y);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, htp);
        if (!buf) {
            ggml_free(ctx);
            ggml_backend_free(htp);
            return 1;
        }
        ggml_backend_buffer_clear(buf, 0);
        const enum ggml_status st = ggml_backend_graph_compute(htp, g);
        ggml_backend_synchronize(htp);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        if (st != GGML_STATUS_SUCCESS) {
            ggml_backend_free(htp);
            return 1;
        }
    }

    // Batch 2: async enqueue followed by ggml_free(ctx) before synchronize() flushes the batch.
    {
        ggml_context * ctx = ggml_init({16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 128, 3);
        ggml_tensor * y = ggml_rms_norm(ctx, x, 1e-6f);
        ggml_set_output(y);
        ggml_cgraph * g = ggml_new_graph(ctx);
        ggml_build_forward_expand(g, y);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, htp);
        if (!buf) {
            ggml_free(ctx);
            ggml_backend_free(htp);
            return 1;
        }
        ggml_backend_buffer_clear(buf, 0);
        const enum ggml_status st = ggml_backend_graph_compute_async(htp, g);
        // Mutate the metadata before freeing it so a late read also fails without ASan.
        // The queue must already own the original name and element count.
        y->op = GGML_OP_NONE;
        y->ne[0] = 1;
        ggml_free(ctx);
        ggml_backend_synchronize(htp);
        ggml_backend_buffer_free(buf);
        if (st != GGML_STATUS_SUCCESS) {
            ggml_backend_free(htp);
            return 1;
        }
    }

    ggml_backend_free(htp);

    std::ifstream in(trace_path);
    std::stringstream ss;
    ss << in.rdbuf();
    const std::string data = ss.str();
    if (data.find("\"ops\":\"SCALE:1024\"") == std::string::npos) {
        std::fprintf(stderr, "FAIL: missing SCALE:1024 in trace:\n%s\n", data.c_str());
        return 1;
    }
    if (data.find("\"ops\":\"RMS_NORM:384\"") == std::string::npos) {
        std::fprintf(stderr, "FAIL: missing RMS_NORM:384 in trace:\n%s\n", data.c_str());
        return 1;
    }
    if (data.find("?:0") != std::string::npos) {
        std::fprintf(stderr, "FAIL: unexpected ?:0 in trace:\n%s\n", data.c_str());
        return 1;
    }
    std::printf("PASS hexagon-io-trace\n");
    return 0;
}

int main(void) {
    char tmpl[] = "/tmp/ggml_hex_io_trace_XXXXXX";
    int fd = mkstemp(tmpl);
    if (fd < 0) {
        std::perror("mkstemp");
        return 1;
    }
    close(fd);
    unlink(tmpl); // hex_io_trace opens with exclusive "wx"

    setenv("GGML_HEXAGON_IO_TRACE", tmpl, 1);
    setenv("GGML_HEXAGON_PROFILE", "0", 1);
    const int rc = check_trace(tmpl);
    unlink(tmpl);
    return rc;
}
