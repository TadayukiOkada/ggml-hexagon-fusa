// Exercise SCALE when the HTP sees neither the integer source nor the cast.
// A split must still compute the exact indices after truncation on the CPU.
#include "ggml.h"
#include "ggml-backend.h"

#include <cstdint>
#include <cstdio>
#include <vector>

static bool check(ggml_backend_t htp, ggml_backend_t cpu, int n, int scale, int bias) {
    ggml_context * ctx = ggml_init({32 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_tensor * x = ggml_arange(ctx, 0, (float) n, 1);
    ggml_tensor * y = ggml_scale_bias(ctx, x, (float) scale, (float) bias);
    ggml_tensor * z = ggml_cast(ctx, y, GGML_TYPE_I32);
    ggml_build_forward_expand(graph, z);

    ggml_backend_t devices[] = {htp, cpu};
    ggml_backend_sched_t sched = ggml_backend_sched_new(devices, nullptr, 2, GGML_DEFAULT_GRAPH_SIZE, false, false);
    ggml_backend_sched_set_tensor_backend(sched, x, cpu);
    ggml_backend_sched_set_tensor_backend(sched, y, htp);
    ggml_backend_sched_set_tensor_backend(sched, z, cpu);
    bool ok = ggml_backend_supports_op(htp, y) && ggml_backend_sched_alloc_graph(sched, graph) &&
              ggml_backend_sched_get_n_splits(sched) == 3 &&
              ggml_backend_sched_get_tensor_backend(sched, y) == htp &&
              ggml_backend_sched_graph_compute(sched, graph) == GGML_STATUS_SUCCESS;
    int wrong = 0;
    if (ok) {
        std::vector<int32_t> got(n);
        ggml_backend_tensor_get(z, got.data(), 0, ggml_nbytes(z));
        for (int i = 0; i < n; ++i) {
            wrong += got[i] != i * scale + bias;
        }
    }
    printf("n=%d scale=%d bias=%d splits=%d computed=%d wrong=%d\n",
           n, scale, bias, ggml_backend_sched_get_n_splits(sched), ok, wrong);
    ggml_backend_sched_free(sched);
    ggml_free(ctx);
    return ok && !wrong;
}

int main(int argc, char ** argv) {
    ggml_backend_load_all();
    ggml_backend_t htp = ggml_backend_init_by_name(argc > 1 ? argv[1] : "HTP0", nullptr);
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    int rc = 77;
    if (htp && cpu) {
        rc = 0;
        for (int n : {513, 4097}) {
            for (int scale : {-1, -2, 2}) {
                if (!check(htp, cpu, n, scale, 2 * (n - 1))) rc = 1;
            }
        }
    }
    if (cpu) ggml_backend_free(cpu);
    if (htp) ggml_backend_free(htp);
    return rc;
}
