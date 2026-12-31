#pragma once

// Included by the build-tree copy of ggml-backend.cpp. Keep ggml-base
// independent of the loadable module and its lifetime.
static void * hexagon_backend_proc(ggml_backend_dev_t dev, const char * name) {
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    return reg ? ggml_backend_reg_get_proc_address(reg, name) : nullptr;
}

static bool hexagon_multi_buffer_host_accessible(ggml_backend_buffer_t buffer);

// A host-visible allocation can become unsafe even when the owning session
// is healthy. Force copies through get_tensor/set_tensor in that case.
static bool hexagon_host_accessible(ggml_backend_buffer_t buffer) {
    if (ggml_backend_buffer_is_multi_buffer(buffer)) {
        return hexagon_multi_buffer_host_accessible(buffer);
    }
    using query = bool (*)(ggml_backend_buffer_t);
    auto dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(buffer));
    auto fn = reinterpret_cast<query>(hexagon_backend_proc(dev, "ggml_backend_hexagon_host_accessible"));
    return !fn || fn(buffer);
}

// Preserve submission errors. Only synchronous entry points check completion.
static ggml_status hexagon_sync_status(ggml_status status, ggml_backend_t * backends, int count) {
    using query = ggml_status (*)(ggml_backend_t);
    for (int i = 0; status == GGML_STATUS_SUCCESS && i < count; ++i) {
        auto dev = ggml_backend_get_device(backends[i]);
        auto fn = reinterpret_cast<query>(hexagon_backend_proc(dev, "ggml_backend_hexagon_compute_status"));
        if (fn) {
            status = fn(backends[i]);
        }
    }
    return status;
}
