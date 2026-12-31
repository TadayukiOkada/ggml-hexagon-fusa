#pragma once

// Included by the build-tree copy of ggml-backend.cpp. Keep ggml-base
// independent of the loadable module and its lifetime.
static void * hexagon_backend_proc(ggml_backend_dev_t dev, const char * name) {
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    return reg ? ggml_backend_reg_get_proc_address(reg, name) : nullptr;
}

static bool hexagon_is_hexagon_buffer(ggml_backend_buffer_t buffer) {
    if (!buffer) {
        return false;
    }
    auto dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(buffer));
    return hexagon_backend_proc(dev, "ggml_backend_hexagon_host_accessible") != nullptr;
}

// A host-visible allocation can become unsafe even when the owning session
// is healthy. Gate raw-pointer copy paths so ggml_backend_buffer_is_host()
// keeps its static buffer-type meaning for llama.cpp input assertions.
static bool hexagon_host_accessible(ggml_backend_buffer_t buffer) {
    if (!buffer) {
        return false;
    }
    using query = bool (*)(ggml_backend_buffer_t);
    auto dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(buffer));
    auto fn = reinterpret_cast<query>(hexagon_backend_proc(dev, "ggml_backend_hexagon_host_accessible"));
    return !fn || fn(buffer);
}

// Synchronize both Hexagon sessions before inspecting either buffer so a peer
// quarantine discovered during flush cannot expose a raw source pointer.
static bool hexagon_tensor_copy(const struct ggml_tensor * src, struct ggml_tensor * dst) {
    ggml_backend_buffer_t src_buf = src->view_src ? src->view_src->buffer : src->buffer;
    ggml_backend_buffer_t dst_buf = dst->view_src ? dst->view_src->buffer : dst->buffer;
    if (!src_buf || !dst_buf) {
        return false;
    }
    using copy_fn = bool (*)(const struct ggml_tensor *, struct ggml_tensor *);
    auto dst_dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(dst_buf));
    auto fn = reinterpret_cast<copy_fn>(hexagon_backend_proc(dst_dev, "ggml_backend_hexagon_copy_tensor"));
    return fn && fn(src, dst);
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
