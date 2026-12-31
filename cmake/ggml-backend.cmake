# The pinned ggml ABI has a void synchronize callback and a type-wide is_host
# callback. Add per-session and per-buffer queries to a build-tree copy only.
function(hexagon_adapt_backend)
    get_target_property(src_dir ggml-base SOURCE_DIR)
    set(src "${src_dir}/ggml-backend.cpp")
    set(dst "${CMAKE_CURRENT_BINARY_DIR}/ggml-backend-adapted.cpp")
    file(READ "${src}" code)
    function(replace_backend_hook original adapted)
        string(FIND "${code}" "${original}" first)
        string(FIND "${code}" "${original}" last REVERSE)
        if(first LESS 0 OR NOT first EQUAL last)
            message(FATAL_ERROR "Review the ggml-backend adapter for changed upstream code: ${original}")
        endif()
        string(REPLACE "${original}" "${adapted}" code "${code}")
        set(code "${code}" PARENT_SCOPE)
    endfunction()

    replace_backend_hook([=[#include "ggml-backend-impl.h"]=]
                         [=[#include "ggml-backend-impl.h"
#include "ggml-backend-hexagon-hooks.h"]=])
    replace_backend_hook("return ggml_backend_buft_is_host(ggml_backend_buffer_get_type(buffer));"
                         "return ggml_backend_buft_is_host(ggml_backend_buffer_get_type(buffer)) && hexagon_host_accessible(buffer);")
    replace_backend_hook([=[bool ggml_backend_buffer_is_multi_buffer(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    return buffer->iface.free_buffer == ggml_backend_multi_buffer_free_buffer;
}]=]
                         [=[bool ggml_backend_buffer_is_multi_buffer(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    return buffer->iface.free_buffer == ggml_backend_multi_buffer_free_buffer;
}

static bool hexagon_multi_buffer_host_accessible(ggml_backend_buffer_t buffer) {
    ggml_backend_multi_buffer_context * ctx = (ggml_backend_multi_buffer_context *) buffer->context;
    if (!ctx || ctx->n_buffers == 0) {
        return false;
    }
    for (size_t i = 0; i < ctx->n_buffers; i++) {
        if (!ggml_backend_buffer_is_host(ctx->buffers[i])) {
            return false;
        }
    }
    return true;
}]=])
    replace_backend_hook("ggml_backend_synchronize(backend);\n    return err;"
                         "ggml_backend_synchronize(backend);\n    return hexagon_sync_status(err, &backend, 1);")
    replace_backend_hook("ggml_backend_sched_synchronize(sched);\n    return err;"
                         "ggml_backend_sched_synchronize(sched);\n    return hexagon_sync_status(err, sched->backends, sched->n_backends);")

    file(CONFIGURE OUTPUT "${dst}" CONTENT "@code@" @ONLY)
    get_target_property(sources ggml-base SOURCES)
    list(FILTER sources EXCLUDE REGEX "(^|/)ggml-backend[.]cpp$")
    set_property(TARGET ggml-base PROPERTY SOURCES ${sources} "${dst}")
    target_include_directories(ggml-base PRIVATE "${CMAKE_CURRENT_FUNCTION_LIST_DIR}" "${src_dir}")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${src}")
endfunction()
# Loaded by project(ggml) in the main, NeMo and SenseVoice builds. Wait for
# ggml/src to define the target before substituting the generated source.
cmake_language(DEFER CALL hexagon_adapt_backend)
