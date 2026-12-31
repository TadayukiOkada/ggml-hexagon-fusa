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
    replace_backend_hook([=[    if (ggml_backend_buffer_is_host(src->buffer)) {
        ggml_backend_tensor_set(dst, src->data, 0, ggml_nbytes(src));
    } else if (ggml_backend_buffer_is_host(dst->buffer)) {
        ggml_backend_tensor_get(src, dst->data, 0, ggml_nbytes(src));
    } else if (!ggml_backend_buffer_copy_tensor(src, dst)) {]=]
                         [=[    if (hexagon_tensor_copy(src, dst)) {
        return;
    }
    if (ggml_backend_buffer_is_host(src->buffer) && hexagon_host_accessible(src->buffer)) {
        ggml_backend_tensor_set(dst, src->data, 0, ggml_nbytes(src));
    } else if (ggml_backend_buffer_is_host(dst->buffer) && hexagon_host_accessible(dst->buffer)) {
        ggml_backend_tensor_get(src, dst->data, 0, ggml_nbytes(src));
    } else if (!ggml_backend_buffer_copy_tensor(src, dst)) {]=])
    replace_backend_hook("ggml_backend_buffer_is_host(input_buf) && !ggml_backend_sched_is_host_weight(input) && ggml_nbytes(input) > 0) {"
                         "ggml_backend_buffer_is_host(input_buf) && !hexagon_is_hexagon_buffer(input_buf) && !ggml_backend_sched_is_host_weight(input) && ggml_nbytes(input) > 0) {")
    replace_backend_hook("if (sched->callback_copy != NULL && ggml_backend_sched_is_host_weight(input) &&"
                         "if (sched->callback_copy != NULL && ggml_backend_sched_is_host_weight(input) && !hexagon_is_hexagon_buffer(input_buf) &&")
    replace_backend_hook("if (input_cpy->buffer == NULL || !ggml_backend_buffer_is_host(input_cpy->buffer)) {"
                         "if (input_cpy->buffer == NULL || !ggml_backend_buffer_is_host(input_cpy->buffer) || hexagon_is_hexagon_buffer(input_cpy->buffer)) {")
    replace_backend_hook([=[    if (ggml_backend_buffer_is_host(src->buffer)) {
        memcpy(dst->data, src->data, ggml_nbytes(src));
        return true;
    }]=]
                         [=[    if (ggml_backend_buffer_is_host(src->buffer) && hexagon_host_accessible(src->buffer)) {
        memcpy(dst->data, src->data, ggml_nbytes(src));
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
