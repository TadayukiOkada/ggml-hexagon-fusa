# Single-sequence completion uses common_batch_get_one, which requests only
# the last token. Reserve two rows because common_init_from_params can double
# n_seq_max for classifier-free guidance after it loads the model.
# A single large tensor can exceed the backend's preferred chunk size.
function(hexagon_adapt_completion)
    if(NOT TARGET llama-completion-impl OR NOT GGML_HEXAGON_HTP_ARCHS STREQUAL "v73")
        return()
    endif()
    set(src "${LLAMA_DIR}/tools/completion/completion.cpp")
    file(READ "${src}" code)
    set(anchor "    auto llama_init = common_init_from_params(params);")
    string(FIND "${code}" "${anchor}" first)
    string(FIND "${code}" "${anchor}" last REVERSE)
    if(first LESS 0 OR NOT first EQUAL last OR code MATCHES "params[.]n_outputs_max[ ]*=")
        message(FATAL_ERROR "llama-completion output reservation changed. Review the v73 adapter.")
    endif()
    set(reserve [=[    if (!params.embedding && params.n_parallel == 1 &&
        params.n_outputs_max == 0 && params.n_outputs_max_per_seq == 1) {
        params.n_outputs_max = 2;
    }]=])
    string(REPLACE "${anchor}" "${reserve}\n${anchor}" code "${code}")
    set(dst "${CMAKE_CURRENT_BINARY_DIR}/completion-adapted.cpp")
    file(CONFIGURE OUTPUT "${dst}" CONTENT "@code@" @ONLY)
    get_target_property(sources llama-completion-impl SOURCES)
    list(FILTER sources EXCLUDE REGEX "(^|/)completion[.]cpp$")
    set_property(TARGET llama-completion-impl PROPERTY SOURCES ${sources} "${dst}")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${src}")
endfunction()
