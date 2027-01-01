cmake_minimum_required(VERSION 3.21)
project(ggml-hexagon-fusa C CXX)

# Keep the pinned llama.cpp checkout untouched. Build every backend as a loadable module.
# Its own Hexagon backend stays off; ours is built below from ggml/src/ggml-hexagon.
set(LLAMA_DIR ${CMAKE_CURRENT_SOURCE_DIR}/llama.cpp)

# Same layout as a standalone llama.cpp build: binaries and backend modules in bin/.
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

set(BUILD_SHARED_LIBS ON  CACHE BOOL "" FORCE)
set(GGML_BACKEND_DL   ON  CACHE BOOL "" FORCE)
set(GGML_HEXAGON      OFF CACHE BOOL "" FORCE)

# Keep build-machine paths out of the binaries: __FILE__ in asserts and aborts,
# and the build-tree RPATH (everything lands in bin/, so $ORIGIN is enough).
add_compile_options(-ffile-prefix-map=${CMAKE_SOURCE_DIR}/= -ffile-prefix-map=${CMAKE_BINARY_DIR}/=)
set(CMAKE_BUILD_RPATH_USE_ORIGIN ON)

# llama.cpp turns these off when it is not the top-level project.
option(LLAMA_BUILD_COMMON   "llama: build common utils library" ON)
option(LLAMA_BUILD_TOOLS    "llama: build tools"                ON)
option(LLAMA_BUILD_SERVER   "llama: build server"               ON)
option(LLAMA_BUILD_TESTS    "llama: build tests"                OFF)
option(LLAMA_BUILD_EXAMPLES "llama: build examples"             OFF)

set(CMAKE_PROJECT_ggml_INCLUDE "${CMAKE_CURRENT_SOURCE_DIR}/cmake/ggml-backend.cmake")
add_subdirectory(${LLAMA_DIR} llama.cpp)

# The pinned common KV parser already accepts f8_e4m3, including in llama-bench.
option(GGML_HEXAGON_EXPERIMENTAL_FP8_KV "Deprecated compatibility option (FP8 KV is available upstream)" OFF)

# The vendored backend CMakeLists calls ggml_add_backend_library() as it would
# inside ggml/src. Redefine it for a backend that lives outside the ggml tree:
# a module that links ggml-base and sees the ggml internal headers.
function(ggml_add_backend_library backend)
    add_library(${backend} MODULE ${ARGN})
    set_target_properties(${backend} PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})
    target_compile_definitions(${backend} PRIVATE GGML_BACKEND_DL GGML_BACKEND_BUILD)
    target_compile_definitions(${backend} PUBLIC  GGML_BACKEND_SHARED)
    target_include_directories(${backend} BEFORE PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../../include
        ${LLAMA_DIR}/ggml/src)
    target_link_libraries(${backend} PRIVATE ggml-base)
    target_compile_features(${backend} PRIVATE c_std_11 cxx_std_17)  # as ggml/src does for its targets
    add_dependencies(ggml ${backend})
    install(TARGETS ${backend} LIBRARY DESTINATION ${CMAKE_INSTALL_BINDIR})

    # g++ before 13 has no _Float16 in C++, and g++ has no __fp16 on x86: both are the same IEEE half.
    include(CheckCXXSourceCompiles)
    check_cxx_source_compiles("int main() { return sizeof(_Float16) == 2 ? 0 : 1; }" GGML_HEXAGON_HAVE_CXX_FLOAT16)
    check_cxx_source_compiles("int main() { return sizeof(__fp16) == 2 ? 0 : 1; }" GGML_HEXAGON_HAVE_CXX_FP16)
    if (NOT GGML_HEXAGON_HAVE_CXX_FLOAT16 AND NOT GGML_HEXAGON_HAVE_CXX_FP16)
        # size-only fallback: __fp16 appears only inside sizeof in host-included DSP headers
        target_compile_definitions(${backend} PRIVATE _Float16=uint16_t __fp16=uint16_t)
    elseif (NOT GGML_HEXAGON_HAVE_CXX_FLOAT16)
        target_compile_definitions(${backend} PRIVATE _Float16=__fp16)
    elseif (NOT GGML_HEXAGON_HAVE_CXX_FP16)
        target_compile_definitions(${backend} PRIVATE __fp16=_Float16)
    endif()
endfunction()

option(GGML_HEXAGON_FUSA "ggml-hexagon: build for functional-safety DSP firmware and check the settings it needs" OFF)
set(GGML_HEXAGON_FUSA_SHELL "$ENV{GGML_HEXAGON_FUSA_SHELL}" CACHE FILEPATH
    "ggml-hexagon: DSP firmware shell (fastrpc_shell_*) to check the skel imports against; optional")
if (GGML_HEXAGON_FUSA)
    if (NOT GGML_HEXAGON_HTP_YIELD_BETWEEN_OPS OR NOT GGML_HEXAGON_HTP_YIELD_IN_CPY OR NOT GGML_HEXAGON_HTP_YIELD_IN_OPS)
        message(FATAL_ERROR "GGML_HEXAGON_FUSA needs GGML_HEXAGON_HTP_YIELD_BETWEEN_OPS, _IN_CPY and _IN_OPS")
    endif()
    if (NOT EXISTS "${GGML_HEXAGON_SWIV_UTILITY}")
        message(FATAL_ERROR "GGML_HEXAGON_FUSA needs GGML_HEXAGON_SWIV_UTILITY (swiv_build_utility.py); got '${GGML_HEXAGON_SWIV_UTILITY}'")
    endif()
endif()

include(cmake/build-id.cmake)
include(GNUInstallDirs)
add_subdirectory(ggml/src/ggml-hexagon)

if (GGML_HEXAGON_FUSA OR GGML_HEXAGON_STUB)
    include(cmake/v73-completion.cmake)
    hexagon_adapt_completion()
endif()

if (GGML_HEXAGON_FUSA)
    # test_prompt and test_gen request only the last logits row. A full ubatch
    # reservation can exhaust aligned 32-bit IOVA ranges on large vocabularies.
    if(TARGET llama-bench-impl AND GGML_HEXAGON_HTP_ARCHS STREQUAL "v73")
        set(_bench_src "${LLAMA_DIR}/tools/llama-bench/llama-bench.cpp")
        file(READ "${_bench_src}" _bench)
        set(_anchor "cparams.embeddings      = embeddings;")
        string(FIND "${_bench}" "${_anchor}" _pos)
        string(FIND "${_bench}" "${_anchor}" _last_pos REVERSE)
        if(_pos LESS 0 OR NOT _pos EQUAL _last_pos OR _bench MATCHES "cparams[.]n_outputs_max[ ]*=")
            message(FATAL_ERROR "llama-bench output reservation changed; review the v73 adapter")
        endif()
        string(REPLACE "${_anchor}" "${_anchor}\n        if (!embeddings) { cparams.n_outputs_max = 1; }" _bench "${_bench}")
        set(_adapted "${CMAKE_CURRENT_BINARY_DIR}/bench-adapted.cpp")
        file(CONFIGURE OUTPUT "${_adapted}" CONTENT "@_bench@" @ONLY)
        get_target_property(_bench_sources llama-bench-impl SOURCES)
        list(FILTER _bench_sources EXCLUDE REGEX "(^|/)llama-bench\\.cpp$")
        set_property(TARGET llama-bench-impl PROPERTY SOURCES ${_bench_sources} "${_adapted}")
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_bench_src}")
    endif()

    # Leave ops that would hold the DSP past half of a 50 ms self-test period without a
    # yield point to the CPU (GGML_HEXAGON_OP_BUDGET_MS overrides at run time, 0 = off).
    target_compile_definitions(ggml-hexagon PRIVATE GGML_HEXAGON_OP_BUDGET_MS_DEFAULT=25)
endif()

if (LLAMA_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

option(GGML_HEXAGON_ASR "ggml-hexagon: build NeMo-Speech.cpp speech recognition (asr/) against this backend" OFF)
if (GGML_HEXAGON_ASR)
    add_subdirectory(asr)
endif()

if (GGML_HEXAGON_FUSA)
    # Check every skel after it is built: SWIV section, and imports against the firmware shell if given.
    foreach(V IN LISTS GGML_HEXAGON_HTP_ARCHS)
        add_custom_target(check-htp-${V} ALL
            COMMAND ${CMAKE_SOURCE_DIR}/scripts/check-skel.sh
                    ${CMAKE_BINARY_DIR}/ggml/src/ggml-hexagon/libggml-htp-${V}.so
                    ${GGML_HEXAGON_HTP_TOOLS_ROOT} "${GGML_HEXAGON_FUSA_SHELL}"
            DEPENDS htp-${V}
            COMMENT "checking libggml-htp-${V}.so"
            VERBATIM)
    endforeach()
endif()

option(GGML_HEXAGON_SENSEVOICE "ggml-hexagon: build the SenseVoice llama.cpp runtime" OFF)
if(GGML_HEXAGON_SENSEVOICE)
    add_subdirectory(sensevoice)
endif()
