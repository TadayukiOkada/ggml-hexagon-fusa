# test-backend-ops with the extra cases for this backend. The upstream sources
# under tests/test-backend-ops/ are copied from the submodule and the minimal
# patches/*.patch are applied at configure time, so the submodule stays untouched.
# Fork-specific test cases live in tests/hexagon-ops/*.inc and are included via
# per-group wrapper translation units. A patch that no longer applies stops configure.
find_package(Git REQUIRED)

set(_src_dir ${LLAMA_DIR}/tests/test-backend-ops)
set(_tmp     ${CMAKE_CURRENT_BINARY_DIR}/patch-work)
set(_dst_dir ${CMAKE_CURRENT_BINARY_DIR}/test-backend-ops-hex-src)
file(GLOB _upstream_files "${_src_dir}/*.cpp" "${_src_dir}/*.h")
list(SORT _upstream_files)
file(GLOB _patches "${CMAKE_CURRENT_SOURCE_DIR}/patches/*.patch")
list(SORT _patches)
file(GLOB _hex_incs "${CMAKE_CURRENT_SOURCE_DIR}/hexagon-ops/*.inc" "${CMAKE_CURRENT_SOURCE_DIR}/hexagon-ops/*.h")
list(SORT _hex_incs)

# git apply works outside a repository, on paths relative to the working directory. Inside one
# (a build directory in this checkout) it skips the paths and still succeeds, so the search for
# a repository stops above the work directory, and a skipped patch is an error.
file(REMOVE_RECURSE ${_tmp})
file(MAKE_DIRECTORY ${_tmp}/tests/test-backend-ops ${_dst_dir})
foreach(_f IN LISTS _upstream_files)
    get_filename_component(_bn "${_f}" NAME)
    file(COPY_FILE "${_f}" "${_tmp}/tests/test-backend-ops/${_bn}")
endforeach()
foreach(_p IN LISTS _patches)
    execute_process(COMMAND ${CMAKE_COMMAND} -E env GIT_CEILING_DIRECTORIES=${CMAKE_CURRENT_BINARY_DIR}
            ${GIT_EXECUTABLE} apply --verbose --whitespace=nowarn ${_p}
        WORKING_DIRECTORY ${_tmp}
        RESULT_VARIABLE _rc OUTPUT_VARIABLE _out ERROR_VARIABLE _out)
    if (NOT _rc EQUAL 0 OR _out MATCHES "Skipped patch")
        message(FATAL_ERROR "tests: ${_p} does not apply to ${_src_dir}:\n${_out}")
    endif()
endforeach()
file(COPY_FILE "${LLAMA_DIR}/tests/backend-feature.h" "${CMAKE_CURRENT_BINARY_DIR}/backend-feature.h" ONLY_IF_DIFFERENT)
foreach(_f IN LISTS _upstream_files)
    get_filename_component(_bn "${_f}" NAME)
    file(COPY_FILE "${_tmp}/tests/test-backend-ops/${_bn}" "${_dst_dir}/${_bn}" ONLY_IF_DIFFERENT)
endforeach()
file(REMOVE_RECURSE ${_tmp})

set(_tbo_sources
    ${_dst_dir}/main.cpp
    ${_dst_dir}/common.cpp
    ${_dst_dir}/example.cpp)
foreach(_grp gemm conv attention recurrent fusion other)
    set(_wrap "${_dst_dir}/${_grp}-hex.cpp")
    set(_wrap_content "#include \"${_grp}.cpp\"\n#include \"hexagon-ops/${_grp}.inc\"\n")
    file(WRITE "${_wrap}.tmp" "${_wrap_content}")
    file(COPY_FILE "${_wrap}.tmp" "${_wrap}" ONLY_IF_DIFFERENT)
    file(REMOVE "${_wrap}.tmp")
    list(APPEND _tbo_sources "${_wrap}")
endforeach()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${LLAMA_DIR}/tests/backend-feature.h ${_upstream_files} ${_patches} ${_hex_incs})

add_executable(test-backend-ops-hex ${_tbo_sources})
target_include_directories(test-backend-ops-hex PRIVATE
    ${_dst_dir}
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${LLAMA_DIR}/tests)
find_package(Threads REQUIRED)
target_link_libraries(test-backend-ops-hex PRIVATE llama llama-common Threads::Threads)

# Metadata of persistent buffers must not grow as graphs are allocated again (run on the target).
add_executable(test-hexagon-metadata test-hexagon-metadata.cpp)
target_link_libraries(test-hexagon-metadata PRIVATE ggml)

# A row of a quantized mat-mul gets the same bits for one to four rows (run on the target).
add_executable(test-hexagon-mm-rows test-hexagon-mm-rows.cpp)
target_link_libraries(test-hexagon-mm-rows PRIVATE ggml)

# Graph lowering gives the same result with the fork's fast transactions as with upstream's loops
# (run on the target).
add_executable(test-hexagon-lower test-hexagon-lower.cpp)
target_link_libraries(test-hexagon-lower PRIVATE ggml)

# The scheduler splits ARANGE, SCALE and the final integer cast across two devices.
add_executable(test-hexagon-index-split test-hexagon-index-split.cpp)
target_link_libraries(test-hexagon-index-split PRIVATE ggml)

# Asynchronous profiles must retain the shape of each submitted graph.
add_executable(test-hexagon-profile test-hexagon-profile.cpp)
target_link_libraries(test-hexagon-profile PRIVATE ggml)

# Splitting a graph at a projection must preserve a shared normalization result.
add_executable(test-hexagon-split-norm test-hexagon-split-norm.cpp)
target_link_libraries(test-hexagon-split-norm PRIVATE ggml)

# State and convolution outputs must survive a graph-view boundary.
add_executable(test-hexagon-split-state test-hexagon-split-state.cpp)
target_link_libraries(test-hexagon-split-state PRIVATE ggml)

# Compare the host packers directly without requiring a DSP session.
set(_hexagon_src ${CMAKE_CURRENT_SOURCE_DIR}/../ggml/src/ggml-hexagon)
foreach(kind norm state)
    target_include_directories(test-hexagon-split-${kind} PRIVATE ${_hexagon_src} ${LLAMA_DIR}/ggml/src)
endforeach()
add_executable(test-hexagon-repack test-hexagon-repack.cpp ${_hexagon_src}/htp-repack.cpp)
target_include_directories(test-hexagon-repack PRIVATE ${_hexagon_src} ${LLAMA_DIR}/ggml/src)
find_package(Threads REQUIRED)
target_compile_features(test-hexagon-repack PRIVATE cxx_std_17)
target_link_libraries(test-hexagon-repack PRIVATE ggml-base Threads::Threads)

if (NOT CMAKE_CROSSCOMPILING)
    add_test(NAME hexagon-backend-ops-groups COMMAND test-backend-ops-hex --check-groups)
    add_test(NAME hexagon-backend-ops-groups-long COMMAND test-backend-ops-hex --check-groups)
    set_tests_properties(hexagon-backend-ops-groups-long PROPERTIES ENVIRONMENT "GGML_TEST_LONG_OPS=1")
    add_test(NAME hexagon-preempt-build-id COMMAND ${CMAKE_COMMAND} -P ${CMAKE_CURRENT_SOURCE_DIR}/test-hexagon-build-id.cmake)
    add_test(NAME hexagon-repack COMMAND test-hexagon-repack)
    if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
        # Pure C11 DSP preemption state/runtime/HMX tests (no Hexagon SDK required).
        add_executable(test-hexagon-preempt-dsp test-hexagon-preempt-dsp.c test-hexagon-preempt-batch.c)
        target_include_directories(test-hexagon-preempt-dsp PRIVATE ${_hexagon_src} ${_hexagon_src}/htp ${_hexagon_src}/stub)
        target_compile_features(test-hexagon-preempt-dsp PRIVATE c_std_11)
        add_test(NAME hexagon-preempt-dsp COMMAND test-hexagon-preempt-dsp)

        # Interpose only in the native test executable, never in the backend.
        add_executable(test-hexagon-repack-failure test-hexagon-repack-failure.cpp ${_hexagon_src}/htp-repack.cpp)
        target_include_directories(test-hexagon-repack-failure PRIVATE ${_hexagon_src} ${LLAMA_DIR}/ggml/src)
        target_compile_features(test-hexagon-repack-failure PRIVATE cxx_std_17)
        target_link_libraries(test-hexagon-repack-failure PRIVATE ggml ggml-base Threads::Threads ${CMAKE_DL_LIBS})
        if (GGML_HEXAGON_STUB)
            target_compile_definitions(test-hexagon-repack-failure PRIVATE GGML_HEXAGON_STUB)
            add_dependencies(test-hexagon-repack-failure ggml-hexagon)
            add_executable(test-hexagon-io-trace test-hexagon-io-trace.cpp)
            target_link_libraries(test-hexagon-io-trace PRIVATE ggml)
            add_dependencies(test-hexagon-io-trace ggml-hexagon)
            add_test(NAME hexagon-io-trace COMMAND test-hexagon-io-trace)
            add_executable(test-hexagon-mmap-extra test-hexagon-mmap-extra.cpp)
            target_include_directories(test-hexagon-mmap-extra PRIVATE ${LLAMA_DIR}/ggml/src ${_hexagon_src} ${_hexagon_src}/stub)
            target_compile_features(test-hexagon-mmap-extra PRIVATE cxx_std_17)
            set_target_properties(test-hexagon-mmap-extra PROPERTIES ENABLE_EXPORTS ON)
            target_link_libraries(test-hexagon-mmap-extra PRIVATE ggml ${CMAKE_DL_LIBS})
            add_dependencies(test-hexagon-mmap-extra ggml-hexagon)
            foreach(suite extra event unmap allreduce inflight)
                add_test(NAME hexagon-mmap-${suite} COMMAND test-hexagon-mmap-extra ${suite})
                set_tests_properties(hexagon-mmap-${suite} PROPERTIES TIMEOUT 25)
            endforeach()
            add_executable(test-hexagon-preempt-host test-hexagon-preempt-host.cpp)
            target_include_directories(test-hexagon-preempt-host PRIVATE ${LLAMA_DIR}/ggml/src ${_hexagon_src} ${_hexagon_src}/stub)
            target_compile_features(test-hexagon-preempt-host PRIVATE cxx_std_17)
            set_target_properties(test-hexagon-preempt-host PROPERTIES ENABLE_EXPORTS ON)
            target_link_libraries(test-hexagon-preempt-host PRIVATE ggml Threads::Threads ${CMAKE_DL_LIBS})
            add_dependencies(test-hexagon-preempt-host ggml-hexagon)
            if (GGML_HEXAGON_HTP_YIELD_IN_OPS)
                set(_callback_test callback_rejected)
            else()
                set(_callback_test callback_allowed)
            endif()
            foreach(suite handshake wrong_skel fatal_and_quarantine scheduler_status scheduler_hostbuf
                          multi_dev_fences quarantine_isolation quarantine_hostbuf virt_copy_quarantine
                          unmap_and_post_start ${_callback_test} callback_unbudgeted)
                add_test(NAME hexagon-preempt-host-${suite} COMMAND test-hexagon-preempt-host ${suite})
                set_tests_properties(hexagon-preempt-host-${suite} PROPERTIES TIMEOUT 25)
            endforeach()
            if (GGML_HEXAGON_AUTOPREEMPT)
                set(_unsupported_arch "")
                if ("v81" IN_LIST GGML_HEXAGON_HTP_ARCHS)
                    set(_unsupported_arch "81")
                else()
                    foreach(_a IN LISTS GGML_HEXAGON_HTP_ARCHS)
                        if (NOT _a STREQUAL "v73")
                            string(SUBSTRING "${_a}" 1 2 _unsupported_arch)
                            break()
                        endif()
                    endforeach()
                endif()
                if (_unsupported_arch)
                    add_test(NAME hexagon-preempt-host-forced-unsupported COMMAND test-hexagon-preempt-host unsupported)
                    set_tests_properties(hexagon-preempt-host-forced-unsupported PROPERTIES
                        TIMEOUT 25 ENVIRONMENT "GGML_HEXAGON_AUTOPREEMPT=1;GGML_HEXAGON_ARCH=${_unsupported_arch}")
                endif()
                if ("v73" IN_LIST GGML_HEXAGON_HTP_ARCHS)
                    foreach(suite handshake wrong_skel fatal_and_quarantine scheduler_hostbuf virt_copy_quarantine callback_rejected)
                        add_test(NAME hexagon-preempt-host-forced-${suite} COMMAND test-hexagon-preempt-host ${suite})
                        set_tests_properties(hexagon-preempt-host-forced-${suite} PROPERTIES
                            TIMEOUT 25
                            ENVIRONMENT "GGML_HEXAGON_AUTOPREEMPT=1;GGML_HEXAGON_ARCH=73")
                    endforeach()
                endif()
            endif()
            if ("v73" IN_LIST GGML_HEXAGON_HTP_ARCHS)
                target_compile_definitions(test-hexagon-split-state PRIVATE GGML_HEXAGON_STUB)
                foreach(ms 0 25)
                    add_test(NAME hexagon-mm-budget-${ms} COMMAND test-hexagon-split-state HTP0 --mm-budget)
                    set_tests_properties(hexagon-mm-budget-${ms} PROPERTIES ENVIRONMENT
                        "GGML_HEXAGON_ARCH=73;GGML_HEXAGON_OPFUSION=1;GGML_HEXAGON_MM_SELECT=1;GGML_HEXAGON_OP_BUDGET_MS=${ms}")
                endforeach()
                add_test(NAME hexagon-mm-budget-auto COMMAND test-hexagon-split-state HTP0 --mm-budget)
                set_tests_properties(hexagon-mm-budget-auto PROPERTIES ENVIRONMENT
                    "GGML_HEXAGON_ARCH=73;GGML_HEXAGON_OPFUSION=1;GGML_HEXAGON_MM_SELECT=3;GGML_HEXAGON_OP_BUDGET_MS=25")
                add_test(NAME hexagon-ssm-alloc COMMAND test-hexagon-split-state HTP0 --ssm-alloc)
                add_test(NAME hexagon-ssm-alloc-mm-only COMMAND test-hexagon-split-state HTP0 --ssm-alloc)
                set_tests_properties(hexagon-ssm-alloc PROPERTIES ENVIRONMENT "GGML_HEXAGON_ARCH=73;GGML_HEXAGON_OPFUSION=1")
                set_tests_properties(hexagon-ssm-alloc-mm-only PROPERTIES ENVIRONMENT "GGML_HEXAGON_ARCH=73;GGML_HEXAGON_OPFUSION=16")
            endif()
            add_test(NAME hexagon-split-state-plan COMMAND test-hexagon-split-state HTP0 --plan-only)
            add_test(NAME hexagon-split-norm-plan COMMAND test-hexagon-split-norm HTP0 --plan-only)
            foreach(kind norm state)
                add_test(NAME hexagon-split-${kind}-partial COMMAND test-hexagon-split-${kind} HTP0 --plan-only)
                set_tests_properties(hexagon-split-${kind}-partial PROPERTIES ENVIRONMENT "GGML_HEXAGON_OPFUSION=4")
            endforeach()
            # Exercise the inherited-off case. Both tests must enable profiling themselves.
            set_tests_properties(hexagon-split-state-plan hexagon-split-norm-plan PROPERTIES
                ENVIRONMENT "GGML_HEXAGON_PROFILE=0" FAIL_REGULAR_EXPRESSION "Profiling mode 0 ")
        endif()
        add_test(NAME hexagon-repack-failure COMMAND test-hexagon-repack-failure)
    endif()
endif()
