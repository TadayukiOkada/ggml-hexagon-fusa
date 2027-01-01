# Same cpp-httplib commit as the pinned NeMo submodule (includes WebSockets).
# Fetch only for optional HTTP builds; CLI-only builds remain offline-capable.
include(FetchContent)
function(fusa_http_dependency output)
    # Read the gitlink from the same tree as git archive, even when the nested
    # submodule is not initialized. The HTTP dependency moves with NeMo.
    execute_process(
        COMMAND "${GIT_EXECUTABLE}" -C "${NEMO_DIR}" rev-parse --verify HEAD:third_party/cpp-httplib
        OUTPUT_VARIABLE _http_commit OUTPUT_STRIP_TRAILING_WHITESPACE
        COMMAND_ERROR_IS_FATAL ANY)
    FetchContent_Declare(fusa_httplib
        GIT_REPOSITORY https://github.com/yhirose/cpp-httplib.git
        GIT_TAG "${_http_commit}"
        GIT_PROGRESS OFF
        SOURCE_SUBDIR fusa-no-cmake)
    FetchContent_MakeAvailable(fusa_httplib)
    set(${output} "${fusa_httplib_SOURCE_DIR}" PARENT_SCOPE)
endfunction()
