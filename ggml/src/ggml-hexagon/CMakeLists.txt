set(TARGET_NAME ggml-hexagon)

set(HEXAGON_HOST_SOURCES
    ggml-hexagon.cpp
    htp-budget.cpp
    htp-budget.h
    htp-v73-policy.h
    htp-v73-lower.h
    htp-common.h
    htp-kparams.cpp
    htp-kparams.h
    htp-opnode.cpp
    htp-opnode.h
    htp-fusion.cpp
    htp-fusion.h
    htp-fusa-fusion.h
    htp-lower.cpp
    htp-lower.h
    htp-repack.cpp
    htp-repack.h
    htp-fusa-repack.h
    htp-fusa-mmap.h
    htp-preempt-host.h
    htp-preempt-session.h
    htp-drv.h
    ../../include/ggml-hexagon.h)

option(GGML_HEXAGON_AUTOPREEMPT "ggml-hexagon: enable autonomous preemption protocol and v73 implementation" OFF)
set(GGML_HEXAGON_AUTOPREEMPT_VERSION 2)
if (GGML_HEXAGON_AUTOPREEMPT)
    set(_htp_ap_tag "1")
else()
    set(_htp_ap_tag "0")
endif()

if (GGML_HEXAGON_STUB)
    message(STATUS "hexagon: building with stubbed HTP/FastRPC (no Hexagon SDK)")

    ggml_add_backend_library(${TARGET_NAME}
        ${HEXAGON_HOST_SOURCES}
        stub/htp-drv-stub.cpp)

    target_include_directories(${TARGET_NAME} PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/stub
        ${CMAKE_CURRENT_SOURCE_DIR}/htp)
    target_compile_definitions(${TARGET_NAME} PRIVATE
        GGML_HEXAGON_STUB=1
        GGML_HEXAGON_BUILD_ID="f.stub.ap${_htp_ap_tag}"
        GGML_HEXAGON_SERIES_ID=2
        GGML_HEXAGON_AUTOPREEMPT_ENABLED=${_htp_ap_tag}
        GGML_HEXAGON_AUTOPREEMPT_VERSION=${GGML_HEXAGON_AUTOPREEMPT_VERSION})
    return()
endif()

file(TO_CMAKE_PATH "${HEXAGON_SDK_ROOT}"   HEXAGON_SDK_ROOT)
file(TO_CMAKE_PATH "${HEXAGON_TOOLS_ROOT}" HEXAGON_TOOLS_ROOT)

if (NOT IS_DIRECTORY "${HEXAGON_SDK_ROOT}")
    message(FATAL_ERROR "Make sure HEXAGON_SDK_ROOT point to the correct Hexagon SDK installation.")
endif()

if (NOT IS_DIRECTORY "${HEXAGON_TOOLS_ROOT}")
    message("Try to read HEXAGON_TOOLS_ROOT from hexagon_sdk.json")
    file(READ "${HEXAGON_SDK_ROOT}/hexagon_sdk.json" HEXAGON_SDK_CONFIG_PATH)
    string(JSON HEXAGON_TOOLS_PATH GET ${HEXAGON_SDK_CONFIG_PATH} "root" "tools" "info" 0 "path")
    message("Found HEXAGON_TOOLS_PATH: ${HEXAGON_TOOLS_PATH}")
    set(HEXAGON_TOOLS_ROOT "${HEXAGON_SDK_ROOT}/${HEXAGON_TOOLS_PATH}")
    file(TO_CMAKE_PATH "${HEXAGON_TOOLS_ROOT}" HEXAGON_TOOLS_ROOT)
    if (NOT IS_DIRECTORY "${HEXAGON_TOOLS_ROOT}")
        message(FATAL_ERROR "Make sure HEXAGON_TOOLS_ROOT point to the correct Hexagon SDK installation.")
    endif()
endif()

include(${HEXAGON_SDK_ROOT}/build/cmake/hexagon_fun.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/htp/cmake-qaic.cmake)
include(ExternalProject)
find_package(Python3 REQUIRED COMPONENTS Interpreter)

option(GGML_HEXAGON_HTP_DEBUG  "ggml-hexagon: enable HTP debug output" OFF)
option(GGML_HEXAGON_HTP_YIELD_BETWEEN_OPS "ggml-hexagon: release VTCM and HMX on request between ops, not only between op batches" OFF)
option(GGML_HEXAGON_HTP_YIELD_IN_CPY "ggml-hexagon: release VTCM and HMX on request within non-contiguous copies" OFF)
option(GGML_HEXAGON_HTP_YIELD_IN_OPS "ggml-hexagon: release VTCM and HMX on request inside long ops (flash attention), between completed output blocks" OFF)
if (GGML_HEXAGON_HTP_YIELD_IN_CPY AND NOT GGML_HEXAGON_HTP_YIELD_BETWEEN_OPS)
    message(FATAL_ERROR "GGML_HEXAGON_HTP_YIELD_IN_CPY requires GGML_HEXAGON_HTP_YIELD_BETWEEN_OPS")
endif()
if (GGML_HEXAGON_HTP_YIELD_IN_OPS AND NOT GGML_HEXAGON_HTP_YIELD_BETWEEN_OPS)
    message(FATAL_ERROR "GGML_HEXAGON_HTP_YIELD_IN_OPS requires GGML_HEXAGON_HTP_YIELD_BETWEEN_OPS")
endif()
set(GGML_HEXAGON_HTP_BUILD_TYPE "Release" CACHE STRING "ggml-hexagon: HTP skel build type (Release, RelWithDebInfo, Debug)")
set(GGML_HEXAGON_HTP_CERT  "$ENV{HEXAGON_HTP_CERT}" CACHE PATH "ggml-hexagon: enable HTP library signing using certificate")

# Older DSP firmware needs skels built against the SDK it was built with.
# For example SDK 5.5.x has toolv87 prebuilts and no QuRT for v79/v81/v85.
set(GGML_HEXAGON_TOOLV     "toolv21"             CACHE STRING "ggml-hexagon: Hexagon SDK prebuilt lib dir prefix (toolv21, toolv87, ...)")
set(GGML_HEXAGON_HTP_ARCHS "v73;v75;v79;v81;v85" CACHE STRING "ggml-hexagon: Hexagon archs to build libggml-htp skels for")
# The CPU side needs SDK 6.x headers (remote_system_request, FASTRPC_MAP_FD_DELAYED_EXTENDED, fastrpc_domain). The skels can use an older SDK.
set(GGML_HEXAGON_HTP_SDK_ROOT   "${HEXAGON_SDK_ROOT}"   CACHE PATH "ggml-hexagon: Hexagon SDK used to build the libggml-htp skels")
set(GGML_HEXAGON_HTP_TOOLS_ROOT "${HEXAGON_TOOLS_ROOT}" CACHE PATH "ggml-hexagon: Hexagon tools used to build the libggml-htp skels")
if (NOT GGML_HEXAGON_HTP_SDK_ROOT STREQUAL HEXAGON_SDK_ROOT)
    message(STATUS "hexagon: using ${HEXAGON_SDK_ROOT} for building libggml-hexagon")
endif()
message(STATUS "hexagon: using ${GGML_HEXAGON_HTP_SDK_ROOT} and ${GGML_HEXAGON_HTP_TOOLS_ROOT} for building libggml-htp skels")
# Functional safety firmware only loads libraries with an SWIV CRC section. htp-swiv.py embeds one;
# set this to the firmware's swiv_build_utility.py to embed it with that instead.
set(GGML_HEXAGON_SWIV_UTILITY "$ENV{SWIV_BUILD_UTILITY}" CACHE FILEPATH "ggml-hexagon: embed the SWIV CRC into HTP libraries with this script instead of htp-swiv.py")

# Host library and skels embed the same build ID; the host checks it when it opens a session.
# GGML_HEXAGON_BUILD_SRC_ID identifies the sources (set by the top-level project); the rest is the skel configuration.
if (NOT GGML_HEXAGON_BUILD_SRC_ID)
    set(GGML_HEXAGON_BUILD_SRC_ID "unknown")
endif()
get_filename_component(_htp_sdk_ver "${GGML_HEXAGON_HTP_SDK_ROOT}" NAME)
get_filename_component(_htp_tools_ver "${GGML_HEXAGON_HTP_TOOLS_ROOT}" NAME)
set(_htp_yield "y")
foreach(_opt GGML_HEXAGON_HTP_YIELD_BETWEEN_OPS GGML_HEXAGON_HTP_YIELD_IN_CPY GGML_HEXAGON_HTP_YIELD_IN_OPS GGML_HEXAGON_HTP_DEBUG)
    if (${_opt})
        string(APPEND _htp_yield "1")
    else()
        string(APPEND _htp_yield "0")
    endif()
endforeach()
set(GGML_HEXAGON_BUILD_ID "f.${GGML_HEXAGON_BUILD_SRC_ID}.${_htp_yield}.ap${_htp_ap_tag}.sdk${_htp_sdk_ver}.tools${_htp_tools_ver}.${GGML_HEXAGON_TOOLV}")
message(STATUS "hexagon: build ID ${GGML_HEXAGON_BUILD_ID}")
file(WRITE ${CMAKE_BINARY_DIR}/hexagon-build-id.txt "${GGML_HEXAGON_BUILD_ID}\n")

add_library(htp_iface OBJECT
    ${CMAKE_CURRENT_BINARY_DIR}/htp_iface_stub.c)

set_target_properties(htp_iface PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(htp_iface PUBLIC
    ${HEXAGON_SDK_ROOT}/incs
    ${HEXAGON_SDK_ROOT}/utils/examples
    ${CMAKE_CURRENT_SOURCE_DIR}/htp
    ${CMAKE_CURRENT_BINARY_DIR})
target_include_directories(htp_iface PRIVATE
    ${HEXAGON_SDK_ROOT}/incs/stddef)

build_idl(htp/htp_iface.idl htp_iface)

if (CMAKE_SYSTEM_NAME MATCHES Android)
    target_link_options(htp_iface PUBLIC -llog -ldl)
elseif (CMAKE_SYSTEM_NAME MATCHES Windows)
    target_precompile_headers(htp_iface PUBLIC <sal.h>)
else()
    target_link_options(htp_iface PUBLIC -ldl)
endif()

ggml_add_backend_library(${TARGET_NAME}
    ${HEXAGON_HOST_SOURCES}
    htp-drv.cpp
    libdl.h)

if (WIN32)
    # some clang-cl drivers do not predefine ARM64 macros for winnt.h
    target_compile_definitions(${TARGET_NAME} PRIVATE _M_ARM64=1 _ARM64_=1)
endif()

target_link_libraries(${TARGET_NAME} PRIVATE htp_iface)
target_compile_definitions(${TARGET_NAME} PRIVATE GGML_HEXAGON_BUILD_ID="${GGML_HEXAGON_BUILD_ID}"
    GGML_HEXAGON_SERIES_ID=2
    GGML_HEXAGON_AUTOPREEMPT_ENABLED=${_htp_ap_tag}
    GGML_HEXAGON_AUTOPREEMPT_VERSION=${GGML_HEXAGON_AUTOPREEMPT_VERSION}
    $<$<BOOL:${GGML_HEXAGON_HTP_YIELD_IN_OPS}>:GGML_HEXAGON_HTP_YIELD_IN_OPS>)

target_include_directories(${TARGET_NAME} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/htp ${CMAKE_CURRENT_BINARY_DIR})
target_include_directories(${TARGET_NAME} SYSTEM PRIVATE ${HEXAGON_SDK_ROOT}/incs/stddef)

# Build HTP skels
set(HTP_SKELS)
set(HTP_PROJECTS)
function(build_htp_skel V)
    ExternalProject_Add(htp-${V}
        SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/htp BUILD_ALWAYS ON
        CMAKE_ARGS
            -DCMAKE_BUILD_TYPE=${GGML_HEXAGON_HTP_BUILD_TYPE}
            -DCMAKE_TOOLCHAIN_FILE=${CMAKE_CURRENT_SOURCE_DIR}/htp/cmake-toolchain.cmake
            -DCMAKE_INSTALL_LIBDIR=${CMAKE_CURRENT_BINARY_DIR}
            -DHEXAGON_SDK_ROOT=${GGML_HEXAGON_HTP_SDK_ROOT}
            -DHEXAGON_TOOLS_ROOT=${GGML_HEXAGON_HTP_TOOLS_ROOT}
            -DHEXAGON_HTP_DEBUG=${GGML_HEXAGON_HTP_DEBUG}
            -DHEXAGON_HTP_YIELD_BETWEEN_OPS=${GGML_HEXAGON_HTP_YIELD_BETWEEN_OPS}
            -DHEXAGON_HTP_YIELD_IN_CPY=${GGML_HEXAGON_HTP_YIELD_IN_CPY}
            -DHEXAGON_HTP_YIELD_IN_OPS=${GGML_HEXAGON_HTP_YIELD_IN_OPS}
            -DDSP_VERSION=${V}
            -DPython3_EXECUTABLE=${Python3_EXECUTABLE}
            -DHEXAGON_SWIV_UTILITY=${GGML_HEXAGON_SWIV_UTILITY}
            -DHEXAGON_BUILD_ID=${GGML_HEXAGON_BUILD_ID}
            -DHEXAGON_AUTOPREEMPT=${GGML_HEXAGON_AUTOPREEMPT}
            -DHEXAGON_AUTOPREEMPT_VERSION=${GGML_HEXAGON_AUTOPREEMPT_VERSION}
            -DPREBUILT_LIB_DIR="${GGML_HEXAGON_TOOLV}_${V}")
    list(APPEND HTP_SKELS ${CMAKE_CURRENT_BINARY_DIR}/libggml-htp-${V}.so)
    list(APPEND HTP_PROJECTS htp-${V})
    set(HTP_SKELS ${HTP_SKELS} PARENT_SCOPE)
    set(HTP_PROJECTS ${HTP_PROJECTS} PARENT_SCOPE)
endfunction()

foreach(V IN LISTS GGML_HEXAGON_HTP_ARCHS)
    build_htp_skel(${V})
endforeach()

# Install Hexagon skels required at runtime
install(FILES ${HTP_SKELS} TYPE LIB)

if (CMAKE_SYSTEM_NAME MATCHES Windows AND GGML_HEXAGON_HTP_CERT)
    file(TO_CMAKE_PATH "$ENV{WINDOWS_SDK_BIN}/arm64"      WINSDK_BIN0_ARM64)
    file(TO_CMAKE_PATH "$ENV{WINDOWS_SDK_BIN}/x86"        WINSDK_BIN0_X86)
    file(TO_CMAKE_PATH "$ENV{WindowsSdkVerBinPath}/arm64" WINSDK_BIN1_ARM64)
    file(TO_CMAKE_PATH "$ENV{WindowsSdkVerBinPath}/x86"   WINSDK_BIN1_X86)

    set(WINSDK_PATHS ${WINSDK_BIN0_ARM64} ${WINSDK_BIN0_X86} ${WINSDK_BIN1_ARM64} ${WINSDK_BIN1_X86})

    find_program(INF2CAT  NAMES inf2cat.exe  PATHS ${WINSDK_PATHS} REQUIRED)
    find_program(SIGNTOOL NAMES signtool.exe PATHS ${WINSDK_PATHS} REQUIRED)

    message(STATUS "hexagon: using ${GGML_HEXAGON_HTP_CERT} to sign libggml-htp skels")

    set(LIBGGML_HTP_CAT ${CMAKE_CURRENT_BINARY_DIR}/libggml-htp.cat)
    add_custom_target(libggml-htp-cat
        BYPRODUCTS ${LIBGGML_HTP_CAT}
        DEPENDS libggml-htp.inf ${HTP_PROJECTS}
        COMMAND ${CMAKE_COMMAND} -E copy ${CMAKE_CURRENT_SOURCE_DIR}/libggml-htp.inf ${CMAKE_CURRENT_BINARY_DIR}
        COMMAND ${INF2CAT} /driver:${CMAKE_CURRENT_BINARY_DIR} /os:10_25H2_ARM64
        COMMAND ${SIGNTOOL} sign /fd sha256 /f ${GGML_HEXAGON_HTP_CERT} ${LIBGGML_HTP_CAT}
        COMMENT "generating and signing libggml-htp.cat file"
        VERBATIM
    )

    add_dependencies(${TARGET_NAME} libggml-htp-cat)
    install(FILES ${LIBGGML_HTP_CAT} TYPE LIB)
endif()
