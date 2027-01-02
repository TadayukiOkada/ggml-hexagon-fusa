# The upstream test writes fixed filenames. Keep concurrent CTest invocations independent.
cmake_minimum_required(VERSION 3.21)
string(RANDOM LENGTH 24 run_id)
set(work "${CMAKE_CURRENT_BINARY_DIR}/query-embed-${run_id}")
file(MAKE_DIRECTORY "${work}")
execute_process(COMMAND "${TEST}" "${CLI}" WORKING_DIRECTORY "${work}"
                RESULT_VARIABLE result TIMEOUT 90)
file(REMOVE_RECURSE "${work}")
if(NOT result STREQUAL "0")
    message(FATAL_ERROR "Query embedding test failed (${result})")
endif()
