llama_add_compile_flags()

function(llama_build source)
    set(TEST_SOURCES ${source} ${ARGN})

    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_TARGET ${LLAMA_TEST_NAME})
    else()
        get_filename_component(TEST_TARGET ${source} NAME_WE)
    endif()

    add_executable(${TEST_TARGET} ${TEST_SOURCES})
    target_link_libraries(${TEST_TARGET} PRIVATE llama llama-common)
    # tests rely on assert() in every build type
    target_compile_options(${TEST_TARGET} PRIVATE -UNDEBUG)
    if (LLAMA_TESTS_INSTALL)
        install(TARGETS ${TEST_TARGET} RUNTIME)
    endif()
endfunction()

function(llama_test target)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_NAME ${LLAMA_TEST_NAME})
    else()
        set(TEST_NAME ${target})
    endif()

    set(TEST_TARGET ${target})

    add_test(
        NAME ${TEST_NAME}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND $<TARGET_FILE:${TEST_TARGET}>
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_NAME} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

# Builds and runs a test source file.
# Optional args:
# - NAME: name of the executable & test target (defaults to the source file name without extension)
# - LABEL: label for the test (defaults to main)
# - ARGS: arguments to pass to the test executable
# - WORKING_DIRECTORY
function(llama_build_and_test source)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    set(TEST_SOURCES ${source} ${LLAMA_TEST_UNPARSED_ARGUMENTS})

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_TARGET ${LLAMA_TEST_NAME})
    else()
        get_filename_component(TEST_TARGET ${source} NAME_WE)
    endif()

    add_executable(${TEST_TARGET} ${TEST_SOURCES})
    if (LLAMA_TESTS_INSTALL)
        install(TARGETS ${TEST_TARGET} RUNTIME)
    endif()
    target_link_libraries(${TEST_TARGET} PRIVATE llama-common)
    target_compile_options(${TEST_TARGET} PRIVATE -UNDEBUG)

    add_test(
        NAME ${TEST_TARGET}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND $<TARGET_FILE:${TEST_TARGET}>
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_TARGET} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

# Chat template, tool-call and reasoning parsing used by moeshift-agent
llama_build_and_test(test-reasoning-budget.cpp)
llama_build_and_test(test-grammar-parser.cpp)
llama_build_and_test(test-grammar-integration.cpp)
llama_build_and_test(test-llama-grammar.cpp)
llama_build_and_test(test-json-schema-to-grammar.cpp WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
target_include_directories(test-json-schema-to-grammar PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
llama_build_and_test(test-chat.cpp WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
target_include_directories(test-chat PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
target_link_libraries(test-chat PRIVATE server-context)
llama_build_and_test(test-chat-peg-parser.cpp peg-parser/simple-tokenize.cpp ARGS "(native|prefix tool names|tagged peg parser)([.].*)?")
llama_build_and_test(test-jinja.cpp)
llama_build_and_test(test-chat-auto-parser.cpp WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
llama_build_and_test(test-chat-template.cpp WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
llama_build_and_test(test-json-partial.cpp)
llama_build_and_test(
    test-peg-parser.cpp
    peg-parser/simple-tokenize.cpp
    peg-parser/test-basic.cpp
    peg-parser/test-gbnf-generation.cpp
    peg-parser/test-json-parser.cpp
    peg-parser/test-json-serialization.cpp
    peg-parser/test-python-dict-parser.cpp
    peg-parser/test-unicode.cpp
    peg-parser/tests.h
)
llama_build_and_test(test-regex-partial.cpp)

# Metal operations used by the Qwen4 graph
if (GGML_METAL)
    llama_build_and_test(test-metal-hc-fusion.cpp LABEL backend)
    llama_build_and_test(test-metal-qwen4.cpp LABEL backend)
    llama_build_and_test(test-metal-moe-phases.cpp LABEL backend)
    llama_build(test-les-active-ranges.cpp)
    target_link_libraries(test-les-active-ranges PRIVATE ggml-metal)
    llama_test(test-les-active-ranges LABEL backend)
endif()

# SSD expert streaming, caches and context state
add_executable(test-ssd-rows test-ssd-rows.cpp ../src/llama-ssd-rows.cpp)
target_include_directories(test-ssd-rows PRIVATE ../src ../ggml/src)
target_link_libraries(test-ssd-rows PRIVATE ggml-base)
target_compile_options(test-ssd-rows PRIVATE -UNDEBUG)
llama_test(test-ssd-rows WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})

add_executable(test-les-protected-cache test-les-protected-cache.cpp)
target_compile_options(test-les-protected-cache PRIVATE -UNDEBUG)
llama_test(test-les-protected-cache)

llama_build(test-recurrent-reset.cpp)
target_include_directories(test-recurrent-reset PRIVATE ${CMAKE_SOURCE_DIR}/src)
llama_test(test-recurrent-reset)

llama_build(test-kv-grow.cpp)
target_include_directories(test-kv-grow PRIVATE ${CMAKE_SOURCE_DIR}/src)
llama_test(test-kv-grow)

llama_build(test-indexer-keys.cpp)
target_include_directories(test-indexer-keys PRIVATE ${CMAKE_SOURCE_DIR}/src)
llama_test(test-indexer-keys)

llama_build(test-kv-state-compat.cpp)
target_include_directories(test-kv-state-compat PRIVATE ${CMAKE_SOURCE_DIR}/src)
llama_test(test-kv-state-compat ARGS ${CMAKE_CURRENT_SOURCE_DIR}/test-kv-state-compat.hex)

add_executable(test-moeshift-update test-moeshift-update.cpp)
target_link_libraries(test-moeshift-update PRIVATE cpp-httplib)
target_compile_features(test-moeshift-update PRIVATE cxx_std_17)
target_include_directories(test-moeshift-update PRIVATE ../vendor ../common ${CMAKE_BINARY_DIR}/tools/server)
target_compile_options(test-moeshift-update PRIVATE -UNDEBUG)
llama_test(test-moeshift-update)
