include_directories(${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_BINARY_DIR})

# server-context containing the core server logic, used by the moeshift worker

set(TARGET server-context)

add_library(${TARGET} STATIC
    server-chat.cpp
    server-chat.h
    server-task.cpp
    server-task.h
    server-queue.cpp
    server-queue.h
    server-common.cpp
    server-common.h
    server-context.cpp
    server-context.h
)

if (BUILD_SHARED_LIBS)
    set_target_properties(${TARGET} PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()

target_include_directories(${TARGET} PUBLIC ../mtmd)
target_include_directories(${TARGET} PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(${TARGET} PRIVATE llama-common mtmd ${CMAKE_THREAD_LIBS_INIT})

# moeshift: localhost OpenAI-compatible server and model worker

# Source archives carry the release version; untagged/dirty checkouts are development builds.
file(STRINGS "${CMAKE_SOURCE_DIR}/moeshift-version.txt" MOESHIFT_VERSION LIMIT_COUNT 1)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_SOURCE_DIR}/moeshift-version.txt")
if (EXISTS "${CMAKE_SOURCE_DIR}/.git")
    execute_process(COMMAND git describe --tags --exact-match HEAD
        WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" OUTPUT_VARIABLE MOESHIFT_TAG OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
    execute_process(COMMAND git diff --quiet HEAD WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" RESULT_VARIABLE MOESHIFT_DIRTY)
    if (NOT MOESHIFT_TAG STREQUAL "v${MOESHIFT_VERSION}" OR NOT MOESHIFT_DIRTY EQUAL 0)
        string(APPEND MOESHIFT_VERSION "-dev")
        # Name the build's commit, so installed development builds can be told apart.
        if (NOT LLAMA_BUILD_COMMIT STREQUAL "unknown")
            string(APPEND MOESHIFT_VERSION "+${LLAMA_BUILD_COMMIT}")
            if (NOT MOESHIFT_DIRTY EQUAL 0)
                string(APPEND MOESHIFT_VERSION ".dirty")
            endif()
        endif()
    endif()
endif()
configure_file(moeshift-version.h.in moeshift-version.h @ONLY)

add_executable(moeshift
    server-les.cpp
    server-les-router.cpp
    server-http-proxy.cpp
    server-http.cpp
)
set_target_properties(moeshift PROPERTIES OUTPUT_NAME moeshift INSTALL_RPATH "@loader_path/../lib")

target_link_libraries(moeshift PRIVATE
    server-context
    llama-common
    cpp-httplib
    ${CMAKE_THREAD_LIBS_INIT}
)

target_include_directories(moeshift PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/vendor
    ${CMAKE_CURRENT_BINARY_DIR}
)

target_compile_features(moeshift PRIVATE cxx_std_17)

if (APPLE AND GGML_METAL)
    target_sources(moeshift PRIVATE gpu-keepalive.mm gpu-keepalive.h)
    set_source_files_properties(gpu-keepalive.mm PROPERTIES LANGUAGE CXX COMPILE_OPTIONS "-x;objective-c++;-fobjc-arc")
    target_compile_definitions(moeshift PRIVATE LLAMA_LES_METAL_KEEPALIVE)
    target_link_libraries(moeshift PRIVATE "-framework Foundation" "-framework Metal")
endif()

install(TARGETS moeshift RUNTIME DESTINATION bin COMPONENT moeshift)
install(FILES ${CMAKE_SOURCE_DIR}/configs/moeshift.json
    DESTINATION share/moeshift COMPONENT moeshift)
install(FILES ${CMAKE_SOURCE_DIR}/tools/moe/experts.py ${CMAKE_SOURCE_DIR}/tools/moe/onboarding.py
    DESTINATION share/moeshift/tools/moe COMPONENT moeshift)
install(DIRECTORY ${CMAKE_SOURCE_DIR}/gguf-py/gguf
    DESTINATION share/moeshift/gguf-py COMPONENT moeshift
    FILES_MATCHING PATTERN "*.py" PATTERN "__pycache__" EXCLUDE)

install(FILES ${CMAKE_SOURCE_DIR}/LICENSE
    DESTINATION share/moeshift/licenses COMPONENT moeshift)
install(DIRECTORY ${CMAKE_SOURCE_DIR}/licenses/
    DESTINATION share/moeshift/licenses COMPONENT moeshift)
install(FILES ${CMAKE_SOURCE_DIR}/gguf-py/LICENSE
    DESTINATION share/moeshift/licenses
    RENAME LICENSE-gguf-py COMPONENT moeshift)
