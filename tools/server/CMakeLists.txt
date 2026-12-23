include_directories(${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_BINARY_DIR})

# server-context containing the core server logic, used by the lode-server worker process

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

# lode-server: localhost OpenAI-compatible server and model worker

# Source archives carry the release version; untagged/dirty checkouts are development builds.
file(STRINGS "${CMAKE_SOURCE_DIR}/lode-version.txt" LODE_VERSION LIMIT_COUNT 1)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_SOURCE_DIR}/lode-version.txt")
if (EXISTS "${CMAKE_SOURCE_DIR}/.git")
    execute_process(COMMAND git describe --tags --exact-match HEAD
        WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" OUTPUT_VARIABLE LODE_TAG OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
    execute_process(COMMAND git diff --quiet HEAD WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" RESULT_VARIABLE LODE_DIRTY)
    if (NOT LODE_TAG STREQUAL "v${LODE_VERSION}" OR NOT LODE_DIRTY EQUAL 0)
        string(APPEND LODE_VERSION "-dev")
        # Name the build's commit, so installed development builds can be told apart.
        if (NOT LLAMA_BUILD_COMMIT STREQUAL "unknown")
            string(APPEND LODE_VERSION "+${LLAMA_BUILD_COMMIT}")
            if (NOT LODE_DIRTY EQUAL 0)
                string(APPEND LODE_VERSION ".dirty")
            endif()
        endif()
    endif()
endif()
configure_file(lode-version.h.in lode-version.h @ONLY)

add_executable(lode-server
    server-les.cpp
    server-les-router.cpp
    server-http-proxy.cpp
    server-http.cpp
)
set_target_properties(lode-server PROPERTIES OUTPUT_NAME lode-server INSTALL_RPATH "@loader_path/../lib")

target_link_libraries(lode-server PRIVATE
    server-context
    llama-common
    cpp-httplib
    ${CMAKE_THREAD_LIBS_INIT}
)

target_include_directories(lode-server PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/vendor
    ${CMAKE_CURRENT_BINARY_DIR}
)

target_compile_features(lode-server PRIVATE cxx_std_17)

if (APPLE AND GGML_METAL)
    target_sources(lode-server PRIVATE gpu-keepalive.mm gpu-keepalive.h)
    set_source_files_properties(gpu-keepalive.mm PROPERTIES LANGUAGE CXX COMPILE_OPTIONS "-x;objective-c++;-fobjc-arc")
    target_compile_definitions(lode-server PRIVATE LLAMA_LES_METAL_KEEPALIVE)
    target_link_libraries(lode-server PRIVATE "-framework Foundation" "-framework Metal")

    add_executable(lode-fan-helper EXCLUDE_FROM_ALL fan-boost-helper.mm)
    set_source_files_properties(fan-boost-helper.mm PROPERTIES LANGUAGE CXX COMPILE_OPTIONS "-x;objective-c++;-fobjc-arc")
    target_compile_features(lode-fan-helper PRIVATE cxx_std_17)
    target_link_libraries(lode-fan-helper PRIVATE "-framework Foundation" "-framework IOKit")
endif()

install(TARGETS lode-server RUNTIME DESTINATION bin COMPONENT lode)
install(FILES ${CMAKE_SOURCE_DIR}/configs/lode.json
    DESTINATION share/lode COMPONENT lode)
install(FILES ${CMAKE_SOURCE_DIR}/tools/moe/experts.py ${CMAKE_SOURCE_DIR}/tools/moe/onboarding.py
    DESTINATION share/lode/tools/moe COMPONENT lode)
install(DIRECTORY ${CMAKE_SOURCE_DIR}/gguf-py/gguf
    DESTINATION share/lode/gguf-py COMPONENT lode
    FILES_MATCHING PATTERN "*.py" PATTERN "__pycache__" EXCLUDE)

install(FILES ${CMAKE_SOURCE_DIR}/LICENSE
    DESTINATION share/lode/licenses COMPONENT lode)
install(DIRECTORY ${CMAKE_SOURCE_DIR}/licenses/
    DESTINATION share/lode/licenses COMPONENT lode)
install(FILES ${CMAKE_SOURCE_DIR}/gguf-py/LICENSE
    DESTINATION share/lode/licenses
    RENAME LICENSE-gguf-py COMPONENT lode)
