# dependencies

find_package(Threads REQUIRED)

# flags

llama_add_compile_flags()

# tools

add_subdirectory(mtmd)
if (LLAMA_BUILD_SERVER)
    add_subdirectory(server)
    if (APPLE)
        add_subdirectory(agent)
    endif()
endif()
