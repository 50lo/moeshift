# lode: coding agent for lode-server, installed next to it

add_executable(lode agent.cpp agent-tools.cpp)
target_include_directories(lode PRIVATE ${CMAKE_SOURCE_DIR}/vendor)
find_package(CURL 7.85 REQUIRED)
find_package(Threads REQUIRED)
target_link_libraries(lode PRIVATE CURL::libcurl edit Threads::Threads)
target_compile_features(lode PRIVATE cxx_std_17)

# Optional, so that a build of the server alone can still be installed
install(TARGETS lode RUNTIME DESTINATION bin COMPONENT lode OPTIONAL)
