# Coding agent for the moeshift server, installed next to it

add_executable(moeshift-agent agent.cpp agent-tools.cpp)
target_include_directories(moeshift-agent PRIVATE ${CMAKE_SOURCE_DIR}/vendor)
# libedit is part of macOS
target_link_libraries(moeshift-agent PRIVATE cpp-httplib edit ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(moeshift-agent PRIVATE cxx_std_17)

# Optional, so that a build of the server alone can still be installed
install(TARGETS moeshift-agent RUNTIME DESTINATION bin COMPONENT moeshift OPTIONAL)
