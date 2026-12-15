cmake_minimum_required(VERSION 3.16)
project(quantbench VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(quantbench_lib
    src/formats.cpp
    src/metrics.cpp
)
target_include_directories(quantbench_lib PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

if (MSVC)
    target_compile_options(quantbench_lib PUBLIC /W4)
else()
    target_compile_options(quantbench_lib PUBLIC -Wall -Wextra -Wpedantic)
endif()

add_executable(quantbench src/main.cpp)
target_link_libraries(quantbench PRIVATE quantbench_lib)

enable_testing()
add_executable(test_quantbench tests/test_quantbench.cpp)
target_link_libraries(test_quantbench PRIVATE quantbench_lib)
add_test(NAME quantbench_tests COMMAND test_quantbench)
