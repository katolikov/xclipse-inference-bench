cmake_minimum_required(VERSION 3.10)
project(benchncnn_real CXX)
# NCNN_SRC: ncnn checkout (for benchmark/*.h param tables); ncnn_DIR: installed ncnn CMake package.
find_package(ncnn REQUIRED)
add_executable(benchncnn_real ${CMAKE_BINARY_DIR}/benchncnn_real.cpp)
target_include_directories(benchncnn_real PRIVATE ${NCNN_SRC}/benchmark ${NCNN_BENCH_BUILD})
target_link_libraries(benchncnn_real PRIVATE ncnn)
