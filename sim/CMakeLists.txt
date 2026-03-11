cmake_minimum_required(VERSION 3.18)
project(farkle_sim LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

find_package(CUDAToolkit REQUIRED)
find_package(OpenMP)

add_executable(farkle_sim
    src/main.cpp
    src/loader.cpp
    src/simulate.cu
)

target_include_directories(farkle_sim PRIVATE include)
target_link_libraries(farkle_sim PRIVATE CUDA::curand)

if(OpenMP_CXX_FOUND)
    target_link_libraries(farkle_sim PRIVATE OpenMP::OpenMP_CXX)
    # Pass OpenMP flag to nvcc's host compiler for .cu host code
    target_compile_options(farkle_sim PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=${OpenMP_CXX_FLAGS}>)
endif()

set_target_properties(farkle_sim PROPERTIES
    CUDA_ARCHITECTURES "89"
)

target_compile_options(farkle_sim PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -O3>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math>
)
