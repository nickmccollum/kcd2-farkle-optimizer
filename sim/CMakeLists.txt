cmake_minimum_required(VERSION 3.18)
project(farkle_sim LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

find_package(CUDAToolkit REQUIRED)

add_executable(farkle_sim
    src/main.cpp
    src/loader.cpp
    src/simulate.cu
)

target_include_directories(farkle_sim PRIVATE include)
target_link_libraries(farkle_sim PRIVATE CUDA::curand)

# sm_75 = Turing (RTX 20xx), sm_86 = Ampere (RTX 30xx), sm_89 = Ada Lovelace (RTX 40xx)
set_target_properties(farkle_sim PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_ARCHITECTURES "75;86;89"
)

target_compile_options(farkle_sim PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -O3>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math>
)
