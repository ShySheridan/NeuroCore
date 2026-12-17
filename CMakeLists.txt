cmake_minimum_required(VERSION 3.16)
project(NeuroCore LANGUAGES C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

option(NEUROCORE_ENABLE_ASAN "Enable AddressSanitizer" OFF)
option(NEUROCORE_ENABLE_PROFILING "Measure forward, backward and epoch time" OFF)
set(NEUROCORE_MATMUL_BACKEND "C" CACHE STRING "Default backend for neuro_matmul")
set_property(CACHE NEUROCORE_MATMUL_BACKEND PROPERTY STRINGS C NEON ARM64_ASM)
if(NOT NEUROCORE_MATMUL_BACKEND MATCHES "^(C|NEON|ARM64_ASM)$")
    message(FATAL_ERROR "NEUROCORE_MATMUL_BACKEND must be C, NEON, or ARM64_ASM")
endif()

if(NEUROCORE_ENABLE_ASAN)
    if(NOT CMAKE_C_COMPILER_ID MATCHES "^(AppleClang|Clang|GNU)$")
        message(FATAL_ERROR "AddressSanitizer requires Clang or GCC")
    endif()
    add_compile_options(
        $<$<COMPILE_LANGUAGE:C>:-fsanitize=address>
        $<$<COMPILE_LANGUAGE:C>:-fno-omit-frame-pointer>
    )
    add_link_options(-fsanitize=address)
endif()

add_library(neurocore STATIC
    src/tensor.c
    src/matmul.c
    src/dataset.c
    src/dense.c
    src/activation.c
    src/loss.c
    src/network.c
    src/optimizer.c
)
target_include_directories(neurocore PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
if(UNIX)
    target_link_libraries(neurocore PRIVATE m)
endif()

set(neurocore_target_architectures "${CMAKE_SYSTEM_PROCESSOR}")
if(APPLE AND CMAKE_OSX_ARCHITECTURES)
    set(neurocore_target_architectures "${CMAKE_OSX_ARCHITECTURES}")
endif()

set(neurocore_arm64_matmul OFF)
if(UNIX AND CMAKE_C_COMPILER_ID MATCHES "^(AppleClang|Clang|GNU)$" AND
   ("arm64" IN_LIST neurocore_target_architectures OR
    "arm64e" IN_LIST neurocore_target_architectures OR
    "aarch64" IN_LIST neurocore_target_architectures))
    enable_language(ASM)
    set(neurocore_arm64_matmul ON)
    target_sources(neurocore PRIVATE src/matmul_neon.c asm/matmul_arm64.S)
    target_compile_definitions(neurocore PRIVATE NEUROCORE_BUILD_ARM64_MATMUL=1)
endif()
if(NOT neurocore_arm64_matmul AND NOT NEUROCORE_MATMUL_BACKEND STREQUAL "C")
    message(FATAL_ERROR "NEON and ARM64_ASM require an ARM64 target with NEON support")
endif()
target_compile_definitions(neurocore PRIVATE
    NEUROCORE_DEFAULT_MATMUL_BACKEND=NEURO_MATMUL_${NEUROCORE_MATMUL_BACKEND}
)

add_executable(neurocore_xor examples/xor.c)
target_link_libraries(neurocore_xor PRIVATE neurocore)

add_executable(neurocore_mnist examples/mnist.c)
target_link_libraries(neurocore_mnist PRIVATE neurocore)

if(UNIX)
    add_executable(benchmark_matmul benchmarks/benchmark_matmul.c)
    target_include_directories(benchmark_matmul PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(benchmark_matmul PRIVATE neurocore)
    if(APPLE AND CMAKE_C_COMPILER_ID MATCHES "^(AppleClang|Clang)$")
        find_library(neurocore_accelerate Accelerate)
        if(neurocore_accelerate)
            target_link_libraries(benchmark_matmul PRIVATE "${neurocore_accelerate}")
            target_compile_definitions(benchmark_matmul PRIVATE
                NEUROCORE_BENCHMARK_ACCELERATE=1 ACCELERATE_NEW_LAPACK=1
            )
        endif()
    endif()
endif()

if(NEUROCORE_ENABLE_PROFILING)
    if(NOT UNIX)
        message(FATAL_ERROR "Training profiling requires a POSIX monotonic clock")
    endif()
    target_sources(neurocore PRIVATE src/profile.c)
    target_compile_definitions(neurocore PRIVATE NEUROCORE_ENABLE_PROFILING=1)
    foreach(neurocore_example IN ITEMS neurocore_xor neurocore_mnist)
        target_compile_definitions(${neurocore_example} PRIVATE NEUROCORE_ENABLE_PROFILING=1)
        target_include_directories(${neurocore_example} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    endforeach()
endif()

include(CTest)
if(BUILD_TESTING)
    foreach(neurocore_test IN ITEMS tensor tensor_ops matmul matmul_backends activation loss network gradient training dataset)
        add_executable(test_${neurocore_test} tests/test_${neurocore_test}.c)
        target_link_libraries(test_${neurocore_test} PRIVATE neurocore)
        add_test(NAME ${neurocore_test} COMMAND test_${neurocore_test})
    endforeach()
    target_include_directories(test_gradient PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    add_test(NAME xor COMMAND neurocore_xor)

    set(neurocore_mnist_fixture_dir "${CMAKE_CURRENT_BINARY_DIR}/mnist-fixture")
    file(MAKE_DIRECTORY "${neurocore_mnist_fixture_dir}")
    set_tests_properties(dataset PROPERTIES
        WORKING_DIRECTORY "${neurocore_mnist_fixture_dir}"
        FIXTURES_SETUP mnist_idx
    )
    add_test(NAME mnist COMMAND "${CMAKE_COMMAND}"
        "-DMNIST_EXECUTABLE=$<TARGET_FILE:neurocore_mnist>"
        "-DMNIST_FIXTURE_DIR=${neurocore_mnist_fixture_dir}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_mnist.cmake"
    )
    set_tests_properties(mnist PROPERTIES FIXTURES_REQUIRED mnist_idx)
endif()
