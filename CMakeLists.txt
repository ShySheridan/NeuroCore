cmake_minimum_required(VERSION 3.21)
project(NeuroCore LANGUAGES C)

if(NOT DEFINED CMAKE_C_STANDARD)
    set(CMAKE_C_STANDARD 17)
endif()
if(NOT CMAKE_C_STANDARD MATCHES "^(11|17|23)$")
    message(FATAL_ERROR "NeuroCore requires C11, C17 or C23")
endif()
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

if(CMAKE_C_COMPILER_ID MATCHES "^(AppleClang|Clang|GNU)$")
    add_compile_options("$<$<COMPILE_LANGUAGE:C>:-pedantic;-Wall;-Wextra;-Werror>")
elseif(MSVC)
    add_compile_options("$<$<COMPILE_LANGUAGE:C>:/W4;/WX>")
endif()

option(NEUROCORE_ENABLE_UBSAN "Enable UndefinedBehaviorSanitizer" OFF)
option(NEUROCORE_ENABLE_ASAN "Enable AddressSanitizer" OFF)
option(NEUROCORE_ENABLE_PROFILING "Measure forward, backward and epoch time" OFF)
set(NEUROCORE_MATMUL_BACKEND "C" CACHE STRING "Default backend for neuro_matmul")
set_property(CACHE NEUROCORE_MATMUL_BACKEND PROPERTY STRINGS C NEON ARM64_ASM)
if(NOT NEUROCORE_MATMUL_BACKEND MATCHES "^(C|NEON|ARM64_ASM)$")
    message(FATAL_ERROR "NEUROCORE_MATMUL_BACKEND must be C, NEON, or ARM64_ASM")
endif()

if(NEUROCORE_ENABLE_ASAN OR NEUROCORE_ENABLE_UBSAN)
    if(NOT CMAKE_C_COMPILER_ID MATCHES "^(AppleClang|Clang|GNU)$")
        message(FATAL_ERROR "Sanitizers require Clang or GCC")
    endif()
    add_compile_options($<$<COMPILE_LANGUAGE:C>:-fno-omit-frame-pointer>)
endif()
if(NEUROCORE_ENABLE_ASAN)
    add_compile_options($<$<COMPILE_LANGUAGE:C>:-fsanitize=address>)
    add_link_options(-fsanitize=address)
endif()
if(NEUROCORE_ENABLE_UBSAN)
    add_compile_options($<$<COMPILE_LANGUAGE:C>:-fsanitize=undefined>
                        $<$<COMPILE_LANGUAGE:C>:-fno-sanitize-recover=undefined>)
    add_link_options(-fsanitize=undefined)
endif()

add_library(neurocore STATIC
    src/core/tensor.c
    src/core/matmul.c
    src/core/dataset.c
    src/core/dense.c
    src/core/activation.c
    src/core/loss.c
    src/core/network.c
    src/core/optimizer.c
)
target_include_directories(neurocore PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src/include")
if(UNIX)
    target_link_libraries(neurocore PRIVATE m)
endif()

set(neurocore_target_architectures "${CMAKE_SYSTEM_PROCESSOR}")
if(APPLE AND CMAKE_OSX_ARCHITECTURES)
    set(neurocore_target_architectures "${CMAKE_OSX_ARCHITECTURES}")
endif()

# C и ASM могут получать разные -march. Проверяем реальные символы для
# каждой конфигурации, включая все архитектуры универсального файла.
function(neurocore_check_kernels config)
    set(CMAKE_TRY_COMPILE_CONFIGURATION "${config}")
    set(CMAKE_TRY_COMPILE_TARGET_TYPE EXECUTABLE)
    set(kernel_definitions -DNEUROCORE_BUILD_ARM64_MATMUL=1)
    if(NOT NEUROCORE_MATMUL_BACKEND STREQUAL "C")
        list(APPEND kernel_definitions -DNEUROCORE_REQUIRE_ARM64_MATMUL=1)
    endif()
    try_compile(kernels_link "${CMAKE_CURRENT_BINARY_DIR}/check-kernels/${config}"
        SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/cmake/check_arm64.c"
                "${CMAKE_CURRENT_SOURCE_DIR}/src/core/matmul_neon.c"
                "${CMAKE_CURRENT_SOURCE_DIR}/src/asm/matmul_arm64.S"
        CMAKE_FLAGS "-DINCLUDE_DIRECTORIES:STRING=${CMAKE_CURRENT_SOURCE_DIR}/src/include;${CMAKE_CURRENT_SOURCE_DIR}/src/core"
        COMPILE_DEFINITIONS ${kernel_definitions}
        LINK_LIBRARIES m
        OUTPUT_VARIABLE kernel_log)
    if(NOT kernels_link)
        message(FATAL_ERROR
            "ARM64 kernels unavailable. Check target architectures and SIMD flags for C and ASM.
${kernel_log}")
    endif()
endfunction()

if(UNIX AND CMAKE_C_COMPILER_ID MATCHES "^(AppleClang|Clang|GNU)$" AND
   ("arm64" IN_LIST neurocore_target_architectures OR
    "arm64e" IN_LIST neurocore_target_architectures OR
    "aarch64" IN_LIST neurocore_target_architectures))
    enable_language(ASM)
    if(CMAKE_CONFIGURATION_TYPES)
        foreach(config IN LISTS CMAKE_CONFIGURATION_TYPES)
            neurocore_check_kernels("${config}")
        endforeach()
    else()
        neurocore_check_kernels("${CMAKE_BUILD_TYPE}")
    endif()
    target_sources(neurocore PRIVATE src/core/matmul_neon.c src/asm/matmul_arm64.S)
    target_compile_definitions(neurocore PRIVATE NEUROCORE_BUILD_ARM64_MATMUL=1)
    if(NOT NEUROCORE_MATMUL_BACKEND STREQUAL "C")
        target_compile_definitions(neurocore PRIVATE NEUROCORE_REQUIRE_ARM64_MATMUL=1)
    endif()
elseif(NOT NEUROCORE_MATMUL_BACKEND STREQUAL "C")
    message(FATAL_ERROR "NEON and ARM64_ASM require an ARM64 target with NEON support")
endif()
target_compile_definitions(neurocore PRIVATE
    NEUROCORE_DEFAULT_MATMUL_BACKEND=NEURO_MATMUL_${NEUROCORE_MATMUL_BACKEND}
)

add_executable(neurocore_xor src/examples/xor.c)
target_link_libraries(neurocore_xor PRIVATE neurocore)

add_executable(neurocore_mnist src/examples/mnist.c)
target_link_libraries(neurocore_mnist PRIVATE neurocore)

if(UNIX)
    add_executable(benchmark_matmul src/benchmarks/benchmark_matmul.c)
    target_include_directories(benchmark_matmul PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/core")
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
    target_sources(neurocore PRIVATE src/core/profile.c)
    target_compile_definitions(neurocore PRIVATE NEUROCORE_ENABLE_PROFILING=1)
    foreach(neurocore_example IN ITEMS neurocore_xor neurocore_mnist)
        target_sources(${neurocore_example} PRIVATE src/examples/profile_report.c)
        target_compile_definitions(${neurocore_example} PRIVATE NEUROCORE_ENABLE_PROFILING=1)
        target_include_directories(${neurocore_example} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/core")
    endforeach()
endif()

include(CTest)
if(BUILD_TESTING)
    foreach(neurocore_test IN ITEMS tensor tensor_ops matmul matmul_backends activation loss network gradient training workspace)
        add_executable(test_${neurocore_test} tests/test_${neurocore_test}.c)
        target_link_libraries(test_${neurocore_test} PRIVATE neurocore)
        add_test(NAME ${neurocore_test} COMMAND test_${neurocore_test})
    endforeach()
    target_include_directories(test_gradient PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/core")
    add_executable(test_matmul_route tests/test_matmul_route.c src/core/matmul.c src/core/tensor.c)
    target_include_directories(test_matmul_route PRIVATE src/include src/core)
    target_compile_definitions(test_matmul_route PRIVATE NEUROCORE_TEST_MATMUL_ROUTE=1
        NEUROCORE_DEFAULT_MATMUL_BACKEND=NEURO_MATMUL_ARM64_ASM)
    if(UNIX)
        target_link_libraries(test_matmul_route PRIVATE m)
    endif()
    add_test(NAME matmul_route COMMAND test_matmul_route)

    target_sources(test_workspace PRIVATE src/core/tensor.c src/core/network.c)
    target_compile_definitions(test_workspace PRIVATE NEUROCORE_TRACE_TENSOR_ALLOCATIONS=1)
    set_tests_properties(workspace PROPERTIES FAIL_REGULAR_EXPRESSION "reuse:alloc")
    target_include_directories(test_workspace PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/core")
    if(NEUROCORE_ENABLE_PROFILING)
        target_compile_definitions(test_workspace PRIVATE NEUROCORE_ENABLE_PROFILING=1)
    endif()
    if(APPLE OR CMAKE_SYSTEM_NAME STREQUAL "Linux")
        add_executable(test_bounds tests/test_bounds.c)
        target_include_directories(test_bounds PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/core")
        target_link_libraries(test_bounds PRIVATE neurocore)
        add_test(NAME bounds COMMAND test_bounds)
    endif()
    add_test(NAME xor COMMAND "${CMAKE_COMMAND}"
        "-DXOR_EXECUTABLE=$<TARGET_FILE:neurocore_xor>"
        "-DPROFILE=${NEUROCORE_ENABLE_PROFILING}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_xor.cmake")

    target_include_directories(test_matmul PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/core")
    target_include_directories(test_matmul_backends PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/core")
    target_compile_definitions(test_matmul_backends PRIVATE
        NEUROCORE_EXPECTED_MATMUL_BACKEND=NEURO_MATMUL_${NEUROCORE_MATMUL_BACKEND})
    set_tests_properties(matmul_backends PROPERTIES SKIP_RETURN_CODE 77)

    add_executable(test_dataset tests/test_dataset.c tests/mnist_reference.c)
    target_link_libraries(test_dataset PRIVATE neurocore)
    add_test(NAME dataset COMMAND "${CMAKE_COMMAND}"
        "-DDATASET_EXECUTABLE=$<TARGET_FILE:test_dataset>"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_mnist.cmake")
    add_test(NAME mnist COMMAND "${CMAKE_COMMAND}"
        "-DDATASET_EXECUTABLE=$<TARGET_FILE:test_dataset>"
        "-DMNIST_EXECUTABLE=$<TARGET_FILE:neurocore_mnist>"
        "-DPROFILE=${NEUROCORE_ENABLE_PROFILING}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_mnist.cmake")
    set_tests_properties(dataset mnist PROPERTIES TIMEOUT 100)
    if(UNIX)
        add_test(NAME output_errors COMMAND sh "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_output_errors.sh"
            "$<TARGET_FILE:test_dataset>" "$<TARGET_FILE:neurocore_mnist>"
            "$<TARGET_FILE:neurocore_xor>" "$<TARGET_FILE:benchmark_matmul>"
            "${NEUROCORE_ENABLE_PROFILING}")
        set_tests_properties(output_errors PROPERTIES TIMEOUT 90)
        add_test(NAME download COMMAND sh "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_download.sh"
            "${CMAKE_CURRENT_SOURCE_DIR}/scripts/download_mnist.sh")
    endif()
endif()
