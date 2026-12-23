#define _POSIX_C_SOURCE 200809L

#include <limits.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#ifdef NEUROCORE_BENCHMARK_ACCELERATE
#include <Availability.h>
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
#include <Accelerate/Accelerate.h>
#define NEUROCORE_HAS_SINGLE_THREAD_ACCELERATE 1
#endif
#endif

#include "matmul_check.h"
#include "matmul_internal.h"
#include "monotonic_internal.h"

enum {
    BACKEND_COUNT = 4,
    SAMPLE_COUNT = 5,
    WARMUP_CALLS = 16,
    XOR_CALLS = 250000,
    LARGE_CALLS = 64,
    SMALL_CALLS = 1500
};

struct MatmulCase {
    const char *model;
    const char *operation;
    struct MatmulShape shape;
    size_t calls;
};

struct BenchmarkBackend {
    const char *name;
    NeuroMatmulKernel kernel;
};

struct MatmulBuffers {
    struct NeuroTensor *left;
    struct NeuroTensor *right;
    struct NeuroTensor *out;
    struct NeuroTensor *reference;
};

struct Measurements {
    double median_us;
    double min_us;
    double max_us;
    double speedup;
    struct MatmulErrors errors;
};

struct CaseResult {
    struct Measurements measurements[BACKEND_COUNT];
    const char *error;
    const char *failed_backend;
};

#ifdef NEUROCORE_HAS_SINGLE_THREAD_ACCELERATE
static void matmul_accelerate(float *const out, const float *const left, const float *const right,
                             size_t rows, size_t inner_size, size_t columns)
{
    const int m = (int)rows;
    const int k = (int)inner_size;
    const int n = (int)columns;
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, m, n, k,
                1.0f, left, k, right, n, 0.0f, out, n);
}
#endif

static NeuroMatmulKernel single_thread_accelerate(void)
{
#ifdef NEUROCORE_HAS_SINGLE_THREAD_ACCELERATE
    if (__builtin_available(macOS 15.0, *)) {
        if (BLASSetThreading(BLAS_THREADING_SINGLE_THREADED) == 0 &&
            BLASGetThreading() == BLAS_THREADING_SINGLE_THREADED) {
            return matmul_accelerate;
        }
    }
#endif
    return NULL;
}

static void destroy_buffers(struct MatmulBuffers *const buffers)
{
    neuro_tensor_destroy(&buffers->reference);
    neuro_tensor_destroy(&buffers->out);
    neuro_tensor_destroy(&buffers->right);
    neuro_tensor_destroy(&buffers->left);
}

static bool prepare_buffers(struct MatmulBuffers *const buffers, struct MatmulShape shape)
{
    const struct NeuroTensorShape output_shape = matrix_shape(shape.rows, shape.columns);
    if (neuro_tensor_create(&buffers->left, matrix_shape(shape.rows, shape.inner_size)) != NEURO_STATUS_OK ||
        neuro_tensor_create(&buffers->right, matrix_shape(shape.inner_size, shape.columns)) != NEURO_STATUS_OK ||
        neuro_tensor_create(&buffers->out, output_shape) != NEURO_STATUS_OK ||
        neuro_tensor_create(&buffers->reference, output_shape) != NEURO_STATUS_OK) {
        destroy_buffers(buffers);
        return false;
    }

    fill_matrix(buffers->left, 0);
    fill_matrix(buffers->right, 7);
    if (neuro_matmul_with_backend(buffers->reference, buffers->left, buffers->right, NEURO_MATMUL_C)
        != NEURO_STATUS_OK) {
        destroy_buffers(buffers);
        return false;
    }
    return true;
}

static int compare_samples(const void *const left, const void *const right)
{
    const double a = *(const double *)left;
    const double b = *(const double *)right;
    return (a > b) - (a < b);
}

static bool measure_kernel(const NeuroMatmulKernel kernel, const struct MatmulCase *const benchmark,
                           const struct MatmulBuffers *const buffers, struct Measurements *const measurements)
{
    const struct MatmulShape shape = benchmark->shape;
    float *const out = neuro_tensor_data(buffers->out);
    const float *const left = neuro_tensor_const_data(buffers->left);
    const float *const right = neuro_tensor_const_data(buffers->right);

    for (size_t call = 0; call < WARMUP_CALLS; ++call) {
        kernel(out, left, right, shape.rows, shape.inner_size, shape.columns);
    }
    double samples[SAMPLE_COUNT];
    for (size_t sample = 0; sample < SAMPLE_COUNT; ++sample) {
        const uint64_t start = neuro_monotonic_ns();
        for (size_t call = 0; call < benchmark->calls; ++call) {
            kernel(out, left, right, shape.rows, shape.inner_size, shape.columns);
        }
        const uint64_t end = neuro_monotonic_ns();
        if (start == 0 || end <= start) {
            return false;
        }
        samples[sample] = (double)(end - start) / ((double)benchmark->calls * 1000.0);
    }

    qsort(samples, SAMPLE_COUNT, sizeof(samples[0]), compare_samples);
    measurements->median_us = samples[SAMPLE_COUNT / 2];
    measurements->min_us = samples[0];
    measurements->max_us = samples[SAMPLE_COUNT - 1];
    return true;
}

static const char *check_and_measure(const NeuroMatmulKernel kernel, const struct MatmulCase *const benchmark,
                                     const struct MatmulBuffers *const buffers, struct Measurements *const result)
{
    const struct MatmulShape shape = benchmark->shape;
    float *const out = neuro_tensor_data(buffers->out);
    const float *const left = neuro_tensor_const_data(buffers->left);
    const float *const right = neuro_tensor_const_data(buffers->right);
    const size_t count = neuro_tensor_element_count(buffers->out);

    if (neuro_tensor_fill(buffers->out, NAN) != NEURO_STATUS_OK) {
        return "ошибка заполнения выходной матрицы";
    }
    kernel(out, left, right, shape.rows, shape.inner_size, shape.columns);
    result->errors = matmul_errors(out, neuro_tensor_const_data(buffers->reference), count);
    if (result->errors.first_mismatch < count) {
        return "превышен допуск относительно C";
    }
    if (!matmul_matches_double(out, left, right, shape)) {
        return "превышен допуск относительно double";
    }
    if (!measure_kernel(kernel, benchmark, buffers, result)) {
        return "ошибка монотонных часов";
    }
    return NULL;
}

static struct CaseResult run_case(const struct MatmulCase *const benchmark,
                                  const struct BenchmarkBackend *const backends)
{
    const struct MatmulShape shape = benchmark->shape;
    if (shape.rows > INT_MAX || shape.inner_size > INT_MAX || shape.columns > INT_MAX) {
        return (struct CaseResult){.error = "размеры матриц выходят за диапазон BLAS"};
    }

    struct MatmulBuffers buffers = {0};
    if (!prepare_buffers(&buffers, shape)) {
        return (struct CaseResult){.error = "не удалось подготовить матрицы"};
    }

    struct CaseResult result = {0};
    for (size_t i = 0; i < BACKEND_COUNT; ++i) {
        if (backends[i].kernel == NULL) {
            continue;
        }
        struct Measurements *const current = &result.measurements[i];
        result.error = check_and_measure(backends[i].kernel, benchmark, &buffers, current);
        if (result.error != NULL) {
            result.failed_backend = backends[i].name;
            break;
        }
        current->speedup = result.measurements[0].median_us / current->median_us;
    }
    destroy_buffers(&buffers);
    return result;
}

static bool print_case(const struct MatmulCase *const benchmark, const struct BenchmarkBackend *const backends,
                       const struct CaseResult *const result)
{
    if (result->error != NULL) {
        const char *const source = result->failed_backend == NULL ? "подготовка" : result->failed_backend;
        fprintf(stderr, "%s %s, %s — %s.\n", benchmark->model, benchmark->operation, source, result->error);
        return false;
    }

    const struct MatmulShape shape = benchmark->shape;
    for (size_t i = 0; i < BACKEND_COUNT; ++i) {
        if (backends[i].kernel == NULL) {
            continue;
        }
        const struct Measurements *const values = &result->measurements[i];
        if (printf("%s,%s,%zu,%zu,%zu,%s,%zu,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g\n",
                   benchmark->model, benchmark->operation, shape.rows, shape.inner_size, shape.columns,
                   backends[i].name, benchmark->calls, values->median_us, values->min_us, values->max_us,
                   values->speedup, values->errors.max_absolute, values->errors.max_relative) < 0) {
            return false;
        }
    }
    return true;
}

int main(void)
{
    const struct MatmulCase cases[] = {
        {"XOR", "XW1",      {4,   2,   4}, XOR_CALLS},
        {"XOR", "A1W2/dW2", {4,   4,   1}, XOR_CALLS},
        {"XOR", "dA1",      {4,   1,   4}, XOR_CALLS},
        {"XOR", "dW1",      {2,   4,   4}, XOR_CALLS},
        {"MNIST", "XW1",    {64, 784, 128}, LARGE_CALLS},
        {"MNIST", "A1W2",   {64, 128,  10}, SMALL_CALLS},
        {"MNIST", "dW2",   {128,  64,  10}, SMALL_CALLS},
        {"MNIST", "dA1",    {64,  10, 128}, SMALL_CALLS},
        {"MNIST", "dW1",   {784,  64, 128}, LARGE_CALLS},
        {"MNIST", "XW1",    {32, 784, 128}, LARGE_CALLS},
        {"MNIST", "A1W2",   {32, 128,  10}, SMALL_CALLS},
        {"MNIST", "dW2",   {128,  32,  10}, SMALL_CALLS},
        {"MNIST", "dA1",    {32,  10, 128}, SMALL_CALLS},
        {"MNIST", "dW1",   {784,  32, 128}, LARGE_CALLS},
        {"MNIST", "XW1",    {16, 784, 128}, LARGE_CALLS},
        {"MNIST", "A1W2",   {16, 128,  10}, SMALL_CALLS},
        {"TAIL", "XW1",     {65, 784, 128}, LARGE_CALLS},
        {"TAIL", "XW1",     {64, 784, 127}, LARGE_CALLS},
        {"TAIL", "XW1",     {64, 784, 129}, LARGE_CALLS},
    };
    const NeuroMatmulKernel accelerate = single_thread_accelerate();
#ifdef NEUROCORE_BENCHMARK_ACCELERATE
    if (accelerate == NULL &&
        (fputs("Однопоточный режим Accelerate недоступен. Замеряются ядра NeuroCore.\n", stderr) == EOF ||
         fflush(stderr) != 0)) {
        return EXIT_FAILURE;
    }
#endif
    const struct BenchmarkBackend backends[BACKEND_COUNT] = {
        {"C", neuro_matmul_select_kernel(NEURO_MATMUL_C)},
        {"NEON", neuro_matmul_select_kernel(NEURO_MATMUL_NEON)},
        {"ARM64_ASM", neuro_matmul_select_kernel(NEURO_MATMUL_ARM64_ASM)},
        {"Accelerate", accelerate},
    };

    if (puts("model,operation,m,k,n,backend,calls,median_us,min_us,max_us,speedup,max_absolute,max_relative") == EOF ||
        fflush(stdout) != 0) {
        return EXIT_FAILURE;
    }
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        const struct CaseResult result = run_case(&cases[i], backends);
        if (!print_case(&cases[i], backends, &result)) {
            return EXIT_FAILURE;
        }
    }
    return fflush(stdout) == 0 && !ferror(stdout) ? EXIT_SUCCESS : EXIT_FAILURE;
}
