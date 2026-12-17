#define _POSIX_C_SOURCE 200809L

#include "matmul_internal.h"
#include "monotonic_internal.h"

#include <limits.h>
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>

#ifdef NEUROCORE_BENCHMARK_ACCELERATE
#include <Availability.h>
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
#include <Accelerate/Accelerate.h>
#define NEUROCORE_HAS_SINGLE_THREAD_ACCELERATE 1
#endif
#endif

enum { SAMPLE_COUNT = 5, WARMUP_CALLS = 16 };

typedef struct {
    const char *model;
    const char *operation;
    size_t rows;
    size_t inner;
    size_t columns;
    size_t calls;
} MatmulCase;

typedef struct {
    const char *name;
    NeuroMatmulKernel kernel;
} BenchmarkBackend;

typedef struct {
    float *out;
    const float *left;
    const float *right;
} MatmulBuffers;

typedef struct {
    double median_us;
    double min_us;
    double max_us;
    double max_absolute;
    double max_relative;
} Measurements;

#ifdef NEUROCORE_HAS_SINGLE_THREAD_ACCELERATE
static void matmul_accelerate(float *out, const float *left, const float *right,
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
#ifdef NEUROCORE_BENCHMARK_ACCELERATE
    fputs("Однопоточный режим Accelerate недоступен. Замеряются ядра NeuroCore.\n", stderr);
#endif
    return NULL;
}

static void fill_matrix(NeuroTensor *matrix, size_t offset)
{
    float *data = neuro_tensor_data(matrix);
    const size_t count = neuro_tensor_element_count(matrix);
    for (size_t index = 0; index < count; ++index) {
        const int value = (int)((index * 17 + offset) % 257) - 128;
        data[index] = (float)value / 113.0f;
    }
}

static void multiply_many(NeuroMatmulKernel kernel, const MatmulCase *benchmark,
                          MatmulBuffers buffers, size_t calls)
{
    for (size_t call = 0; call < calls; ++call) {
        kernel(buffers.out, buffers.left, buffers.right,
               benchmark->rows, benchmark->inner, benchmark->columns);
    }
}

static int compare_samples(const void *left, const void *right)
{
    const double a = *(const double *)left;
    const double b = *(const double *)right;
    return (a > b) - (a < b);
}

static bool compare_results(const float *out, const float *reference, size_t count,
                            Measurements *measurements)
{
    for (size_t index = 0; index < count; ++index) {
        const double magnitude = fabs((double)reference[index]);
        const double error = fabs((double)out[index] - (double)reference[index]);
        if (!(error <= 1e-4 + 1e-5 * magnitude)) {
            fprintf(stderr, "Элемент %zu вышел за допуск, эталон %.9g, результат %.9g.\n",
                    index, (double)reference[index], (double)out[index]);
            return false;
        }
        measurements->max_absolute = fmax(measurements->max_absolute, error);
        if (magnitude > 0.0) {
            measurements->max_relative = fmax(measurements->max_relative, error / magnitude);
        }
    }
    return true;
}

static bool measure_kernel(NeuroMatmulKernel kernel, const MatmulCase *benchmark,
                           MatmulBuffers buffers, Measurements *measurements)
{
    /* В измеряемый интервал входят только повторные вызовы ядра. */
    multiply_many(kernel, benchmark, buffers, WARMUP_CALLS);
    double samples[SAMPLE_COUNT];
    for (size_t sample = 0; sample < SAMPLE_COUNT; ++sample) {
        const uint64_t start = neuro_monotonic_ns();
        multiply_many(kernel, benchmark, buffers, benchmark->calls);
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

static bool measure_case(const MatmulCase *benchmark, const BenchmarkBackend *backends,
                         size_t backend_count)
{
    NeuroTensor *left = NULL;
    NeuroTensor *right = NULL;
    NeuroTensor *out = NULL;
    NeuroTensor *reference = NULL;
    bool measured = false;
    const NeuroTensorShape output_shape = {.rank = 2, .dimensions = {benchmark->rows, benchmark->columns}};
    NeuroStatus status = neuro_tensor_create(&left,
        (NeuroTensorShape){.rank = 2, .dimensions = {benchmark->rows, benchmark->inner}});
    if (status == NEURO_STATUS_OK) {
        status = neuro_tensor_create(&right,
            (NeuroTensorShape){.rank = 2, .dimensions = {benchmark->inner, benchmark->columns}});
    }
    if (status == NEURO_STATUS_OK) {
        status = neuro_tensor_create(&out, output_shape);
    }
    if (status == NEURO_STATUS_OK) {
        status = neuro_tensor_create(&reference, output_shape);
    }
    if (status != NEURO_STATUS_OK) {
        fprintf(stderr, "Не удалось выделить буферы %s %s (код %d).\n",
                benchmark->model, benchmark->operation, (int)status);
        goto cleanup;
    }

    /* Все ядра используют одни и те же входные данные и выходной буфер. */
    fill_matrix(left, 0);
    fill_matrix(right, 7);
    const MatmulBuffers buffers = {
        .out = neuro_tensor_data(out),
        .left = neuro_tensor_const_data(left),
        .right = neuro_tensor_const_data(right),
    };
    backends[0].kernel(neuro_tensor_data(reference), buffers.left, buffers.right,
                       benchmark->rows, benchmark->inner, benchmark->columns);
    const float *expected = neuro_tensor_const_data(reference);
    const size_t count = neuro_tensor_element_count(reference);
    double c_median_us = 0.0;
    for (size_t index = 0; index < backend_count; ++index) {
        const BenchmarkBackend *backend = &backends[index];
        if (backend->kernel == NULL) {
            continue;
        }
        (void)neuro_tensor_fill(out, NAN);
        multiply_many(backend->kernel, benchmark, buffers, 1);
        Measurements measurements = {0};
        if (!compare_results(buffers.out, expected, count, &measurements) ||
            !measure_kernel(backend->kernel, benchmark, buffers, &measurements)) {
            fprintf(stderr, "Ошибка замера %s %s для %s.\n",
                    benchmark->model, benchmark->operation, backend->name);
            goto cleanup;
        }
        if (index == 0) {
            c_median_us = measurements.median_us;
        }
        printf("%s,%s,%zu,%zu,%zu,%s,%zu,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g\n",
               benchmark->model, benchmark->operation, benchmark->rows, benchmark->inner,
               benchmark->columns, backend->name, benchmark->calls, measurements.median_us,
               measurements.min_us, measurements.max_us, c_median_us / measurements.median_us,
               measurements.max_absolute, measurements.max_relative);
    }
    measured = true;

cleanup:
    neuro_tensor_destroy(&reference);
    neuro_tensor_destroy(&out);
    neuro_tensor_destroy(&right);
    neuro_tensor_destroy(&left);
    return measured;
}

int main(void)
{
    const MatmulCase cases[] = {
        {"XOR", "XW1",     4,   2,   4, 250000},
        {"XOR", "A1W2/dW2", 4,  4,   1, 250000},
        {"XOR", "dA1",     4,   1,   4, 250000},
        {"XOR", "dW1",     2,   4,   4, 250000},
        {"MNIST", "XW1",  64, 784, 128,     64},
        {"MNIST", "A1W2", 64, 128,  10,   1500},
        {"MNIST", "dW2", 128,  64,  10,   1500},
        {"MNIST", "dA1",  64,  10, 128,   1500},
        {"MNIST", "dW1", 784,  64, 128,     64},
    };

    const BenchmarkBackend backends[] = {
        {"C", neuro_matmul_select_kernel(NEURO_MATMUL_C)},
        {"NEON", neuro_matmul_select_kernel(NEURO_MATMUL_NEON)},
        {"ARM64_ASM", neuro_matmul_select_kernel(NEURO_MATMUL_ARM64_ASM)},
        {"Accelerate", single_thread_accelerate()},
    };
    const size_t backend_count = sizeof(backends) / sizeof(backends[0]);

    puts("model,operation,m,k,n,backend,calls,median_us,min_us,max_us,speedup,max_absolute,max_relative");
    for (size_t index = 0; index < sizeof(cases) / sizeof(cases[0]); ++index) {
        const MatmulCase *benchmark = &cases[index];
        if (benchmark->rows > INT_MAX || benchmark->inner > INT_MAX || benchmark->columns > INT_MAX) {
            fputs("Размеры матриц выходят за диапазон BLAS.\n", stderr);
            return EXIT_FAILURE;
        }
        if (!measure_case(benchmark, backends, backend_count)) {
            return EXIT_FAILURE;
        }
    }
    return EXIT_SUCCESS;
}
