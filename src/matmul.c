#include "matmul_internal.h"

#include <math.h>

#ifndef NEUROCORE_DEFAULT_MATMUL_BACKEND
#define NEUROCORE_DEFAULT_MATMUL_BACKEND NEURO_MATMUL_C
#endif

enum { SMALL_MATRIX_WIDTH = 4 };

static void matmul_narrow(float *restrict const out, const float *const left, const float *const right,
                          size_t rows, size_t inner_size, size_t columns)
{
    for (size_t row = 0; row < rows; ++row) {
        const float *const left_row = left + row * inner_size;
        float *const out_row = out + row * columns;
        for (size_t column = 0; column < columns; ++column) {
            float sum = 0.0f;
            for (size_t index = 0; index < inner_size; ++index) {
                sum = fmaf(left_row[index], right[index * columns + column], sum);
            }
            out_row[column] = sum;
        }
    }
}

static void matmul_ten_columns(float *restrict const out, const float *const left, const float *const right,
                               size_t rows, size_t inner_size)
{
    for (size_t row = 0; row < rows; ++row) {
        float sums[NEURO_OUTPUT_COLUMNS] = {0};
        for (size_t k = 0; k < inner_size; ++k) {
            const float scalar = left[row * inner_size + k];
            const float *const weights = right + k * NEURO_OUTPUT_COLUMNS;
            for (size_t col = 0; col < NEURO_OUTPUT_COLUMNS; ++col) {
                sums[col] += scalar * weights[col];
            }
        }
        for (size_t col = 0; col < NEURO_OUTPUT_COLUMNS; ++col) {
            out[row * NEURO_OUTPUT_COLUMNS + col] = sums[col];
        }
    }
}

/* Группировка строк позволяет переиспользовать веса правой матрицы. */
static void matmul_tile(float *restrict const out, const float *const left, const float *const right,
                        size_t inner_size, size_t columns)
{
    float sums[NEURO_TILE_ROWS][NEURO_TILE_COLUMNS] = {0};
    for (size_t k = 0; k < inner_size; ++k) {
        const float *const weights = right + k * columns;
        for (size_t row = 0; row < NEURO_TILE_ROWS; ++row) {
            const float value = left[row * inner_size + k];
            for (size_t col = 0; col < NEURO_TILE_COLUMNS; ++col) {
                sums[row][col] += value * weights[col];
            }
        }
    }
    for (size_t row = 0; row < NEURO_TILE_ROWS; ++row) {
        for (size_t col = 0; col < NEURO_TILE_COLUMNS; ++col) {
            out[row * columns + col] = sums[row][col];
        }
    }
}

static void matmul_c(float *restrict const out, const float *const left, const float *const right,
                     size_t rows, size_t inner_size, size_t columns)
{
    /* Для форм XOR отдельный проход обнуления дороже скалярного накопления. */
    if (columns <= SMALL_MATRIX_WIDTH) {
        matmul_narrow(out, left, right, rows, inner_size, columns);
        return;
    }
    if (columns == NEURO_OUTPUT_COLUMNS) {
        matmul_ten_columns(out, left, right, rows, inner_size);
        return;
    }

    if (neuro_matmul_tiles(out, left, right, rows, inner_size, columns, matmul_tile)) {
        return;
    }

    for (size_t row = 0; row < rows; ++row) {
        float *const result = out + row * columns;
        const float *const input = left + row * inner_size;
        for (size_t col = 0; col < columns; ++col) {
            result[col] = 0.0f;
        }
        for (size_t k = 0; k < inner_size; ++k) {
            const float *const weights = right + k * columns;
            const float value = input[k];
            for (size_t col = 0; col < columns; ++col) {
                result[col] += value * weights[col];
            }
        }
    }
}

NeuroMatmulKernel neuro_matmul_select_kernel(NeuroMatmulBackend backend)
{
    switch (backend) {
    case NEURO_MATMUL_C:
        return matmul_c;
    case NEURO_MATMUL_NEON:
#if NEUROCORE_HAS_ARM64_MATMUL
        return neuro_matmul_neon_kernel;
#else
        return NULL;
#endif
    case NEURO_MATMUL_ARM64_ASM:
#if NEUROCORE_HAS_ARM64_MATMUL
        return neuro_matmul_arm64_kernel;
#else
        return NULL;
#endif
    }
    return NULL;
}

bool neuro_matmul_backend_available(NeuroMatmulBackend backend)
{
    return neuro_matmul_select_kernel(backend) != NULL;
}

NeuroMatmulBackend neuro_matmul_default_backend(void)
{
    return NEUROCORE_DEFAULT_MATMUL_BACKEND;
}

NeuroStatus neuro_matmul_with_backend(struct NeuroTensor *const out,
                                     const struct NeuroTensor *const left,
                                     const struct NeuroTensor *const right,
                                     NeuroMatmulBackend backend)
{
    if (out == NULL || left == NULL || right == NULL || out == left || out == right) {
        return NEURO_STATUS_INVALID_ARGUMENT;
    }

    const NeuroMatmulKernel kernel = neuro_matmul_select_kernel(backend);
    if (kernel == NULL) {
        return backend == NEURO_MATMUL_NEON || backend == NEURO_MATMUL_ARM64_ASM
            ? NEURO_STATUS_UNSUPPORTED
            : NEURO_STATUS_INVALID_ARGUMENT;
    }

    const struct NeuroTensorShape left_shape = neuro_tensor_shape(left);
    const struct NeuroTensorShape right_shape = neuro_tensor_shape(right);
    const struct NeuroTensorShape out_shape = neuro_tensor_shape(out);
    const size_t rows = left_shape.dimensions[0];
    const size_t inner_size = left_shape.dimensions[1];
    const size_t columns = right_shape.dimensions[1];

    if (left_shape.rank != 2 || right_shape.rank != 2 || out_shape.rank != 2 ||
        right_shape.dimensions[0] != inner_size ||
        out_shape.dimensions[0] != rows || out_shape.dimensions[1] != columns) {
        return NEURO_STATUS_INVALID_SHAPE;
    }

    kernel(neuro_tensor_data(out), neuro_tensor_const_data(left), neuro_tensor_const_data(right),
           rows, inner_size, columns);
    return NEURO_STATUS_OK;
}

NeuroStatus neuro_matmul(struct NeuroTensor *const out,
                        const struct NeuroTensor *const left,
                        const struct NeuroTensor *const right)
{
    return neuro_matmul_with_backend(out, left, right, neuro_matmul_default_backend());
}
