#include "matmul_internal.h"

static void matmul_c(float *out, const float *left, const float *right,
                     size_t rows, size_t inner_size, size_t columns)
{
    /* Каждый элемент результата — скалярное произведение строки и столбца. */
    for (size_t row = 0; row < rows; ++row) {
        const float *left_row = left + row * inner_size;
        float *out_row = out + row * columns;
        for (size_t column = 0; column < columns; ++column) {
            float sum = 0.0f;
            for (size_t index = 0; index < inner_size; ++index) {
                sum += left_row[index] * right[index * columns + column];
            }
            out_row[column] = sum;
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

NeuroStatus neuro_matmul_with_backend(NeuroTensor *out,
                                     const NeuroTensor *left,
                                     const NeuroTensor *right,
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

    const NeuroTensorShape left_shape = neuro_tensor_shape(left);
    const NeuroTensorShape right_shape = neuro_tensor_shape(right);
    const NeuroTensorShape out_shape = neuro_tensor_shape(out);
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

NeuroStatus neuro_matmul(NeuroTensor *out,
                        const NeuroTensor *left,
                        const NeuroTensor *right)
{
#if NEUROCORE_HAS_ARM64_MATMUL && defined(NEUROCORE_DEFAULT_MATMUL_BACKEND)
    return neuro_matmul_with_backend(out, left, right, NEUROCORE_DEFAULT_MATMUL_BACKEND);
#else
    return neuro_matmul_with_backend(out, left, right, NEURO_MATMUL_C);
#endif
}
