#include <stdlib.h>

#include "matmul_check.h"
#include "matmul_internal.h"
#include "tensor_test_helpers.h"

/* Заглушки записывают разные маркеры для проверки выбора ядра. */
enum { NEON_MARKER = 11, ASM_MARKER = 13 };

static void check_call(const float *const left, const float *const right,
                       size_t rows, size_t inner_size, size_t columns)
{
    CHECK(rows == 1 && inner_size == 1 && columns == 1);
    CHECK(left[0] == 2.0f && right[0] == 3.0f);
}

void neuro_matmul_neon_kernel(float *const out, const float *const left, const float *const right,
                             size_t rows, size_t inner_size, size_t columns)
{
    check_call(left, right, rows, inner_size, columns);
    out[0] = NEON_MARKER;
}

void neuro_matmul_arm64_kernel(float *const out, const float *const left, const float *const right,
                              size_t rows, size_t inner_size, size_t columns)
{
    check_call(left, right, rows, inner_size, columns);
    out[0] = ASM_MARKER;
}

int main(void)
{
    const struct NeuroTensorShape shape = matrix_shape(1, 1);
    struct NeuroTensor *left = tensor_from_values(shape, (const float[]){2.0f}, 1);
    struct NeuroTensor *right = tensor_from_values(shape, (const float[]){3.0f}, 1);
    struct NeuroTensor *out = create_tensor(shape);

    CHECK(neuro_matmul_default_backend() == NEURO_MATMUL_ARM64_ASM);
    CHECK(neuro_matmul(out, left, right) == NEURO_STATUS_OK);
    check_values(out, (const float[]){ASM_MARKER}, 1);
    CHECK(neuro_matmul_with_backend(out, left, right, NEURO_MATMUL_NEON) == NEURO_STATUS_OK);
    check_values(out, (const float[]){NEON_MARKER}, 1);
    CHECK(neuro_matmul_with_backend(out, left, right, NEURO_MATMUL_C) == NEURO_STATUS_OK);
    check_values(out, (const float[]){6.0f}, 1);

    neuro_tensor_destroy(&out);
    neuro_tensor_destroy(&right);
    neuro_tensor_destroy(&left);
    return EXIT_SUCCESS;
}
