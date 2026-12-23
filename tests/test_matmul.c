#include <float.h>
#include <math.h>
#include <stdlib.h>

#include "matmul.h"
#include "matmul_check.h"
#include "tensor_test_helpers.h"

static void check_backends(struct NeuroTensor *const out, const struct NeuroTensor *const left,
                           const struct NeuroTensor *const right, struct MatmulShape shape)
{
    const float *const a = neuro_tensor_const_data(left);
    const float *const b = neuro_tensor_const_data(right);
    CHECK(neuro_matmul(out, left, right) == NEURO_STATUS_OK);
    CHECK(matmul_matches_double(neuro_tensor_const_data(out), a, b, shape));
    const NeuroMatmulBackend backends[] = {NEURO_MATMUL_C, NEURO_MATMUL_NEON, NEURO_MATMUL_ARM64_ASM};
    for (size_t i = 0; i < sizeof(backends) / sizeof(backends[0]); ++i) {
        if (neuro_matmul_backend_available(backends[i])) {
            CHECK(neuro_tensor_fill(out, NAN) == NEURO_STATUS_OK);
            CHECK(neuro_matmul_with_backend(out, left, right, backends[i]) == NEURO_STATUS_OK);
            CHECK(matmul_matches_double(neuro_tensor_const_data(out), a, b, shape));
        }
    }
}

static void check_product(size_t rows, size_t inner_size, size_t columns,
                          const float *const left_values, const float *const right_values,
                          const float *const expected)
{
    struct NeuroTensor *left = tensor_from_values(matrix_shape(rows, inner_size),
                                                  left_values, rows * inner_size);
    struct NeuroTensor *right = tensor_from_values(matrix_shape(inner_size, columns),
                                                   right_values, inner_size * columns);
    struct NeuroTensor *out = create_tensor(matrix_shape(rows, columns));

    CHECK(neuro_tensor_fill(out, 42.0f) == NEURO_STATUS_OK);
    CHECK(neuro_matmul(out, left, right) == NEURO_STATUS_OK);
    check_values(out, expected, rows * columns);
    CHECK(neuro_matmul(out, left, right) == NEURO_STATUS_OK);
    check_values(out, expected, rows * columns);
    check_backends(out, left, right, (struct MatmulShape){rows, inner_size, columns});
    check_values(left, left_values, rows * inner_size);
    check_values(right, right_values, inner_size * columns);

    neuro_tensor_destroy(&out);
    neuro_tensor_destroy(&right);
    neuro_tensor_destroy(&left);
}

static void test_products(void)
{
    check_product(2, 3, 4,
                  (const float[]){1.0f, -2.0f, 3.0f, 0.0f, 4.0f, -1.0f},
                  (const float[]){2.0f, 0.0f, -1.0f, 3.0f,
                            1.0f, -1.0f, 2.0f, 0.0f,
                            0.0f, 2.0f, 1.0f, -2.0f},
                  (const float[]){0.0f, 8.0f, -2.0f, -3.0f, 4.0f, -6.0f, 7.0f, 2.0f});
    check_product(3, 1, 2,
                  (const float[]){-2.0f, 0.0f, 3.0f},
                  (const float[]){0.5f, -4.0f},
                  (const float[]){-1.0f, 8.0f, 0.0f, 0.0f, 1.5f, -12.0f});
    check_product(1, 3, 1,
                  (const float[]){2.0f, 1.0f, -3.0f},
                  (const float[]){0.5f, -4.0f, -2.0f},
                  (const float[]){3.0f});
}

static void test_invalid_shapes(void)
{
    const float values[] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
    struct NeuroTensor *left = create_tensor(matrix_shape(2, 3));
    struct NeuroTensor *right = create_tensor(matrix_shape(3, 4));
    struct NeuroTensor *wrong_inner = create_tensor(matrix_shape(2, 4));
    struct NeuroTensor *vector = create_tensor((struct NeuroTensorShape){.rank = 1, .dimensions = {3}});
    struct NeuroTensor *out = tensor_from_values(matrix_shape(2, 4), values, 8);

    CHECK(neuro_matmul(out, left, wrong_inner) == NEURO_STATUS_INVALID_SHAPE);
    CHECK(neuro_matmul(out, vector, right) == NEURO_STATUS_INVALID_SHAPE);
    CHECK(neuro_matmul(out, left, vector) == NEURO_STATUS_INVALID_SHAPE);
    check_values(out, values, 8);

    const struct NeuroTensorShape wrong_shapes[] = {
        matrix_shape(1, 4),
        matrix_shape(2, 3),
        {.rank = 1, .dimensions = {8}},
    };
    const size_t counts[] = {4, 6, 8};
    for (size_t index = 0; index < sizeof(wrong_shapes) / sizeof(wrong_shapes[0]); ++index) {
        struct NeuroTensor *wrong_out = tensor_from_values(wrong_shapes[index], values, counts[index]);
        CHECK(neuro_matmul(wrong_out, left, right) == NEURO_STATUS_INVALID_SHAPE);
        check_values(wrong_out, values, counts[index]);
        neuro_tensor_destroy(&wrong_out);
    }

    neuro_tensor_destroy(&out);
    neuro_tensor_destroy(&vector);
    neuro_tensor_destroy(&wrong_inner);
    neuro_tensor_destroy(&right);
    neuro_tensor_destroy(&left);
}

static void test_arguments_and_aliasing(void)
{
    const float values[] = {1.0f, 2.0f, -1.0f, 3.0f};
    const float expected[] = {-1.0f, 8.0f, -4.0f, 7.0f};
    struct NeuroTensor *matrix = tensor_from_values(matrix_shape(2, 2), values, 4);
    struct NeuroTensor *out = create_tensor(matrix_shape(2, 2));
    CHECK(neuro_matmul(out, matrix, matrix) == NEURO_STATUS_OK);
    check_values(out, expected, 4);

    CHECK(neuro_matmul(NULL, matrix, matrix) == NEURO_STATUS_INVALID_ARGUMENT);
    CHECK(neuro_matmul(out, NULL, matrix) == NEURO_STATUS_INVALID_ARGUMENT);
    CHECK(neuro_matmul(out, matrix, NULL) == NEURO_STATUS_INVALID_ARGUMENT);
    CHECK(neuro_matmul(matrix, matrix, out) == NEURO_STATUS_INVALID_ARGUMENT);
    CHECK(neuro_matmul(matrix, out, matrix) == NEURO_STATUS_INVALID_ARGUMENT);
    check_values(matrix, values, 4);
    check_values(out, expected, 4);

    neuro_tensor_destroy(&out);
    neuro_tensor_destroy(&matrix);
}

static void test_exact_cancellation(void)
{
    /* Первые две строки B одинаковы, а их коэффициенты в A противоположны.
     * Эти вклады взаимно уничтожаются, остаётся малое слагаемое. */
    enum { ROWS = 5, INNER = 3, COLUMNS = 32 };
    const struct MatmulShape shape = {ROWS, INNER, COLUMNS};
    struct NeuroTensor *left = create_tensor(matrix_shape(ROWS, INNER));
    struct NeuroTensor *right = create_tensor(matrix_shape(INNER, COLUMNS));
    struct NeuroTensor *out = create_tensor(matrix_shape(ROWS, COLUMNS));
    float *const a = neuro_tensor_data(left);
    float *const b = neuro_tensor_data(right);
    for (size_t row = 0; row < ROWS; ++row) {
        a[row * INNER] = (float)(row + 1) * 256.0f;
        a[row * INNER + 1] = -a[row * INNER];
        a[row * INNER + 2] = 0.00390625f;
    }
    for (size_t col = 0; col < COLUMNS; ++col) {
        b[col] = (float)(col + 1);
        b[COLUMNS + col] = b[col];
        b[2 * COLUMNS + col] = (col % 2 == 0 ? 1.0f : -1.0f) * b[col];
    }

    check_backends(out, left, right, shape);
    neuro_tensor_destroy(&out);
    neuro_tensor_destroy(&right);
    neuro_tensor_destroy(&left);
}

static void test_narrow_rounding(void)
{
    /* 64,015625² − 64 × 64,03125 = 2⁻¹². При округлении квадрата
     * до вычитания разность теряется. */
    const float left[] = {
        -64.0f, 64.015625f, 0, 0, -64.0f, 64.015625f, 0, 0,
        -64.0f, 64.015625f, 0, 0, -64.0f, 64.015625f, 0, 0,
    };
    const float right[] = {64.03125f, 64.015625f, 0, 0};
    const float expected[] = {0x1p-12f, 0x1p-12f, 0x1p-12f, 0x1p-12f};
    check_product(4, 4, 1, left, right, expected);
}

/* Столбцы одинаковы. Оцениваем погрешность по сумме модулей слагаемых
 * и требуем точность не хуже последовательного суммирования в float. */
static double cancellation_tolerance(const float *const weights, size_t inner_size, size_t columns,
                                     double exact)
{
    float sequential = 0.0f;
    double absolute_sum = 0.0;
    for (size_t k = 0; k < inner_size; ++k) {
        const float value = weights[k * columns];
        sequential += value;
        absolute_sum += fabs((double)value);
    }
    const double ku = (double)inner_size * FLT_EPSILON / 2;
    const double bound = ku / (1.0 - ku) * absolute_sum;
    return fmin(bound, fabs((double)sequential - exact));
}

static void test_long_cancellation(void)
{
    enum { ROWS = 64, INNER = 784, COLUMNS = 128 };
    const float residual = 0x1p-20f;
    struct NeuroTensor *left = create_tensor(matrix_shape(ROWS, INNER));
    struct NeuroTensor *right = create_tensor(matrix_shape(INNER, COLUMNS));
    struct NeuroTensor *out = create_tensor(matrix_shape(ROWS, COLUMNS));
    CHECK(neuro_tensor_fill(left, 1.0f) == NEURO_STATUS_OK);

    float *const weights = neuro_tensor_data(right);
    for (size_t k = 0; k < INNER; ++k) {
        const float value = k < INNER / 2 ? 1.0f : -1.0f + residual;
        for (size_t col = 0; col < COLUMNS; ++col) {
            weights[k * COLUMNS + col] = value;
        }
    }

    const double exact = (INNER / 2) * (double)residual;
    const double tolerance = cancellation_tolerance(weights, INNER, COLUMNS, exact);
    const NeuroMatmulBackend backends[] = {NEURO_MATMUL_C, NEURO_MATMUL_NEON, NEURO_MATMUL_ARM64_ASM};
    for (size_t i = 0; i < sizeof(backends) / sizeof(backends[0]); ++i) {
        if (neuro_matmul_backend_available(backends[i])) {
            CHECK(neuro_tensor_fill(out, NAN) == NEURO_STATUS_OK);
            CHECK(neuro_matmul_with_backend(out, left, right, backends[i]) == NEURO_STATUS_OK);
            const float *const actual = neuro_tensor_const_data(out);
            for (size_t j = 0; j < ROWS * COLUMNS; ++j) {
                check_close(actual[j], exact, tolerance);
            }
        }
    }
    neuro_tensor_destroy(&out);
    neuro_tensor_destroy(&right);
    neuro_tensor_destroy(&left);
}

int main(void)
{
    test_products();
    test_exact_cancellation();
    test_narrow_rounding();
    test_long_cancellation();
    test_invalid_shapes();
    test_arguments_and_aliasing();
    return EXIT_SUCCESS;
}
