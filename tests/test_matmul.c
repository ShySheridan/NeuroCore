#include "matmul.h"
#include "tensor_test_helpers.h"

static NeuroTensorShape matrix_shape(size_t rows, size_t columns)
{
    return (NeuroTensorShape){.rank = 2, .dimensions = {rows, columns}};
}

static void check_product(size_t rows, size_t inner_size, size_t columns,
                          const float *left_values, const float *right_values,
                          const float *expected)
{
    NeuroTensor *left = tensor_from_values(matrix_shape(rows, inner_size),
                                           left_values, rows * inner_size);
    NeuroTensor *right = tensor_from_values(matrix_shape(inner_size, columns),
                                            right_values, inner_size * columns);
    NeuroTensor *out = create_tensor(matrix_shape(rows, columns));

    CHECK(neuro_tensor_fill(out, 42.0f) == NEURO_STATUS_OK);
    CHECK(neuro_matmul(out, left, right) == NEURO_STATUS_OK);
    check_values(out, expected, rows * columns);
    CHECK(neuro_matmul(out, left, right) == NEURO_STATUS_OK);
    check_values(out, expected, rows * columns);
    check_values(left, left_values, rows * inner_size);
    check_values(right, right_values, inner_size * columns);

    neuro_tensor_destroy(&out);
    neuro_tensor_destroy(&right);
    neuro_tensor_destroy(&left);
}

static void test_products(void)
{
    check_product(2, 3, 4,
                  (float[]){1.0f, -2.0f, 3.0f, 0.0f, 4.0f, -1.0f},
                  (float[]){2.0f, 0.0f, -1.0f, 3.0f,
                            1.0f, -1.0f, 2.0f, 0.0f,
                            0.0f, 2.0f, 1.0f, -2.0f},
                  (float[]){0.0f, 8.0f, -2.0f, -3.0f, 4.0f, -6.0f, 7.0f, 2.0f});
    check_product(3, 1, 2,
                  (float[]){-2.0f, 0.0f, 3.0f},
                  (float[]){0.5f, -4.0f},
                  (float[]){-1.0f, 8.0f, 0.0f, 0.0f, 1.5f, -12.0f});
    check_product(1, 3, 1,
                  (float[]){2.0f, 1.0f, -3.0f},
                  (float[]){0.5f, -4.0f, -2.0f},
                  (float[]){3.0f});
}

static void test_invalid_shapes(void)
{
    const float values[] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
    NeuroTensor *left = create_tensor(matrix_shape(2, 3));
    NeuroTensor *right = create_tensor(matrix_shape(3, 4));
    NeuroTensor *wrong_inner = create_tensor(matrix_shape(2, 4));
    NeuroTensor *vector = create_tensor((NeuroTensorShape){.rank = 1, .dimensions = {3}});
    NeuroTensor *out = tensor_from_values(matrix_shape(2, 4), values, 8);

    CHECK(neuro_matmul(out, left, wrong_inner) == NEURO_STATUS_INVALID_SHAPE);
    CHECK(neuro_matmul(out, vector, right) == NEURO_STATUS_INVALID_SHAPE);
    CHECK(neuro_matmul(out, left, vector) == NEURO_STATUS_INVALID_SHAPE);
    check_values(out, values, 8);

    const NeuroTensorShape wrong_shapes[] = {
        matrix_shape(1, 4),
        matrix_shape(2, 3),
        {.rank = 1, .dimensions = {8}},
    };
    const size_t counts[] = {4, 6, 8};
    for (size_t index = 0; index < sizeof(wrong_shapes) / sizeof(wrong_shapes[0]); ++index) {
        NeuroTensor *wrong_out = tensor_from_values(wrong_shapes[index], values, counts[index]);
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
    NeuroTensor *matrix = tensor_from_values(matrix_shape(2, 2), values, 4);
    NeuroTensor *out = create_tensor(matrix_shape(2, 2));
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

int main(void)
{
    test_products();
    test_invalid_shapes();
    test_arguments_and_aliasing();
    return EXIT_SUCCESS;
}
