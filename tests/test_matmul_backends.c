#include "matmul.h"
#include "tensor_test_helpers.h"

typedef struct {
    size_t rows;
    size_t inner_size;
    size_t columns;
} MatmulShape;

typedef struct {
    NeuroMatmulBackend backend;
    const char *name;
    double max_absolute;
    double max_relative;
} BackendComparison;

static NeuroTensorShape matrix_shape(size_t rows, size_t columns)
{
    return (NeuroTensorShape){.rank = 2, .dimensions = {rows, columns}};
}

static void fill_matrix(NeuroTensor *matrix, size_t offset)
{
    float *values = neuro_tensor_data(matrix);
    const size_t count = neuro_tensor_element_count(matrix);
    for (size_t index = 0; index < count; ++index) {
        const int numerator = (int)((index * 17 + offset) % 257) - 128;
        values[index] = (float)numerator / 113.0f;
    }
}

static void compare_backend(BackendComparison *comparison, const MatmulShape *shape,
                            NeuroTensor *out, const NeuroTensor *reference,
                            const NeuroTensor *left, const NeuroTensor *right)
{
    CHECK(neuro_tensor_fill(out, NAN) == NEURO_STATUS_OK);
    CHECK(neuro_matmul_with_backend(out, left, right, comparison->backend) == NEURO_STATUS_OK);

    const float *expected = neuro_tensor_const_data(reference);
    const float *actual = neuro_tensor_const_data(out);
    const size_t count = neuro_tensor_element_count(reference);
    for (size_t index = 0; index < count; ++index) {
        const double magnitude = fabs((double)expected[index]);
        const double error = fabs((double)actual[index] - (double)expected[index]);
        const double tolerance = 1e-4 + 1e-5 * magnitude;
        if (!(error <= tolerance)) {
            fprintf(stderr, "%s при M=%zu, K=%zu, N=%zu, элемент [%zu, %zu]: ошибка %.8g, допуск %.8g\n",
                    comparison->name, shape->rows, shape->inner_size, shape->columns,
                    index / shape->columns, index % shape->columns, error, tolerance);
            exit(EXIT_FAILURE);
        }
        comparison->max_absolute = fmax(comparison->max_absolute, error);
        if (magnitude > 0.0) {
            comparison->max_relative = fmax(comparison->max_relative, error / magnitude);
        }
    }
}

static void compare_shape(const MatmulShape *shape, BackendComparison *comparisons,
                          size_t backend_count)
{
    NeuroTensor *left = create_tensor(matrix_shape(shape->rows, shape->inner_size));
    NeuroTensor *right = create_tensor(matrix_shape(shape->inner_size, shape->columns));
    NeuroTensor *reference = create_tensor(matrix_shape(shape->rows, shape->columns));
    NeuroTensor *out = create_tensor(matrix_shape(shape->rows, shape->columns));
    fill_matrix(left, 3);
    fill_matrix(right, 7);
    CHECK(neuro_matmul_with_backend(reference, left, right, NEURO_MATMUL_C) == NEURO_STATUS_OK);

    for (size_t index = 0; index < backend_count; ++index) {
        compare_backend(&comparisons[index], shape, out, reference, left, right);
    }

    neuro_tensor_destroy(&out);
    neuro_tensor_destroy(&reference);
    neuro_tensor_destroy(&right);
    neuro_tensor_destroy(&left);
}

static void test_backend_accuracy(void)
{
    BackendComparison comparisons[2];
    size_t count = 0;
    if (neuro_matmul_backend_available(NEURO_MATMUL_NEON)) {
        comparisons[count++] = (BackendComparison){.backend = NEURO_MATMUL_NEON, .name = "NEON"};
    }
    if (neuro_matmul_backend_available(NEURO_MATMUL_ARM64_ASM)) {
        comparisons[count++] = (BackendComparison){.backend = NEURO_MATMUL_ARM64_ASM, .name = "ARM64_ASM"};
    }
#if defined(__APPLE__) && defined(__aarch64__) && defined(__ARM_NEON)
    CHECK(count == 2);
#endif
    if (count == 0) {
        return;
    }

    /* Проверяем все остатки N по модулю 4, включая матрицы шириной меньше четырёх. */
    const MatmulShape shapes[] = {
        {1, 1, 1}, {2, 3, 2}, {3, 5, 3}, {3, 5, 5}, {5, 7, 6}, {7, 9, 7},
        {4, 2, 4}, {4, 4, 1}, {4, 1, 4}, {2, 4, 4},
        {64, 784, 128}, {64, 128, 10}, {128, 64, 10}, {64, 10, 128}, {784, 64, 128},
        {5, 783, 127},
    };
    const size_t shape_count = sizeof(shapes) / sizeof(shapes[0]);
    for (size_t index = 0; index < shape_count; ++index) {
        compare_shape(&shapes[index], comparisons, count);
    }

    for (size_t index = 0; index < count; ++index) {
        printf("%s против C, форм %zu, максимальная абсолютная ошибка %.9g, относительная %.9g\n",
               comparisons[index].name, shape_count,
               comparisons[index].max_absolute, comparisons[index].max_relative);
    }
}

static void test_backend_errors(void)
{
    const NeuroMatmulBackend backends[] = {NEURO_MATMUL_C, NEURO_MATMUL_NEON, NEURO_MATMUL_ARM64_ASM};
    const NeuroMatmulBackend invalid_backend = (NeuroMatmulBackend)42;
    NeuroTensor *matrix = create_tensor(matrix_shape(2, 2));
    NeuroTensor *wrong_inner = create_tensor(matrix_shape(1, 2));
    NeuroTensor *out = create_tensor(matrix_shape(2, 2));
    CHECK(neuro_tensor_fill(out, 42.0f) == NEURO_STATUS_OK);
    CHECK(neuro_matmul_backend_available(NEURO_MATMUL_C));
    CHECK(!neuro_matmul_backend_available(invalid_backend));
    CHECK(neuro_matmul_with_backend(out, matrix, matrix, invalid_backend) == NEURO_STATUS_INVALID_ARGUMENT);

    for (size_t index = 0; index < sizeof(backends) / sizeof(backends[0]); ++index) {
        const NeuroMatmulBackend backend = backends[index];
        if (neuro_matmul_backend_available(backend)) {
            CHECK(neuro_matmul_with_backend(out, NULL, matrix, backend) == NEURO_STATUS_INVALID_ARGUMENT);
            CHECK(neuro_matmul_with_backend(matrix, matrix, out, backend) == NEURO_STATUS_INVALID_ARGUMENT);
            CHECK(neuro_matmul_with_backend(out, matrix, wrong_inner, backend) == NEURO_STATUS_INVALID_SHAPE);
        } else {
            CHECK(neuro_matmul_with_backend(out, matrix, matrix, backend) == NEURO_STATUS_UNSUPPORTED);
        }
        check_values(out, (float[]){42.0f, 42.0f, 42.0f, 42.0f}, 4);
    }

    neuro_tensor_destroy(&out);
    neuro_tensor_destroy(&wrong_inner);
    neuro_tensor_destroy(&matrix);
}

int main(void)
{
    test_backend_errors();
    test_backend_accuracy();
    return EXIT_SUCCESS;
}
