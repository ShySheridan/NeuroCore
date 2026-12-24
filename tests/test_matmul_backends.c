#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "matmul.h"
#include "matmul_check.h"
#include "tensor_test_helpers.h"

enum { NO_VECTOR_KERNELS = 77 };

struct BackendComparison {
  NeuroMatmulBackend backend;
  const char *name;
  double max_absolute;
  double max_relative;
};

static void compare_backend(struct BackendComparison *const comparison,
                            struct MatmulShape shape,
                            struct NeuroTensor *const out,
                            const struct NeuroTensor *const reference,
                            const struct NeuroTensor *const left,
                            const struct NeuroTensor *const right) {
  CHECK(neuro_tensor_fill(out, NAN) == NEURO_STATUS_OK);
  CHECK(neuro_matmul_with_backend(out, left, right, comparison->backend) ==
        NEURO_STATUS_OK);

  const float *const expected = neuro_tensor_const_data(reference);
  const float *const actual = neuro_tensor_const_data(out);
  const size_t count = neuro_tensor_element_count(reference);
  const struct MatmulErrors errors = matmul_errors(actual, expected, count);
  CHECK(errors.first_mismatch == count);
  CHECK(matmul_matches_double(actual, neuro_tensor_const_data(left),
                              neuro_tensor_const_data(right), shape));
  comparison->max_absolute =
      fmax(comparison->max_absolute, errors.max_absolute);
  comparison->max_relative =
      fmax(comparison->max_relative, errors.max_relative);
}

static void compare_shape(const struct MatmulShape *const shape,
                          struct BackendComparison *const comparisons,
                          size_t backend_count) {
  struct NeuroTensor *left =
      create_tensor(matrix_shape(shape->rows, shape->inner_size));
  struct NeuroTensor *right =
      create_tensor(matrix_shape(shape->inner_size, shape->columns));
  struct NeuroTensor *reference =
      create_tensor(matrix_shape(shape->rows, shape->columns));
  struct NeuroTensor *out =
      create_tensor(matrix_shape(shape->rows, shape->columns));
  fill_matrix(left, 3);
  fill_matrix(right, 7);
  CHECK(neuro_matmul_with_backend(reference, left, right, NEURO_MATMUL_C) ==
        NEURO_STATUS_OK);
  CHECK(matmul_matches_double(neuro_tensor_const_data(reference),
                              neuro_tensor_const_data(left),
                              neuro_tensor_const_data(right), *shape));

  for (size_t index = 0; index < backend_count; ++index) {
    compare_backend(&comparisons[index], *shape, out, reference, left, right);
  }

  neuro_tensor_destroy(&out);
  neuro_tensor_destroy(&reference);
  neuro_tensor_destroy(&right);
  neuro_tensor_destroy(&left);
}

static size_t test_shapes(struct BackendComparison *const comparisons,
                          size_t count) {
  /* Проверяем все остатки N по модулю 4, включая матрицы шириной меньше
   * четырёх. */
  const struct MatmulShape shapes[] = {
      {1, 1, 1},      {2, 3, 2},     {3, 5, 3},      {3, 5, 5},
      {5, 7, 6},      {7, 9, 7},     {4, 2, 4},      {4, 4, 1},
      {4, 1, 4},      {2, 4, 4},     {64, 784, 128}, {64, 128, 10},
      {128, 64, 10},  {64, 10, 128}, {784, 64, 128}, {32, 784, 128},
      {32, 128, 10},  {128, 32, 10}, {32, 10, 128},  {784, 32, 128},
      {16, 784, 128}, {16, 128, 10}, {5, 783, 127},  {4, 1, 16},
      {5, 3, 32},     {6, 9, 16},    {7, 7, 32},     {8, 2, 17},
      {9, 4, 30},     {5, 9, 35},    {65, 784, 128}, {64, 784, 127},
      {64, 784, 129},
  };
  const size_t shape_count = sizeof(shapes) / sizeof(shapes[0]);
  for (size_t index = 0; index < shape_count; ++index) {
    compare_shape(&shapes[index], comparisons, count);
  }

  return shape_count;
}

static int print_errors(const struct BackendComparison *const comparisons,
                        size_t count, size_t shape_count) {
  if (count == 0) {
    return NO_VECTOR_KERNELS;
  }
  for (size_t index = 0; index < count; ++index) {
    CHECK(printf("%s против C, форм %zu, максимальная абсолютная ошибка %.9g, "
                 "относительная %.9g\n",
                 comparisons[index].name, shape_count,
                 comparisons[index].max_absolute,
                 comparisons[index].max_relative) >= 0);
  }
  CHECK(fflush(stdout) == 0);
  return EXIT_SUCCESS;
}

static int test_backend_accuracy(void) {
  struct BackendComparison comparisons[2];
  size_t count = 0;
  if (neuro_matmul_backend_available(NEURO_MATMUL_NEON)) {
    comparisons[count++] = (struct BackendComparison){
        .backend = NEURO_MATMUL_NEON, .name = "NEON"};
  }
  if (neuro_matmul_backend_available(NEURO_MATMUL_ARM64_ASM)) {
    comparisons[count++] = (struct BackendComparison){
        .backend = NEURO_MATMUL_ARM64_ASM, .name = "ARM64_ASM"};
  }
#if defined(__APPLE__) && defined(__aarch64__) && defined(__ARM_NEON)
  CHECK(count == 2);
#endif
  const size_t shape_count = test_shapes(comparisons, count);
  return print_errors(comparisons, count, shape_count);
}

static void test_backend_errors(void) {
  const NeuroMatmulBackend backends[] = {NEURO_MATMUL_C, NEURO_MATMUL_NEON,
                                         NEURO_MATMUL_ARM64_ASM};
  const NeuroMatmulBackend invalid_backend = (NeuroMatmulBackend)42;
  struct NeuroTensor *matrix = create_tensor(matrix_shape(2, 2));
  struct NeuroTensor *wrong_inner = create_tensor(matrix_shape(1, 2));
  struct NeuroTensor *out = create_tensor(matrix_shape(2, 2));
  CHECK(neuro_tensor_fill(out, 42.0f) == NEURO_STATUS_OK);
  CHECK(neuro_matmul_backend_available(NEURO_MATMUL_C));
  CHECK(!neuro_matmul_backend_available(invalid_backend));
  CHECK(neuro_matmul_with_backend(out, matrix, matrix, invalid_backend) ==
        NEURO_STATUS_INVALID_ARGUMENT);

  for (size_t index = 0; index < sizeof(backends) / sizeof(backends[0]);
       ++index) {
    const NeuroMatmulBackend backend = backends[index];
    if (neuro_matmul_backend_available(backend)) {
      CHECK(neuro_matmul_with_backend(out, NULL, matrix, backend) ==
            NEURO_STATUS_INVALID_ARGUMENT);
      CHECK(neuro_matmul_with_backend(matrix, matrix, out, backend) ==
            NEURO_STATUS_INVALID_ARGUMENT);
      CHECK(neuro_matmul_with_backend(out, matrix, wrong_inner, backend) ==
            NEURO_STATUS_INVALID_SHAPE);
    } else {
      CHECK(neuro_matmul_with_backend(out, matrix, matrix, backend) ==
            NEURO_STATUS_UNSUPPORTED);
    }
    check_values(out, (const float[]){42.0f, 42.0f, 42.0f, 42.0f}, 4);
  }

  neuro_tensor_destroy(&out);
  neuro_tensor_destroy(&wrong_inner);
  neuro_tensor_destroy(&matrix);
}

int main(void) {
  CHECK(neuro_matmul_default_backend() == NEUROCORE_EXPECTED_MATMUL_BACKEND);
  CHECK(neuro_matmul_backend_available(NEUROCORE_EXPECTED_MATMUL_BACKEND));
  test_backend_errors();
  return test_backend_accuracy();
}
