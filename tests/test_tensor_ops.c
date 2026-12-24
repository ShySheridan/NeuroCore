#include "tensor_test_helpers.h"

static void test_elementwise_and_sum(struct NeuroTensorShape shape,
                                     size_t count, float expected_sum) {
  const float left_values[] = {2.0f, -3.0f, 0.0f, 0.5f, -2.0f, 4.0f};
  const float right_values[] = {-4.0f, 1.0f, 2.0f, -2.0f, -1.0f, 0.0f};
  struct NeuroTensor *left = tensor_from_values(shape, left_values, count);
  struct NeuroTensor *right = tensor_from_values(shape, right_values, count);
  struct NeuroTensor *out = create_tensor(shape);

  CHECK(neuro_tensor_add(out, left, right) == NEURO_STATUS_OK);
  check_values(out, (const float[]){-2.0f, -2.0f, 2.0f, -1.5f, -3.0f, 4.0f},
               count);
  CHECK(neuro_tensor_subtract(out, left, right) == NEURO_STATUS_OK);
  check_values(out, (const float[]){6.0f, -4.0f, -2.0f, 2.5f, -1.0f, 4.0f},
               count);
  CHECK(neuro_tensor_multiply(out, left, right) == NEURO_STATUS_OK);
  check_values(out, (const float[]){-8.0f, -3.0f, 0.0f, -1.0f, 2.0f, 0.0f},
               count);
  CHECK(neuro_tensor_scale(out, left, -2.0f) == NEURO_STATUS_OK);
  check_values(out, (const float[]){-4.0f, 6.0f, 0.0f, -1.0f, 4.0f, -8.0f},
               count);

  float sum = 0.0f;
  CHECK(neuro_tensor_sum(&sum, left) == NEURO_STATUS_OK);
  CHECK(sum == expected_sum);
  check_values(left, left_values, count);
  check_values(right, right_values, count);

  neuro_tensor_destroy(&out);
  neuro_tensor_destroy(&right);
  neuro_tensor_destroy(&left);
}

static void test_elementwise_in_place(void) {
  const struct NeuroTensorShape shape = {.rank = 1, .dimensions = {2}};
  struct NeuroTensor *left =
      tensor_from_values(shape, (const float[]){1.0f, 3.0f}, 2);
  struct NeuroTensor *right =
      tensor_from_values(shape, (const float[]){2.0f, -4.0f}, 2);

  CHECK(neuro_tensor_add(left, left, right) == NEURO_STATUS_OK);
  check_values(left, (const float[]){3.0f, -1.0f}, 2);
  CHECK(neuro_tensor_subtract(right, left, right) == NEURO_STATUS_OK);
  check_values(right, (const float[]){1.0f, 3.0f}, 2);
  CHECK(neuro_tensor_multiply(right, right, right) == NEURO_STATUS_OK);
  check_values(right, (const float[]){1.0f, 9.0f}, 2);
  CHECK(neuro_tensor_scale(right, right, -0.5f) == NEURO_STATUS_OK);
  check_values(right, (const float[]){-0.5f, -4.5f}, 2);

  neuro_tensor_destroy(&right);
  neuro_tensor_destroy(&left);
}

static void test_elementwise_errors(void) {
  const struct NeuroTensorShape shape = {.rank = 2, .dimensions = {1, 2}};
  const float original[] = {7.0f, 9.0f};
  struct NeuroTensor *out = tensor_from_values(shape, original, 2);
  struct NeuroTensor *input = create_tensor(shape);
  struct NeuroTensor *other_shape =
      create_tensor((struct NeuroTensorShape){.rank = 2, .dimensions = {2, 1}});
  struct NeuroTensor *vector =
      create_tensor((struct NeuroTensorShape){.rank = 1, .dimensions = {2}});
  NeuroStatus (*const operations[])(struct NeuroTensor *,
                                    const struct NeuroTensor *,
                                    const struct NeuroTensor *) = {
      neuro_tensor_add,
      neuro_tensor_subtract,
      neuro_tensor_multiply,
  };

  for (size_t index = 0; index < sizeof(operations) / sizeof(operations[0]);
       ++index) {
    CHECK(operations[index](NULL, input, input) ==
          NEURO_STATUS_INVALID_ARGUMENT);
    CHECK(operations[index](out, NULL, input) == NEURO_STATUS_INVALID_ARGUMENT);
    CHECK(operations[index](out, input, NULL) == NEURO_STATUS_INVALID_ARGUMENT);
    CHECK(operations[index](out, other_shape, input) ==
          NEURO_STATUS_INVALID_SHAPE);
    CHECK(operations[index](out, input, vector) == NEURO_STATUS_INVALID_SHAPE);
    CHECK(operations[index](other_shape, input, input) ==
          NEURO_STATUS_INVALID_SHAPE);
  }

  CHECK(neuro_tensor_scale(NULL, input, 2.0f) == NEURO_STATUS_INVALID_ARGUMENT);
  CHECK(neuro_tensor_scale(out, NULL, 2.0f) == NEURO_STATUS_INVALID_ARGUMENT);
  CHECK(neuro_tensor_scale(out, other_shape, 2.0f) ==
        NEURO_STATUS_INVALID_SHAPE);
  check_values(out, original, 2);

  float sum = 8.0f;
  CHECK(neuro_tensor_sum(NULL, input) == NEURO_STATUS_INVALID_ARGUMENT);
  CHECK(neuro_tensor_sum(&sum, NULL) == NEURO_STATUS_INVALID_ARGUMENT);
  CHECK(sum == 8.0f);
  CHECK(neuro_tensor_sum(neuro_tensor_data(out) + 1, out) ==
        NEURO_STATUS_INVALID_ARGUMENT);
  check_values(out, original, 2);

  neuro_tensor_destroy(&vector);
  neuro_tensor_destroy(&other_shape);
  neuro_tensor_destroy(&input);
  neuro_tensor_destroy(&out);
}

static void test_transpose(void) {
  const struct NeuroTensorShape shape = {.rank = 2, .dimensions = {2, 3}};
  const float values[] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  struct NeuroTensor *input = tensor_from_values(shape, values, 6);
  struct NeuroTensor *out =
      create_tensor((struct NeuroTensorShape){.rank = 2, .dimensions = {3, 2}});

  CHECK(neuro_tensor_transpose(out, input) == NEURO_STATUS_OK);
  check_values(out, (const float[]){1.0f, 4.0f, 2.0f, 5.0f, 3.0f, 6.0f}, 6);
  check_values(input, values, 6);

  neuro_tensor_destroy(&out);
  neuro_tensor_destroy(&input);
}

static void test_transpose_errors(void) {
  const struct NeuroTensorShape shape = {.rank = 2, .dimensions = {2, 3}};
  const float values[] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  struct NeuroTensor *input = tensor_from_values(shape, values, 6);
  struct NeuroTensor *wrong_out = tensor_from_values(shape, values, 6);
  struct NeuroTensor *vector = tensor_from_values(
      (struct NeuroTensorShape){.rank = 1, .dimensions = {6}}, values, 6);

  CHECK(neuro_tensor_transpose(NULL, input) == NEURO_STATUS_INVALID_ARGUMENT);
  CHECK(neuro_tensor_transpose(wrong_out, NULL) ==
        NEURO_STATUS_INVALID_ARGUMENT);
  CHECK(neuro_tensor_transpose(input, input) == NEURO_STATUS_INVALID_ARGUMENT);
  CHECK(neuro_tensor_transpose(wrong_out, input) == NEURO_STATUS_INVALID_SHAPE);
  CHECK(neuro_tensor_transpose(wrong_out, vector) ==
        NEURO_STATUS_INVALID_SHAPE);
  CHECK(neuro_tensor_transpose(vector, input) == NEURO_STATUS_INVALID_SHAPE);
  check_values(input, values, 6);
  check_values(wrong_out, values, 6);
  check_values(vector, values, 6);

  neuro_tensor_destroy(&vector);
  neuro_tensor_destroy(&wrong_out);
  neuro_tensor_destroy(&input);
}

static void test_bias_and_sum_rows(void) {
  const struct NeuroTensorShape matrix_shape = {.rank = 2,
                                                .dimensions = {2, 3}};
  const struct NeuroTensorShape vector_shape = {.rank = 1, .dimensions = {3}};
  const float values[] = {1.0f, 2.0f, 3.0f, 4.0f, -5.0f, 6.0f};
  const float bias_values[] = {-1.0f, 3.0f, 0.5f};
  const float expected[] = {0.0f, 5.0f, 3.5f, 3.0f, -2.0f, 6.5f};
  struct NeuroTensor *matrix = tensor_from_values(matrix_shape, values, 6);
  struct NeuroTensor *bias = tensor_from_values(vector_shape, bias_values, 3);
  struct NeuroTensor *out = create_tensor(matrix_shape);
  struct NeuroTensor *sums = create_tensor(vector_shape);

  CHECK(neuro_tensor_sum_rows(sums, matrix) == NEURO_STATUS_OK);
  check_values(sums, (const float[]){5.0f, -3.0f, 9.0f}, 3);
  CHECK(neuro_tensor_add_bias(out, matrix, bias) == NEURO_STATUS_OK);
  check_values(out, expected, 6);
  check_values(matrix, values, 6);
  CHECK(neuro_tensor_add_bias(matrix, matrix, bias) == NEURO_STATUS_OK);
  check_values(matrix, expected, 6);
  check_values(bias, bias_values, 3);
  CHECK(neuro_tensor_sum_rows(sums, matrix) == NEURO_STATUS_OK);
  check_values(sums, (const float[]){3.0f, 3.0f, 10.0f}, 3);

  neuro_tensor_destroy(&sums);
  neuro_tensor_destroy(&out);
  neuro_tensor_destroy(&bias);
  neuro_tensor_destroy(&matrix);
}

static void test_bias_and_sum_rows_errors(void) {
  const float values[] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  struct NeuroTensor *matrix = tensor_from_values(
      (struct NeuroTensorShape){.rank = 2, .dimensions = {2, 3}}, values, 6);
  struct NeuroTensor *one_row = tensor_from_values(
      (struct NeuroTensorShape){.rank = 2, .dimensions = {1, 3}}, values, 3);
  struct NeuroTensor *vector = tensor_from_values(
      (struct NeuroTensorShape){.rank = 1, .dimensions = {3}}, values, 3);
  struct NeuroTensor *short_vector = tensor_from_values(
      (struct NeuroTensorShape){.rank = 1, .dimensions = {2}}, values, 2);

  CHECK(neuro_tensor_add_bias(NULL, matrix, vector) ==
        NEURO_STATUS_INVALID_ARGUMENT);
  CHECK(neuro_tensor_add_bias(matrix, NULL, vector) ==
        NEURO_STATUS_INVALID_ARGUMENT);
  CHECK(neuro_tensor_add_bias(matrix, matrix, NULL) ==
        NEURO_STATUS_INVALID_ARGUMENT);
  CHECK(neuro_tensor_add_bias(one_row, matrix, vector) ==
        NEURO_STATUS_INVALID_SHAPE);
  CHECK(neuro_tensor_add_bias(matrix, matrix, short_vector) ==
        NEURO_STATUS_INVALID_SHAPE);
  CHECK(neuro_tensor_add_bias(matrix, matrix, one_row) ==
        NEURO_STATUS_INVALID_SHAPE);
  CHECK(neuro_tensor_add_bias(vector, vector, vector) ==
        NEURO_STATUS_INVALID_SHAPE);

  CHECK(neuro_tensor_sum_rows(NULL, matrix) == NEURO_STATUS_INVALID_ARGUMENT);
  CHECK(neuro_tensor_sum_rows(vector, NULL) == NEURO_STATUS_INVALID_ARGUMENT);
  CHECK(neuro_tensor_sum_rows(one_row, matrix) == NEURO_STATUS_INVALID_SHAPE);
  CHECK(neuro_tensor_sum_rows(short_vector, matrix) ==
        NEURO_STATUS_INVALID_SHAPE);
  CHECK(neuro_tensor_sum_rows(vector, vector) == NEURO_STATUS_INVALID_SHAPE);
  check_values(matrix, values, 6);
  check_values(one_row, values, 3);
  check_values(vector, values, 3);
  check_values(short_vector, values, 2);

  neuro_tensor_destroy(&short_vector);
  neuro_tensor_destroy(&vector);
  neuro_tensor_destroy(&one_row);
  neuro_tensor_destroy(&matrix);
}

int main(void) {
  test_elementwise_and_sum((struct NeuroTensorShape){.rank = 0}, 1, 2.0f);
  test_elementwise_and_sum(
      (struct NeuroTensorShape){.rank = 1, .dimensions = {3}}, 3, -1.0f);
  test_elementwise_and_sum(
      (struct NeuroTensorShape){.rank = 2, .dimensions = {2, 3}}, 6, 1.5f);
  test_elementwise_in_place();
  test_elementwise_errors();
  test_transpose();
  test_transpose_errors();
  test_bias_and_sum_rows();
  test_bias_and_sum_rows_errors();
  return EXIT_SUCCESS;
}
