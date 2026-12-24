#include <float.h>
#include <math.h>

#include "activation.h"
#include "loss.h"
#include "tensor_test_helpers.h"

static void test_binary_loss(void) {
  const struct NeuroTensorShape shape = {.rank = 2, .dimensions = {3, 1}};
  const float log_three = (float)log(3.0);
  struct NeuroTensor *logits = tensor_from_values(
      shape, (const float[]){0.0f, log_three, -log_three}, 3);
  struct NeuroTensor *targets =
      tensor_from_values(shape, (const float[]){0.0f, 1.0f, 0.0f}, 3);

  float loss = 0.0f;
  CHECK(neuro_loss_from_logits(&loss, NEURO_LOSS_BINARY_CROSS_ENTROPY, logits,
                               targets) == NEURO_STATUS_OK);
  check_close(loss, (log(2.0) + 2.0 * log(4.0 / 3.0)) / 3.0, 1e-7);

  neuro_tensor_destroy(&targets);
  neuro_tensor_destroy(&logits);
}

static void test_binary_loss_large_logits(void) {
  const struct NeuroTensorShape shape = {.rank = 2, .dimensions = {4, 1}};
  struct NeuroTensor *logits = tensor_from_values(
      shape, (const float[]){1000.0f, -1000.0f, 1000.0f, -1000.0f}, 4);
  struct NeuroTensor *targets =
      tensor_from_values(shape, (const float[]){1.0f, 0.0f, 0.0f, 1.0f}, 4);

  float loss = 0.0f;
  CHECK(neuro_loss_from_logits(&loss, NEURO_LOSS_BINARY_CROSS_ENTROPY, logits,
                               targets) == NEURO_STATUS_OK);
  CHECK(loss == 500.0f);

  neuro_tensor_destroy(&targets);
  neuro_tensor_destroy(&logits);
}

static void test_categorical_loss(void) {
  const struct NeuroTensorShape shape = {.rank = 2, .dimensions = {2, 3}};
  struct NeuroTensor *logits = tensor_from_values(
      shape,
      (const float[]){1000.0f, 1001.0f, 1002.0f, -1000.0f, -999.0f, -998.0f},
      6);
  struct NeuroTensor *targets = tensor_from_values(
      shape, (const float[]){0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f}, 6);

  float loss = 0.0f;
  CHECK(neuro_loss_from_logits(&loss, NEURO_LOSS_CATEGORICAL_CROSS_ENTROPY,
                               logits, targets) == NEURO_STATUS_OK);
  check_close(loss, -(log(0.24472847105479764) + log(0.6652409557748219)) / 2.0,
              1e-7);

  neuro_tensor_destroy(&targets);
  neuro_tensor_destroy(&logits);
}

static void test_small_losses(void) {
  const struct NeuroTensorShape binary_shape = {.rank = 2,
                                                .dimensions = {1, 1}};
  const struct NeuroTensorShape categorical_shape = {.rank = 2,
                                                     .dimensions = {1, 2}};
  struct NeuroTensor *bin_logits =
      tensor_from_values(binary_shape, (const float[]){80.0f}, 1);
  struct NeuroTensor *bin_targets =
      tensor_from_values(binary_shape, (const float[]){1.0f}, 1);
  struct NeuroTensor *cat_logits =
      tensor_from_values(categorical_shape, (const float[]){0.0f, -80.0f}, 2);
  struct NeuroTensor *cat_targets =
      tensor_from_values(categorical_shape, (const float[]){1.0f, 0.0f}, 2);

  float loss = 0.0f;
  CHECK(neuro_loss_from_logits(&loss, NEURO_LOSS_BINARY_CROSS_ENTROPY,
                               bin_logits, bin_targets) == NEURO_STATUS_OK);
  check_close(loss, exp(-80.0), 1e-41);
  CHECK(neuro_loss_from_logits(&loss, NEURO_LOSS_CATEGORICAL_CROSS_ENTROPY,
                               cat_logits, cat_targets) == NEURO_STATUS_OK);
  check_close(loss, exp(-80.0), 1e-41);

  neuro_tensor_destroy(&cat_targets);
  neuro_tensor_destroy(&cat_logits);
  neuro_tensor_destroy(&bin_targets);
  neuro_tensor_destroy(&bin_logits);
}

static void test_categorical_loss_float_range(void) {
  const struct NeuroTensorShape shape = {.rank = 2, .dimensions = {2, 2}};
  struct NeuroTensor *logits = tensor_from_values(
      shape, (const float[]){FLT_MAX, -FLT_MAX, FLT_MAX, -FLT_MAX}, 4);
  struct NeuroTensor *targets =
      tensor_from_values(shape, (const float[]){1.0f, 0.0f, 0.0f, 1.0f}, 4);
  const NeuroLossKind kind = NEURO_LOSS_CATEGORICAL_CROSS_ENTROPY;

  float loss = 0.0f;
  CHECK(neuro_loss_from_logits(&loss, kind, logits, targets) ==
        NEURO_STATUS_OK);
  CHECK(loss == FLT_MAX);

  float *const labels = neuro_tensor_data(targets);
  labels[0] = 0.0f;
  labels[1] = 1.0f;
  loss = 7.0f;
  CHECK(neuro_loss_from_logits(&loss, kind, logits, targets) ==
        NEURO_STATUS_INVALID_DATA);
  CHECK(loss == 7.0f);

  neuro_tensor_destroy(&targets);
  neuro_tensor_destroy(&logits);
}

static void check_boundary_loss(float step, NeuroStatus expected) {
  const float offsets[] = {-1, -2, -2, 2, 2, 2};
  const size_t count = sizeof(offsets) / sizeof(offsets[0]);
  const struct NeuroTensorShape shape = {.rank = 2, .dimensions = {count, 2}};
  struct NeuroTensor *logits = create_tensor(shape);
  struct NeuroTensor *targets = create_tensor(shape);
  const NeuroLossKind kind = NEURO_LOSS_CATEGORICAL_CROSS_ENTROPY;
  for (size_t row = 0; row < count; ++row) {
    neuro_tensor_data(logits)[row * 2] = FLT_MAX;
    neuro_tensor_data(targets)[row * 2 + 1] = 1.0f;
  }

  /* Потеря равна FLT_MAX − step / 6 с точностью до исчезающе малой поправки. */
  for (size_t order = 0; order < 2; ++order) {
    for (size_t row = 0; row < count; ++row) {
      const size_t index = order == 0 ? row : count - row - 1;
      neuro_tensor_data(logits)[row * 2 + 1] = offsets[index] * step;
    }
    float loss = 7.0f;
    CHECK(neuro_loss_from_logits(&loss, kind, logits, targets) == expected);
    CHECK(loss == (expected == NEURO_STATUS_OK ? FLT_MAX : 7.0f));
  }
  neuro_tensor_destroy(&targets);
  neuro_tensor_destroy(&logits);
}

static void test_loss_cancellation_at_limit(void) {
  const struct NeuroTensorShape shape = {2, {3, 2}};
  struct NeuroTensor *logits = create_tensor(shape);
  struct NeuroTensor *targets =
      tensor_from_values(shape, (const float[]){0, 1, 0, 1, 0, 1}, 6);
  const float orders[][3] = {{0x1p63f, -1, -0x1p63f}, {0x1p63f, -0x1p63f, -1}};
  const NeuroLossKind kind = NEURO_LOSS_CATEGORICAL_CROSS_ENTROPY;
  for (size_t i = 0; i < sizeof(orders) / sizeof(orders[0]); ++i) {
    for (size_t row = 0; row < 3; ++row) {
      neuro_tensor_data(logits)[2 * row] = FLT_MAX;
      neuro_tensor_data(logits)[2 * row + 1] = orders[i][row];
    }
    float loss = 7.0f;
    CHECK(neuro_loss_from_logits(&loss, kind, logits, targets) ==
          NEURO_STATUS_INVALID_DATA);
    CHECK(loss == 7.0f);
    for (size_t row = 0; row < 3; ++row) {
      neuro_tensor_data(logits)[2 * row + 1] *= -1.0f;
    }
    CHECK(neuro_loss_from_logits(&loss, kind, logits, targets) ==
          NEURO_STATUS_OK);
    CHECK(loss == FLT_MAX);
  }
  neuro_tensor_destroy(&targets);
  neuro_tensor_destroy(&logits);
}

static void test_loss_rejects_overlapping_outputs(void) {
  const struct NeuroTensorShape shape = {.rank = 2, .dimensions = {1, 3}};
  const NeuroLossKind kind = NEURO_LOSS_CATEGORICAL_CROSS_ENTROPY;
  const float inputs[] = {7, 8, 9};
  const float labels[] = {0, 0, 1};
  struct NeuroTensor *logits = tensor_from_values(shape, inputs, 3);
  struct NeuroTensor *targets = tensor_from_values(shape, labels, 3);

  for (size_t index = 0; index < 3; ++index) {
    CHECK(neuro_loss_from_logits(neuro_tensor_data(logits) + index, kind,
                                 logits,
                                 targets) == NEURO_STATUS_INVALID_ARGUMENT);
    CHECK(neuro_loss_from_logits(neuro_tensor_data(targets) + index, kind,
                                 logits,
                                 targets) == NEURO_STATUS_INVALID_ARGUMENT);
  }
  check_values(logits, inputs, 3);
  check_values(targets, labels, 3);
  neuro_tensor_destroy(&targets);
  neuro_tensor_destroy(&logits);
}

static void test_gradient_probability_validation(void) {
  const struct NeuroTensorShape shape = {.rank = 2, .dimensions = {2, 2}};
  const NeuroLossKind kind = NEURO_LOSS_CATEGORICAL_CROSS_ENTROPY;
  const float labels[] = {1, 0, 0, 1};
  struct NeuroTensor *targets = tensor_from_values(shape, labels, 4);
  struct NeuroTensor *probabilities =
      tensor_from_values(shape, (const float[]){0.25f, 0.75f, 1, 1}, 4);
  const float bad_rows[][2] = {
      {1, 1},   {0, 0},        {0.5f, 0.5f - 9 * FLT_EPSILON},
      {NAN, 1}, {0, INFINITY}, {2, -1},
  };
  float *const second = neuro_tensor_data(probabilities) + 2;
  for (size_t row = 0; row < sizeof(bad_rows) / sizeof(bad_rows[0]); ++row) {
    second[0] = bad_rows[row][0];
    second[1] = bad_rows[row][1];
    CHECK(neuro_loss_logits_gradient(targets, kind, probabilities, targets) ==
          NEURO_STATUS_INVALID_DATA);
    check_values(targets, labels, 4);
  }

  second[0] = 0.5f;
  second[1] = 0.5f + FLT_EPSILON;
  CHECK(neuro_loss_logits_gradient(targets, kind, probabilities, targets) ==
        NEURO_STATUS_OK);
  check_values(targets, (const float[]){-0.375f, 0.375f, 0.25f, -0.25f}, 4);
  neuro_tensor_destroy(&probabilities);
  neuro_tensor_destroy(&targets);
}

static void test_gradient_saturated_target(void) {
  const struct NeuroTensorShape shape = {.rank = 2, .dimensions = {2, 3}};
  const NeuroLossKind kind = NEURO_LOSS_CATEGORICAL_CROSS_ENTROPY;
  const float small = 0x1p-30f;
  const float values[] = {1, small, small, small, small, 1};
  struct NeuroTensor *probabilities = tensor_from_values(shape, values, 6);
  struct NeuroTensor *targets =
      tensor_from_values(shape, (const float[]){1, 0, 0, 0, 0, 1}, 6);

  CHECK(neuro_loss_logits_gradient(probabilities, kind, probabilities,
                                   targets) == NEURO_STATUS_OK);
  const float half = small / 2;
  check_values(probabilities,
               (const float[]){-small, half, half, half, half, -small}, 6);
  neuro_tensor_destroy(&targets);
  neuro_tensor_destroy(&probabilities);
}

static void test_gradient_near_saturation(void) {
  const struct NeuroTensorShape shape = {.rank = 2, .dimensions = {1, 2}};
  const NeuroLossKind kind = NEURO_LOSS_CATEGORICAL_CROSS_ENTROPY;
  struct NeuroTensor *values =
      tensor_from_values(shape, (const float[]){17, 0}, 2);
  struct NeuroTensor *targets =
      tensor_from_values(shape, (const float[]){1, 0}, 2);
  CHECK(neuro_softmax(values, values) == NEURO_STATUS_OK);
  CHECK(neuro_tensor_const_data(values)[0] < 1.0f);
  CHECK(neuro_loss_logits_gradient(values, kind, values, targets) ==
        NEURO_STATUS_OK);
  const float *const gradient = neuro_tensor_const_data(values);
  const double derivative =
      (double)gradient[0] * 131072.0 + (double)gradient[1] * 163840.0;
  CHECK(gradient[0] == -gradient[1]);
  check_close((float)derivative, 32768.0 / (1.0 + exp(17.0)), 1.0e-10);
  neuro_tensor_destroy(&targets);
  neuro_tensor_destroy(&values);
}

static void test_loss_errors(void) {
  const NeuroLossKind bce = NEURO_LOSS_BINARY_CROSS_ENTROPY;
  const NeuroLossKind cce = NEURO_LOSS_CATEGORICAL_CROSS_ENTROPY;
  const struct NeuroTensorShape binary_shape = {.rank = 2,
                                                .dimensions = {2, 1}};
  const struct NeuroTensorShape categorical_shape = {.rank = 2,
                                                     .dimensions = {1, 2}};
  struct NeuroTensor *bin_logits = create_tensor(binary_shape);
  struct NeuroTensor *bin_targets =
      tensor_from_values(binary_shape, (const float[]){0.0f, 0.5f}, 2);
  struct NeuroTensor *cat_logits = create_tensor(categorical_shape);
  struct NeuroTensor *cat_targets =
      tensor_from_values(categorical_shape, (const float[]){1.0f, 1.0f}, 2);
  struct NeuroTensor *vector =
      create_tensor((struct NeuroTensorShape){.rank = 1, .dimensions = {2}});
  float loss = 7.0f;

  CHECK(neuro_loss_from_logits(NULL, bce, bin_logits, bin_targets) ==
        NEURO_STATUS_INVALID_ARGUMENT);
  CHECK(neuro_loss_from_logits(&loss, bce, NULL, bin_targets) ==
        NEURO_STATUS_INVALID_ARGUMENT);
  CHECK(neuro_loss_from_logits(&loss, bce, bin_logits, NULL) ==
        NEURO_STATUS_INVALID_ARGUMENT);
  CHECK(neuro_loss_from_logits(&loss, (NeuroLossKind)42, bin_logits,
                               bin_targets) == NEURO_STATUS_INVALID_ARGUMENT);
  CHECK(neuro_loss_from_logits(&loss, bce, bin_logits, vector) ==
        NEURO_STATUS_INVALID_SHAPE);
  CHECK(neuro_loss_from_logits(&loss, bce, vector, vector) ==
        NEURO_STATUS_INVALID_SHAPE);
  CHECK(neuro_loss_from_logits(&loss, bce, cat_logits, cat_targets) ==
        NEURO_STATUS_INVALID_SHAPE);
  CHECK(neuro_loss_from_logits(&loss, cce, bin_logits, bin_targets) ==
        NEURO_STATUS_INVALID_SHAPE);
  CHECK(neuro_loss_from_logits(&loss, bce, bin_logits, bin_targets) ==
        NEURO_STATUS_INVALID_DATA);
  CHECK(neuro_loss_from_logits(&loss, cce, cat_logits, cat_targets) ==
        NEURO_STATUS_INVALID_DATA);
  CHECK(neuro_tensor_fill(cat_targets, 0.0f) == NEURO_STATUS_OK);
  CHECK(neuro_loss_from_logits(&loss, cce, cat_logits, cat_targets) ==
        NEURO_STATUS_INVALID_DATA);

  neuro_tensor_data(bin_targets)[1] = 1.0f;
  neuro_tensor_data(bin_logits)[1] = INFINITY;
  CHECK(neuro_loss_from_logits(&loss, bce, bin_logits, bin_targets) ==
        NEURO_STATUS_INVALID_DATA);
  neuro_tensor_data(cat_targets)[0] = 1.0f;
  neuro_tensor_data(cat_logits)[1] = NAN;
  CHECK(neuro_loss_from_logits(&loss, cce, cat_logits, cat_targets) ==
        NEURO_STATUS_INVALID_DATA);
  CHECK(loss == 7.0f);

  neuro_tensor_destroy(&vector);
  neuro_tensor_destroy(&cat_targets);
  neuro_tensor_destroy(&cat_logits);
  neuro_tensor_destroy(&bin_targets);
  neuro_tensor_destroy(&bin_logits);
}

int main(void) {
  test_binary_loss();
  test_binary_loss_large_logits();
  test_categorical_loss();
  test_small_losses();
  test_categorical_loss_float_range();
  check_boundary_loss(0x1p75f, NEURO_STATUS_OK);
  check_boundary_loss(-0x1p75f, NEURO_STATUS_INVALID_DATA);
  check_boundary_loss(1.0f, NEURO_STATUS_OK);
  check_boundary_loss(-1.0f, NEURO_STATUS_INVALID_DATA);
  test_loss_cancellation_at_limit();
  test_loss_rejects_overlapping_outputs();
  test_gradient_probability_validation();
  test_gradient_saturated_target();
  test_gradient_near_saturation();
  test_loss_errors();
  return EXIT_SUCCESS;
}
