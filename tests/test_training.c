#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>

#include "network_test_helpers.h"
#include "optimizer.h"

static void check_same_predictions(const struct NeuroNetwork *const left,
                                   const struct NeuroNetwork *const right,
                                   const struct NeuroTensor *const inputs,
                                   struct NeuroTensorShape output_shape) {
  struct NeuroTensor *left_predictions = create_tensor(output_shape);
  struct NeuroTensor *right_predictions = create_tensor(output_shape);
  CHECK(neuro_network_predict(left_predictions, left, inputs) ==
        NEURO_STATUS_OK);
  CHECK(neuro_network_predict(right_predictions, right, inputs) ==
        NEURO_STATUS_OK);
  check_values(left_predictions, neuro_tensor_const_data(right_predictions),
               neuro_tensor_element_count(right_predictions));
  neuro_tensor_destroy(&right_predictions);
  neuro_tensor_destroy(&left_predictions);
}

static void test_seeded_initialization(void) {
  struct NeuroNetworkConfig config = {
      .input_size = 2,
      .hidden_size = 5,
      .output_size = 3,
      .loss = NEURO_LOSS_CATEGORICAL_CROSS_ENTROPY,
      .seed = 0,
  };
  struct NeuroNetwork *first = create_network(config);
  struct NeuroNetwork *same_seed = create_network(config);
  config.seed = 1;
  struct NeuroNetwork *other_seed = create_network(config);
  const struct NeuroTensorShape output_shape = {.rank = 2,
                                                .dimensions = {3, 3}};
  struct NeuroTensor *inputs = tensor_from_values(
      (struct NeuroTensorShape){.rank = 2, .dimensions = {3, 2}},
      (const float[]){2, 1, -2, -1, 0, 0}, 6);
  struct NeuroTensor *first_predictions = create_tensor(output_shape);
  struct NeuroTensor *other_predictions = create_tensor(output_shape);

  check_same_predictions(first, same_seed, inputs, output_shape);
  CHECK(neuro_network_predict(first_predictions, first, inputs) ==
        NEURO_STATUS_OK);
  CHECK(neuro_network_predict(other_predictions, other_seed, inputs) ==
        NEURO_STATUS_OK);
  const float *const first_values = neuro_tensor_const_data(first_predictions);
  const float *const other_values = neuro_tensor_const_data(other_predictions);
  bool different = false;
  for (size_t index = 0; index < 6; ++index) {
    different =
        different || fabsf(first_values[index] - other_values[index]) > 1e-6f;
  }
  CHECK(different);
  for (size_t index = 6; index < 9; ++index) {
    check_close(first_values[index], 1.0 / 3.0, 1e-7);
    check_close(other_values[index], 1.0 / 3.0, 1e-7);
  }

  neuro_tensor_destroy(&other_predictions);
  neuro_tensor_destroy(&first_predictions);
  neuro_tensor_destroy(&inputs);
  neuro_network_destroy(&other_seed);
  neuro_network_destroy(&same_seed);
  neuro_network_destroy(&first);
}

static void test_sgd_step(void) {
  const struct NeuroTensorShape shape = {.rank = 1, .dimensions = {3}};
  struct NeuroTensor *parameters =
      tensor_from_values(shape, (const float[]){1, -2, 4}, 3);
  struct NeuroTensor *gradients =
      tensor_from_values(shape, (const float[]){-2, 1, -1}, 3);
  struct NeuroTensor *wrong_shape =
      create_tensor((struct NeuroTensorShape){.rank = 2, .dimensions = {1, 3}});

  CHECK(neuro_sgd_step(parameters, gradients, 0.25f) == NEURO_STATUS_OK);
  check_values(parameters, (const float[]){1.5f, -2.25f, 4.25f}, 3);
  CHECK(neuro_sgd_step(parameters, wrong_shape, 0.25f) ==
        NEURO_STATUS_INVALID_SHAPE);
  CHECK(neuro_sgd_step(parameters, gradients, 0.0f) ==
        NEURO_STATUS_INVALID_ARGUMENT);
  CHECK(neuro_sgd_step(parameters, gradients, INFINITY) ==
        NEURO_STATUS_INVALID_ARGUMENT);

  neuro_tensor_data(parameters)[2] = FLT_MAX;
  neuro_tensor_data(gradients)[2] = -FLT_MAX;
  CHECK(neuro_sgd_step(parameters, gradients, 1.0f) ==
        NEURO_STATUS_INVALID_DATA);
  check_values(parameters, (const float[]){1.5f, -2.25f, FLT_MAX}, 3);

  CHECK(neuro_sgd_step(parameters, parameters, 0.5f) == NEURO_STATUS_OK);
  check_values(parameters, (const float[]){0.75f, -1.125f, FLT_MAX / 2.0f}, 3);
  neuro_tensor_destroy(&wrong_shape);
  neuro_tensor_destroy(&gradients);
  neuro_tensor_destroy(&parameters);
}

static void
test_batch_update_and_retry(struct NeuroNetworkConfig binary_config) {
  const struct NeuroTensorShape shape = {.rank = 2, .dimensions = {1, 1}};
  struct NeuroNetwork *network = create_network(binary_config);
  struct NeuroTensor *inputs = tensor_from_values(shape, (const float[]){4}, 1);
  struct NeuroTensor *targets = create_tensor(shape);
  struct NeuroTensor *out = create_tensor(shape);
  set_parameters(network, binary_config, (const float[]){1}, (const float[]){0},
                 (const float[]){0.125f}, (const float[]){-0.5f});

  float loss = 7.0f;
  CHECK(neuro_network_train_batch(&loss, network, inputs, targets, FLT_MAX) ==
        NEURO_STATUS_INVALID_DATA);
  CHECK(loss == 7.0f);
  CHECK(neuro_network_predict(out, network, inputs) == NEURO_STATUS_OK);
  check_values(out, (const float[]){0.5f}, 1);

  CHECK(neuro_network_train_batch(&loss, network, inputs, targets, 0.25f) ==
        NEURO_STATUS_OK);
  check_close(loss, log(2.0), 1e-7);
  float new_loss = 0.0f;
  CHECK(neuro_network_evaluate(out, &new_loss, network, inputs, targets) ==
        NEURO_STATUS_OK);
  check_close(neuro_tensor_const_data(out)[0], 1.0 / (1.0 + exp(2.025390625)),
              1e-7);
  CHECK(new_loss < loss);

  neuro_tensor_destroy(&out);
  neuro_tensor_destroy(&targets);
  neuro_tensor_destroy(&inputs);
  neuro_network_destroy(&network);
}

static void test_full_batch_training(struct NeuroNetworkConfig binary_config) {
  const struct NeuroTensorShape shape = {.rank = 2, .dimensions = {2, 1}};
  const struct NeuroTrainingConfig config = {
      .epochs = 3, .batch_size = SIZE_MAX, .learning_rate = 0.2f};
  struct NeuroNetwork *network = create_network(binary_config);
  struct NeuroNetwork *reference = create_network(binary_config);
  struct NeuroTensor *inputs =
      tensor_from_values(shape, (const float[]){-1, 1}, 2);
  struct NeuroTensor *targets =
      tensor_from_values(shape, (const float[]){0, 1}, 2);

  float expected = 0.0f;
  for (size_t epoch = 0; epoch < config.epochs; ++epoch) {
    CHECK(neuro_network_train_batch(&expected, reference, inputs, targets,
                                    config.learning_rate) == NEURO_STATUS_OK);
  }

  float loss = 0.0f;
  CHECK(neuro_network_train(&loss, network, inputs, targets, config) ==
        NEURO_STATUS_OK);
  CHECK(loss == expected);
  check_same_predictions(network, reference, inputs, shape);

  neuro_tensor_destroy(&targets);
  neuro_tensor_destroy(&inputs);
  neuro_network_destroy(&reference);
  neuro_network_destroy(&network);
}

static void test_minibatch_training(void) {
  const struct NeuroNetworkConfig model_config = {
      .input_size = 2,
      .hidden_size = 3,
      .output_size = 3,
      .loss = NEURO_LOSS_CATEGORICAL_CROSS_ENTROPY,
      .seed = 7,
  };
  const struct NeuroTrainingConfig config = {
      .epochs = 2, .batch_size = 2, .learning_rate = 0.15f};
  const struct NeuroTensorShape output_shape = {.rank = 2,
                                                .dimensions = {5, 3}};
  const float input_values[] = {1, 0, 0, 1, -1, 0, 1, 1, 0, -1};
  const float target_values[] = {1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1};
  struct NeuroNetwork *network = create_network(model_config);
  struct NeuroNetwork *reference = create_network(model_config);
  struct NeuroTensor *inputs = tensor_from_values(
      (struct NeuroTensorShape){.rank = 2, .dimensions = {5, 2}}, input_values,
      10);
  struct NeuroTensor *targets =
      tensor_from_values(output_shape, target_values, 15);

  const size_t offsets[] = {0, 2, 4, 5};
  float batch_losses[3] = {0};
  for (size_t epoch = 0; epoch < config.epochs; ++epoch) {
    for (size_t batch = 0; batch < 3; ++batch) {
      const size_t offset = offsets[batch];
      const size_t rows = offsets[batch + 1] - offset;
      struct NeuroTensor *batch_inputs = tensor_from_values(
          (struct NeuroTensorShape){.rank = 2, .dimensions = {rows, 2}},
          input_values + 2 * offset, 2 * rows);
      struct NeuroTensor *batch_targets = tensor_from_values(
          (struct NeuroTensorShape){.rank = 2, .dimensions = {rows, 3}},
          target_values + 3 * offset, 3 * rows);
      CHECK(neuro_network_train_batch(&batch_losses[batch], reference,
                                      batch_inputs, batch_targets,
                                      config.learning_rate) == NEURO_STATUS_OK);
      neuro_tensor_destroy(&batch_targets);
      neuro_tensor_destroy(&batch_inputs);
    }
  }

  float loss = 0.0f;
  const double expected =
      (2.0 * (double)batch_losses[0] + 2.0 * (double)batch_losses[1] +
       (double)batch_losses[2]) /
      5.0;
  CHECK(neuro_network_train(&loss, network, inputs, targets, config) ==
        NEURO_STATUS_OK);
  check_close(loss, expected, 1e-7);
  check_same_predictions(network, reference, inputs, output_shape);

  neuro_tensor_destroy(&targets);
  neuro_tensor_destroy(&inputs);
  neuro_network_destroy(&reference);
  neuro_network_destroy(&network);
}

static void
test_training_stops_at_invalid_batch(struct NeuroNetworkConfig binary_config) {
  const struct NeuroTensorShape shape = {.rank = 2, .dimensions = {3, 1}};
  const struct NeuroTensorShape batch_shape = {.rank = 2, .dimensions = {2, 1}};
  const struct NeuroTrainingConfig config = {
      .epochs = 2, .batch_size = 2, .learning_rate = 0.2f};
  struct NeuroNetwork *network = create_network(binary_config);
  struct NeuroNetwork *reference = create_network(binary_config);
  struct NeuroTensor *inputs =
      tensor_from_values(shape, (const float[]){1, 2, 3}, 3);
  struct NeuroTensor *targets =
      tensor_from_values(shape, (const float[]){0, 1, 0.5f}, 3);
  struct NeuroTensor *batch_inputs =
      tensor_from_values(batch_shape, (const float[]){1, 2}, 2);
  struct NeuroTensor *batch_targets =
      tensor_from_values(batch_shape, (const float[]){0, 1}, 2);
  set_parameters(network, binary_config, (const float[]){1}, (const float[]){0},
                 (const float[]){0}, (const float[]){0});
  set_parameters(reference, binary_config, (const float[]){1},
                 (const float[]){0}, (const float[]){0}, (const float[]){0});

  float loss = 7.0f;
  const struct NeuroTrainingConfig no_batches = {
      .epochs = 2, .batch_size = 0, .learning_rate = 0.2f};
  CHECK(neuro_network_train(&loss, network, inputs, targets, no_batches) ==
        NEURO_STATUS_INVALID_ARGUMENT);
  CHECK(neuro_network_train(&loss, network, inputs, batch_targets, config) ==
        NEURO_STATUS_INVALID_SHAPE);
  check_same_predictions(network, reference, inputs, shape);

  float batch_loss = 0.0f;
  CHECK(neuro_network_train_batch(&batch_loss, reference, batch_inputs,
                                  batch_targets,
                                  config.learning_rate) == NEURO_STATUS_OK);
  CHECK(neuro_network_train(&loss, network, inputs, targets, config) ==
        NEURO_STATUS_INVALID_DATA);
  CHECK(loss == 7.0f);
  check_same_predictions(network, reference, inputs, shape);

  neuro_tensor_destroy(&batch_targets);
  neuro_tensor_destroy(&batch_inputs);
  neuro_tensor_destroy(&targets);
  neuro_tensor_destroy(&inputs);
  neuro_network_destroy(&reference);
  neuro_network_destroy(&network);
}

int main(void) {
  const struct NeuroNetworkConfig binary_config = {
      .input_size = 1,
      .hidden_size = 1,
      .output_size = 1,
      .loss = NEURO_LOSS_BINARY_CROSS_ENTROPY,
  };
  test_seeded_initialization();
  test_sgd_step();
  test_batch_update_and_retry(binary_config);
  test_full_batch_training(binary_config);
  test_minibatch_training();
  test_training_stops_at_invalid_batch(binary_config);
  return EXIT_SUCCESS;
}
