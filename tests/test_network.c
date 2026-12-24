#include <float.h>
#include <math.h>
#include <stdint.h>

#include "dense.h"
#include "network_test_helpers.h"

static void test_dense(void) {
  const struct NeuroTensorShape input_shape = {.rank = 2, .dimensions = {2, 3}};
  const struct NeuroTensorShape weight_shape = {.rank = 2,
                                                .dimensions = {3, 2}};
  const struct NeuroTensorShape out_shape = {.rank = 2, .dimensions = {2, 2}};
  const struct NeuroTensorShape bias_shape = {.rank = 1, .dimensions = {2}};
  const float expected[] = {-2.5f, 7.0f, -1.5f, 5.0f};
  struct NeuroTensor *inputs =
      tensor_from_values(input_shape, (const float[]){1, -2, 3, 0, 2, 4}, 6);
  struct NeuroTensor *weights =
      tensor_from_values(weight_shape, (const float[]){2, 0, 1, -1, -1, 2}, 6);
  struct NeuroTensor *bias =
      tensor_from_values(bias_shape, (const float[]){0.5f, -1.0f}, 2);
  struct NeuroTensor *out = create_tensor(out_shape);
  struct NeuroTensor *wrong_bias =
      create_tensor((struct NeuroTensorShape){.rank = 2, .dimensions = {1, 2}});

  CHECK(neuro_dense_forward(out, inputs, weights, bias) == NEURO_STATUS_OK);
  check_values(out, expected, 4);
  CHECK(neuro_dense_forward(out, inputs, weights, wrong_bias) ==
        NEURO_STATUS_INVALID_SHAPE);
  CHECK(neuro_dense_forward(out, inputs, out, bias) ==
        NEURO_STATUS_INVALID_ARGUMENT);
  CHECK(neuro_dense_forward(out, inputs, NULL, bias) ==
        NEURO_STATUS_INVALID_ARGUMENT);
  CHECK(neuro_dense_forward(out, inputs, inputs, bias) ==
        NEURO_STATUS_INVALID_SHAPE);
  check_values(out, expected, 4);

  neuro_tensor_destroy(&wrong_bias);
  neuro_tensor_destroy(&out);
  neuro_tensor_destroy(&bias);
  neuro_tensor_destroy(&weights);
  neuro_tensor_destroy(&inputs);
}

static void test_binary_network(void) {
  const struct NeuroNetworkConfig config = {
      .input_size = 2,
      .hidden_size = 3,
      .output_size = 1,
      .loss = NEURO_LOSS_BINARY_CROSS_ENTROPY,
  };
  const struct NeuroTensorShape input_shape = {.rank = 2, .dimensions = {3, 2}};
  const struct NeuroTensorShape output_shape = {.rank = 2,
                                                .dimensions = {3, 1}};
  struct NeuroNetwork *network = create_network(config);
  struct NeuroTensor *inputs =
      tensor_from_values(input_shape, (const float[]){1, 2, -2, 1, 2, 0}, 6);
  struct NeuroTensor *targets =
      tensor_from_values(output_shape, (const float[]){1, 0, 0}, 3);
  struct NeuroTensor *out = create_tensor(output_shape);

  struct NeuroTensor *zero_inputs = create_tensor(input_shape);
  CHECK(neuro_network_predict(out, network, zero_inputs) == NEURO_STATUS_OK);
  check_values(out, (const float[]){0.5f, 0.5f, 0.5f}, 3);
  neuro_tensor_destroy(&zero_inputs);

  set_parameters(network, config, (const float[]){1, -1, 2, -1, 1, 1},
                 (const float[]){0, 0, -0.5f},
                 (const float[]){0.5f, -1.0f, 0.5f}, (const float[]){-0.25f});
  const double expected[] = {
      1.0 / (1.0 + exp(-0.5)),
      1.0 / (1.0 + exp(3.25)),
      1.0 / (1.0 + exp(-2.5)),
  };
  CHECK(neuro_network_predict(out, network, inputs) == NEURO_STATUS_OK);
  for (size_t row = 0; row < 3; ++row) {
    check_close(neuro_tensor_const_data(out)[row], expected[row], 1e-7);
  }

  float loss = 0.0f;
  CHECK(neuro_network_evaluate(out, &loss, network, inputs, targets) ==
        NEURO_STATUS_OK);
  for (size_t row = 0; row < 3; ++row) {
    check_close(neuro_tensor_const_data(out)[row], expected[row], 1e-7);
  }
  check_close(loss,
              -(log(expected[0]) + log1p(-expected[1]) + log1p(-expected[2])) /
                  3.0,
              1e-7);

  struct NeuroTensor *single_input = tensor_from_values(
      (struct NeuroTensorShape){.rank = 2, .dimensions = {1, 2}},
      (const float[]){2, 0}, 2);
  struct NeuroTensor *single_out =
      create_tensor((struct NeuroTensorShape){.rank = 2, .dimensions = {1, 1}});
  CHECK(neuro_network_predict(single_out, network, single_input) ==
        NEURO_STATUS_OK);
  check_close(neuro_tensor_const_data(single_out)[0], expected[2], 1e-7);

  neuro_tensor_destroy(&single_out);
  neuro_tensor_destroy(&single_input);
  neuro_tensor_destroy(&out);
  neuro_tensor_destroy(&targets);
  neuro_tensor_destroy(&inputs);
  neuro_network_destroy(&network);
}

static void test_categorical_network(void) {
  const struct NeuroNetworkConfig config = {
      .input_size = 2,
      .hidden_size = 2,
      .output_size = 3,
      .loss = NEURO_LOSS_CATEGORICAL_CROSS_ENTROPY,
  };
  const struct NeuroTensorShape input_shape = {.rank = 2, .dimensions = {2, 2}};
  const struct NeuroTensorShape output_shape = {.rank = 2,
                                                .dimensions = {2, 3}};
  struct NeuroNetwork *network = create_network(config);
  struct NeuroTensor *inputs =
      tensor_from_values(input_shape, (const float[]){1, 2, 2, 0}, 4);
  struct NeuroTensor *targets =
      tensor_from_values(output_shape, (const float[]){0, 1, 0, 0, 0, 1}, 6);
  struct NeuroTensor *out = create_tensor(output_shape);

  set_parameters(network, config, (const float[]){1, 0, -1, 1},
                 (const float[]){0, -1}, (const float[]){1, 0.5f, -1, 0, 1, -1},
                 (const float[]){0, 1, 0});
  const double first_total = 1.0 + exp(2.0) + exp(-1.0);
  const double second_total = 2.0 * exp(2.0) + exp(-2.0);
  const double expected[] = {
      1.0 / first_total,       exp(2.0) / first_total,
      exp(-1.0) / first_total, exp(2.0) / second_total,
      exp(2.0) / second_total, exp(-2.0) / second_total,
  };
  float loss = 0.0f;
  CHECK(neuro_network_evaluate(out, &loss, network, inputs, targets) ==
        NEURO_STATUS_OK);
  const float *const probabilities = neuro_tensor_const_data(out);
  for (size_t index = 0; index < 6; ++index) {
    check_close(probabilities[index], expected[index], 1e-7);
  }
  check_close(loss, -(log(expected[1]) + log(expected[5])) / 2.0, 2e-7);

  neuro_tensor_destroy(&out);
  neuro_tensor_destroy(&targets);
  neuro_tensor_destroy(&inputs);
  neuro_network_destroy(&network);
}

static void test_network_loss_from_large_logits(void) {
  const struct NeuroNetworkConfig config = {
      .input_size = 1,
      .hidden_size = 1,
      .output_size = 2,
      .loss = NEURO_LOSS_CATEGORICAL_CROSS_ENTROPY,
  };
  const struct NeuroTensorShape output_shape = {.rank = 2,
                                                .dimensions = {1, 2}};
  struct NeuroNetwork *network = create_network(config);
  struct NeuroTensor *inputs =
      create_tensor((struct NeuroTensorShape){.rank = 2, .dimensions = {1, 1}});
  struct NeuroTensor *targets =
      tensor_from_values(output_shape, (const float[]){0.0f, 1.0f}, 2);
  struct NeuroTensor *out = create_tensor(output_shape);

  set_parameters(network, config, (const float[]){0.0f}, (const float[]){0.0f},
                 (const float[]){0.0f, 0.0f},
                 (const float[]){1000.0f, -1000.0f});
  float loss = 0.0f;
  CHECK(neuro_network_evaluate(out, &loss, network, inputs, targets) ==
        NEURO_STATUS_OK);
  check_values(out, (const float[]){1.0f, 0.0f}, 2);
  CHECK(loss == 2000.0f);

  neuro_tensor_destroy(&out);
  neuro_tensor_destroy(&targets);
  neuro_tensor_destroy(&inputs);
  neuro_network_destroy(&network);
}

static void test_create_errors(void) {
  const struct NeuroNetworkConfig valid = {
      .input_size = 1,
      .hidden_size = 1,
      .output_size = 1,
      .loss = NEURO_LOSS_BINARY_CROSS_ENTROPY,
  };
  struct NeuroNetwork *network = NULL;

  CHECK(neuro_network_create(NULL, valid) == NEURO_STATUS_INVALID_ARGUMENT);
  struct NeuroNetworkConfig config = valid;
  config.loss = (NeuroLossKind)42;
  CHECK(neuro_network_create(&network, config) ==
        NEURO_STATUS_INVALID_ARGUMENT);
  config = valid;
  config.input_size = 0;
  CHECK(neuro_network_create(&network, config) == NEURO_STATUS_INVALID_SHAPE);
  config = valid;
  config.hidden_size = 0;
  CHECK(neuro_network_create(&network, config) == NEURO_STATUS_INVALID_SHAPE);
  config = valid;
  config.output_size = 2;
  CHECK(neuro_network_create(&network, config) == NEURO_STATUS_INVALID_SHAPE);
  config = valid;
  config.loss = NEURO_LOSS_CATEGORICAL_CROSS_ENTROPY;
  CHECK(neuro_network_create(&network, config) == NEURO_STATUS_INVALID_SHAPE);
  config.output_size = SIZE_MAX;
  CHECK(neuro_network_create(&network, config) == NEURO_STATUS_SIZE_OVERFLOW);
  CHECK(network == NULL);

  network = create_network(valid);
  struct NeuroNetwork *const original = network;
  CHECK(neuro_network_create(&network, valid) == NEURO_STATUS_INVALID_ARGUMENT);
  CHECK(network == original);
  neuro_network_destroy(&network);
  CHECK(network == NULL);
  neuro_network_destroy(&network);
  neuro_network_destroy(NULL);
}

static void test_inference_errors(void) {
  const struct NeuroTensorShape shape = {.rank = 2, .dimensions = {2, 1}};
  const float original[] = {7.0f, 8.0f};
  struct NeuroNetwork *network = create_network((struct NeuroNetworkConfig){
      .input_size = 1,
      .hidden_size = 1,
      .output_size = 1,
      .loss = NEURO_LOSS_BINARY_CROSS_ENTROPY,
  });
  struct NeuroTensor *inputs =
      tensor_from_values(shape, (const float[]){1.0f, 2.0f}, 2);
  struct NeuroTensor *targets =
      tensor_from_values(shape, (const float[]){1.0f, 0.5f}, 2);
  struct NeuroTensor *out = tensor_from_values(shape, original, 2);
  struct NeuroTensor *wrong_shape =
      create_tensor((struct NeuroTensorShape){.rank = 2, .dimensions = {1, 2}});
  float loss = 7.0f;

  CHECK(neuro_network_predict(NULL, network, inputs) ==
        NEURO_STATUS_INVALID_ARGUMENT);
  CHECK(neuro_network_predict(out, NULL, inputs) ==
        NEURO_STATUS_INVALID_ARGUMENT);
  CHECK(neuro_network_predict(out, network, NULL) ==
        NEURO_STATUS_INVALID_ARGUMENT);
  CHECK(neuro_network_predict(inputs, network, inputs) ==
        NEURO_STATUS_INVALID_ARGUMENT);
  CHECK(neuro_network_predict(out, network, wrong_shape) ==
        NEURO_STATUS_INVALID_SHAPE);
  CHECK(neuro_network_predict(wrong_shape, network, inputs) ==
        NEURO_STATUS_INVALID_SHAPE);
  CHECK(neuro_network_evaluate(out, NULL, network, inputs, targets) ==
        NEURO_STATUS_INVALID_ARGUMENT);
  CHECK(neuro_network_evaluate(out, &loss, network, inputs, NULL) ==
        NEURO_STATUS_INVALID_ARGUMENT);
  CHECK(neuro_network_evaluate(targets, &loss, network, inputs, targets) ==
        NEURO_STATUS_INVALID_ARGUMENT);
  CHECK(neuro_network_evaluate(out, &loss, network, inputs, wrong_shape) ==
        NEURO_STATUS_INVALID_SHAPE);
  CHECK(neuro_network_evaluate(out, &loss, network, inputs, targets) ==
        NEURO_STATUS_INVALID_DATA);
  neuro_tensor_data(inputs)[1] = NAN;
  CHECK(neuro_network_predict(out, network, inputs) ==
        NEURO_STATUS_INVALID_DATA);
  check_values(out, original, 2);
  CHECK(loss == 7.0f);

  neuro_tensor_destroy(&wrong_shape);
  neuro_tensor_destroy(&out);
  neuro_tensor_destroy(&targets);
  neuro_tensor_destroy(&inputs);
  neuro_network_destroy(&network);
}

static void test_parameters_preserved_on_error(void) {
  const struct NeuroTensorShape matrix_shape = {.rank = 2,
                                                .dimensions = {1, 1}};
  const struct NeuroTensorShape vector_shape = {.rank = 1, .dimensions = {1}};
  struct NeuroNetwork *network = create_network((struct NeuroNetworkConfig){
      .input_size = 1,
      .hidden_size = 1,
      .output_size = 1,
      .loss = NEURO_LOSS_BINARY_CROSS_ENTROPY,
  });
  struct NeuroTensor *weights =
      tensor_from_values(matrix_shape, (const float[]){1.0f}, 1);
  struct NeuroTensor *bias = create_tensor(vector_shape);
  struct NeuroTensor *changed =
      tensor_from_values(matrix_shape, (const float[]){10.0f}, 1);
  struct NeuroTensor *invalid_bias =
      tensor_from_values(vector_shape, (const float[]){INFINITY}, 1);
  struct NeuroTensor *inputs =
      tensor_from_values(matrix_shape, (const float[]){2.0f}, 1);
  struct NeuroTensor *out = create_tensor(matrix_shape);

  CHECK(neuro_network_set_parameters(network, weights, bias, weights, bias) ==
        NEURO_STATUS_OK);
  CHECK(neuro_network_set_parameters(network, changed, bias, changed,
                                     changed) == NEURO_STATUS_INVALID_SHAPE);
  CHECK(neuro_network_set_parameters(network, changed, bias, changed,
                                     invalid_bias) ==
        NEURO_STATUS_INVALID_DATA);
  CHECK(neuro_network_predict(out, network, inputs) == NEURO_STATUS_OK);
  check_close(neuro_tensor_const_data(out)[0], 1.0 / (1.0 + exp(-2.0)), 1e-7);

  neuro_tensor_destroy(&out);
  neuro_tensor_destroy(&inputs);
  neuro_tensor_destroy(&invalid_bias);
  neuro_tensor_destroy(&changed);
  neuro_tensor_destroy(&bias);
  neuro_tensor_destroy(&weights);
  neuro_network_destroy(&network);
}

static void test_dense_overflow(void) {
  const struct NeuroTensorShape matrix = {.rank = 2, .dimensions = {1, 1}};
  const struct NeuroTensorShape vector = {.rank = 1, .dimensions = {1}};
  struct NeuroTensor *x = tensor_from_values(matrix, (const float[]){2}, 1);
  struct NeuroTensor *w =
      tensor_from_values(matrix, (const float[]){FLT_MAX}, 1);
  struct NeuroTensor *bias = create_tensor(vector);
  struct NeuroTensor *out = tensor_from_values(matrix, (const float[]){7}, 1);
  struct NeuroTensor *dw = tensor_from_values(matrix, (const float[]){8}, 1);
  struct NeuroTensor *db = tensor_from_values(vector, (const float[]){9}, 1);

  CHECK(neuro_dense_forward(out, x, w, bias) == NEURO_STATUS_INVALID_DATA);
  CHECK(neuro_dense_backward(out, dw, db, x, x, w) ==
        NEURO_STATUS_INVALID_DATA);
  CHECK(neuro_dense_backward(NULL, dw, db, w, x, w) ==
        NEURO_STATUS_INVALID_DATA);
  neuro_tensor_data(w)[0] = 1;
  neuro_tensor_data(x)[0] = FLT_MAX;
  neuro_tensor_data(bias)[0] = FLT_MAX;
  CHECK(neuro_dense_forward(out, x, w, bias) == NEURO_STATUS_INVALID_DATA);
  check_values(out, (const float[]){7}, 1);
  check_values(dw, (const float[]){8}, 1);
  check_values(db, (const float[]){9}, 1);
  neuro_tensor_destroy(&db);
  neuro_tensor_destroy(&dw);
  neuro_tensor_destroy(&out);
  neuro_tensor_destroy(&bias);
  neuro_tensor_destroy(&w);
  neuro_tensor_destroy(&x);
}

static void test_loss_storage(void) {
  const struct NeuroNetworkConfig model = {
      .input_size = 1,
      .hidden_size = 1,
      .output_size = 2,
      .loss = NEURO_LOSS_CATEGORICAL_CROSS_ENTROPY};
  const struct NeuroTrainingConfig training = {
      .epochs = 1, .batch_size = 1, .learning_rate = 0.1f};
  const struct NeuroTensorShape pair = {.rank = 2, .dimensions = {1, 2}};
  struct NeuroNetwork *network = create_network(model);
  struct NeuroTensor *inputs =
      create_tensor((struct NeuroTensorShape){.rank = 2, .dimensions = {1, 1}});
  struct NeuroTensor *targets =
      tensor_from_values(pair, (const float[]){1, 0}, 2);
  struct NeuroTensor *predictions =
      tensor_from_values(pair, (const float[]){7, 8}, 2);
  float *const overlaps[] = {neuro_tensor_data(inputs),
                             neuro_tensor_data(targets) + 1};
  for (size_t i = 0; i < sizeof(overlaps) / sizeof(overlaps[0]); ++i) {
    CHECK(neuro_network_evaluate(predictions, overlaps[i], network, inputs,
                                 targets) == NEURO_STATUS_INVALID_ARGUMENT);
    CHECK(neuro_network_train_batch(overlaps[i], network, inputs, targets,
                                    0.1f) == NEURO_STATUS_INVALID_ARGUMENT);
    CHECK(neuro_network_train(overlaps[i], network, inputs, targets,
                              training) == NEURO_STATUS_INVALID_ARGUMENT);
  }
  CHECK(neuro_network_evaluate(predictions, neuro_tensor_data(predictions) + 1,
                               network, inputs,
                               targets) == NEURO_STATUS_INVALID_ARGUMENT);
  check_values(predictions, (const float[]){7, 8}, 2);
  check_values(targets, (const float[]){1, 0}, 2);
  check_values(inputs, (const float[]){0}, 1);
  CHECK(neuro_network_predict(predictions, network, inputs) == NEURO_STATUS_OK);
  check_values(predictions, (const float[]){0.5f, 0.5f}, 2);

  neuro_tensor_destroy(&predictions);
  neuro_tensor_destroy(&targets);
  neuro_tensor_destroy(&inputs);
  neuro_network_destroy(&network);
}

int main(void) {
  test_dense();
  test_dense_overflow();
  test_loss_storage();
  test_binary_network();
  test_categorical_network();
  test_network_loss_from_large_logits();
  test_create_errors();
  test_inference_errors();
  test_parameters_preserved_on_error();
  return EXIT_SUCCESS;
}
