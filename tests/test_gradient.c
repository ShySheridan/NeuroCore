#include <float.h>
#include <math.h>

#include "activation.h"
#include "dense.h"
#include "loss_internal.h"
#include "network_internal.h"
#include "network_test_helpers.h"

struct GradientCase {
  struct NeuroNetworkConfig config;
  size_t rows;
  const float *inputs;
  const float *targets;
  const float *hidden_weights;
  const float *hidden_bias;
  const float *output_weights;
  const float *output_bias;
};

static void
copy_parameters(struct NeuroNetwork *const network,
                const struct NeuroNetworkParameters *const parameters) {
  CHECK(neuro_network_set_parameters(
            network, parameters->hidden_weights, parameters->hidden_bias,
            parameters->output_weights,
            parameters->output_bias) == NEURO_STATUS_OK);
}

static float evaluate_loss(struct NeuroTensor *const out,
                           const struct NeuroNetwork *const network,
                           const struct NeuroTensor *const inputs,
                           const struct NeuroTensor *const targets) {
  float loss = 0.0f;
  CHECK(neuro_network_evaluate(out, &loss, network, inputs, targets) ==
        NEURO_STATUS_OK);
  return loss;
}

static struct NeuroNetworkParameters
create_parameters(struct GradientCase fixture) {
  const struct NeuroNetworkConfig config = fixture.config;
  return (struct NeuroNetworkParameters){
      .hidden_weights = matrix_parameter(config.input_size, config.hidden_size,
                                         fixture.hidden_weights),
      .hidden_bias = vector_parameter(config.hidden_size, fixture.hidden_bias),
      .output_weights = matrix_parameter(config.hidden_size, config.output_size,
                                         fixture.output_weights),
      .output_bias = vector_parameter(config.output_size, fixture.output_bias),
  };
}

static void
check_derivatives(struct NeuroNetwork *const network,
                  struct NeuroTensor *const predictions,
                  const struct NeuroTensor *const inputs,
                  const struct NeuroTensor *const targets,
                  const struct NeuroNetworkParameters *const parameters,
                  const struct NeuroNetworkParameters *const gradients) {
  const struct {
    struct NeuroTensor *parameter;
    const struct NeuroTensor *gradient;
  } checks[] = {
      {parameters->hidden_weights, gradients->hidden_weights},
      {parameters->hidden_bias, gradients->hidden_bias},
      {parameters->output_weights, gradients->output_weights},
      {parameters->output_bias, gradients->output_bias},
  };

  /* Предактивации в обоих примерах удалены от излома ReLU в нуле. */
  const float step = 0.005f;
  for (size_t group = 0; group < sizeof(checks) / sizeof(checks[0]); ++group) {
    const size_t count = neuro_tensor_element_count(checks[group].parameter);
    float *const values = neuro_tensor_data(checks[group].parameter);
    const float *const actual = neuro_tensor_const_data(checks[group].gradient);
    CHECK(neuro_tensor_element_count(checks[group].gradient) == count);

    for (size_t index = 0; index < count; ++index) {
      const float original = values[index];
      const float plus = original + step;
      const float minus = original - step;

      values[index] = plus;
      copy_parameters(network, parameters);
      const double upper_loss =
          (double)evaluate_loss(predictions, network, inputs, targets);
      values[index] = minus;
      copy_parameters(network, parameters);
      const double lower_loss =
          (double)evaluate_loss(predictions, network, inputs, targets);
      values[index] = original;

      const double numerical =
          (upper_loss - lower_loss) / ((double)plus - (double)minus);
      check_close(actual[index], numerical, 3e-4 + 0.003 * fabs(numerical));
    }
  }
}

static void check_finite_differences(struct GradientCase fixture) {
  const struct NeuroNetworkConfig config = fixture.config;
  const struct NeuroTensorShape inputs_shape = {
      .rank = 2, .dimensions = {fixture.rows, config.input_size}};
  const struct NeuroTensorShape output_shape = {
      .rank = 2, .dimensions = {fixture.rows, config.output_size}};
  struct NeuroTensor *inputs = tensor_from_values(
      inputs_shape, fixture.inputs, fixture.rows * config.input_size);
  struct NeuroTensor *targets = tensor_from_values(
      output_shape, fixture.targets, fixture.rows * config.output_size);
  struct NeuroTensor *predictions = create_tensor(output_shape);
  struct NeuroNetwork *network = create_network(config);
  struct NeuroNetworkParameters parameters = create_parameters(fixture);
  copy_parameters(network, &parameters);

  struct NeuroNetworkParameters gradients = {0};
  float analytical_loss = 0.0f;
  CHECK(neuro_network_compute_gradients(&gradients, &analytical_loss, network,
                                        inputs, targets) == NEURO_STATUS_OK);
  CHECK(analytical_loss ==
        evaluate_loss(predictions, network, inputs, targets));
  check_derivatives(network, predictions, inputs, targets, &parameters,
                    &gradients);

  neuro_network_parameters_destroy(&gradients);
  neuro_network_parameters_destroy(&parameters);
  neuro_network_destroy(&network);
  neuro_tensor_destroy(&predictions);
  neuro_tensor_destroy(&targets);
  neuro_tensor_destroy(&inputs);
}

static void test_binary_gradient_saturation(void) {
  const NeuroLossKind kind = NEURO_LOSS_BINARY_CROSS_ENTROPY;
  const struct NeuroTensorShape shape = {.rank = 2, .dimensions = {2, 1}};
  struct NeuroTensor *logits =
      tensor_from_values(shape, (const float[]){80, -80}, 2);
  struct NeuroTensor *targets =
      tensor_from_values(shape, (const float[]){1, 0}, 2);
  float loss = -1;
  CHECK(neuro_loss_backward_from_logits(&loss, kind, logits, targets, NULL) ==
        NEURO_STATUS_OK);
  check_close(loss, exp(-80.0), 1e-41);
  const float *const gradient = neuro_tensor_const_data(logits);
  check_close(gradient[0], -0.5 * exp(-80.0), 1e-41);
  check_close(gradient[1], 0.5 * exp(-80.0), 1e-41);
  check_values(targets, (const float[]){1, 0}, 2);
  neuro_tensor_destroy(&targets);
  neuro_tensor_destroy(&logits);
}

static void test_binary_network_saturation(void) {
  const struct NeuroNetworkConfig config = {
      .input_size = 1,
      .hidden_size = 1,
      .output_size = 1,
      .loss = NEURO_LOSS_BINARY_CROSS_ENTROPY,
  };
  const struct NeuroTensorShape shape = {.rank = 2, .dimensions = {1, 1}};
  struct NeuroTensor *inputs = tensor_from_values(shape, (const float[]){1}, 1);
  struct NeuroTensor *targets =
      tensor_from_values(shape, (const float[]){1}, 1);
  struct NeuroNetwork *network = create_network(config);
  set_parameters(network, config, (const float[]){1}, (const float[]){0},
                 (const float[]){18}, (const float[]){0});

  struct NeuroNetworkParameters gradients = {0};
  float loss = 0.0f;
  CHECK(neuro_network_compute_gradients(&gradients, &loss, network, inputs,
                                        targets) == NEURO_STATUS_OK);
  check_close(neuro_tensor_const_data(gradients.hidden_weights)[0],
              -18.0 / (1.0 + exp(18.0)), 4e-14);
  check_close(loss, log1p(exp(-18.0)), 2e-15);

  neuro_network_parameters_destroy(&gradients);
  neuro_network_destroy(&network);
  neuro_tensor_destroy(&targets);
  neuro_tensor_destroy(&inputs);
}

static void test_categorical_gradient_saturation(void) {
  const NeuroLossKind kind = NEURO_LOSS_CATEGORICAL_CROSS_ENTROPY;
  const struct NeuroTensorShape shape = {.rank = 2, .dimensions = {2, 3}};
  struct NeuroTensor *logits =
      tensor_from_values(shape, (const float[]){0, 80, 0, 80, 0, 0}, 6);
  struct NeuroTensor *targets =
      tensor_from_values(shape, (const float[]){0, 1, 0, 1, 0, 0}, 6);
  float loss = -1;
  CHECK(neuro_loss_backward_from_logits(&loss, kind, logits, targets, NULL) ==
        NEURO_STATUS_OK);
  check_close(loss, 2.0 * exp(-80.0), 1e-41);
  const float *const gradient = neuro_tensor_const_data(logits);
  for (size_t row = 0; row < 2; ++row) {
    const float *const values = gradient + row * 3;
    check_close(values[1 - row], -exp(-80.0), 1e-41);
    check_close(values[row], 0.5 * exp(-80.0), 1e-41);
    check_close(values[2], 0.5 * exp(-80.0), 1e-41);
    check_close(values[0] + values[1] + values[2], 0.0, 1e-41);
  }
  neuro_tensor_destroy(&targets);
  neuro_tensor_destroy(&logits);
}

static void test_softmax_rounding(size_t columns) {
  const struct NeuroTensorShape shape = {2, {1, columns}};
  struct NeuroTensor *logits = create_tensor(shape);
  struct NeuroTensor *targets = create_tensor(shape);
  struct NeuroTensor *probabilities = create_tensor(shape);
  CHECK(neuro_tensor_fill(logits, -1000.0f) == NEURO_STATUS_OK);
  neuro_tensor_data(logits)[0] = 0.0f;
  neuro_tensor_data(logits)[columns - 1] = -13.0f;
  neuro_tensor_data(targets)[0] = 1.0f;
  /* Округление exp(-13) до нормировки сдвигает результат на один ULP. */
  const float expected = (float)(1.0 / (1.0 + exp(13.0)));
  CHECK(neuro_softmax(probabilities, logits) == NEURO_STATUS_OK);
  CHECK(neuro_tensor_const_data(probabilities)[columns - 1] == expected);
  struct NeuroTensor *evaluation = NULL;
  CHECK(neuro_tensor_clone(&evaluation, logits) == NEURO_STATUS_OK);
  float evaluation_loss = 0.0f;
  CHECK(neuro_loss_evaluate_from_logits(
            &evaluation_loss, NEURO_LOSS_CATEGORICAL_CROSS_ENTROPY, evaluation,
            targets) == NEURO_STATUS_OK);
  check_values(evaluation, neuro_tensor_const_data(probabilities), columns);
  float loss = 0.0f;
  CHECK(neuro_loss_backward_from_logits(
            &loss, NEURO_LOSS_CATEGORICAL_CROSS_ENTROPY, logits, targets,
            NULL) == NEURO_STATUS_OK);
  CHECK(neuro_tensor_const_data(logits)[columns - 1] == expected);
  CHECK(neuro_tensor_const_data(logits)[0] == -expected);
  CHECK(loss == evaluation_loss);
  neuro_tensor_destroy(&evaluation);
  neuro_tensor_destroy(&probabilities);
  neuro_tensor_destroy(&targets);
  neuro_tensor_destroy(&logits);
}

static void test_gradient_range_errors(void) {
  const NeuroLossKind kind = NEURO_LOSS_CATEGORICAL_CROSS_ENTROPY;
  const struct NeuroTensorShape shape = {.rank = 2, .dimensions = {1, 2}};
  struct NeuroTensor *logits =
      tensor_from_values(shape, (const float[]){FLT_MAX, -FLT_MAX}, 2);
  struct NeuroTensor *targets =
      tensor_from_values(shape, (const float[]){0, 1}, 2);
  float loss = 7;
  CHECK(neuro_loss_evaluate_from_logits(&loss, kind, targets, targets) ==
        NEURO_STATUS_INVALID_ARGUMENT);
  CHECK(neuro_loss_evaluate_from_logits(&loss, kind, logits, targets) ==
        NEURO_STATUS_INVALID_DATA);
  CHECK(loss == 7);
  neuro_tensor_data(logits)[0] = FLT_MAX;
  neuro_tensor_data(logits)[1] = -FLT_MAX;
  CHECK(neuro_loss_backward_from_logits(&loss, kind, NULL, targets, NULL) ==
        NEURO_STATUS_INVALID_ARGUMENT);
  CHECK(neuro_loss_backward_from_logits(&loss, kind, targets, targets, NULL) ==
        NEURO_STATUS_INVALID_ARGUMENT);
  CHECK(neuro_loss_backward_from_logits(&loss, kind, logits, targets, NULL) ==
        NEURO_STATUS_INVALID_DATA);
  CHECK(loss == 7);
  check_values(targets, (const float[]){0, 1}, 2);
  neuro_tensor_destroy(&targets);
  neuro_tensor_destroy(&logits);
}

static float shifted_derivative(float shift, size_t hidden) {
  const struct NeuroNetworkConfig config = {
      .input_size = 1,
      .hidden_size = hidden,
      .output_size = 3,
      .loss = NEURO_LOSS_CATEGORICAL_CROSS_ENTROPY,
  };
  const struct NeuroTensorShape shape = {.rank = 2, .dimensions = {1, 3}};
  struct NeuroTensor *inputs = matrix_parameter(1, 1, (const float[]){1});
  struct NeuroTensor *targets =
      tensor_from_values(shape, (const float[]){1, 0, 0}, 3);
  struct NeuroTensor *predictions = create_tensor(shape);
  struct NeuroNetwork *network = create_network(config);

  /* Только последний нейрон активен. Общий сдвиг строки W2 не меняет Softmax.
   */
  enum { MAX_HIDDEN = 65 };
  CHECK(hidden > 0 && hidden <= MAX_HIDDEN);
  float first_layer[MAX_HIDDEN] = {0};
  float second_layer[MAX_HIDDEN * 3] = {0};
  first_layer[hidden - 1] = 20.0f / 131072.0f;
  second_layer[(hidden - 1) * 3] = shift;
  second_layer[(hidden - 1) * 3 + 1] = shift;
  second_layer[(hidden - 1) * 3 + 2] = shift - 131072.0f;
  set_parameters(network, config, first_layer, (float[MAX_HIDDEN]){0},
                 second_layer, (const float[]){0, 0, 2});

  struct NeuroNetworkParameters gradients = {0};
  float loss = 0.0f;
  CHECK(neuro_network_compute_gradients(&gradients, &loss, network, inputs,
                                        targets) == NEURO_STATUS_OK);
  const float derivative =
      neuro_tensor_const_data(gradients.hidden_weights)[hidden - 1];
  check_close(derivative, -131072.0 / (2.0 * exp(18.0) + 1.0), 1.0e-10);
  CHECK(neuro_network_train_batch(&loss, network, inputs, targets, 0.1f) ==
        NEURO_STATUS_OK);
  CHECK(evaluate_loss(predictions, network, inputs, targets) < loss);
  neuro_network_parameters_destroy(&gradients);
  neuro_network_destroy(&network);
  neuro_tensor_destroy(&predictions);
  neuro_tensor_destroy(&targets);
  neuro_tensor_destroy(&inputs);
  return derivative;
}

static void test_hidden_gradient_shift(void) {
  const float reference = shifted_derivative(0.0f, 1);
  CHECK(shifted_derivative(262144.0f, 1) == reference);
  CHECK(shifted_derivative(-262144.0f, 65) == reference);
}

static void test_non_target_cancellation(void) {
  const struct NeuroNetworkConfig config = {
      .input_size = 1,
      .hidden_size = 1,
      .output_size = 3,
      .loss = NEURO_LOSS_CATEGORICAL_CROSS_ENTROPY,
  };
  struct NeuroTensor *inputs = matrix_parameter(1, 1, (const float[]){1});
  struct NeuroTensor *targets =
      matrix_parameter(1, 3, (const float[]){1, 0, 0});
  struct NeuroNetwork *network = create_network(config);
  set_parameters(network, config, (const float[]){0x1p-24f}, (const float[]){0},
                 (const float[]){0, 131072, -131071.9921875f},
                 (const float[]){-0x1p-25f, -0x1p-7f, 0x1.00009ep-7f});

  /* Вероятности двух нецелевых классов округляются в одно и то же число.
   * Выражаем разность их вкладов через expm1 для логитов [−2⁻²⁵, 0, 159·2⁻³¹].
   */
  const double gap = 159.0 * 0x1p-31;
  const double numerator = 0x1p-7 - 131071.9921875 * expm1(gap);
  const double expected = numerator / (exp(-0x1p-25) + 1.0 + exp(gap));
  struct NeuroNetworkParameters gradients = {0};
  float loss = -1.0f;
  CHECK(neuro_network_compute_gradients(&gradients, &loss, network, inputs,
                                        targets) == NEURO_STATUS_OK);
  const float derivative = neuro_tensor_const_data(gradients.hidden_weights)[0];
  CHECK(derivative < 0.0f);
  check_close(derivative, expected, 1e-10);
  neuro_network_parameters_destroy(&gradients);
  neuro_network_destroy(&network);
  neuro_tensor_destroy(&targets);
  neuro_tensor_destroy(&inputs);
}

static void test_hidden_gradient_range(void) {
  const struct NeuroNetworkConfig config = {
      .input_size = 1,
      .hidden_size = 1,
      .output_size = 2,
      .loss = NEURO_LOSS_CATEGORICAL_CROSS_ENTROPY,
  };
  struct NeuroTensor *inputs = matrix_parameter(1, 1, (const float[]){1});
  struct NeuroTensor *targets = matrix_parameter(1, 2, (const float[]){1, 0});
  struct NeuroNetwork *network = create_network(config);
  set_parameters(network, config, (const float[]){FLT_MIN}, (const float[]){0},
                 (const float[]){FLT_MAX, -FLT_MAX}, (const float[]){0, 0});
  struct NeuroNetworkParameters gradients = {0};
  float loss = 0.0f;
  CHECK(neuro_network_compute_gradients(&gradients, &loss, network, inputs,
                                        targets) == NEURO_STATUS_OK);
  const double gap = 2.0 * (double)FLT_MAX * (double)FLT_MIN;
  const double expected = -2.0 * (double)FLT_MAX / (1.0 + exp(gap));
  check_close(neuro_tensor_const_data(gradients.hidden_weights)[0], expected,
              fabs(expected) * FLT_EPSILON);
  neuro_network_parameters_destroy(&gradients);

  neuro_tensor_data(targets)[0] = 0.0f;
  neuro_tensor_data(targets)[1] = 1.0f;
  loss = 7.0f;
  CHECK(neuro_network_train_batch(&loss, network, inputs, targets, 0.1f) ==
        NEURO_STATUS_INVALID_DATA);
  CHECK(loss == 7.0f);
  neuro_network_destroy(&network);
  neuro_tensor_destroy(&targets);
  neuro_tensor_destroy(&inputs);
}

static void test_hidden_gradient_sign(void) {
  const struct NeuroNetworkConfig config = {
      .input_size = 1,
      .hidden_size = 1,
      .output_size = 2,
      .loss = NEURO_LOSS_CATEGORICAL_CROSS_ENTROPY,
  };
  const struct NeuroTensorShape single = {.rank = 2, .dimensions = {1, 1}};
  const struct NeuroTensorShape pair = {.rank = 2, .dimensions = {1, 2}};
  struct NeuroTensor *inputs =
      tensor_from_values(single, (const float[]){1}, 1);
  struct NeuroTensor *targets =
      tensor_from_values(pair, (const float[]){1, 0}, 2);
  struct NeuroTensor *predictions = create_tensor(pair);
  struct NeuroNetwork *network = create_network(config);

  /* Для логитов [18, 0] вероятность первого класса округляется до 1.
   * Если потерять её производную, dW1 поменяет знак. */
  const float weight = 18.0f / 131072.0f;
  const float step = 0x1p-24f;
  const float output_weights[] = {131072, 65536};
  const float output_bias[] = {0, -9};
  set_parameters(network, config, (const float[]){weight + step},
                 (const float[]){0}, output_weights, output_bias);
  const double upper =
      (double)evaluate_loss(predictions, network, inputs, targets);
  set_parameters(network, config, (const float[]){weight - step},
                 (const float[]){0}, output_weights, output_bias);
  const double lower =
      (double)evaluate_loss(predictions, network, inputs, targets);
  set_parameters(network, config, &weight, (const float[]){0}, output_weights,
                 output_bias);

  struct NeuroNetworkParameters gradients = {0};
  float loss = 0.0f;
  CHECK(neuro_network_compute_gradients(&gradients, &loss, network, inputs,
                                        targets) == NEURO_STATUS_OK);
  const float derivative = neuro_tensor_const_data(gradients.hidden_weights)[0];
  CHECK(derivative < 0.0f);
  check_close(derivative, -65536.0 / (1.0 + exp(18.0)), 1e-10);
  check_close(derivative, (upper - lower) / (2.0 * (double)step), 1e-8);
  float before = 0.0f;
  CHECK(neuro_network_train_batch(&before, network, inputs, targets, 0.1f) ==
        NEURO_STATUS_OK);
  CHECK(before == loss);
  CHECK(evaluate_loss(predictions, network, inputs, targets) < before);

  neuro_network_parameters_destroy(&gradients);
  neuro_network_destroy(&network);
  neuro_tensor_destroy(&predictions);
  neuro_tensor_destroy(&targets);
  neuro_tensor_destroy(&inputs);
}

static void test_dense_backward(void) {
  const struct NeuroTensorShape inputs_shape = {.rank = 2,
                                                .dimensions = {2, 3}};
  const struct NeuroTensorShape weights_shape = {.rank = 2,
                                                 .dimensions = {3, 2}};
  const struct NeuroTensorShape upstream_shape = {.rank = 2,
                                                  .dimensions = {2, 2}};
  const struct NeuroTensorShape bias_shape = {.rank = 1, .dimensions = {2}};
  struct NeuroTensor *inputs =
      tensor_from_values(inputs_shape, (const float[]){1, 2, -1, 0, 3, 4}, 6);
  struct NeuroTensor *weights = tensor_from_values(
      weights_shape, (const float[]){1, -1, 3, 2, 0.5f, -2}, 6);
  struct NeuroTensor *upstream =
      tensor_from_values(upstream_shape, (const float[]){1, -2, 2, 1}, 4);
  struct NeuroTensor *grad_inputs = create_tensor(inputs_shape);
  struct NeuroTensor *grad_weights = create_tensor(weights_shape);
  struct NeuroTensor *grad_bias = create_tensor(bias_shape);
  const float expected_weights[] = {1, -2, 8, -1, 7, 6};

  CHECK(neuro_dense_backward(grad_inputs, grad_weights, grad_bias, upstream,
                             inputs, weights) == NEURO_STATUS_OK);
  check_values(grad_inputs, (const float[]){3, -1, 4.5f, 1, 8, -1}, 6);
  check_values(grad_weights, expected_weights, 6);
  check_values(grad_bias, (const float[]){3, -1}, 2);

  CHECK(neuro_dense_backward(NULL, grad_weights, grad_bias, upstream, inputs,
                             weights) == NEURO_STATUS_OK);
  CHECK(neuro_dense_backward(NULL, weights, grad_bias, upstream, inputs,
                             weights) == NEURO_STATUS_INVALID_ARGUMENT);
  CHECK(neuro_dense_backward(NULL, grad_weights, grad_inputs, upstream, inputs,
                             weights) == NEURO_STATUS_INVALID_SHAPE);
  check_values(grad_weights, expected_weights, 6);

  neuro_tensor_destroy(&grad_bias);
  neuro_tensor_destroy(&grad_weights);
  neuro_tensor_destroy(&grad_inputs);
  neuro_tensor_destroy(&upstream);
  neuro_tensor_destroy(&weights);
  neuro_tensor_destroy(&inputs);
}

static void test_activation_and_loss_gradient(void) {
  const struct NeuroTensorShape vector_shape = {.rank = 1, .dimensions = {3}};
  struct NeuroTensor *values =
      tensor_from_values(vector_shape, (const float[]){-2, 0, 3}, 3);
  struct NeuroTensor *upstream =
      tensor_from_values(vector_shape, (const float[]){-1, 2, -3}, 3);
  CHECK(neuro_relu_backward(upstream, upstream, values) == NEURO_STATUS_OK);
  check_values(upstream, (const float[]){0, 0, -3}, 3);

  const struct NeuroTensorShape matrix_shape = {.rank = 2,
                                                .dimensions = {2, 2}};
  const NeuroLossKind loss = NEURO_LOSS_CATEGORICAL_CROSS_ENTROPY;
  struct NeuroTensor *probabilities = tensor_from_values(
      matrix_shape, (const float[]){0.75f, 0.25f, 0.5f, 0.5f}, 4);
  struct NeuroTensor *targets =
      tensor_from_values(matrix_shape, (const float[]){1, 0, 0, 1}, 4);
  CHECK(neuro_loss_logits_gradient(probabilities, loss, probabilities,
                                   targets) == NEURO_STATUS_OK);
  check_values(probabilities, (const float[]){-0.125f, 0.125f, 0.25f, -0.25f},
               4);
  CHECK(neuro_loss_logits_gradient(targets, loss, probabilities, targets) ==
        NEURO_STATUS_INVALID_DATA);
  check_values(targets, (const float[]){1, 0, 0, 1}, 4);

  neuro_tensor_destroy(&targets);
  neuro_tensor_destroy(&probabilities);
  neuro_tensor_destroy(&upstream);
  neuro_tensor_destroy(&values);
}

int main(void) {
  test_dense_backward();
  test_activation_and_loss_gradient();
  test_binary_gradient_saturation();
  test_binary_network_saturation();
  test_categorical_gradient_saturation();
  test_softmax_rounding(2);
  test_softmax_rounding(65);
  test_gradient_range_errors();
  test_hidden_gradient_sign();
  test_hidden_gradient_shift();
  test_non_target_cancellation();
  test_hidden_gradient_range();
  check_finite_differences((struct GradientCase){
      .config = {.input_size = 2,
                 .hidden_size = 3,
                 .output_size = 1,
                 .loss = NEURO_LOSS_BINARY_CROSS_ENTROPY},
      .rows = 3,
      .inputs = (const float[]){1, 2, -2, 1, 2, 0},
      .targets = (const float[]){1, 0, 0},
      .hidden_weights = (const float[]){1, -1, 2, -1, 1, 1},
      .hidden_bias = (const float[]){0.2f, 0.1f, -0.5f},
      .output_weights = (const float[]){0.5f, -1.0f, 0.5f},
      .output_bias = (const float[]){-0.25f},
  });
  check_finite_differences((struct GradientCase){
      .config = {.input_size = 2,
                 .hidden_size = 2,
                 .output_size = 3,
                 .loss = NEURO_LOSS_CATEGORICAL_CROSS_ENTROPY},
      .rows = 2,
      .inputs = (const float[]){1, 2, 2, 0},
      .targets = (const float[]){0, 1, 0, 0, 0, 1},
      .hidden_weights = (const float[]){1, 0, -1, 1},
      .hidden_bias = (const float[]){0.25f, -1},
      .output_weights = (const float[]){1, 0.5f, -1, 0, 1, -1},
      .output_bias = (const float[]){0, 1, 0},
  });
  return EXIT_SUCCESS;
}
