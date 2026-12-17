#include "activation.h"
#include "dense.h"
#include "network_internal.h"
#include "network_test_helpers.h"

typedef struct {
    NeuroNetworkConfig config;
    size_t rows;
    const float *inputs;
    const float *targets;
    const float *weights1;
    const float *bias1;
    const float *weights2;
    const float *bias2;
} GradientCase;

static void copy_parameters(NeuroNetwork *network, const NeuroNetworkParameters *parameters)
{
    CHECK(neuro_network_set_parameters(network, parameters->hidden_weights, parameters->hidden_bias,
                                       parameters->output_weights, parameters->output_bias)
          == NEURO_STATUS_OK);
}

static float evaluate_loss(NeuroTensor *out, const NeuroNetwork *network,
                           const NeuroTensor *inputs, const NeuroTensor *targets)
{
    float loss = 0.0f;
    CHECK(neuro_network_evaluate(out, &loss, network, inputs, targets) == NEURO_STATUS_OK);
    return loss;
}

static void check_finite_differences(GradientCase fixture)
{
    const NeuroNetworkConfig config = fixture.config;
    const NeuroTensorShape inputs_shape = {.rank = 2, .dimensions = {fixture.rows, config.input_size}};
    const NeuroTensorShape output_shape = {.rank = 2, .dimensions = {fixture.rows, config.output_size}};
    NeuroTensor *inputs = tensor_from_values(inputs_shape, fixture.inputs, fixture.rows * config.input_size);
    NeuroTensor *targets = tensor_from_values(output_shape, fixture.targets, fixture.rows * config.output_size);
    NeuroTensor *predictions = create_tensor(output_shape);
    NeuroNetwork *network = create_network(config);

    NeuroNetworkParameters parameters = {
        .hidden_weights = tensor_from_values(
            (NeuroTensorShape){.rank = 2, .dimensions = {config.input_size, config.hidden_size}},
            fixture.weights1, config.input_size * config.hidden_size),
        .hidden_bias = tensor_from_values((NeuroTensorShape){.rank = 1, .dimensions = {config.hidden_size}},
                                          fixture.bias1, config.hidden_size),
        .output_weights = tensor_from_values(
            (NeuroTensorShape){.rank = 2, .dimensions = {config.hidden_size, config.output_size}},
            fixture.weights2, config.hidden_size * config.output_size),
        .output_bias = tensor_from_values((NeuroTensorShape){.rank = 1, .dimensions = {config.output_size}},
                                          fixture.bias2, config.output_size),
    };
    copy_parameters(network, &parameters);

    NeuroNetworkParameters gradients = {0};
    float analytical_loss = 0.0f;
    CHECK(neuro_network_compute_gradients(&gradients, &analytical_loss, network, inputs, targets)
          == NEURO_STATUS_OK);
    CHECK(analytical_loss == evaluate_loss(predictions, network, inputs, targets));

    const struct {
        NeuroTensor *parameter;
        const NeuroTensor *gradient;
    } checks[] = {
        {parameters.hidden_weights, gradients.hidden_weights},
        {parameters.hidden_bias, gradients.hidden_bias},
        {parameters.output_weights, gradients.output_weights},
        {parameters.output_bias, gradients.output_bias},
    };

    /* Предактивации в обоих примерах удалены от излома ReLU в нуле. */
    const float step = 0.005f;
    for (size_t group = 0; group < sizeof(checks) / sizeof(checks[0]); ++group) {
        const size_t count = neuro_tensor_element_count(checks[group].parameter);
        float *values = neuro_tensor_data(checks[group].parameter);
        const float *actual = neuro_tensor_const_data(checks[group].gradient);
        CHECK(neuro_tensor_element_count(checks[group].gradient) == count);

        for (size_t index = 0; index < count; ++index) {
            const float original = values[index];
            const float plus = original + step;
            const float minus = original - step;

            values[index] = plus;
            copy_parameters(network, &parameters);
            const double upper_loss = (double)evaluate_loss(predictions, network, inputs, targets);
            values[index] = minus;
            copy_parameters(network, &parameters);
            const double lower_loss = (double)evaluate_loss(predictions, network, inputs, targets);
            values[index] = original;

            const double numerical = (upper_loss - lower_loss) / ((double)plus - (double)minus);
            check_close(actual[index], numerical, 3e-4 + 0.003 * fabs(numerical));
        }
    }

    neuro_network_parameters_destroy(&gradients);
    neuro_network_parameters_destroy(&parameters);
    neuro_network_destroy(&network);
    neuro_tensor_destroy(&predictions);
    neuro_tensor_destroy(&targets);
    neuro_tensor_destroy(&inputs);
}

static void test_dense_backward(void)
{
    const NeuroTensorShape inputs_shape = {.rank = 2, .dimensions = {2, 3}};
    const NeuroTensorShape weights_shape = {.rank = 2, .dimensions = {3, 2}};
    const NeuroTensorShape upstream_shape = {.rank = 2, .dimensions = {2, 2}};
    const NeuroTensorShape bias_shape = {.rank = 1, .dimensions = {2}};
    NeuroTensor *inputs = tensor_from_values(inputs_shape, (float[]){1, 2, -1, 0, 3, 4}, 6);
    NeuroTensor *weights = tensor_from_values(weights_shape, (float[]){1, -1, 3, 2, 0.5f, -2}, 6);
    NeuroTensor *upstream = tensor_from_values(upstream_shape, (float[]){1, -2, 2, 1}, 4);
    NeuroTensor *grad_inputs = create_tensor(inputs_shape);
    NeuroTensor *grad_weights = create_tensor(weights_shape);
    NeuroTensor *grad_bias = create_tensor(bias_shape);
    const float expected_weights[] = {1, -2, 8, -1, 7, 6};

    CHECK(neuro_dense_backward(grad_inputs, grad_weights, grad_bias, upstream, inputs, weights)
          == NEURO_STATUS_OK);
    check_values(grad_inputs, (float[]){3, -1, 4.5f, 1, 8, -1}, 6);
    check_values(grad_weights, expected_weights, 6);
    check_values(grad_bias, (float[]){3, -1}, 2);

    CHECK(neuro_dense_backward(NULL, grad_weights, grad_bias, upstream, inputs, weights)
          == NEURO_STATUS_OK);
    CHECK(neuro_dense_backward(NULL, weights, grad_bias, upstream, inputs, weights)
          == NEURO_STATUS_INVALID_ARGUMENT);
    CHECK(neuro_dense_backward(NULL, grad_weights, grad_inputs, upstream, inputs, weights)
          == NEURO_STATUS_INVALID_SHAPE);
    check_values(grad_weights, expected_weights, 6);

    neuro_tensor_destroy(&grad_bias);
    neuro_tensor_destroy(&grad_weights);
    neuro_tensor_destroy(&grad_inputs);
    neuro_tensor_destroy(&upstream);
    neuro_tensor_destroy(&weights);
    neuro_tensor_destroy(&inputs);
}

static void test_activation_and_loss_gradient(void)
{
    const NeuroTensorShape vector_shape = {.rank = 1, .dimensions = {3}};
    NeuroTensor *values = tensor_from_values(vector_shape, (float[]){-2, 0, 3}, 3);
    NeuroTensor *upstream = tensor_from_values(vector_shape, (float[]){-1, 2, -3}, 3);
    CHECK(neuro_relu_backward(upstream, upstream, values) == NEURO_STATUS_OK);
    check_values(upstream, (float[]){0, 0, -3}, 3);

    const NeuroTensorShape matrix_shape = {.rank = 2, .dimensions = {2, 2}};
    const NeuroLossKind loss = NEURO_LOSS_CATEGORICAL_CROSS_ENTROPY;
    NeuroTensor *probabilities = tensor_from_values(matrix_shape, (float[]){0.75f, 0.25f, 0.5f, 0.5f}, 4);
    NeuroTensor *targets = tensor_from_values(matrix_shape, (float[]){1, 0, 0, 1}, 4);
    CHECK(neuro_loss_logits_gradient(probabilities, loss, probabilities, targets) == NEURO_STATUS_OK);
    check_values(probabilities, (float[]){-0.125f, 0.125f, 0.25f, -0.25f}, 4);
    CHECK(neuro_loss_logits_gradient(targets, loss, probabilities, targets) == NEURO_STATUS_INVALID_DATA);
    check_values(targets, (float[]){1, 0, 0, 1}, 4);

    neuro_tensor_destroy(&targets);
    neuro_tensor_destroy(&probabilities);
    neuro_tensor_destroy(&upstream);
    neuro_tensor_destroy(&values);
}

int main(void)
{
    test_dense_backward();
    test_activation_and_loss_gradient();
    check_finite_differences((GradientCase){
        .config = {.input_size = 2, .hidden_size = 3, .output_size = 1,
                   .loss = NEURO_LOSS_BINARY_CROSS_ENTROPY},
        .rows = 3,
        .inputs = (float[]){1, 2, -2, 1, 2, 0},
        .targets = (float[]){1, 0, 0},
        .weights1 = (float[]){1, -1, 2, -1, 1, 1},
        .bias1 = (float[]){0.2f, 0.1f, -0.5f},
        .weights2 = (float[]){0.5f, -1.0f, 0.5f},
        .bias2 = (float[]){-0.25f},
    });
    check_finite_differences((GradientCase){
        .config = {.input_size = 2, .hidden_size = 2, .output_size = 3,
                   .loss = NEURO_LOSS_CATEGORICAL_CROSS_ENTROPY},
        .rows = 2,
        .inputs = (float[]){1, 2, 2, 0},
        .targets = (float[]){0, 1, 0, 0, 0, 1},
        .weights1 = (float[]){1, 0, -1, 1},
        .bias1 = (float[]){0.25f, -1},
        .weights2 = (float[]){1, 0.5f, -1, 0, 1, -1},
        .bias2 = (float[]){0, 1, 0},
    });
    return EXIT_SUCCESS;
}
