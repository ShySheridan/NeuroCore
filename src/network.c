#include "network_internal.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "activation.h"
#include "dense.h"
#include "optimizer_internal.h"
#include "random_internal.h"
#include "tensor_internal.h"

#ifdef NEUROCORE_ENABLE_PROFILING
#include "profile_internal.h"
#endif

struct NeuroNetwork {
    NeuroLossKind loss;
    NeuroNetworkParameters parameters;
};

typedef struct {
    NeuroTensor *hidden_logits;
    NeuroTensor *hidden_activations;
    NeuroTensor *output_logits;
} ForwardPass;

void neuro_network_parameters_destroy(NeuroNetworkParameters *parameters)
{
    neuro_tensor_destroy(&parameters->hidden_weights);
    neuro_tensor_destroy(&parameters->hidden_bias);
    neuro_tensor_destroy(&parameters->output_weights);
    neuro_tensor_destroy(&parameters->output_bias);
}

static NeuroStatus create_parameters(NeuroNetworkParameters *out,
                                     size_t input_size, size_t hidden_size, size_t output_size)
{
    NeuroStatus status = neuro_tensor_create(&out->hidden_weights,
        (NeuroTensorShape){.rank = 2, .dimensions = {input_size, hidden_size}});
    if (status == NEURO_STATUS_OK) {
        status = neuro_tensor_create(&out->hidden_bias,
            (NeuroTensorShape){.rank = 1, .dimensions = {hidden_size}});
    }
    if (status == NEURO_STATUS_OK) {
        status = neuro_tensor_create(&out->output_weights,
            (NeuroTensorShape){.rank = 2, .dimensions = {hidden_size, output_size}});
    }
    if (status == NEURO_STATUS_OK) {
        status = neuro_tensor_create(&out->output_bias,
            (NeuroTensorShape){.rank = 1, .dimensions = {output_size}});
    }
    return status;
}

static void initialize_weights(NeuroTensor *weights, double bound, uint64_t *state)
{
    const size_t count = neuro_tensor_element_count(weights);
    float *values = neuro_tensor_data(weights);
    for (size_t index = 0; index < count; ++index) {
        const double unit = (double)(neuro_splitmix64(state) >> 11) * 0x1p-53;
        values[index] = (float)((2.0 * unit - 1.0) * bound);
    }
}

NeuroStatus neuro_network_create(NeuroNetwork **out, NeuroNetworkConfig config)
{
    if (out == NULL || *out != NULL ||
        (config.loss != NEURO_LOSS_BINARY_CROSS_ENTROPY &&
         config.loss != NEURO_LOSS_CATEGORICAL_CROSS_ENTROPY)) {
        return NEURO_STATUS_INVALID_ARGUMENT;
    }

    const bool binary = config.loss == NEURO_LOSS_BINARY_CROSS_ENTROPY;
    if (config.input_size == 0 || config.hidden_size == 0 ||
        (binary ? config.output_size != 1 : config.output_size < 2)) {
        return NEURO_STATUS_INVALID_SHAPE;
    }

    NeuroNetwork *network = malloc(sizeof(*network));
    if (network == NULL) {
        return NEURO_STATUS_OUT_OF_MEMORY;
    }
    *network = (NeuroNetwork){.loss = config.loss};

    const NeuroStatus status = create_parameters(&network->parameters, config.input_size,
                                                 config.hidden_size, config.output_size);
    if (status != NEURO_STATUS_OK) {
        neuro_network_destroy(&network);
        return status;
    }

    uint64_t state = config.seed;
    const double he_bound = sqrt(6.0 / (double)config.input_size);
    const double xavier_bound = sqrt(6.0 / ((double)config.hidden_size + (double)config.output_size));
    initialize_weights(network->parameters.hidden_weights, he_bound, &state);
    initialize_weights(network->parameters.output_weights, xavier_bound, &state);

    *out = network;
    return NEURO_STATUS_OK;
}

void neuro_network_destroy(NeuroNetwork **network)
{
    if (network == NULL || *network == NULL) {
        return;
    }

    NeuroNetwork *model = *network;
    neuro_network_parameters_destroy(&model->parameters);
    free(model);
    *network = NULL;
}

NeuroStatus neuro_network_set_parameters(NeuroNetwork *network,
                                         const NeuroTensor *weights1,
                                         const NeuroTensor *bias1,
                                         const NeuroTensor *weights2,
                                         const NeuroTensor *bias2)
{
    if (network == NULL || weights1 == NULL || bias1 == NULL ||
        weights2 == NULL || bias2 == NULL) {
        return NEURO_STATUS_INVALID_ARGUMENT;
    }

    const struct {
        NeuroTensor *destination;
        const NeuroTensor *source;
    } parameters[] = {
        {network->parameters.hidden_weights, weights1},
        {network->parameters.hidden_bias, bias1},
        {network->parameters.output_weights, weights2},
        {network->parameters.output_bias, bias2},
    };
    const size_t count = sizeof(parameters) / sizeof(parameters[0]);

    for (size_t index = 0; index < count; ++index) {
        if (!neuro_tensor_same_shape(parameters[index].destination, parameters[index].source)) {
            return NEURO_STATUS_INVALID_SHAPE;
        }
        if (!neuro_tensor_is_finite(parameters[index].source)) {
            return NEURO_STATUS_INVALID_DATA;
        }
    }
    for (size_t index = 0; index < count; ++index) {
        (void)neuro_tensor_copy(parameters[index].destination, parameters[index].source);
    }
    return NEURO_STATUS_OK;
}

static void forward_pass_destroy(ForwardPass *pass)
{
    neuro_tensor_destroy(&pass->hidden_logits);
    neuro_tensor_destroy(&pass->hidden_activations);
    neuro_tensor_destroy(&pass->output_logits);
}

/* Сохраняет Z1, A1 и Z2 одного батча до завершения работы с прямым проходом. */
static NeuroStatus network_forward(ForwardPass *pass, const NeuroNetwork *network,
                                   const NeuroTensor *inputs)
{
    const NeuroNetworkParameters *parameters = &network->parameters;
    const size_t rows = neuro_tensor_shape(inputs).dimensions[0];
    const size_t hidden_size = neuro_tensor_shape(parameters->hidden_weights).dimensions[1];
    const size_t output_size = neuro_tensor_shape(parameters->output_weights).dimensions[1];
    const NeuroTensorShape hidden_shape = {.rank = 2, .dimensions = {rows, hidden_size}};
    const NeuroTensorShape output_shape = {.rank = 2, .dimensions = {rows, output_size}};

    NeuroStatus status = neuro_tensor_create(&pass->hidden_logits, hidden_shape);
    if (status == NEURO_STATUS_OK) {
        status = neuro_tensor_create(&pass->hidden_activations, hidden_shape);
    }
    if (status == NEURO_STATUS_OK) {
        status = neuro_tensor_create(&pass->output_logits, output_shape);
    }
    if (status == NEURO_STATUS_OK) {
        status = neuro_dense_forward(pass->hidden_logits, inputs,
                                     parameters->hidden_weights, parameters->hidden_bias);
    }
    if (status == NEURO_STATUS_OK) {
        status = neuro_relu(pass->hidden_activations, pass->hidden_logits);
    }
    if (status == NEURO_STATUS_OK) {
        status = neuro_dense_forward(pass->output_logits, pass->hidden_activations,
                                     parameters->output_weights, parameters->output_bias);
    }
    return status;
}

static bool batch_shapes_match(const NeuroNetwork *network, const NeuroTensor *inputs,
                               const NeuroTensor *targets)
{
    const NeuroTensorShape input_shape = neuro_tensor_shape(inputs);
    const size_t input_size = neuro_tensor_shape(network->parameters.hidden_weights).dimensions[0];
    if (input_shape.rank != 2 || input_shape.dimensions[1] != input_size) {
        return false;
    }
    if (targets == NULL) {
        return true;
    }

    const NeuroTensorShape target_shape = neuro_tensor_shape(targets);
    const size_t output_size = neuro_tensor_shape(network->parameters.output_weights).dimensions[1];
    return target_shape.rank == 2 && target_shape.dimensions[0] == input_shape.dimensions[0] &&
           target_shape.dimensions[1] == output_size;
}

static NeuroStatus network_activate_output(NeuroTensor *out, NeuroLossKind loss,
                                           const NeuroTensor *logits)
{
    return loss == NEURO_LOSS_BINARY_CROSS_ENTROPY
        ? neuro_sigmoid(out, logits)
        : neuro_softmax(out, logits);
}

static NeuroStatus network_run(NeuroTensor *out, float *out_loss,
                               const NeuroNetwork *network, const NeuroTensor *inputs,
                               const NeuroTensor *targets)
{
    if (out == NULL || network == NULL || inputs == NULL || out == inputs || out == targets) {
        return NEURO_STATUS_INVALID_ARGUMENT;
    }

    const NeuroTensorShape input_shape = neuro_tensor_shape(inputs);
    const NeuroTensorShape out_shape = neuro_tensor_shape(out);
    const size_t output_size = neuro_tensor_shape(network->parameters.output_weights).dimensions[1];
    if (!batch_shapes_match(network, inputs, targets) || out_shape.rank != 2 ||
        out_shape.dimensions[1] != output_size ||
        out_shape.dimensions[0] != input_shape.dimensions[0]) {
        return NEURO_STATUS_INVALID_SHAPE;
    }

    ForwardPass pass = {0};
    NeuroStatus status = network_forward(&pass, network, inputs);
    float loss = 0.0f;
    if (status == NEURO_STATUS_OK && out_loss != NULL) {
        status = neuro_loss_from_logits(&loss, network->loss, pass.output_logits, targets);
    }
    if (status == NEURO_STATUS_OK) {
        status = network_activate_output(out, network->loss, pass.output_logits);
    }
    if (status == NEURO_STATUS_OK && out_loss != NULL) {
        *out_loss = loss;
    }
    forward_pass_destroy(&pass);
    return status;
}

NeuroStatus neuro_network_predict(NeuroTensor *out,
                                  const NeuroNetwork *network,
                                  const NeuroTensor *inputs)
{
    return network_run(out, NULL, network, inputs, NULL);
}

NeuroStatus neuro_network_evaluate(NeuroTensor *out_probabilities,
                                   float *out_loss,
                                   const NeuroNetwork *network,
                                   const NeuroTensor *inputs,
                                   const NeuroTensor *targets)
{
    if (out_loss == NULL || targets == NULL) {
        return NEURO_STATUS_INVALID_ARGUMENT;
    }
    return network_run(out_probabilities, out_loss, network, inputs, targets);
}

NeuroStatus neuro_network_compute_gradients(NeuroNetworkParameters *out_gradients,
                                           float *out_loss,
                                           const NeuroNetwork *network,
                                           const NeuroTensor *inputs,
                                           const NeuroTensor *targets)
{
    if (out_gradients == NULL || out_loss == NULL || network == NULL || inputs == NULL ||
        targets == NULL || out_gradients->hidden_weights != NULL || out_gradients->hidden_bias != NULL ||
        out_gradients->output_weights != NULL || out_gradients->output_bias != NULL) {
        return NEURO_STATUS_INVALID_ARGUMENT;
    }
    if (!batch_shapes_match(network, inputs, targets)) {
        return NEURO_STATUS_INVALID_SHAPE;
    }

    const NeuroNetworkParameters *parameters = &network->parameters;
    const NeuroTensorShape hidden_weights_shape = neuro_tensor_shape(parameters->hidden_weights);
    const NeuroTensorShape output_weights_shape = neuro_tensor_shape(parameters->output_weights);
    ForwardPass pass = {0};
    NeuroNetworkParameters gradients = {0};
    NeuroTensor *grad_hidden = NULL;
    float loss = 0.0f;

#ifdef NEUROCORE_ENABLE_PROFILING
    const uint64_t forward_start = neuro_profile_now_ns();
#endif
    NeuroStatus status = network_forward(&pass, network, inputs);
    if (status == NEURO_STATUS_OK) {
        status = neuro_loss_from_logits(&loss, network->loss, pass.output_logits, targets);
    }

    /* После вычисления потерь буфер Z2 можно использовать для вероятностей и dZ2. */
    NeuroTensor *grad_output = pass.output_logits;
    if (status == NEURO_STATUS_OK) {
        status = network_activate_output(grad_output, network->loss, grad_output);
    }
#ifdef NEUROCORE_ENABLE_PROFILING
    const uint64_t backward_start = neuro_profile_now_ns();
#endif
    if (status == NEURO_STATUS_OK) {
        status = create_parameters(&gradients, hidden_weights_shape.dimensions[0],
                                   hidden_weights_shape.dimensions[1], output_weights_shape.dimensions[1]);
    }
    if (status == NEURO_STATUS_OK) {
        status = neuro_tensor_create(&grad_hidden, neuro_tensor_shape(pass.hidden_logits));
    }

    if (status == NEURO_STATUS_OK) {
        status = neuro_loss_logits_gradient(grad_output, network->loss, grad_output, targets);
    }
    if (status == NEURO_STATUS_OK) {
        status = neuro_dense_backward(grad_hidden, gradients.output_weights, gradients.output_bias,
                                      grad_output, pass.hidden_activations, parameters->output_weights);
    }
    if (status == NEURO_STATUS_OK) {
        status = neuro_relu_backward(grad_hidden, grad_hidden, pass.hidden_logits);
    }
    if (status == NEURO_STATUS_OK) {
        status = neuro_dense_backward(NULL, gradients.hidden_weights, gradients.hidden_bias,
                                      grad_hidden, inputs, parameters->hidden_weights);
    }

    neuro_tensor_destroy(&grad_hidden);
    forward_pass_destroy(&pass);
    if (status != NEURO_STATUS_OK) {
        neuro_network_parameters_destroy(&gradients);
        return status;
    }
#ifdef NEUROCORE_ENABLE_PROFILING
    neuro_profile_record_passes(forward_start, backward_start);
#endif
    *out_gradients = gradients;
    *out_loss = loss;
    return NEURO_STATUS_OK;
}

static NeuroStatus apply_gradients(NeuroNetworkParameters *parameters,
                                   const NeuroNetworkParameters *gradients, float learning_rate)
{
    const struct {
        NeuroTensor *parameter;
        const NeuroTensor *gradient;
    } updates[] = {
        {parameters->hidden_weights, gradients->hidden_weights},
        {parameters->hidden_bias, gradients->hidden_bias},
        {parameters->output_weights, gradients->output_weights},
        {parameters->output_bias, gradients->output_bias},
    };
    const size_t count = sizeof(updates) / sizeof(updates[0]);
    for (size_t index = 0; index < count; ++index) {
        const NeuroStatus status = neuro_sgd_check_step(updates[index].parameter,
                                                        updates[index].gradient, learning_rate);
        if (status != NEURO_STATUS_OK) {
            return status;
        }
    }
    for (size_t index = 0; index < count; ++index) {
        neuro_sgd_apply_step(updates[index].parameter, updates[index].gradient, learning_rate);
    }
    return NEURO_STATUS_OK;
}

NeuroStatus neuro_network_train_batch(float *out_loss,
                                      NeuroNetwork *network,
                                      const NeuroTensor *inputs,
                                      const NeuroTensor *targets,
                                      float learning_rate)
{
    if (out_loss == NULL || !neuro_sgd_learning_rate_valid(learning_rate)) {
        return NEURO_STATUS_INVALID_ARGUMENT;
    }

    NeuroNetworkParameters gradients = {0};
    float loss = 0.0f;
    NeuroStatus status = neuro_network_compute_gradients(&gradients, &loss, network, inputs, targets);
    if (status == NEURO_STATUS_OK) {
        status = apply_gradients(&network->parameters, &gradients, learning_rate);
    }
    neuro_network_parameters_destroy(&gradients);

    if (status == NEURO_STATUS_OK) {
        *out_loss = loss;
    }
    return status;
}

typedef struct {
    NeuroTensor *inputs;
    NeuroTensor *targets;
} TrainingBatch;

static NeuroStatus create_training_batch(TrainingBatch *batch,
                                         size_t rows, size_t input_size, size_t output_size)
{
    NeuroStatus status = neuro_tensor_create(&batch->inputs,
        (NeuroTensorShape){.rank = 2, .dimensions = {rows, input_size}});
    if (status == NEURO_STATUS_OK) {
        status = neuro_tensor_create(&batch->targets,
            (NeuroTensorShape){.rank = 2, .dimensions = {rows, output_size}});
    }
    return status;
}

static void destroy_training_batch(TrainingBatch *batch)
{
    neuro_tensor_destroy(&batch->inputs);
    neuro_tensor_destroy(&batch->targets);
}

static void copy_batch_rows(NeuroTensor *out, const NeuroTensor *source, size_t first_row)
{
    const size_t width = neuro_tensor_shape(source).dimensions[1];
    const size_t count = neuro_tensor_element_count(out);
    memcpy(neuro_tensor_data(out), neuro_tensor_const_data(source) + first_row * width,
           count * sizeof(float));
}

NeuroStatus neuro_network_train(float *out_loss,
                                NeuroNetwork *network,
                                const NeuroTensor *inputs,
                                const NeuroTensor *targets,
                                NeuroTrainingConfig config)
{
    if (out_loss == NULL || network == NULL || inputs == NULL || targets == NULL ||
        config.epochs == 0 || config.batch_size == 0 ||
        !neuro_sgd_learning_rate_valid(config.learning_rate)) {
        return NEURO_STATUS_INVALID_ARGUMENT;
    }
    if (!batch_shapes_match(network, inputs, targets)) {
        return NEURO_STATUS_INVALID_SHAPE;
    }

    const NeuroTensorShape input_shape = neuro_tensor_shape(inputs);
    const size_t rows = input_shape.dimensions[0];
    const size_t batch_rows = config.batch_size < rows ? config.batch_size : rows;
    const size_t remaining_rows = rows % batch_rows;
    TrainingBatch batch = {0};
    TrainingBatch last_batch = {0};
    NeuroStatus status = NEURO_STATUS_OK;
    if (batch_rows < rows) {
        const size_t input_size = input_shape.dimensions[1];
        const size_t output_size = neuro_tensor_shape(targets).dimensions[1];
        status = create_training_batch(&batch, batch_rows, input_size, output_size);
        if (status == NEURO_STATUS_OK && remaining_rows != 0) {
            status = create_training_batch(&last_batch, remaining_rows, input_size, output_size);
        }
    }

    float final_loss = 0.0f;
    for (size_t epoch = 0; epoch < config.epochs && status == NEURO_STATUS_OK; ++epoch) {
        double weighted_loss = 0.0;
        for (size_t first_row = 0; first_row < rows;) {
            const size_t available = rows - first_row;
            const size_t count = available < batch_rows ? available : batch_rows;
            const NeuroTensor *batch_inputs = inputs;
            const NeuroTensor *batch_targets = targets;
            if (batch_rows < rows) {
                const TrainingBatch *buffer = count == batch_rows ? &batch : &last_batch;
                copy_batch_rows(buffer->inputs, inputs, first_row);
                copy_batch_rows(buffer->targets, targets, first_row);
                batch_inputs = buffer->inputs;
                batch_targets = buffer->targets;
            }

            float loss = 0.0f;
            status = neuro_network_train_batch(&loss, network, batch_inputs, batch_targets,
                                               config.learning_rate);
            if (status != NEURO_STATUS_OK) {
                break;
            }
            weighted_loss += (double)loss * (double)count;
            first_row += count;
        }
        if (status == NEURO_STATUS_OK) {
            final_loss = (float)fmin(weighted_loss / (double)rows, (double)FLT_MAX);
        }
    }

    destroy_training_batch(&last_batch);
    destroy_training_batch(&batch);
    if (status == NEURO_STATUS_OK) {
        *out_loss = final_loss;
    }
    return status;
}
