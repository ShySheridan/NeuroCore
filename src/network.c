#include "network_internal.h"

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "activation.h"
#include "dense_internal.h"
#include "loss_internal.h"
#include "optimizer_internal.h"
#include "random_internal.h"
#include "tensor_internal.h"

#ifdef NEUROCORE_ENABLE_PROFILING
#include "profile_internal.h"
#endif

struct TrainingBatch {
    struct NeuroTensor *inputs;
    struct NeuroTensor *targets;
};

struct ForwardPass {
    struct NeuroTensor *hidden_logits;
    struct NeuroTensor *hidden_activations;
    struct NeuroTensor *output_buffer;
};

struct NeuroEvaluation {
    struct ForwardPass pass;
};

struct TrainingWorkspace {
    struct ForwardPass pass;
    struct NeuroNetworkParameters gradients;
    struct NeuroTensor *grad_hidden;
    double *non_target;
    size_t non_target_capacity;
    struct DenseWorkspace dense;
#ifdef NEUROCORE_ENABLE_PROFILING
    struct EpochProfile profile;
#endif
};

struct NeuroNetwork {
    NeuroLossKind loss;
    struct NeuroNetworkParameters parameters;
    struct TrainingWorkspace training;
};

#ifdef NEUROCORE_ENABLE_PROFILING
struct EpochProfile *neuro_network_profile(struct NeuroNetwork *const network)
{
    return &network->training.profile;
}
#endif

static void forward_pass_destroy(struct ForwardPass *const pass)
{
    neuro_tensor_destroy(&pass->hidden_logits);
    neuro_tensor_destroy(&pass->hidden_activations);
    neuro_tensor_destroy(&pass->output_buffer);
}

static void workspace_destroy(struct TrainingWorkspace *const work)
{
    forward_pass_destroy(&work->pass);
    neuro_network_parameters_destroy(&work->gradients);
    neuro_tensor_destroy(&work->grad_hidden);
    free(work->non_target);
    work->non_target = NULL;
    work->non_target_capacity = 0;
    neuro_dense_workspace_destroy(&work->dense);
}

void neuro_network_parameters_destroy(struct NeuroNetworkParameters *const parameters)
{
    neuro_tensor_destroy(&parameters->hidden_weights);
    neuro_tensor_destroy(&parameters->hidden_bias);
    neuro_tensor_destroy(&parameters->output_weights);
    neuro_tensor_destroy(&parameters->output_bias);
}

static NeuroStatus prepare_parameters(struct NeuroNetworkParameters *const out,
                                      size_t input_size, size_t hidden_size, size_t output_size)
{
    const struct {
        struct NeuroTensor **tensor;
        struct NeuroTensorShape shape;
    } layers[] = {
        {&out->hidden_weights, {2, {input_size, hidden_size}}},
        {&out->hidden_bias, {1, {hidden_size}}},
        {&out->output_weights, {2, {hidden_size, output_size}}},
        {&out->output_bias, {1, {output_size}}},
    };
    for (size_t i = 0; i < sizeof(layers) / sizeof(layers[0]); ++i) {
        const NeuroStatus status = neuro_tensor_prepare(layers[i].tensor, layers[i].shape);
        if (status != NEURO_STATUS_OK) {
            return status;
        }
    }
    return NEURO_STATUS_OK;
}

static void initialize_weights(struct NeuroTensor *const weights, double bound, uint64_t *const state)
{
    const size_t count = neuro_tensor_element_count(weights);
    float *const values = neuro_tensor_data(weights);
    for (size_t index = 0; index < count; ++index) {
        const double unit = (double)(neuro_splitmix64(state) >> 11) * 0x1p-53;
        values[index] = (float)((2.0 * unit - 1.0) * bound);
    }
}

NeuroStatus neuro_network_create(struct NeuroNetwork **const out, struct NeuroNetworkConfig config)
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

    struct NeuroNetwork *network = malloc(sizeof(*network));
    if (network == NULL) {
        return NEURO_STATUS_OUT_OF_MEMORY;
    }
    *network = (struct NeuroNetwork){.loss = config.loss};

    const NeuroStatus status = prepare_parameters(&network->parameters, config.input_size,
                                                 config.hidden_size, config.output_size);
    if (status != NEURO_STATUS_OK) {
        neuro_network_destroy(&network);
        return status;
    }

    (void)neuro_tensor_fill(network->parameters.hidden_bias, 0.0f);
    (void)neuro_tensor_fill(network->parameters.output_bias, 0.0f);
    uint64_t state = config.seed;
    const double he_bound = sqrt(6.0 / (double)config.input_size);
    const double xavier_bound = sqrt(6.0 / ((double)config.hidden_size + (double)config.output_size));
    initialize_weights(network->parameters.hidden_weights, he_bound, &state);
    initialize_weights(network->parameters.output_weights, xavier_bound, &state);

    *out = network;
    return NEURO_STATUS_OK;
}

void neuro_network_destroy(struct NeuroNetwork **const network)
{
    if (network == NULL || *network == NULL) {
        return;
    }

    struct NeuroNetwork *const model = *network;
    workspace_destroy(&model->training);
    neuro_network_parameters_destroy(&model->parameters);
    free(model);
    *network = NULL;
}

NeuroStatus neuro_network_set_parameters(struct NeuroNetwork *const network,
                                         const struct NeuroTensor *const hidden_weights,
                                         const struct NeuroTensor *const hidden_bias,
                                         const struct NeuroTensor *const output_weights,
                                         const struct NeuroTensor *const output_bias)
{
    if (network == NULL || hidden_weights == NULL || hidden_bias == NULL ||
        output_weights == NULL || output_bias == NULL) {
        return NEURO_STATUS_INVALID_ARGUMENT;
    }

    const struct {
        struct NeuroTensor *destination;
        const struct NeuroTensor *source;
    } parameters[] = {
        {network->parameters.hidden_weights, hidden_weights},
        {network->parameters.hidden_bias, hidden_bias},
        {network->parameters.output_weights, output_weights},
        {network->parameters.output_bias, output_bias},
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

static NeuroStatus prepare_pass(struct ForwardPass *const pass, const struct NeuroNetworkParameters *const params,
                                size_t rows)
{
    const size_t hidden_size = neuro_tensor_shape(params->hidden_bias).dimensions[0];
    const size_t output_size = neuro_tensor_shape(params->output_bias).dimensions[0];
    const struct NeuroTensorShape hidden = {.rank = 2, .dimensions = {rows, hidden_size}};
    const struct NeuroTensorShape output = {.rank = 2, .dimensions = {rows, output_size}};
    NeuroStatus status = neuro_tensor_prepare(&pass->hidden_logits, hidden);
    if (status != NEURO_STATUS_OK) {
        return status;
    }
    status = neuro_tensor_prepare(&pass->hidden_activations, hidden);
    if (status != NEURO_STATUS_OK) {
        return status;
    }
    return neuro_tensor_prepare(&pass->output_buffer, output);
}

static NeuroStatus network_forward(struct ForwardPass *const pass, const struct NeuroNetwork *const network,
                                   const struct NeuroTensor *const inputs)
{
    const struct NeuroNetworkParameters *const params = &network->parameters;
    NeuroStatus status = prepare_pass(pass, params, neuro_tensor_shape(inputs).dimensions[0]);
    if (status != NEURO_STATUS_OK) {
        return status;
    }
    status = neuro_dense_compute(pass->hidden_logits, inputs, params->hidden_weights, params->hidden_bias);
    if (status != NEURO_STATUS_OK) {
        return status;
    }
    status = neuro_relu(pass->hidden_activations, pass->hidden_logits);
    if (status != NEURO_STATUS_OK) {
        return status;
    }
    return neuro_dense_compute(pass->output_buffer, pass->hidden_activations,
                               params->output_weights, params->output_bias);
}

static bool batch_shapes_match(const struct NeuroNetwork *const network, const struct NeuroTensor *const inputs,
                               const struct NeuroTensor *const targets)
{
    const struct NeuroTensorShape input_shape = neuro_tensor_shape(inputs);
    const size_t input_size = neuro_tensor_shape(network->parameters.hidden_weights).dimensions[0];
    if (input_shape.rank != 2 || input_shape.dimensions[1] != input_size) {
        return false;
    }
    if (targets == NULL) {
        return true;
    }

    const struct NeuroTensorShape target_shape = neuro_tensor_shape(targets);
    const size_t output_size = neuro_tensor_shape(network->parameters.output_weights).dimensions[1];
    return target_shape.rank == 2 && target_shape.dimensions[0] == input_shape.dimensions[0] &&
           target_shape.dimensions[1] == output_size;
}

static NeuroStatus network_activate_output(struct NeuroTensor *const out, NeuroLossKind loss,
                                           const struct NeuroTensor *const logits)
{
    return loss == NEURO_LOSS_BINARY_CROSS_ENTROPY
        ? neuro_sigmoid(out, logits)
        : neuro_softmax(out, logits);
}

static NeuroStatus network_run(struct ForwardPass *const pass, struct NeuroTensor *const out, float *const out_loss,
                               const struct NeuroNetwork *const network, const struct NeuroTensor *const inputs,
                               const struct NeuroTensor *const targets)
{
    if (out == NULL || network == NULL || inputs == NULL || out == inputs || out == targets) {
        return NEURO_STATUS_INVALID_ARGUMENT;
    }

    const struct NeuroTensorShape input_shape = neuro_tensor_shape(inputs);
    const struct NeuroTensorShape out_shape = neuro_tensor_shape(out);
    const size_t output_size = neuro_tensor_shape(network->parameters.output_weights).dimensions[1];
    if (!batch_shapes_match(network, inputs, targets) || out_shape.rank != 2 ||
        out_shape.dimensions[1] != output_size ||
        out_shape.dimensions[0] != input_shape.dimensions[0]) {
        return NEURO_STATUS_INVALID_SHAPE;
    }

    const NeuroStatus status = network_forward(pass, network, inputs);
    if (status != NEURO_STATUS_OK) {
        return status;
    }
    if (targets == NULL) {
        return network_activate_output(out, network->loss, pass->output_buffer);
    }

    float loss = 0.0f;
    const NeuroStatus result = neuro_loss_evaluate_from_logits(&loss, network->loss,
                                                               pass->output_buffer, targets);
    if (result == NEURO_STATUS_OK) {
        (void)neuro_tensor_copy(out, pass->output_buffer);
        *out_loss = loss;
    }
    return result;
}

NeuroStatus neuro_network_predict(struct NeuroTensor *const out, const struct NeuroNetwork *const network,
                                  const struct NeuroTensor *const inputs)
{
    struct ForwardPass pass = {0};
    const NeuroStatus status = network_run(&pass, out, NULL, network, inputs, NULL);
    forward_pass_destroy(&pass);
    return status;
}

NeuroStatus neuro_evaluation_create(struct NeuroEvaluation **const out)
{
    if (out == NULL || *out != NULL) {
        return NEURO_STATUS_INVALID_ARGUMENT;
    }
    struct NeuroEvaluation *const evaluation = malloc(sizeof(*evaluation));
    if (evaluation == NULL) {
        return NEURO_STATUS_OUT_OF_MEMORY;
    }
    *evaluation = (struct NeuroEvaluation){0};
    *out = evaluation;
    return NEURO_STATUS_OK;
}

void neuro_evaluation_destroy(struct NeuroEvaluation **const evaluation)
{
    if (evaluation != NULL && *evaluation != NULL) {
        forward_pass_destroy(&(*evaluation)->pass);
        free(*evaluation);
        *evaluation = NULL;
    }
}

NeuroStatus neuro_network_evaluate_batch(struct NeuroTensor *const out_probabilities,
                                         float *const out_loss, const struct NeuroNetwork *const network,
                                         const struct NeuroTensor *const inputs,
                                         const struct NeuroTensor *const targets,
                                         struct NeuroEvaluation *const evaluation)
{
    if (evaluation == NULL || out_loss == NULL || targets == NULL ||
        neuro_tensor_contains(inputs, out_loss) || neuro_tensor_contains(targets, out_loss) ||
        neuro_tensor_contains(out_probabilities, out_loss)) {
        return NEURO_STATUS_INVALID_ARGUMENT;
    }
    return network_run(&evaluation->pass, out_probabilities, out_loss, network, inputs, targets);
}

NeuroStatus neuro_network_evaluate(struct NeuroTensor *const out_probabilities, float *const out_loss,
                                   const struct NeuroNetwork *const network,
                                   const struct NeuroTensor *const inputs,
                                   const struct NeuroTensor *const targets)
{
    struct NeuroEvaluation evaluation = {0};
    const NeuroStatus status = neuro_network_evaluate_batch(out_probabilities, out_loss, network,
                                                            inputs, targets, &evaluation);
    forward_pass_destroy(&evaluation.pass);
    return status;
}

static NeuroStatus validate_training(const float *const out_loss, const struct NeuroNetwork *const network,
                                     const struct NeuroTensor *const inputs, const struct NeuroTensor *const targets)
{
    if (out_loss == NULL || network == NULL || inputs == NULL || targets == NULL ||
        neuro_tensor_contains(inputs, out_loss) || neuro_tensor_contains(targets, out_loss)) {
        return NEURO_STATUS_INVALID_ARGUMENT;
    }
    return batch_shapes_match(network, inputs, targets) ? NEURO_STATUS_OK : NEURO_STATUS_INVALID_SHAPE;
}

static NeuroStatus prepare_non_target(struct TrainingWorkspace *const work)
{
    const struct NeuroTensor *const output = work->pass.output_buffer;
    const size_t rows = neuro_tensor_shape(output).dimensions[0];
    const size_t count = neuro_tensor_element_count(output) - rows;
    if (count <= work->non_target_capacity) {
        return NEURO_STATUS_OK;
    }
    if (count > SIZE_MAX / sizeof(*work->non_target)) {
        return NEURO_STATUS_SIZE_OVERFLOW;
    }
#ifdef NEUROCORE_TRACE_TENSOR_ALLOCATIONS
    neuro_trace_tensor_allocation();
#endif
    double *const buffer = malloc(count * sizeof(*buffer));
    if (buffer == NULL) {
        return NEURO_STATUS_OUT_OF_MEMORY;
    }
    free(work->non_target);
    work->non_target = buffer;
    work->non_target_capacity = count;
    return NEURO_STATUS_OK;
}

static NeuroStatus backpropagate(struct TrainingWorkspace *const work,
                                 const struct NeuroNetworkParameters *const parameters,
                                 const struct NeuroTensor *const inputs,
                                 const struct NeuroTensor *const targets)
{
    const struct NeuroTensorShape hidden = neuro_tensor_shape(parameters->hidden_weights);
    const size_t classes = neuro_tensor_shape(parameters->output_bias).dimensions[0];
    struct NeuroNetworkParameters *const gradients = &work->gradients;
    NeuroStatus status = prepare_parameters(gradients, hidden.dimensions[0], hidden.dimensions[1], classes);
    if (status != NEURO_STATUS_OK) {
        return status;
    }
    const struct ForwardPass *const pass = &work->pass;
    status = neuro_tensor_prepare(&work->grad_hidden, neuro_tensor_shape(pass->hidden_logits));
    if (status != NEURO_STATUS_OK) {
        return status;
    }

    /* В обратном проходе dZ2 заменяет логиты, затем dZ1 заменяет dA1. */
    const struct NeuroTensor *const output_gradient = pass->output_buffer;
    const struct CategoricalGradient categorical = {.targets = targets, .non_target = work->non_target};
    status = neuro_dense_gradients(&work->dense, work->grad_hidden, gradients->output_weights,
                                   gradients->output_bias, output_gradient, pass->hidden_activations,
                                   parameters->output_weights, classes > 1 ? &categorical : NULL);
    if (status != NEURO_STATUS_OK) {
        return status;
    }
    status = neuro_relu_backward(work->grad_hidden, work->grad_hidden, pass->hidden_logits);
    if (status != NEURO_STATUS_OK) {
        return status;
    }
    return neuro_dense_gradients(&work->dense, NULL, gradients->hidden_weights, gradients->hidden_bias,
                                 work->grad_hidden, inputs, parameters->hidden_weights, NULL);
}

static NeuroStatus compute_batch(struct TrainingWorkspace *const work, float *const out_loss,
                                 const struct NeuroNetwork *const network,
                                 const struct NeuroTensor *const inputs, const struct NeuroTensor *const targets)
{
#ifdef NEUROCORE_ENABLE_PROFILING
    const uint64_t forward_start = neuro_profile_now_ns();
#endif
    NeuroStatus status = network_forward(&work->pass, network, inputs);
    if (status == NEURO_STATUS_OK && network->loss == NEURO_LOSS_CATEGORICAL_CROSS_ENTROPY) {
        status = prepare_non_target(work);
    }
    if (status != NEURO_STATUS_OK) {
        return status;
    }
    float loss = 0.0f;
    status = neuro_loss_backward_from_logits(&loss, network->loss, work->pass.output_buffer,
                                             targets, work->non_target);
    if (status != NEURO_STATUS_OK) {
        return status;
    }
#ifdef NEUROCORE_ENABLE_PROFILING
    const uint64_t backward_start = neuro_profile_now_ns();
#endif
    status = backpropagate(work, &network->parameters, inputs, targets);
    if (status != NEURO_STATUS_OK) {
        return status;
    }
#ifdef NEUROCORE_ENABLE_PROFILING
    neuro_profile_record_passes(&work->profile, forward_start, backward_start);
#endif
    *out_loss = loss;
    return NEURO_STATUS_OK;
}

NeuroStatus neuro_network_compute_gradients(struct NeuroNetworkParameters *const out_gradients,
                                           float *const out_loss, const struct NeuroNetwork *const network,
                                           const struct NeuroTensor *const inputs,
                                           const struct NeuroTensor *const targets)
{
    if (out_gradients == NULL || out_gradients->hidden_weights != NULL ||
        out_gradients->hidden_bias != NULL || out_gradients->output_weights != NULL ||
        out_gradients->output_bias != NULL) {
        return NEURO_STATUS_INVALID_ARGUMENT;
    }
    const NeuroStatus validation = validate_training(out_loss, network, inputs, targets);
    if (validation != NEURO_STATUS_OK) {
        return validation;
    }
    struct TrainingWorkspace work = {0};
    float loss = 0.0f;
    NeuroStatus status = compute_batch(&work, &loss, network, inputs, targets);
    const struct NeuroNetworkParameters *const gradients = &work.gradients;
    if (status == NEURO_STATUS_OK &&
        (!neuro_tensor_is_finite(gradients->hidden_weights) || !neuro_tensor_is_finite(gradients->hidden_bias) ||
         !neuro_tensor_is_finite(gradients->output_weights) || !neuro_tensor_is_finite(gradients->output_bias))) {
        status = NEURO_STATUS_INVALID_DATA;
    }
    if (status == NEURO_STATUS_OK) {
        *out_gradients = work.gradients;
        work.gradients = (struct NeuroNetworkParameters){0};
        *out_loss = loss;
    }
    workspace_destroy(&work);
    return status;
}

static NeuroStatus apply_gradients(const struct NeuroNetworkParameters *const parameters,
                                   const struct NeuroNetworkParameters *const gradients, float learning_rate)
{
    const struct {
        struct NeuroTensor *parameter;
        const struct NeuroTensor *gradient;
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

NeuroStatus neuro_network_train_batch(float *const out_loss,
                                      struct NeuroNetwork *const network,
                                      const struct NeuroTensor *const inputs,
                                      const struct NeuroTensor *const targets,
                                      float learning_rate)
{
    if (!neuro_sgd_learning_rate_valid(learning_rate)) {
        return NEURO_STATUS_INVALID_ARGUMENT;
    }
    const NeuroStatus validation = validate_training(out_loss, network, inputs, targets);
    if (validation != NEURO_STATUS_OK) {
        return validation;
    }

    float loss = 0.0f;
    const NeuroStatus status = compute_batch(&network->training, &loss, network, inputs, targets);
    if (status != NEURO_STATUS_OK) {
        return status;
    }
    const NeuroStatus update = apply_gradients(&network->parameters, &network->training.gradients,
                                               learning_rate);
    if (update == NEURO_STATUS_OK) {
        *out_loss = loss;
    }
    return update;
}

static NeuroStatus copy_rows(struct NeuroTensor **const out, const struct NeuroTensor *const source,
                             size_t first_row, size_t count)
{
    const size_t width = neuro_tensor_shape(source).dimensions[1];
    const struct NeuroTensorShape shape = {.rank = 2, .dimensions = {count, width}};
    const NeuroStatus status = neuro_tensor_prepare(out, shape);
    if (status == NEURO_STATUS_OK) {
        memcpy(neuro_tensor_data(*out), neuro_tensor_const_data(source) + first_row * width,
               count * width * sizeof(float));
    }
    return status;
}

static NeuroStatus train_epoch(float *const out_loss, struct NeuroNetwork *const network,
                               struct TrainingBatch *const batch, const struct NeuroTensor *const inputs,
                               const struct NeuroTensor *const targets, struct NeuroTrainingConfig config)
{
    const size_t rows = neuro_tensor_shape(inputs).dimensions[0];
    if (config.batch_size >= rows) {
        return neuro_network_train_batch(out_loss, network, inputs, targets, config.learning_rate);
    }
    double weighted_loss = 0.0;
    for (size_t first = 0; first < rows;) {
        const size_t available = rows - first;
        const size_t count = available < config.batch_size ? available : config.batch_size;
        NeuroStatus status = copy_rows(&batch->inputs, inputs, first, count);
        if (status != NEURO_STATUS_OK) {
            return status;
        }
        status = copy_rows(&batch->targets, targets, first, count);
        if (status != NEURO_STATUS_OK) {
            return status;
        }
        float loss = 0.0f;
        status = neuro_network_train_batch(&loss, network, batch->inputs, batch->targets,
                                           config.learning_rate);
        if (status != NEURO_STATUS_OK) {
            return status;
        }
        weighted_loss += (double)loss * (double)count;
        first += count;
    }
    *out_loss = (float)fmin(weighted_loss / (double)rows, (double)FLT_MAX);
    return NEURO_STATUS_OK;
}

NeuroStatus neuro_network_train(float *const out_loss, struct NeuroNetwork *const network,
                                const struct NeuroTensor *const inputs,
                                const struct NeuroTensor *const targets,
                                struct NeuroTrainingConfig config)
{
    if (config.epochs == 0 || config.batch_size == 0 ||
        !neuro_sgd_learning_rate_valid(config.learning_rate)) {
        return NEURO_STATUS_INVALID_ARGUMENT;
    }
    NeuroStatus status = validate_training(out_loss, network, inputs, targets);
    if (status != NEURO_STATUS_OK) {
        return status;
    }

    struct TrainingBatch batch = {0};
    float final_loss = 0.0f;
    for (size_t epoch = 0; epoch < config.epochs && status == NEURO_STATUS_OK; ++epoch) {
        status = train_epoch(&final_loss, network, &batch, inputs, targets, config);
    }
    neuro_tensor_destroy(&batch.targets);
    neuro_tensor_destroy(&batch.inputs);
    if (status == NEURO_STATUS_OK) {
        *out_loss = final_loss;
    }
    return status;
}
