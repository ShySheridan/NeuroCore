#include "activation.h"

#include <math.h>
#include <stdbool.h>

#include "logits_internal.h"
#include "tensor_internal.h"

static NeuroStatus validate_activation(const struct NeuroTensor *const out, const struct NeuroTensor *const input,
                                       bool require_matrix)
{
    if (out == NULL || input == NULL) {
        return NEURO_STATUS_INVALID_ARGUMENT;
    }
    if (!neuro_tensor_same_shape(out, input) ||
        (require_matrix && neuro_tensor_shape(input).rank != 2)) {
        return NEURO_STATUS_INVALID_SHAPE;
    }
    if (!neuro_tensor_is_finite(input)) {
        return NEURO_STATUS_INVALID_DATA;
    }
    return NEURO_STATUS_OK;
}

NeuroStatus neuro_relu(struct NeuroTensor *const out, const struct NeuroTensor *const input)
{
    const NeuroStatus status = validate_activation(out, input, false);
    if (status != NEURO_STATUS_OK) {
        return status;
    }

    const size_t count = neuro_tensor_element_count(input);
    const float *const values = neuro_tensor_const_data(input);
    float *const result = neuro_tensor_data(out);
    for (size_t index = 0; index < count; ++index) {
        result[index] = values[index] > 0.0f ? values[index] : 0.0f;
    }
    return NEURO_STATUS_OK;
}

NeuroStatus neuro_sigmoid(struct NeuroTensor *const out, const struct NeuroTensor *const input)
{
    const NeuroStatus status = validate_activation(out, input, false);
    if (status != NEURO_STATUS_OK) {
        return status;
    }

    const size_t count = neuro_tensor_element_count(input);
    const float *const values = neuro_tensor_const_data(input);
    float *const result = neuro_tensor_data(out);
    for (size_t index = 0; index < count; ++index) {
        const double value = (double)values[index];
        const double decay = exp(-fabs(value));
        result[index] = (float)neuro_sigmoid_from_decay(value, decay);
    }
    return NEURO_STATUS_OK;
}

NeuroStatus neuro_relu_backward(struct NeuroTensor *const out,
                                const struct NeuroTensor *const upstream,
                                const struct NeuroTensor *const preactivation)
{
    NeuroStatus status = validate_activation(out, upstream, false);
    if (status == NEURO_STATUS_OK) {
        status = validate_activation(out, preactivation, false);
    }
    if (status != NEURO_STATUS_OK) {
        return status;
    }

    const size_t count = neuro_tensor_element_count(out);
    const float *const gradients = neuro_tensor_const_data(upstream);
    const float *const values = neuro_tensor_const_data(preactivation);
    float *const result = neuro_tensor_data(out);
    for (size_t index = 0; index < count; ++index) {
        result[index] = values[index] > 0.0f ? gradients[index] : 0.0f;
    }
    return NEURO_STATUS_OK;
}

NeuroStatus neuro_softmax(struct NeuroTensor *const out, const struct NeuroTensor *const logits)
{
    const NeuroStatus status = validate_activation(out, logits, true);
    if (status != NEURO_STATUS_OK) {
        return status;
    }

    const struct NeuroTensorShape shape = neuro_tensor_shape(logits);
    const size_t columns = shape.dimensions[1];
    const float *const values = neuro_tensor_const_data(logits);
    float *const result = neuro_tensor_data(out);

    for (size_t row = 0; row < shape.dimensions[0]; ++row) {
        const float *const input_row = values + row * columns;
        float *const output_row = result + row * columns;
        struct NeuroLogitSum sum;
        neuro_shifted_exponentials(&sum, input_row, columns);
        neuro_normalize_logits(output_row, input_row, columns, &sum);
    }
    return NEURO_STATUS_OK;
}
