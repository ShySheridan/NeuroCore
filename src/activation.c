#include "activation.h"

#include "logits_internal.h"
#include "tensor_internal.h"

static NeuroStatus validate_activation(const NeuroTensor *out, const NeuroTensor *input,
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

NeuroStatus neuro_relu(NeuroTensor *out, const NeuroTensor *input)
{
    const NeuroStatus status = validate_activation(out, input, false);
    if (status != NEURO_STATUS_OK) {
        return status;
    }

    const size_t count = neuro_tensor_element_count(input);
    const float *values = neuro_tensor_const_data(input);
    float *result = neuro_tensor_data(out);
    for (size_t index = 0; index < count; ++index) {
        result[index] = values[index] > 0.0f ? values[index] : 0.0f;
    }
    return NEURO_STATUS_OK;
}

NeuroStatus neuro_sigmoid(NeuroTensor *out, const NeuroTensor *input)
{
    const NeuroStatus status = validate_activation(out, input, false);
    if (status != NEURO_STATUS_OK) {
        return status;
    }

    const size_t count = neuro_tensor_element_count(input);
    const float *values = neuro_tensor_const_data(input);
    float *result = neuro_tensor_data(out);
    for (size_t index = 0; index < count; ++index) {
        const float value = values[index];
        const float decay = expf(-fabsf(value));
        result[index] = (value >= 0.0f ? 1.0f : decay) / (1.0f + decay);
    }
    return NEURO_STATUS_OK;
}

NeuroStatus neuro_relu_backward(NeuroTensor *out,
                                const NeuroTensor *upstream,
                                const NeuroTensor *preactivation)
{
    NeuroStatus status = validate_activation(out, upstream, false);
    if (status == NEURO_STATUS_OK) {
        status = validate_activation(out, preactivation, false);
    }
    if (status != NEURO_STATUS_OK) {
        return status;
    }

    const size_t count = neuro_tensor_element_count(out);
    const float *gradients = neuro_tensor_const_data(upstream);
    const float *values = neuro_tensor_const_data(preactivation);
    float *result = neuro_tensor_data(out);
    for (size_t index = 0; index < count; ++index) {
        result[index] = values[index] > 0.0f ? gradients[index] : 0.0f;
    }
    return NEURO_STATUS_OK;
}

NeuroStatus neuro_softmax(NeuroTensor *out, const NeuroTensor *logits)
{
    const NeuroStatus status = validate_activation(out, logits, true);
    if (status != NEURO_STATUS_OK) {
        return status;
    }

    const NeuroTensorShape shape = neuro_tensor_shape(logits);
    const size_t columns = shape.dimensions[1];
    const float *values = neuro_tensor_const_data(logits);
    float *result = neuro_tensor_data(out);

    for (size_t row = 0; row < shape.dimensions[0]; ++row) {
        const float *input_row = values + row * columns;
        float *output_row = result + row * columns;
        double maximum = 0.0;
        const double denominator = 1.0 + neuro_shifted_exp_tail(input_row, columns, &maximum);

        for (size_t column = 0; column < columns; ++column) {
            output_row[column] = (float)(exp((double)input_row[column] - maximum) / denominator);
        }
    }
    return NEURO_STATUS_OK;
}
