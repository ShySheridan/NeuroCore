#include "dense.h"

#include "matmul.h"
#include "tensor_internal.h"

NeuroStatus neuro_dense_forward(NeuroTensor *out,
                                const NeuroTensor *inputs,
                                const NeuroTensor *weights,
                                const NeuroTensor *bias)
{
    if (out == NULL || inputs == NULL || weights == NULL || bias == NULL || out == bias) {
        return NEURO_STATUS_INVALID_ARGUMENT;
    }

    const NeuroTensorShape out_shape = neuro_tensor_shape(out);
    const NeuroTensorShape bias_shape = neuro_tensor_shape(bias);
    if (out_shape.rank != 2 || bias_shape.rank != 1 ||
        bias_shape.dimensions[0] != out_shape.dimensions[1]) {
        return NEURO_STATUS_INVALID_SHAPE;
    }

    const NeuroStatus status = neuro_matmul(out, inputs, weights);
    if (status != NEURO_STATUS_OK) {
        return status;
    }
    return neuro_tensor_add_bias(out, out, bias);
}

NeuroStatus neuro_dense_backward(NeuroTensor *grad_inputs,
                                 NeuroTensor *grad_weights,
                                 NeuroTensor *grad_bias,
                                 const NeuroTensor *upstream,
                                 const NeuroTensor *inputs,
                                 const NeuroTensor *weights)
{
    if (grad_weights == NULL || grad_bias == NULL || upstream == NULL ||
        inputs == NULL || weights == NULL || grad_weights == grad_bias ||
        grad_inputs == grad_weights || grad_inputs == grad_bias) {
        return NEURO_STATUS_INVALID_ARGUMENT;
    }

    const NeuroTensor *outputs[] = {grad_inputs, grad_weights, grad_bias};
    for (size_t index = 0; index < sizeof(outputs) / sizeof(outputs[0]); ++index) {
        if (outputs[index] == upstream || outputs[index] == inputs || outputs[index] == weights) {
            return NEURO_STATUS_INVALID_ARGUMENT;
        }
    }

    const NeuroTensorShape input_shape = neuro_tensor_shape(inputs);
    const NeuroTensorShape weight_shape = neuro_tensor_shape(weights);
    const NeuroTensorShape upstream_shape = neuro_tensor_shape(upstream);
    const NeuroTensorShape bias_shape = neuro_tensor_shape(grad_bias);
    const size_t rows = input_shape.dimensions[0];
    const size_t input_width = input_shape.dimensions[1];
    const size_t output_width = weight_shape.dimensions[1];

    if (input_shape.rank != 2 || weight_shape.rank != 2 || upstream_shape.rank != 2 ||
        weight_shape.dimensions[0] != input_width ||
        upstream_shape.dimensions[0] != rows ||
        upstream_shape.dimensions[1] != output_width ||
        bias_shape.rank != 1 || bias_shape.dimensions[0] != output_width ||
        !neuro_tensor_same_shape(grad_weights, weights) ||
        (grad_inputs != NULL && !neuro_tensor_same_shape(grad_inputs, inputs))) {
        return NEURO_STATUS_INVALID_SHAPE;
    }
    if (!neuro_tensor_is_finite(upstream) || !neuro_tensor_is_finite(inputs) ||
        !neuro_tensor_is_finite(weights)) {
        return NEURO_STATUS_INVALID_DATA;
    }

    NeuroTensor *inputs_transposed = NULL;
    NeuroTensor *weights_transposed = NULL;
    NeuroStatus status = neuro_tensor_create(&inputs_transposed,
        (NeuroTensorShape){.rank = 2, .dimensions = {input_width, rows}});
    if (status == NEURO_STATUS_OK && grad_inputs != NULL) {
        status = neuro_tensor_create(&weights_transposed,
            (NeuroTensorShape){.rank = 2, .dimensions = {output_width, input_width}});
    }
    if (status == NEURO_STATUS_OK) {
        status = neuro_tensor_transpose(inputs_transposed, inputs);
    }
    if (status == NEURO_STATUS_OK && grad_inputs != NULL) {
        status = neuro_tensor_transpose(weights_transposed, weights);
    }
    if (status == NEURO_STATUS_OK) {
        status = neuro_matmul(grad_weights, inputs_transposed, upstream);
    }
    if (status == NEURO_STATUS_OK) {
        status = neuro_tensor_sum_rows(grad_bias, upstream);
    }
    if (status == NEURO_STATUS_OK && grad_inputs != NULL) {
        status = neuro_matmul(grad_inputs, upstream, weights_transposed);
    }

    neuro_tensor_destroy(&weights_transposed);
    neuro_tensor_destroy(&inputs_transposed);
    return status;
}
