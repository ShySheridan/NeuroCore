#include "dense.h"

#include <float.h>
#include <math.h>

#include "dense_internal.h"
#include "matmul.h"
#include "tensor_internal.h"

enum GradientIndex {
    WEIGHT_GRADIENT,
    BIAS_GRADIENT,
    INPUT_GRADIENT,
    GRADIENT_COUNT,
};

NeuroStatus neuro_dense_compute(struct NeuroTensor *const out, const struct NeuroTensor *const inputs,
                                const struct NeuroTensor *const weights, const struct NeuroTensor *const bias)
{
    const NeuroStatus status = neuro_matmul(out, inputs, weights);
    if (status != NEURO_STATUS_OK) {
        return status;
    }
    return neuro_tensor_add_bias(out, out, bias);
}

NeuroStatus neuro_dense_forward(struct NeuroTensor *const out,
                                const struct NeuroTensor *const inputs,
                                const struct NeuroTensor *const weights,
                                const struct NeuroTensor *const bias)
{
    if (out == NULL || inputs == NULL || weights == NULL || bias == NULL ||
        out == inputs || out == weights || out == bias) {
        return NEURO_STATUS_INVALID_ARGUMENT;
    }
    const struct NeuroTensorShape result = neuro_tensor_shape(out);
    const struct NeuroTensorShape x = neuro_tensor_shape(inputs);
    const struct NeuroTensorShape w = neuro_tensor_shape(weights);
    const struct NeuroTensorShape b = neuro_tensor_shape(bias);
    if (result.rank != 2 || x.rank != 2 || w.rank != 2 || b.rank != 1 ||
        x.dimensions[1] != w.dimensions[0] || x.dimensions[0] != result.dimensions[0] ||
        w.dimensions[1] != result.dimensions[1] || b.dimensions[0] != w.dimensions[1]) {
        return NEURO_STATUS_INVALID_SHAPE;
    }

    struct NeuroTensor *temporary = NULL;
    NeuroStatus status = neuro_tensor_prepare(&temporary, result);
    if (status == NEURO_STATUS_OK) {
        status = neuro_dense_compute(temporary, inputs, weights, bias);
    }
    if (status == NEURO_STATUS_OK && !neuro_tensor_is_finite(temporary)) {
        status = NEURO_STATUS_INVALID_DATA;
    }
    if (status == NEURO_STATUS_OK) {
        status = neuro_tensor_copy(out, temporary);
    }
    neuro_tensor_destroy(&temporary);
    return status;
}

static NeuroStatus transpose_into(struct NeuroTensor **const out, const struct NeuroTensor *const matrix)
{
    const struct NeuroTensorShape shape = neuro_tensor_shape(matrix);
    const struct NeuroTensorShape transposed = {
        .rank = 2, .dimensions = {shape.dimensions[1], shape.dimensions[0]}
    };
    const NeuroStatus status = neuro_tensor_prepare(out, transposed);
    return status == NEURO_STATUS_OK ? neuro_tensor_transpose(*out, matrix) : status;
}

void neuro_dense_workspace_destroy(struct DenseWorkspace *const workspace)
{
    neuro_tensor_destroy(&workspace->weights_transposed);
    neuro_tensor_destroy(&workspace->inputs_transposed);
}

/* Сумма dZ по классам равна нулю. Вычитание W[y] исключает из dA
 * погрешность, внесённую округлением целевой производной dZ[y]. */
static NeuroStatus categorical_gradient_row(float *const out, const double *const non_target,
                                             const float *const weights, size_t target,
                                             size_t hidden, size_t classes)
{
    enum { BLOCK = 64 };
    const float *const target_weights = weights + target * hidden;
    for (size_t offset = 0; offset < hidden; offset += BLOCK) {
        const size_t count = hidden - offset < BLOCK ? hidden - offset : BLOCK;
        double values[BLOCK] = {0};
        for (size_t column = 0; column < classes; ++column) {
            if (column == target) {
                continue;
            }
            const float *const row = weights + column * hidden;
            const double delta = non_target[column < target ? column : column - 1];
            for (size_t index = 0; index < count; ++index) {
                values[index] += delta * ((double)row[offset + index] - (double)target_weights[offset + index]);
            }
        }
        for (size_t index = 0; index < count; ++index) {
            if (fabs(values[index]) > (double)FLT_MAX) {
                return NEURO_STATUS_INVALID_DATA;
            }
            out[offset + index] = (float)values[index];
        }
    }
    return NEURO_STATUS_OK;
}

static NeuroStatus categorical_input_gradient(struct NeuroTensor *const out,
                                               const struct NeuroTensor *const transposed,
                                               const struct CategoricalGradient *const gradient)
{
    const struct NeuroTensorShape shape = neuro_tensor_shape(gradient->targets);
    const size_t classes = shape.dimensions[1];
    const size_t hidden = neuro_tensor_shape(out).dimensions[1];
    const float *const labels = neuro_tensor_const_data(gradient->targets);
    const float *const weights = neuro_tensor_const_data(transposed);
    float *const result = neuro_tensor_data(out);
    for (size_t row = 0; row < shape.dimensions[0]; ++row) {
        size_t target = 0;
        while (target < classes && labels[row * classes + target] != 1.0f) {
            ++target;
        }
        if (target == classes) {
            return NEURO_STATUS_INVALID_DATA;
        }
        const double *const non_target = gradient->non_target + row * (classes - 1);
        const NeuroStatus status = categorical_gradient_row(result + row * hidden, non_target,
                                                            weights, target, hidden, classes);
        if (status != NEURO_STATUS_OK) {
            return status;
        }
    }
    return NEURO_STATUS_OK;
}

NeuroStatus neuro_dense_gradients(struct DenseWorkspace *const workspace,
                                  struct NeuroTensor *const grad_inputs,
                                  struct NeuroTensor *const grad_weights,
                                  struct NeuroTensor *const grad_bias,
                                  const struct NeuroTensor *const upstream,
                                  const struct NeuroTensor *const inputs,
                                  const struct NeuroTensor *const weights,
                                  const struct CategoricalGradient *const categorical)
{
    NeuroStatus status = transpose_into(&workspace->inputs_transposed, inputs);
    if (status != NEURO_STATUS_OK) {
        return status;
    }
    status = neuro_matmul(grad_weights, workspace->inputs_transposed, upstream);
    if (status != NEURO_STATUS_OK) {
        return status;
    }
    status = neuro_tensor_sum_rows(grad_bias, upstream);
    if (status != NEURO_STATUS_OK || grad_inputs == NULL) {
        return status;
    }
    status = transpose_into(&workspace->weights_transposed, weights);
    if (status != NEURO_STATUS_OK) {
        return status;
    }
    if (categorical != NULL) {
        return categorical_input_gradient(grad_inputs, workspace->weights_transposed, categorical);
    }
    return neuro_matmul(grad_inputs, upstream, workspace->weights_transposed);
}

static NeuroStatus validate_backward(const struct NeuroTensor *const grad_inputs,
                                      const struct NeuroTensor *const grad_weights,
                                      const struct NeuroTensor *const grad_bias,
                                      const struct NeuroTensor *const upstream,
                                      const struct NeuroTensor *const inputs,
                                      const struct NeuroTensor *const weights)
{
    if (grad_weights == NULL || grad_bias == NULL || upstream == NULL ||
        inputs == NULL || weights == NULL || grad_weights == grad_bias ||
        grad_inputs == grad_weights || grad_inputs == grad_bias) {
        return NEURO_STATUS_INVALID_ARGUMENT;
    }
    const struct NeuroTensor *const outputs[] = {grad_inputs, grad_weights, grad_bias};
    for (size_t index = 0; index < sizeof(outputs) / sizeof(outputs[0]); ++index) {
        if (outputs[index] == upstream || outputs[index] == inputs || outputs[index] == weights) {
            return NEURO_STATUS_INVALID_ARGUMENT;
        }
    }

    const struct NeuroTensorShape x = neuro_tensor_shape(inputs);
    const struct NeuroTensorShape w = neuro_tensor_shape(weights);
    const struct NeuroTensorShape dy = neuro_tensor_shape(upstream);
    const struct NeuroTensorShape db = neuro_tensor_shape(grad_bias);
    if (x.rank != 2 || w.rank != 2 || dy.rank != 2 || db.rank != 1 ||
        x.dimensions[1] != w.dimensions[0] || dy.dimensions[0] != x.dimensions[0] ||
        dy.dimensions[1] != w.dimensions[1] || db.dimensions[0] != w.dimensions[1] ||
        !neuro_tensor_same_shape(grad_weights, weights) ||
        (grad_inputs != NULL && !neuro_tensor_same_shape(grad_inputs, inputs))) {
        return NEURO_STATUS_INVALID_SHAPE;
    }
    if (!neuro_tensor_is_finite(upstream) || !neuro_tensor_is_finite(inputs) ||
        !neuro_tensor_is_finite(weights)) {
        return NEURO_STATUS_INVALID_DATA;
    }
    return NEURO_STATUS_OK;
}

NeuroStatus neuro_dense_backward(struct NeuroTensor *const grad_inputs,
                                 struct NeuroTensor *const grad_weights,
                                 struct NeuroTensor *const grad_bias,
                                 const struct NeuroTensor *const upstream,
                                 const struct NeuroTensor *const inputs,
                                 const struct NeuroTensor *const weights)
{
    NeuroStatus status = validate_backward(grad_inputs, grad_weights, grad_bias, upstream, inputs, weights);
    if (status != NEURO_STATUS_OK) {
        return status;
    }

    struct DenseWorkspace workspace = {0};
    struct NeuroTensor *const outputs[GRADIENT_COUNT] = {
        [WEIGHT_GRADIENT] = grad_weights,
        [BIAS_GRADIENT] = grad_bias,
        [INPUT_GRADIENT] = grad_inputs,
    };
    struct NeuroTensor *results[GRADIENT_COUNT] = {0};
    for (size_t i = 0; i < GRADIENT_COUNT && status == NEURO_STATUS_OK; ++i) {
        if (outputs[i] != NULL) {
            status = neuro_tensor_prepare(&results[i], neuro_tensor_shape(outputs[i]));
        }
    }
    if (status == NEURO_STATUS_OK) {
        status = neuro_dense_gradients(&workspace, results[INPUT_GRADIENT], results[WEIGHT_GRADIENT],
                                       results[BIAS_GRADIENT], upstream, inputs, weights, NULL);
    }
    for (size_t i = 0; i < GRADIENT_COUNT && status == NEURO_STATUS_OK; ++i) {
        if (results[i] != NULL && !neuro_tensor_is_finite(results[i])) {
            status = NEURO_STATUS_INVALID_DATA;
        }
    }
    for (size_t i = 0; i < GRADIENT_COUNT; ++i) {
        if (status == NEURO_STATUS_OK && outputs[i] != NULL) {
            (void)neuro_tensor_copy(outputs[i], results[i]);
        }
        neuro_tensor_destroy(&results[i]);
    }
    neuro_dense_workspace_destroy(&workspace);
    return status;
}
