#include "loss.h"

#include <float.h>

#include "logits_internal.h"
#include "tensor_internal.h"

static NeuroStatus validate_loss_operands(NeuroLossKind loss, const NeuroTensor *values,
                                          const NeuroTensor *targets)
{
    if (values == NULL || targets == NULL ||
        (loss != NEURO_LOSS_BINARY_CROSS_ENTROPY && loss != NEURO_LOSS_CATEGORICAL_CROSS_ENTROPY)) {
        return NEURO_STATUS_INVALID_ARGUMENT;
    }

    const NeuroTensorShape shape = neuro_tensor_shape(values);
    const size_t columns = shape.dimensions[1];
    const bool binary = loss == NEURO_LOSS_BINARY_CROSS_ENTROPY;
    if (shape.rank != 2 || !neuro_tensor_same_shape(values, targets) ||
        (binary ? columns != 1 : columns < 2)) {
        return NEURO_STATUS_INVALID_SHAPE;
    }
    return NEURO_STATUS_OK;
}

static bool is_binary_target(float value)
{
    return value == 0.0f || value == 1.0f;
}

static size_t categorical_target_column(const float *row, size_t columns)
{
    size_t target_column = columns;
    for (size_t column = 0; column < columns; ++column) {
        if (row[column] == 1.0f && target_column == columns) {
            target_column = column;
        } else if (row[column] != 0.0f) {
            return columns;
        }
    }
    return target_column;
}

static NeuroStatus binary_loss_sum(double *out_sum, const float *logits,
                                  const float *targets, size_t rows)
{
    double sum = 0.0;
    for (size_t row = 0; row < rows; ++row) {
        if (!is_binary_target(targets[row])) {
            return NEURO_STATUS_INVALID_DATA;
        }
        const double z = (double)logits[row];
        const double y = (double)targets[row];
        sum += fmax(z, 0.0) - y * z + log1p(exp(-fabs(z)));
    }
    *out_sum = sum;
    return NEURO_STATUS_OK;
}

static NeuroStatus categorical_loss_sum(double *out_sum, const float *logits,
                                       const float *targets, size_t rows, size_t columns)
{
    double sum = 0.0;
    for (size_t row = 0; row < rows; ++row) {
        const float *logit_row = logits + row * columns;
        const float *target_row = targets + row * columns;
        const size_t target_column = categorical_target_column(target_row, columns);
        if (target_column == columns) {
            return NEURO_STATUS_INVALID_DATA;
        }

        double maximum = 0.0;
        const double tail = neuro_shifted_exp_tail(logit_row, columns, &maximum);
        sum += (maximum - (double)logit_row[target_column]) + log1p(tail);
    }
    *out_sum = sum;
    return NEURO_STATUS_OK;
}

NeuroStatus neuro_loss_from_logits(float *out_loss,
                                  NeuroLossKind loss,
                                  const NeuroTensor *logits,
                                  const NeuroTensor *targets)
{
    if (out_loss == NULL) {
        return NEURO_STATUS_INVALID_ARGUMENT;
    }
    const NeuroStatus validation = validate_loss_operands(loss, logits, targets);
    if (validation != NEURO_STATUS_OK) {
        return validation;
    }
    if (!neuro_tensor_is_finite(logits)) {
        return NEURO_STATUS_INVALID_DATA;
    }

    const NeuroTensorShape shape = neuro_tensor_shape(logits);
    const size_t rows = shape.dimensions[0];
    const size_t columns = shape.dimensions[1];
    const bool binary = loss == NEURO_LOSS_BINARY_CROSS_ENTROPY;

    const float *logit_data = neuro_tensor_const_data(logits);
    const float *target_data = neuro_tensor_const_data(targets);
    double sum = 0.0;
    const NeuroStatus status = binary
        ? binary_loss_sum(&sum, logit_data, target_data, rows)
        : categorical_loss_sum(&sum, logit_data, target_data, rows, columns);
    if (status != NEURO_STATUS_OK) {
        return status;
    }

    const double mean = sum / (double)rows;
    if (mean > (double)FLT_MAX) {
        return NEURO_STATUS_INVALID_DATA;
    }
    *out_loss = (float)mean;
    return NEURO_STATUS_OK;
}

NeuroStatus neuro_loss_logits_gradient(NeuroTensor *out,
                                       NeuroLossKind loss,
                                       const NeuroTensor *probabilities,
                                       const NeuroTensor *targets)
{
    if (out == NULL) {
        return NEURO_STATUS_INVALID_ARGUMENT;
    }
    const NeuroStatus validation = validate_loss_operands(loss, probabilities, targets);
    if (validation != NEURO_STATUS_OK) {
        return validation;
    }
    if (!neuro_tensor_same_shape(out, probabilities)) {
        return NEURO_STATUS_INVALID_SHAPE;
    }

    const NeuroTensorShape shape = neuro_tensor_shape(probabilities);
    const size_t rows = shape.dimensions[0];
    const size_t columns = shape.dimensions[1];
    const size_t count = neuro_tensor_element_count(probabilities);
    const float *probability_data = neuro_tensor_const_data(probabilities);
    const float *target_data = neuro_tensor_const_data(targets);

    for (size_t row = 0; row < rows; ++row) {
        const float *labels = target_data + row * columns;
        const bool valid = loss == NEURO_LOSS_BINARY_CROSS_ENTROPY
            ? is_binary_target(labels[0])
            : categorical_target_column(labels, columns) < columns;
        if (!valid) {
            return NEURO_STATUS_INVALID_DATA;
        }
    }
    for (size_t index = 0; index < count; ++index) {
        const float probability = probability_data[index];
        if (!(probability >= 0.0f && probability <= 1.0f)) {
            return NEURO_STATUS_INVALID_DATA;
        }
    }

    float *gradient = neuro_tensor_data(out);
    const double scale = 1.0 / (double)rows;
    for (size_t index = 0; index < count; ++index) {
        gradient[index] = (float)(((double)probability_data[index] - (double)target_data[index]) * scale);
    }
    return NEURO_STATUS_OK;
}
