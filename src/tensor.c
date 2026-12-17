#include "tensor_internal.h"

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

_Static_assert(CHAR_BIT == 8 && sizeof(float) == 4 && FLT_RADIX == 2 &&
                   FLT_MANT_DIG == 24 && FLT_MIN_EXP == -125 && FLT_MAX_EXP == 128,
               "NeuroCore requires a binary32 float");

struct NeuroTensor {
    NeuroTensorShape shape;
    size_t element_count;
    float data[];
};

bool neuro_tensor_same_shape(const NeuroTensor *left, const NeuroTensor *right)
{
    return left->shape.rank == right->shape.rank &&
           left->shape.dimensions[0] == right->shape.dimensions[0] &&
           left->shape.dimensions[1] == right->shape.dimensions[1];
}

NeuroStatus neuro_tensor_create(NeuroTensor **out, NeuroTensorShape shape)
{
    if (out == NULL || *out != NULL) {
        return NEURO_STATUS_INVALID_ARGUMENT;
    }
    if (shape.rank > NEURO_TENSOR_MAX_RANK) {
        return NEURO_STATUS_INVALID_SHAPE;
    }

    NeuroTensorShape normalized = {.rank = shape.rank};
    size_t element_count = 1;

    for (size_t axis = 0; axis < shape.rank; ++axis) {
        const size_t dimension = shape.dimensions[axis];
        if (dimension == 0) {
            return NEURO_STATUS_INVALID_SHAPE;
        }
        if (element_count > SIZE_MAX / dimension) {
            return NEURO_STATUS_SIZE_OVERFLOW;
        }

        normalized.dimensions[axis] = dimension;
        element_count *= dimension;
    }

    if (element_count > (SIZE_MAX - sizeof(NeuroTensor)) / sizeof(float)) {
        return NEURO_STATUS_SIZE_OVERFLOW;
    }

    const size_t allocation_size = sizeof(NeuroTensor) + element_count * sizeof(float);
    NeuroTensor *tensor = calloc(1, allocation_size);
    if (tensor == NULL) {
        return NEURO_STATUS_OUT_OF_MEMORY;
    }

    tensor->shape = normalized;
    tensor->element_count = element_count;
    *out = tensor;
    return NEURO_STATUS_OK;
}

NeuroStatus neuro_tensor_clone(NeuroTensor **out, const NeuroTensor *source)
{
    if (source == NULL) {
        return NEURO_STATUS_INVALID_ARGUMENT;
    }

    const NeuroStatus status = neuro_tensor_create(out, source->shape);
    if (status != NEURO_STATUS_OK) {
        return status;
    }

    memcpy((*out)->data, source->data, source->element_count * sizeof(float));
    return NEURO_STATUS_OK;
}

void neuro_tensor_destroy(NeuroTensor **tensor)
{
    if (tensor == NULL) {
        return;
    }

    free(*tensor);
    *tensor = NULL;
}

NeuroStatus neuro_tensor_fill(NeuroTensor *tensor, float value)
{
    if (tensor == NULL) {
        return NEURO_STATUS_INVALID_ARGUMENT;
    }

    for (size_t index = 0; index < tensor->element_count; ++index) {
        tensor->data[index] = value;
    }

    return NEURO_STATUS_OK;
}

NeuroStatus neuro_tensor_copy(NeuroTensor *destination, const NeuroTensor *source)
{
    if (destination == NULL || source == NULL) {
        return NEURO_STATUS_INVALID_ARGUMENT;
    }

    if (!neuro_tensor_same_shape(destination, source)) {
        return NEURO_STATUS_INVALID_SHAPE;
    }

    memmove(destination->data, source->data, source->element_count * sizeof(float));
    return NEURO_STATUS_OK;
}

NeuroTensorShape neuro_tensor_shape(const NeuroTensor *tensor)
{
    return tensor->shape;
}

size_t neuro_tensor_element_count(const NeuroTensor *tensor)
{
    return tensor->element_count;
}

float *neuro_tensor_data(NeuroTensor *tensor)
{
    return tensor->data;
}

const float *neuro_tensor_const_data(const NeuroTensor *tensor)
{
    return tensor->data;
}

bool neuro_tensor_is_finite(const NeuroTensor *tensor)
{
    for (size_t index = 0; index < tensor->element_count; ++index) {
        if (!isfinite(tensor->data[index])) {
            return false;
        }
    }
    return true;
}

static NeuroStatus validate_elementwise(const NeuroTensor *out,
                                        const NeuroTensor *left,
                                        const NeuroTensor *right)
{
    if (out == NULL || left == NULL || right == NULL) {
        return NEURO_STATUS_INVALID_ARGUMENT;
    }
    if (!neuro_tensor_same_shape(out, left) || !neuro_tensor_same_shape(out, right)) {
        return NEURO_STATUS_INVALID_SHAPE;
    }
    return NEURO_STATUS_OK;
}

NeuroStatus neuro_tensor_add(NeuroTensor *out,
                            const NeuroTensor *left,
                            const NeuroTensor *right)
{
    const NeuroStatus status = validate_elementwise(out, left, right);
    if (status != NEURO_STATUS_OK) {
        return status;
    }

    for (size_t index = 0; index < out->element_count; ++index) {
        out->data[index] = left->data[index] + right->data[index];
    }
    return NEURO_STATUS_OK;
}

NeuroStatus neuro_tensor_subtract(NeuroTensor *out,
                                 const NeuroTensor *left,
                                 const NeuroTensor *right)
{
    const NeuroStatus status = validate_elementwise(out, left, right);
    if (status != NEURO_STATUS_OK) {
        return status;
    }

    for (size_t index = 0; index < out->element_count; ++index) {
        out->data[index] = left->data[index] - right->data[index];
    }
    return NEURO_STATUS_OK;
}

NeuroStatus neuro_tensor_multiply(NeuroTensor *out,
                                 const NeuroTensor *left,
                                 const NeuroTensor *right)
{
    const NeuroStatus status = validate_elementwise(out, left, right);
    if (status != NEURO_STATUS_OK) {
        return status;
    }

    for (size_t index = 0; index < out->element_count; ++index) {
        out->data[index] = left->data[index] * right->data[index];
    }
    return NEURO_STATUS_OK;
}

NeuroStatus neuro_tensor_scale(NeuroTensor *out, const NeuroTensor *input, float factor)
{
    if (out == NULL || input == NULL) {
        return NEURO_STATUS_INVALID_ARGUMENT;
    }
    if (!neuro_tensor_same_shape(out, input)) {
        return NEURO_STATUS_INVALID_SHAPE;
    }

    for (size_t index = 0; index < out->element_count; ++index) {
        out->data[index] = input->data[index] * factor;
    }
    return NEURO_STATUS_OK;
}

NeuroStatus neuro_tensor_sum(float *out_sum, const NeuroTensor *input)
{
    if (out_sum == NULL || input == NULL) {
        return NEURO_STATUS_INVALID_ARGUMENT;
    }

    float sum = 0.0f;
    for (size_t index = 0; index < input->element_count; ++index) {
        sum += input->data[index];
    }
    *out_sum = sum;
    return NEURO_STATUS_OK;
}

NeuroStatus neuro_tensor_sum_rows(NeuroTensor *out, const NeuroTensor *matrix)
{
    if (out == NULL || matrix == NULL) {
        return NEURO_STATUS_INVALID_ARGUMENT;
    }

    const size_t rows = matrix->shape.dimensions[0];
    const size_t columns = matrix->shape.dimensions[1];
    if (matrix->shape.rank != 2 || out->shape.rank != 1 ||
        out->shape.dimensions[0] != columns) {
        return NEURO_STATUS_INVALID_SHAPE;
    }

    (void)neuro_tensor_fill(out, 0.0f);
    for (size_t row = 0; row < rows; ++row) {
        const float *input_row = matrix->data + row * columns;
        for (size_t column = 0; column < columns; ++column) {
            out->data[column] += input_row[column];
        }
    }
    return NEURO_STATUS_OK;
}

NeuroStatus neuro_tensor_transpose(NeuroTensor *out, const NeuroTensor *matrix)
{
    if (out == NULL || matrix == NULL || out == matrix) {
        return NEURO_STATUS_INVALID_ARGUMENT;
    }

    const size_t rows = matrix->shape.dimensions[0];
    const size_t columns = matrix->shape.dimensions[1];
    if (matrix->shape.rank != 2 || out->shape.rank != 2 ||
        out->shape.dimensions[0] != columns || out->shape.dimensions[1] != rows) {
        return NEURO_STATUS_INVALID_SHAPE;
    }

    for (size_t row = 0; row < rows; ++row) {
        const float *input_row = matrix->data + row * columns;
        for (size_t column = 0; column < columns; ++column) {
            out->data[column * rows + row] = input_row[column];
        }
    }
    return NEURO_STATUS_OK;
}

NeuroStatus neuro_tensor_add_bias(NeuroTensor *out,
                                 const NeuroTensor *matrix,
                                 const NeuroTensor *bias)
{
    if (out == NULL || matrix == NULL || bias == NULL) {
        return NEURO_STATUS_INVALID_ARGUMENT;
    }

    const size_t rows = matrix->shape.dimensions[0];
    const size_t columns = matrix->shape.dimensions[1];
    if (!neuro_tensor_same_shape(out, matrix) || matrix->shape.rank != 2 ||
        bias->shape.rank != 1 || bias->shape.dimensions[0] != columns) {
        return NEURO_STATUS_INVALID_SHAPE;
    }

    for (size_t row = 0; row < rows; ++row) {
        const float *input_row = matrix->data + row * columns;
        float *out_row = out->data + row * columns;
        for (size_t column = 0; column < columns; ++column) {
            out_row[column] = input_row[column] + bias->data[column];
        }
    }
    return NEURO_STATUS_OK;
}
