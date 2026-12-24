#if defined(__APPLE__)
#define _POSIX_C_SOURCE 200809L
#endif

#include "tensor_internal.h"

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _MSC_VER
#include <malloc.h>
#endif

#if defined(__FAST_MATH__) ||                                                  \
    (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__)
#error                                                                         \
    "NeuroCore requires finite-value checks. Disable fast-math and finite-math-only."
#endif

_Static_assert(CHAR_BIT == 8 && sizeof(float) == 4 && FLT_RADIX == 2 &&
                   FLT_MANT_DIG == 24 && FLT_MIN_EXP == -125 &&
                   FLT_MAX_EXP == 128,
               "NeuroCore requires a binary32 float");
_Static_assert(sizeof(double) == 8 && DBL_MANT_DIG == 53 &&
                   DBL_MIN_EXP == -1021 && DBL_MAX_EXP == 1024,
               "NeuroCore requires a binary64 double");

struct NeuroTensor {
  struct NeuroTensorShape shape;
  size_t element_count;
  size_t capacity;
  _Alignas(NEURO_TENSOR_ALIGNMENT) float data[];
};

bool neuro_tensor_same_shape(const struct NeuroTensor *const left,
                             const struct NeuroTensor *const right) {
  return left->shape.rank == right->shape.rank &&
         left->shape.dimensions[0] == right->shape.dimensions[0] &&
         left->shape.dimensions[1] == right->shape.dimensions[1];
}

static NeuroStatus tensor_layout(struct NeuroTensorShape *const normalized,
                                 size_t *const count,
                                 struct NeuroTensorShape shape) {
  if (shape.rank > NEURO_TENSOR_MAX_RANK) {
    return NEURO_STATUS_INVALID_SHAPE;
  }

  *normalized = (struct NeuroTensorShape){.rank = shape.rank};
  size_t elements = 1;
  for (size_t axis = 0; axis < shape.rank; ++axis) {
    const size_t dimension = shape.dimensions[axis];
    if (dimension == 0) {
      return NEURO_STATUS_INVALID_SHAPE;
    }
    if (elements > SIZE_MAX / dimension) {
      return NEURO_STATUS_SIZE_OVERFLOW;
    }
    normalized->dimensions[axis] = dimension;
    elements *= dimension;
  }

  /* aligned_alloc требует размер, кратный выравниванию. */
  const size_t overhead =
      sizeof(struct NeuroTensor) + NEURO_TENSOR_ALIGNMENT - 1;
  if (elements > (SIZE_MAX - overhead) / sizeof(float)) {
    return NEURO_STATUS_SIZE_OVERFLOW;
  }
  *count = elements;
  return NEURO_STATUS_OK;
}

static struct NeuroTensor *allocate_tensor(size_t count) {
  const size_t bytes = sizeof(struct NeuroTensor) + count * sizeof(float);
  const size_t rounded = (bytes + NEURO_TENSOR_ALIGNMENT - 1) /
                         NEURO_TENSOR_ALIGNMENT * NEURO_TENSOR_ALIGNMENT;
#ifdef NEUROCORE_TRACE_TENSOR_ALLOCATIONS
  neuro_trace_tensor_allocation();
#endif
#ifdef _MSC_VER
  return _aligned_malloc(rounded, NEURO_TENSOR_ALIGNMENT);
#elif defined(__APPLE__)
  void *storage = NULL;
  return posix_memalign(&storage, NEURO_TENSOR_ALIGNMENT, rounded) == 0
             ? storage
             : NULL;
#else
  return aligned_alloc(NEURO_TENSOR_ALIGNMENT, rounded);
#endif
}

static void release_tensor(struct NeuroTensor *const tensor) {
#ifdef _MSC_VER
  _aligned_free(tensor);
#else
  free(tensor);
#endif
}

NeuroStatus neuro_tensor_prepare(struct NeuroTensor **const out,
                                 struct NeuroTensorShape shape) {
  if (out == NULL) {
    return NEURO_STATUS_INVALID_ARGUMENT;
  }
  struct NeuroTensorShape normalized;
  size_t count = 0;
  const NeuroStatus status = tensor_layout(&normalized, &count, shape);
  if (status != NEURO_STATUS_OK) {
    return status;
  }

  if (*out == NULL || (*out)->capacity < count) {
    struct NeuroTensor *const tensor = allocate_tensor(count);
    if (tensor == NULL) {
      return NEURO_STATUS_OUT_OF_MEMORY;
    }
    tensor->capacity = count;
    release_tensor(*out);
    *out = tensor;
  }
  (*out)->shape = normalized;
  (*out)->element_count = count;
  return NEURO_STATUS_OK;
}

NeuroStatus neuro_tensor_create(struct NeuroTensor **const out,
                                struct NeuroTensorShape shape) {
  if (out == NULL || *out != NULL) {
    return NEURO_STATUS_INVALID_ARGUMENT;
  }
  const NeuroStatus status = neuro_tensor_prepare(out, shape);
  return status == NEURO_STATUS_OK ? neuro_tensor_fill(*out, 0.0f) : status;
}

NeuroStatus neuro_tensor_clone(struct NeuroTensor **const out,
                               const struct NeuroTensor *const source) {
  if (source == NULL || out == NULL || *out != NULL) {
    return NEURO_STATUS_INVALID_ARGUMENT;
  }

  const NeuroStatus status = neuro_tensor_prepare(out, source->shape);
  if (status != NEURO_STATUS_OK) {
    return status;
  }

  memcpy((*out)->data, source->data, source->element_count * sizeof(float));
  return NEURO_STATUS_OK;
}

void neuro_tensor_destroy(struct NeuroTensor **const tensor) {
  if (tensor == NULL) {
    return;
  }

  release_tensor(*tensor);
  *tensor = NULL;
}

NeuroStatus neuro_tensor_fill(struct NeuroTensor *const tensor, float value) {
  if (tensor == NULL) {
    return NEURO_STATUS_INVALID_ARGUMENT;
  }

  for (size_t index = 0; index < tensor->element_count; ++index) {
    tensor->data[index] = value;
  }

  return NEURO_STATUS_OK;
}

NeuroStatus neuro_tensor_copy(struct NeuroTensor *const destination,
                              const struct NeuroTensor *const source) {
  if (destination == NULL || source == NULL) {
    return NEURO_STATUS_INVALID_ARGUMENT;
  }

  if (!neuro_tensor_same_shape(destination, source)) {
    return NEURO_STATUS_INVALID_SHAPE;
  }

  memmove(destination->data, source->data,
          source->element_count * sizeof(float));
  return NEURO_STATUS_OK;
}

struct NeuroTensorShape
neuro_tensor_shape(const struct NeuroTensor *const tensor) {
  return tensor != NULL
             ? tensor->shape
             : (struct NeuroTensorShape){.rank = NEURO_TENSOR_MAX_RANK + 1};
}

size_t neuro_tensor_element_count(const struct NeuroTensor *const tensor) {
  return tensor != NULL ? tensor->element_count : 0;
}

float *neuro_tensor_data(struct NeuroTensor *const tensor) {
  return tensor != NULL ? tensor->data : NULL;
}

const float *neuro_tensor_const_data(const struct NeuroTensor *const tensor) {
  return tensor != NULL ? tensor->data : NULL;
}

bool neuro_tensor_contains(const struct NeuroTensor *const tensor,
                           const float *const value) {
  if (tensor == NULL || value == NULL) {
    return false;
  }
#if defined(UINTPTR_MAX) &&                                                    \
    (defined(__APPLE__) || defined(__linux__) || defined(_WIN32))
  /* value может указывать за пределы тензора. На платформах с линейной
   * адресацией проверяем диапазон по целочисленным адресам. */
  const uintptr_t start = (uintptr_t)tensor->data;
  const uintptr_t address = (uintptr_t)value;
  return address >= start &&
         address - start < tensor->element_count * sizeof(float);
#else
  for (size_t i = 0; i < tensor->element_count; ++i) {
    if (value == &tensor->data[i]) {
      return true;
    }
  }
  return false;
#endif
}

bool neuro_tensor_is_finite(const struct NeuroTensor *const tensor) {
  for (size_t index = 0; index < tensor->element_count; ++index) {
    if (!isfinite(tensor->data[index])) {
      return false;
    }
  }
  return true;
}

static NeuroStatus validate_elementwise(const struct NeuroTensor *const out,
                                        const struct NeuroTensor *const left,
                                        const struct NeuroTensor *const right) {
  if (out == NULL || left == NULL || right == NULL) {
    return NEURO_STATUS_INVALID_ARGUMENT;
  }
  if (!neuro_tensor_same_shape(out, left) ||
      !neuro_tensor_same_shape(out, right)) {
    return NEURO_STATUS_INVALID_SHAPE;
  }
  return NEURO_STATUS_OK;
}

NeuroStatus neuro_tensor_add(struct NeuroTensor *const out,
                             const struct NeuroTensor *const left,
                             const struct NeuroTensor *const right) {
  const NeuroStatus status = validate_elementwise(out, left, right);
  if (status != NEURO_STATUS_OK) {
    return status;
  }

  for (size_t index = 0; index < out->element_count; ++index) {
    out->data[index] = left->data[index] + right->data[index];
  }
  return NEURO_STATUS_OK;
}

NeuroStatus neuro_tensor_subtract(struct NeuroTensor *const out,
                                  const struct NeuroTensor *const left,
                                  const struct NeuroTensor *const right) {
  const NeuroStatus status = validate_elementwise(out, left, right);
  if (status != NEURO_STATUS_OK) {
    return status;
  }

  for (size_t index = 0; index < out->element_count; ++index) {
    out->data[index] = left->data[index] - right->data[index];
  }
  return NEURO_STATUS_OK;
}

NeuroStatus neuro_tensor_multiply(struct NeuroTensor *const out,
                                  const struct NeuroTensor *const left,
                                  const struct NeuroTensor *const right) {
  const NeuroStatus status = validate_elementwise(out, left, right);
  if (status != NEURO_STATUS_OK) {
    return status;
  }

  for (size_t index = 0; index < out->element_count; ++index) {
    out->data[index] = left->data[index] * right->data[index];
  }
  return NEURO_STATUS_OK;
}

NeuroStatus neuro_tensor_scale(struct NeuroTensor *const out,
                               const struct NeuroTensor *const input,
                               float factor) {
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

NeuroStatus neuro_tensor_sum(float *const out_sum,
                             const struct NeuroTensor *const input) {
  if (out_sum == NULL || input == NULL ||
      neuro_tensor_contains(input, out_sum)) {
    return NEURO_STATUS_INVALID_ARGUMENT;
  }

  float sum = 0.0f;
  for (size_t index = 0; index < input->element_count; ++index) {
    sum += input->data[index];
  }
  *out_sum = sum;
  return NEURO_STATUS_OK;
}

NeuroStatus neuro_tensor_sum_rows(struct NeuroTensor *const out,
                                  const struct NeuroTensor *const matrix) {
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
    const float *const input_row = matrix->data + row * columns;
    for (size_t column = 0; column < columns; ++column) {
      out->data[column] += input_row[column];
    }
  }
  return NEURO_STATUS_OK;
}

NeuroStatus neuro_tensor_transpose(struct NeuroTensor *const out,
                                   const struct NeuroTensor *const matrix) {
  if (out == NULL || matrix == NULL || out == matrix) {
    return NEURO_STATUS_INVALID_ARGUMENT;
  }

  const size_t rows = matrix->shape.dimensions[0];
  const size_t columns = matrix->shape.dimensions[1];
  if (matrix->shape.rank != 2 || out->shape.rank != 2 ||
      out->shape.dimensions[0] != columns || out->shape.dimensions[1] != rows) {
    return NEURO_STATUS_INVALID_SHAPE;
  }

  for (size_t column = 0; column < columns; ++column) {
    for (size_t row = 0; row < rows; ++row) {
      out->data[column * rows + row] = matrix->data[row * columns + column];
    }
  }
  return NEURO_STATUS_OK;
}

NeuroStatus neuro_tensor_add_bias(struct NeuroTensor *const out,
                                  const struct NeuroTensor *const matrix,
                                  const struct NeuroTensor *const bias) {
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
    const float *const input_row = matrix->data + row * columns;
    float *const out_row = out->data + row * columns;
    for (size_t column = 0; column < columns; ++column) {
      out_row[column] = input_row[column] + bias->data[column];
    }
  }
  return NEURO_STATUS_OK;
}
