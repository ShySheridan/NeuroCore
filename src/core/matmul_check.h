#ifndef NEUROCORE_MATMUL_CHECK_H
#define NEUROCORE_MATMUL_CHECK_H

#include <math.h>
#include <stdbool.h>
#include <stdint.h>

#include "tensor.h"

struct MatmulShape {
  size_t rows;
  size_t inner_size;
  size_t columns;
};

struct MatmulErrors {
  double max_absolute;
  double max_relative;
  size_t first_mismatch;
};

static inline struct NeuroTensorShape matrix_shape(size_t rows,
                                                   size_t columns) {
  return (struct NeuroTensorShape){.rank = 2, .dimensions = {rows, columns}};
}

static inline void fill_matrix(struct NeuroTensor *const matrix,
                               size_t offset) {
  /* За полный период из 257 элементов каждый числитель от −128 до 128
   * встречается один раз. Делитель 113 даёт значения с округлением в float. */
  enum { STEP = 17, PERIOD = 257, SCALE = 113 };
  float *const values = neuro_tensor_data(matrix);
  const size_t count = neuro_tensor_element_count(matrix);
  for (size_t i = 0; i < count; ++i) {
    const int_fast32_t numerator =
        (int_fast32_t)((i * STEP + offset) % PERIOD) - PERIOD / 2;
    values[i] = (float)numerator / (float)SCALE;
  }
}

static inline double matmul_tolerance(double reference) {
  return 1e-4 + 1e-5 * fabs(reference);
}

static inline struct MatmulErrors matmul_errors(const float *const out,
                                                const float *const reference,
                                                size_t count) {
  struct MatmulErrors errors = {.first_mismatch = count};
  for (size_t i = 0; i < count; ++i) {
    const double magnitude = fabs((double)reference[i]);
    const double error = fabs((double)out[i] - (double)reference[i]);
    if (!isfinite(error) || error > matmul_tolerance(magnitude)) {
      errors.first_mismatch = i;
      break;
    }
    errors.max_absolute = fmax(errors.max_absolute, error);
    if (magnitude > 0) {
      errors.max_relative = fmax(errors.max_relative, error / magnitude);
    }
  }
  return errors;
}

static inline bool matmul_matches_double(const float *const out,
                                         const float *const left,
                                         const float *const right,
                                         struct MatmulShape shape) {
  for (size_t row = 0; row < shape.rows; ++row) {
    for (size_t col = 0; col < shape.columns; ++col) {
      double dot = 0;
      for (size_t k = 0; k < shape.inner_size; ++k) {
        dot += (double)left[row * shape.inner_size + k] *
               (double)right[k * shape.columns + col];
      }
      const double error = fabs((double)out[row * shape.columns + col] - dot);
      if (!(error <= matmul_tolerance(dot))) {
        return false;
      }
    }
  }
  return true;
}

#endif
