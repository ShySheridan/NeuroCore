#include "matmul_internal.h"

#if NEUROCORE_HAS_ARM64_MATMUL
#include <math.h>

#include <arm_neon.h>

enum { LANES = 4, TILE_VECTORS = NEURO_TILE_COLUMNS / LANES };

/* Выходной слой MNIST. Два хвостовых элемента используют тот же проход по k. */
static void multiply_ten_columns(float *restrict const out,
                                 const float *const left,
                                 const float *const right, size_t rows,
                                 size_t inner_size) {
  for (size_t row = 0; row < rows; ++row) {
    float32x4_t first = vdupq_n_f32(0.0f);
    float32x4_t second = vdupq_n_f32(0.0f);
    float tail0 = 0.0f;
    float tail1 = 0.0f;
    for (size_t k = 0; k < inner_size; ++k) {
      const float scalar = left[row * inner_size + k];
      const float *const weights = right + k * NEURO_OUTPUT_COLUMNS;
      first = vfmaq_n_f32(first, vld1q_f32(weights), scalar);
      second = vfmaq_n_f32(second, vld1q_f32(weights + LANES), scalar);
      tail0 = fmaf(scalar, weights[2 * LANES], tail0);
      tail1 = fmaf(scalar, weights[2 * LANES + 1], tail1);
    }
    float *const result = out + row * NEURO_OUTPUT_COLUMNS;
    vst1q_f32(result, first);
    vst1q_f32(result + LANES, second);
    result[2 * LANES] = tail0;
    result[2 * LANES + 1] = tail1;
  }
}

/* Для блока 4×16 используются 16 векторных аккумуляторов. На каждом шаге k
 * четыре вектора правой матрицы загружаются один раз для всех строк блока. */
static inline void multiply_tile(float *restrict const out,
                                 const float *const left,
                                 const float *const right, size_t inner_size,
                                 size_t columns) {
  float32x4_t sums[NEURO_TILE_ROWS][TILE_VECTORS] = {0};
  for (size_t k = 0; k < inner_size; ++k) {
    float32x4_t weights[TILE_VECTORS];
    for (size_t v = 0; v < TILE_VECTORS; ++v) {
      weights[v] = vld1q_f32(right + k * columns + LANES * v);
    }
    for (size_t r = 0; r < NEURO_TILE_ROWS; ++r) {
      const float scalar = left[r * inner_size + k];
      for (size_t v = 0; v < TILE_VECTORS; ++v) {
        sums[r][v] = vfmaq_n_f32(sums[r][v], weights[v], scalar);
      }
    }
  }

  for (size_t r = 0; r < NEURO_TILE_ROWS; ++r) {
    for (size_t v = 0; v < TILE_VECTORS; ++v) {
      vst1q_f32(out + r * columns + LANES * v, sums[r][v]);
    }
  }
}

static inline void multiply_row(float *restrict const out,
                                const float *const left,
                                const float *const right, size_t inner_size,
                                size_t columns) {
  const size_t vector_end = columns - columns % LANES;
  for (size_t col = 0; col < vector_end; col += LANES) {
    float32x4_t sum = vdupq_n_f32(0.0f);
    for (size_t k = 0; k < inner_size; ++k) {
      const float32x4_t values = vld1q_f32(right + k * columns + col);
      sum = vfmaq_n_f32(sum, values, left[k]);
    }
    vst1q_f32(out + col, sum);
  }

  for (size_t col = vector_end; col < columns; ++col) {
    float sum = 0.0f;
    for (size_t k = 0; k < inner_size; ++k) {
      sum = fmaf(left[k], right[k * columns + col], sum);
    }
    out[col] = sum;
  }
}

void neuro_matmul_neon_kernel(float *restrict const out,
                              const float *const left, const float *const right,
                              size_t rows, size_t inner_size, size_t columns) {
  if (columns == NEURO_OUTPUT_COLUMNS) {
    multiply_ten_columns(out, left, right, rows, inner_size);
    return;
  }

  if (neuro_matmul_tiles(out, left, right, rows, inner_size, columns,
                         multiply_tile)) {
    return;
  }

  for (size_t row = 0; row < rows; ++row) {
    multiply_row(out + row * columns, left + row * inner_size, right,
                 inner_size, columns);
  }
}
#endif
