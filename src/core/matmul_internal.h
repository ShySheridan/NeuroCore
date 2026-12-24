#ifndef NEUROCORE_MATMUL_INTERNAL_H
#define NEUROCORE_MATMUL_INTERNAL_H

#include "matmul.h"

#if defined(NEUROCORE_TEST_MATMUL_ROUTE) ||                                    \
    (defined(NEUROCORE_BUILD_ARM64_MATMUL) && defined(__aarch64__) &&          \
     defined(__ARM_NEON))
#define NEUROCORE_HAS_ARM64_MATMUL 1
#else
#define NEUROCORE_HAS_ARM64_MATMUL 0
#endif

#if defined(NEUROCORE_REQUIRE_ARM64_MATMUL) && !NEUROCORE_HAS_ARM64_MATMUL
#error The requested matmul backend requires ARM64 with NEON
#endif

enum {
  NEURO_TILE_ROWS = 4,
  NEURO_TILE_COLUMNS = 16,
  NEURO_OUTPUT_COLUMNS = 10
};
/* Ядра принимают непрерывные матрицы [M, K] и [K, N] с построчным
 * хранением. Для результата нужен отдельный буфер [M, N]. */
typedef void (*NeuroMatmulKernel)(float *, const float *, const float *, size_t,
                                  size_t, size_t);
typedef void (*NeuroMatmulTile)(float *, const float *, const float *, size_t,
                                size_t);

/* Последние блоки сдвигаются к нижней и правой границам. Пересечение безопасно,
 * поскольку каждый блок перезаписывает результат и читает только входы. */
static inline bool neuro_matmul_tiles(float *restrict const out,
                                      const float *const left,
                                      const float *const right, size_t rows,
                                      size_t inner_size, size_t columns,
                                      const NeuroMatmulTile tile) {
  if (rows < NEURO_TILE_ROWS || columns < NEURO_TILE_COLUMNS) {
    return false;
  }

  const size_t last_row = rows - NEURO_TILE_ROWS;
  const size_t last_column = columns - NEURO_TILE_COLUMNS;
  for (size_t i = 0; i < rows; i += NEURO_TILE_ROWS) {
    const size_t row = i < last_row ? i : last_row;
    for (size_t j = 0; j < columns; j += NEURO_TILE_COLUMNS) {
      const size_t col = j < last_column ? j : last_column;
      tile(out + row * columns + col, left + row * inner_size, right + col,
           inner_size, columns);
    }
  }
  return true;
}

NeuroMatmulKernel neuro_matmul_select_kernel(NeuroMatmulBackend backend);

#if NEUROCORE_HAS_ARM64_MATMUL
void neuro_matmul_neon_kernel(float *out, const float *left, const float *right,
                              size_t rows, size_t inner_size, size_t columns);
void neuro_matmul_arm64_kernel(float *out, const float *left,
                               const float *right, size_t rows,
                               size_t inner_size, size_t columns);
#endif

#endif
