#include "matmul_internal.h"

#if NEUROCORE_HAS_ARM64_MATMUL
#include <arm_neon.h>
#include <math.h>

void neuro_matmul_neon_kernel(float *out, const float *left, const float *right,
                             size_t rows, size_t inner_size, size_t columns)
{
    const size_t vector_columns = columns - columns % 4;
    for (size_t row = 0; row < rows; ++row) {
        const float *left_row = left + row * inner_size;
        float *out_row = out + row * columns;
        size_t column = 0;

        /* Четыре соседних столбца образуют один вектор результата. */
        for (; column < vector_columns; column += 4) {
            float32x4_t sum = vdupq_n_f32(0.0f);
            for (size_t index = 0; index < inner_size; ++index) {
                const float32x4_t values = vld1q_f32(right + index * columns + column);
                sum = vfmaq_n_f32(sum, values, left_row[index]);
            }
            vst1q_f32(out_row + column, sum);
        }

        /* В хвосте читаем и записываем только существующие столбцы. */
        for (; column < columns; ++column) {
            float sum = 0.0f;
            for (size_t index = 0; index < inner_size; ++index) {
                sum = fmaf(left_row[index], right[index * columns + column], sum);
            }
            out_row[column] = sum;
        }
    }
}
#endif
