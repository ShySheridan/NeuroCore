#ifndef NEUROCORE_LOGITS_INTERNAL_H
#define NEUROCORE_LOGITS_INTERNAL_H

#include <math.h>
#include <stddef.h>

enum { NEURO_CACHED_WEIGHTS = 16 };

struct NeuroLogitSum {
  double maximum;
  double tail;
  double weights[NEURO_CACHED_WEIGHTS];
};

/* Исключаем один максимум, чтобы log1p сохранил малые слагаемые. */
static inline void neuro_shifted_exponentials(struct NeuroLogitSum *const sum,
                                              const float *const logits,
                                              size_t columns) {
  size_t max_column = 0;
  for (size_t column = 1; column < columns; ++column) {
    if (logits[column] > logits[max_column]) {
      max_column = column;
    }
  }

  sum->maximum = (double)logits[max_column];
  sum->tail = 0.0;
  for (size_t column = 0; column < columns; ++column) {
    const double weight =
        column == max_column ? 1.0 : exp((double)logits[column] - sum->maximum);
    if (column != max_column) {
      sum->tail += weight;
    }
    if (column < NEURO_CACHED_WEIGHTS) {
      sum->weights[column] = weight;
    }
  }
}

/* Первые 16 весов строки берём из кэша. Начиная с 17-го столбца
 * вычисляем веса повторно в double без выделения памяти. */
static inline double neuro_logit_weight(const struct NeuroLogitSum *const sum,
                                        const float *const logits,
                                        size_t column) {
  return column < NEURO_CACHED_WEIGHTS
             ? sum->weights[column]
             : exp((double)logits[column] - sum->maximum);
}

static inline void
neuro_normalize_logits(float *const out, const float *const logits,
                       size_t columns, const struct NeuroLogitSum *const sum) {
  const double inverse_sum = 1.0 / (1.0 + sum->tail);
  for (size_t column = 0; column < columns; ++column) {
    out[column] =
        (float)(neuro_logit_weight(sum, logits, column) * inverse_sum);
  }
}

static inline double neuro_sigmoid_from_decay(double logit, double decay) {
  return (logit >= 0.0 ? 1.0 : decay) / (1.0 + decay);
}

#endif
