#ifndef NEUROCORE_OPTIMIZER_INTERNAL_H
#define NEUROCORE_OPTIMIZER_INTERNAL_H

#include <math.h>
#include <stdbool.h>

#include "optimizer.h"

static inline bool neuro_sgd_learning_rate_valid(float learning_rate) {
  return learning_rate > 0.0f && isfinite(learning_rate);
}

/* Проверка отделена от записи, чтобы сеть могла обновить все параметры вместе.
 */
NeuroStatus neuro_sgd_check_step(const struct NeuroTensor *parameters,
                                 const struct NeuroTensor *gradients,
                                 float learning_rate);
void neuro_sgd_apply_step(struct NeuroTensor *parameters,
                          const struct NeuroTensor *gradients,
                          float learning_rate);

#endif
