#ifndef NEUROCORE_OPTIMIZER_H
#define NEUROCORE_OPTIMIZER_H

#include "tensor.h"

/* Поэлементно вычитает learning_rate * gradients из parameters. Формы
 * совпадают. parameters и gradients могут обозначать один тензор.
 * Шаг обучения положителен и конечен. При ошибке параметры сохраняются. */
NeuroStatus neuro_sgd_step(struct NeuroTensor *parameters,
                           const struct NeuroTensor *gradients,
                           float learning_rate);

#endif
