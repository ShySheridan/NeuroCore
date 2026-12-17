#ifndef NEUROCORE_OPTIMIZER_H
#define NEUROCORE_OPTIMIZER_H

#include "tensor.h"

/* Поэлементно вычитает learning_rate * gradients из parameters. Формы
 * совпадают. Шаг обучения положителен и конечен. Градиенты уже усреднены,
 * если вычисление требовало усреднения. При ошибке параметры сохраняются. */
NeuroStatus neuro_sgd_step(NeuroTensor *parameters,
                           const NeuroTensor *gradients,
                           float learning_rate);

#endif
