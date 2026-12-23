#ifndef NEUROCORE_DENSE_H
#define NEUROCORE_DENSE_H

#include "tensor.h"

/* Для обоих проходов требуются конечные значения. Неконечный результат
 * даёт NEURO_STATUS_INVALID_DATA. При любой ошибке выходы сохраняются.
 * Для проверки до публикации результатов выделяются временные тензоры. */

/* Вычисляет out [B, H] = inputs [B, D] * weights [D, H] + bias [H].
 * Результат записывается в отдельный заранее выделенный тензор. */
NeuroStatus neuro_dense_forward(struct NeuroTensor *out,
                                const struct NeuroTensor *inputs,
                                const struct NeuroTensor *weights,
                                const struct NeuroTensor *bias);

/* Применяет входящий градиент [B, H]. Градиенты по весам и смещениям имеют
 * формы [D, H] и [H]. Для градиента по входам передайте отдельный тензор
 * [B, D] или NULL. Все выходные тензоры используют отдельные буферы. */
NeuroStatus neuro_dense_backward(struct NeuroTensor *grad_inputs,
                                 struct NeuroTensor *grad_weights,
                                 struct NeuroTensor *grad_bias,
                                 const struct NeuroTensor *upstream,
                                 const struct NeuroTensor *inputs,
                                 const struct NeuroTensor *weights);

#endif
