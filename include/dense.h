#ifndef NEUROCORE_DENSE_H
#define NEUROCORE_DENSE_H

#include "tensor.h"

/* Вычисляет out [B, H] = inputs [B, D] * weights [D, H] + bias [H].
 * Результат записывается в отдельный заранее выделенный тензор. */
NeuroStatus neuro_dense_forward(NeuroTensor *out,
                                const NeuroTensor *inputs,
                                const NeuroTensor *weights,
                                const NeuroTensor *bias);

/* Применяет входящий градиент [B, H]. Градиенты по весам и смещениям имеют
 * формы [D, H] и [H]. Для градиента по входам передайте отдельный тензор
 * [B, D] или NULL. Все выходные тензоры используют отдельные буферы. */
NeuroStatus neuro_dense_backward(NeuroTensor *grad_inputs,
                                 NeuroTensor *grad_weights,
                                 NeuroTensor *grad_bias,
                                 const NeuroTensor *upstream,
                                 const NeuroTensor *inputs,
                                 const NeuroTensor *weights);

#endif
