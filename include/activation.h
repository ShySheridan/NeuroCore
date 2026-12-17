#ifndef NEUROCORE_ACTIVATION_H
#define NEUROCORE_ACTIVATION_H

#include "tensor.h"

/* ReLU и Sigmoid принимают тензоры одинаковой формы с конечными значениями.
 * Допустима запись на месте. */
NeuroStatus neuro_relu(NeuroTensor *out, const NeuroTensor *input);
NeuroStatus neuro_sigmoid(NeuroTensor *out, const NeuroTensor *input);

/* Пропускает входящий градиент там, где значение до активации строго
 * положительно. Все три тензора имеют одинаковую форму. Допустима запись
 * результата в один из входных тензоров. */
NeuroStatus neuro_relu_backward(NeuroTensor *out,
                                const NeuroTensor *upstream,
                                const NeuroTensor *preactivation);

/* Нормализует каждую строку матрицы конечных логитов [B, K].
 * Результат имеет ту же форму. Допустима запись на месте. */
NeuroStatus neuro_softmax(NeuroTensor *out, const NeuroTensor *logits);

#endif
