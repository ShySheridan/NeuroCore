#ifndef NEUROCORE_ACTIVATION_H
#define NEUROCORE_ACTIVATION_H

#include "tensor.h"

/* При ошибке все функции активации сохраняют содержимое выхода. */

/* ReLU и Sigmoid принимают конечные входные значения.
 * Формы входа и выхода совпадают. Допустима запись на месте. */
NeuroStatus neuro_relu(struct NeuroTensor *out,
                       const struct NeuroTensor *input);
NeuroStatus neuro_sigmoid(struct NeuroTensor *out,
                          const struct NeuroTensor *input);

/* Пропускает входящий градиент там, где значение до активации строго
 * положительно. Все три тензора имеют одинаковую форму. Допустима запись
 * результата в один из входных тензоров. */
NeuroStatus neuro_relu_backward(struct NeuroTensor *out,
                                const struct NeuroTensor *upstream,
                                const struct NeuroTensor *preactivation);

/* Нормализует каждую строку матрицы конечных логитов [B, K].
 * Результат имеет ту же форму. Допустима запись на месте. */
NeuroStatus neuro_softmax(struct NeuroTensor *out,
                          const struct NeuroTensor *logits);

#endif
