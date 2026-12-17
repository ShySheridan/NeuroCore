#ifndef NEUROCORE_LOSS_H
#define NEUROCORE_LOSS_H

#include "tensor.h"

typedef enum {
    NEURO_LOSS_BINARY_CROSS_ENTROPY,
    NEURO_LOSS_CATEGORICAL_CROSS_ENTROPY,
} NeuroLossKind;

/* Вычисляет кросс-энтропию по логитам и усредняет её по батчу. Для BCE
 * передаются матрицы [B, 1] с бинарными метками. Для категориальной
 * кросс-энтропии передаются матрицы [B, K], где K >= 2, а метка класса
 * представлена вектором с единицей на позиции этого класса. Логиты должны
 * быть конечны, а средние потери должны помещаться в float.
 * При ошибке значение out_loss сохраняется. */
NeuroStatus neuro_loss_from_logits(float *out_loss,
                                    NeuroLossKind loss,
                                    const NeuroTensor *logits,
                                    const NeuroTensor *targets);

/* Вычисляет градиент по логитам из вероятностей после сигмоиды или Softmax
 * по формуле (probabilities - targets) / B. Формы всех тензоров совпадают.
 * Вероятности лежат в [0, 1], а к меткам применяются правила функции потерь.
 * Результат можно записать в тензор вероятностей или меток. */
NeuroStatus neuro_loss_logits_gradient(NeuroTensor *out,
                                       NeuroLossKind loss,
                                       const NeuroTensor *probabilities,
                                       const NeuroTensor *targets);

#endif
