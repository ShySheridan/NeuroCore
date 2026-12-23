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
 * out_loss не должен указывать внутрь тензоров. При ошибке он сохраняется. */
NeuroStatus neuro_loss_from_logits(float *out_loss,
                                   NeuroLossKind loss,
                                   const struct NeuroTensor *logits,
                                   const struct NeuroTensor *targets);

/* Вычисляет градиент по логитам из вероятностей после сигмоиды или Softmax.
 * Для BCE он равен (probabilities - targets) / B. Для Softmax градиент
 * нецелевого класса равен его вероятности, делённой на B. Для целевого
 * класса берётся отрицательная сумма остальных вероятностей, делённая на B.
 * Формы всех тензоров совпадают. Вероятности лежат в [0, 1]. Для Softmax
 * сумма строки отличается от 1 не более чем на 8 * FLT_EPSILON.
 * Для BCE округлённая до 1 вероятность при метке 1 даёт нулевой градиент.
 * Результат можно записать в тензор вероятностей или меток.
 * При ошибке содержимое выхода сохраняется. */
NeuroStatus neuro_loss_logits_gradient(struct NeuroTensor *out,
                                       NeuroLossKind loss,
                                       const struct NeuroTensor *probabilities,
                                       const struct NeuroTensor *targets);

#endif
