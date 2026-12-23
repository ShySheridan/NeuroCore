#ifndef NEUROCORE_LOSS_INTERNAL_H
#define NEUROCORE_LOSS_INTERNAL_H

#include "loss.h"

/* Преобразует рабочий буфер логитов в dZ и возвращает среднюю потерю.
 * Для Softmax можно дополнительно сохранить нецелевые dZ в double[B * (K - 1)]
 * в порядке столбцов, пропуская целевой класс каждой строки.
 * При ошибке out_loss сохраняется, содержимое рабочего буфера не определено. */
NeuroStatus neuro_loss_backward_from_logits(float *out_loss,
                                            NeuroLossKind loss,
                                            struct NeuroTensor *logits,
                                            const struct NeuroTensor *targets,
                                            double *non_target);

/* Вычисляет среднюю потерю и заменяет рабочие логиты вероятностями.
 * При ошибке out_loss сохраняется, рабочий буфер может быть изменён. */
NeuroStatus neuro_loss_evaluate_from_logits(float *out_loss,
                                            NeuroLossKind loss,
                                            struct NeuroTensor *logits,
                                            const struct NeuroTensor *targets);

#endif
