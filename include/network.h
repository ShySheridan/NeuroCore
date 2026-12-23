#ifndef NEUROCORE_NETWORK_H
#define NEUROCORE_NETWORK_H

#include <stdint.h>

#include "loss.h"

struct NeuroNetwork;
struct NeuroEvaluation;

struct NeuroNetworkConfig {
    size_t input_size;
    size_t hidden_size;
    size_t output_size;
    NeuroLossKind loss;
    uint64_t seed;
};

struct NeuroTrainingConfig {
    size_t epochs;
    size_t batch_size;
    float learning_rate;
};

/* Сеть владеет обоими полносвязными слоями. В скрытом слое используется ReLU.
 * Для BCE выходной слой использует сигмоиду с одним выходом. Для
 * категориальной кросс-энтропии применяется Softmax с двумя или более
 * выходами. Указатель-владелец изначально равен NULL. Веса инициализируются
 * по He и Xavier с заданным seed, смещения заполняются нулями. */
NeuroStatus neuro_network_create(struct NeuroNetwork **out, struct NeuroNetworkConfig config);
void neuro_network_destroy(struct NeuroNetwork **network);

/* Копирует параметры W1 [D, H], b1 [H], W2 [H, K] и b2 [K] в сеть.
 * Все значения конечны. При ошибке прежние параметры сохраняются. */
NeuroStatus neuro_network_set_parameters(struct NeuroNetwork *network,
                                         const struct NeuroTensor *hidden_weights,
                                         const struct NeuroTensor *hidden_bias,
                                         const struct NeuroTensor *output_weights,
                                         const struct NeuroTensor *output_bias);

/* Для батча [B, input_size] записывает вероятности в отдельный [B, output_size]. */
NeuroStatus neuro_network_predict(struct NeuroTensor *out,
                                  const struct NeuroNetwork *network,
                                  const struct NeuroTensor *inputs);

/* Во всех вызовах с out_loss выделите отдельный float вне входных,
 * целевых и выходных тензоров. Пересечение даёт INVALID_ARGUMENT. */

/* Записывает вероятности в отдельный тензор и среднюю потерю по батчу
 * в out_loss. При ошибке оба выхода сохраняют значения. */
NeuroStatus neuro_network_evaluate(struct NeuroTensor *out_probabilities,
                                   float *out_loss,
                                   const struct NeuroNetwork *network,
                                   const struct NeuroTensor *inputs,
                                   const struct NeuroTensor *targets);

/* Передайте адрес указателя-владельца со значением NULL. Буферы растут
 * по мере необходимости. Один объект можно переиспользовать последовательно
 * с разными сетями. Сроки жизни объекта оценки и сети независимы.
 * Для одновременных вызовов нужны отдельные объекты оценки. */
NeuroStatus neuro_evaluation_create(struct NeuroEvaluation **out);
void neuro_evaluation_destroy(struct NeuroEvaluation **evaluation);

/* Контракт neuro_network_evaluate с повторным использованием буферов.
 * После ошибки следующий вызов может использовать тот же объект оценки. */
NeuroStatus neuro_network_evaluate_batch(struct NeuroTensor *out_probabilities,
                                         float *out_loss,
                                         const struct NeuroNetwork *network,
                                         const struct NeuroTensor *inputs,
                                         const struct NeuroTensor *targets,
                                         struct NeuroEvaluation *evaluation);

/* Обновляет модель по одному батчу и записывает средние потери до обновления.
 * Сеть переиспользует временные буферы до её уничтожения.
 * При ошибке параметры и out_loss сохраняют прежние значения. */
NeuroStatus neuro_network_train_batch(float *out_loss,
                                      struct NeuroNetwork *network,
                                      const struct NeuroTensor *inputs,
                                      const struct NeuroTensor *targets,
                                      float learning_rate);

/* Обходит строки входов и меток последовательно в каждой эпохе. Обрабатывает
 * последний неполный батч. Записывает средние потери последней эпохи,
 * взвешенные по числу примеров. При ошибке модель сохраняет состояние после
 * последнего успешного батча, а out_loss сохраняет прежнее значение. */
NeuroStatus neuro_network_train(float *out_loss,
                                struct NeuroNetwork *network,
                                const struct NeuroTensor *inputs,
                                const struct NeuroTensor *targets,
                                struct NeuroTrainingConfig config);

#endif
