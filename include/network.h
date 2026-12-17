#ifndef NEUROCORE_NETWORK_H
#define NEUROCORE_NETWORK_H

#include <stdint.h>

#include "loss.h"

typedef struct NeuroNetwork NeuroNetwork;

typedef struct {
    size_t input_size;
    size_t hidden_size;
    size_t output_size;
    NeuroLossKind loss;
    uint64_t seed;
} NeuroNetworkConfig;

/* Сеть владеет обоими полносвязными слоями. В скрытом слое используется ReLU.
 * Для BCE выходной слой использует сигмоиду с одним выходом. Для
 * категориальной кросс-энтропии применяется Softmax с двумя или более
 * выходами. Указатель-владелец изначально равен NULL. Веса инициализируются
 * по He и Xavier с заданным seed, смещения заполняются нулями. */
NeuroStatus neuro_network_create(NeuroNetwork **out, NeuroNetworkConfig config);
void neuro_network_destroy(NeuroNetwork **network);

/* Копирует параметры W1 [D, H], b1 [H], W2 [H, K] и b2 [K] в сеть.
 * Все значения конечны. При ошибке прежние параметры сохраняются. */
NeuroStatus neuro_network_set_parameters(NeuroNetwork *network,
                                         const NeuroTensor *weights1,
                                         const NeuroTensor *bias1,
                                         const NeuroTensor *weights2,
                                         const NeuroTensor *bias2);

/* Для батча [B, input_size] записывает вероятности в отдельный [B, output_size]. */
NeuroStatus neuro_network_predict(NeuroTensor *out,
                                  const NeuroNetwork *network,
                                  const NeuroTensor *inputs);

/* Записывает вероятности и среднее значение потерь для батча.
 * Выходы используют отдельное хранилище. При ошибке оба сохраняют значения. */
NeuroStatus neuro_network_evaluate(NeuroTensor *out_probabilities,
                                   float *out_loss,
                                   const NeuroNetwork *network,
                                   const NeuroTensor *inputs,
                                   const NeuroTensor *targets);

/* Обновляет модель по одному батчу и записывает средние потери до обновления.
 * При ошибке параметры и out_loss сохраняют прежние значения. */
NeuroStatus neuro_network_train_batch(float *out_loss,
                                      NeuroNetwork *network,
                                      const NeuroTensor *inputs,
                                      const NeuroTensor *targets,
                                      float learning_rate);

typedef struct {
    size_t epochs;
    size_t batch_size;
    float learning_rate;
} NeuroTrainingConfig;

/* Обходит строки входов и меток последовательно в каждой эпохе. Обрабатывает
 * последний неполный батч. Записывает средние потери последней эпохи,
 * взвешенные по числу примеров. При ошибке модель сохраняет состояние после
 * последнего успешного батча, а out_loss сохраняет прежнее значение. */
NeuroStatus neuro_network_train(float *out_loss,
                                NeuroNetwork *network,
                                const NeuroTensor *inputs,
                                const NeuroTensor *targets,
                                NeuroTrainingConfig config);

#endif
