#ifndef NEUROCORE_DATASET_H
#define NEUROCORE_DATASET_H

#include <stdint.h>

#include "tensor.h"

typedef struct NeuroDataset NeuroDataset;

enum {
    NEURO_MNIST_SIDE = 28,
    NEURO_MNIST_PIXELS = NEURO_MNIST_SIDE * NEURO_MNIST_SIDE,
    NEURO_MNIST_CLASSES = 10,
};

/* Загружает изображения MNIST и соответствующие метки из несжатых файлов IDX.
 * Датасет владеет записями. Передайте адрес указателя-владельца со значением NULL.
 * Загрузчик проверяет заголовки, размер файлов и диапазон меток [0, 9]. */
NeuroStatus neuro_dataset_load_mnist(NeuroDataset **out,
                                     const char *images_path,
                                     const char *labels_path);
void neuro_dataset_destroy(NeuroDataset **dataset);
size_t neuro_dataset_size(const NeuroDataset *dataset);

/* Копирует B записей в порядке переданных индексов во входы [B, 784] и метки
 * [B, 10]. Пиксели нормализуются до диапазона [0, 1]. Метки представлены
 * векторами с единицей на позиции класса. Все индексы проверяются до записи. */
NeuroStatus neuro_dataset_copy_batch(NeuroTensor *out_inputs,
                                     NeuroTensor *out_targets,
                                     const NeuroDataset *dataset,
                                     const size_t *indices,
                                     size_t batch_size);

/* Перемешивает переданный массив индексов на месте. Состояние генератора
 * обновляется, чтобы следующая эпоха использовала другую последовательность. */
NeuroStatus neuro_dataset_shuffle_indices(size_t *indices, size_t count, uint64_t *state);

#endif
