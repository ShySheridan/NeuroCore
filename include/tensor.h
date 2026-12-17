#ifndef NEUROCORE_TENSOR_H
#define NEUROCORE_TENSOR_H

#include <stddef.h>

#include "status.h"

#define NEURO_TENSOR_MAX_RANK 2

typedef struct NeuroTensor NeuroTensor;

/* Скаляр имеет ранг 0. Размеры активных осей положительны. */
typedef struct {
    size_t rank;
    size_t dimensions[NEURO_TENSOR_MAX_RANK];
} NeuroTensorShape;

/* При создании и клонировании передайте адрес указателя-владельца со значением
 * NULL. При ошибке исходное значение указателя сохраняется. */

/* Создаёт тензор из активных размеров shape и заполняет его нулями. */
NeuroStatus neuro_tensor_create(NeuroTensor **out, NeuroTensorShape shape);

/* Выделяет память для независимой копии исходного тензора. */
NeuroStatus neuro_tensor_clone(NeuroTensor **out, const NeuroTensor *source);

/* Освобождает тензор и сбрасывает указатель-владелец в NULL.
 * Допустимо передать NULL или адрес указателя со значением NULL. */
void neuro_tensor_destroy(NeuroTensor **tensor);

NeuroStatus neuro_tensor_fill(NeuroTensor *tensor, float value);

/* Копирует значения между тензорами одинаковой формы.
 * Копирование тензора в себя допустимо. */
NeuroStatus neuro_tensor_copy(NeuroTensor *destination, const NeuroTensor *source);

/* Функции доступа принимают указатель на существующий тензор.
 * Для неактивных осей возвращается нулевой размер. */
NeuroTensorShape neuro_tensor_shape(const NeuroTensor *tensor);
size_t neuro_tensor_element_count(const NeuroTensor *tensor);

/* Возвращает указатель на непрерывный буфер, действительный до освобождения
 * тензора. Элементы матрицы расположены построчно. */
float *neuro_tensor_data(NeuroTensor *tensor);
const float *neuro_tensor_const_data(const NeuroTensor *tensor);

/* Формы тензоров совпадают. Результат можно записать в любой из входов. */
NeuroStatus neuro_tensor_add(NeuroTensor *out,
                            const NeuroTensor *left,
                            const NeuroTensor *right);
NeuroStatus neuro_tensor_subtract(NeuroTensor *out,
                                 const NeuroTensor *left,
                                 const NeuroTensor *right);
NeuroStatus neuro_tensor_multiply(NeuroTensor *out,
                                 const NeuroTensor *left,
                                 const NeuroTensor *right);

/* Умножает каждый элемент на скаляр. Формы совпадают, запись на месте допустима. */
NeuroStatus neuro_tensor_scale(NeuroTensor *out, const NeuroTensor *input, float factor);

/* Суммирует все элементы тензора в одно число. */
NeuroStatus neuro_tensor_sum(float *out_sum, const NeuroTensor *input);

/* Суммирует строки матрицы [M, N], получая вектор [N] с суммой по каждому столбцу. */
NeuroStatus neuro_tensor_sum_rows(NeuroTensor *out, const NeuroTensor *matrix);

/* Транспонирует матрицу [M, N] в отдельную матрицу [N, M]. */
NeuroStatus neuro_tensor_transpose(NeuroTensor *out, const NeuroTensor *matrix);

/* Прибавляет вектор [N] к каждой строке матрицы [M, N].
 * Результат [M, N] можно записать в исходную матрицу. */
NeuroStatus neuro_tensor_add_bias(NeuroTensor *out,
                                 const NeuroTensor *matrix,
                                 const NeuroTensor *bias);

#endif
