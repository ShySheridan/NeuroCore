#ifndef NEUROCORE_TENSOR_H
#define NEUROCORE_TENSOR_H

#include <stddef.h>

#include "status.h"

#define NEURO_TENSOR_MAX_RANK 2

struct NeuroTensor;

/* Скаляр имеет ранг 0. Размеры активных осей положительны. */
struct NeuroTensorShape {
  size_t rank;
  size_t dimensions[NEURO_TENSOR_MAX_RANK];
};

/* При создании и клонировании передайте адрес указателя-владельца со значением
 * NULL. При ошибке исходное значение указателя сохраняется. */

/* Создаёт тензор из активных размеров shape и заполняет его нулями. */
NeuroStatus neuro_tensor_create(struct NeuroTensor **out,
                                struct NeuroTensorShape shape);

/* Выделяет память для независимой копии исходного тензора. */
NeuroStatus neuro_tensor_clone(struct NeuroTensor **out,
                               const struct NeuroTensor *source);

/* Освобождает тензор и сбрасывает указатель-владелец в NULL.
 * Допустимо передать NULL или адрес указателя со значением NULL. */
void neuro_tensor_destroy(struct NeuroTensor **tensor);

NeuroStatus neuro_tensor_fill(struct NeuroTensor *tensor, float value);

/* Копирует значения между тензорами одинаковой формы.
 * Копирование тензора в себя допустимо. */
NeuroStatus neuro_tensor_copy(struct NeuroTensor *destination,
                              const struct NeuroTensor *source);

/* Для неактивных осей возвращается нулевой размер. Для NULL ранг равен
 * NEURO_TENSOR_MAX_RANK + 1, число элементов равно нулю, указатели на данные —
 * NULL. */
struct NeuroTensorShape neuro_tensor_shape(const struct NeuroTensor *tensor);
size_t neuro_tensor_element_count(const struct NeuroTensor *tensor);

/* Возвращает указатель на непрерывный буфер, действительный до освобождения
 * тензора. Элементы матрицы расположены построчно. */
float *neuro_tensor_data(struct NeuroTensor *tensor);
const float *neuro_tensor_const_data(const struct NeuroTensor *tensor);

/* Формы тензоров совпадают. Результат можно записать в любой из входов. */
NeuroStatus neuro_tensor_add(struct NeuroTensor *out,
                             const struct NeuroTensor *left,
                             const struct NeuroTensor *right);
NeuroStatus neuro_tensor_subtract(struct NeuroTensor *out,
                                  const struct NeuroTensor *left,
                                  const struct NeuroTensor *right);
NeuroStatus neuro_tensor_multiply(struct NeuroTensor *out,
                                  const struct NeuroTensor *left,
                                  const struct NeuroTensor *right);

/* Формы совпадают. Допустима запись на месте. */
NeuroStatus neuro_tensor_scale(struct NeuroTensor *out,
                               const struct NeuroTensor *input, float factor);

/* Суммирует все элементы в отдельный float за пределами входного буфера. */
NeuroStatus neuro_tensor_sum(float *out_sum, const struct NeuroTensor *input);

/* Суммирует строки матрицы [M, N], получая вектор [N] с суммой по каждому
 * столбцу. */
NeuroStatus neuro_tensor_sum_rows(struct NeuroTensor *out,
                                  const struct NeuroTensor *matrix);

/* Транспонирует матрицу [M, N] в отдельную матрицу [N, M]. */
NeuroStatus neuro_tensor_transpose(struct NeuroTensor *out,
                                   const struct NeuroTensor *matrix);

/* Прибавляет вектор [N] к каждой строке матрицы [M, N].
 * Результат [M, N] можно записать в исходную матрицу. */
NeuroStatus neuro_tensor_add_bias(struct NeuroTensor *out,
                                  const struct NeuroTensor *matrix,
                                  const struct NeuroTensor *bias);

#endif
