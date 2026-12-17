#ifndef NEUROCORE_MATMUL_H
#define NEUROCORE_MATMUL_H

#include <stdbool.h>

#include "tensor.h"

typedef enum {
    NEURO_MATMUL_C,
    NEURO_MATMUL_NEON,
    NEURO_MATMUL_ARM64_ASM,
} NeuroMatmulBackend;

/* Проверяет, доступно ли ядро в текущей сборке. */
bool neuro_matmul_backend_available(NeuroMatmulBackend backend);

/* Умножает left [M, K] на right [K, N] и записывает произведение
 * в отдельную, заранее выделенную матрицу [M, N]. Ядро выбирает сборка. */
NeuroStatus neuro_matmul(NeuroTensor *out,
                        const NeuroTensor *left,
                        const NeuroTensor *right);

/* Выполняет ту же операцию выбранным ядром. Для недоступного ядра возвращает
 * NEURO_STATUS_UNSUPPORTED. При ошибке выходная матрица сохраняется. */
NeuroStatus neuro_matmul_with_backend(NeuroTensor *out,
                                     const NeuroTensor *left,
                                     const NeuroTensor *right,
                                     NeuroMatmulBackend backend);

#endif
