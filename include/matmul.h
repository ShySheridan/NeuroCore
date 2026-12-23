#ifndef NEUROCORE_MATMUL_H
#define NEUROCORE_MATMUL_H

#include <stdbool.h>

#include "tensor.h"

typedef enum {
    NEURO_MATMUL_C,
    NEURO_MATMUL_NEON,
    NEURO_MATMUL_ARM64_ASM,
} NeuroMatmulBackend;

bool neuro_matmul_backend_available(NeuroMatmulBackend backend);

NeuroMatmulBackend neuro_matmul_default_backend(void);

/* Умножает left [M, K] на right [K, N] и записывает произведение
 * в отдельную, заранее выделенную матрицу [M, N]. */
NeuroStatus neuro_matmul(struct NeuroTensor *out,
                        const struct NeuroTensor *left,
                        const struct NeuroTensor *right);

NeuroStatus neuro_matmul_with_backend(struct NeuroTensor *out,
                                     const struct NeuroTensor *left,
                                     const struct NeuroTensor *right,
                                     NeuroMatmulBackend backend);

#endif
