#ifndef NEUROCORE_MATMUL_INTERNAL_H
#define NEUROCORE_MATMUL_INTERNAL_H

#include "matmul.h"

#if defined(NEUROCORE_BUILD_ARM64_MATMUL) && defined(__aarch64__) && defined(__ARM_NEON)
#define NEUROCORE_HAS_ARM64_MATMUL 1
#else
#define NEUROCORE_HAS_ARM64_MATMUL 0
#endif

/* Ядра получают непрерывные массивы после проверки форм и указателей. */
typedef void (*NeuroMatmulKernel)(float *, const float *, const float *, size_t, size_t, size_t);
NeuroMatmulKernel neuro_matmul_select_kernel(NeuroMatmulBackend backend);

#if NEUROCORE_HAS_ARM64_MATMUL
void neuro_matmul_neon_kernel(float *out, const float *left, const float *right,
                             size_t rows, size_t inner_size, size_t columns);
void neuro_matmul_arm64_kernel(float *out, const float *left, const float *right,
                              size_t rows, size_t inner_size, size_t columns);
#endif

#endif
