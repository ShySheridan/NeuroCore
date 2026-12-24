#ifndef NEUROCORE_TENSOR_INTERNAL_H
#define NEUROCORE_TENSOR_INTERNAL_H

#include <stdbool.h>

#include "tensor.h"

enum { NEURO_TENSOR_ALIGNMENT = 64 };

#ifdef NEUROCORE_TRACE_TENSOR_ALLOCATIONS
void neuro_trace_tensor_allocation(void);
#endif

/* Внутренний буфер может менять размер и адрес. Перед чтением нужно
 * переписать все элементы. При ошибке старый буфер остаётся у владельца. */
NeuroStatus neuro_tensor_prepare(struct NeuroTensor **out,
                                 struct NeuroTensorShape shape);
bool neuro_tensor_contains(const struct NeuroTensor *tensor,
                           const float *value);
bool neuro_tensor_same_shape(const struct NeuroTensor *left,
                             const struct NeuroTensor *right);
bool neuro_tensor_is_finite(const struct NeuroTensor *tensor);

#endif
