#ifndef NEUROCORE_TENSOR_INTERNAL_H
#define NEUROCORE_TENSOR_INTERNAL_H

#include <stdbool.h>

#include "tensor.h"

bool neuro_tensor_same_shape(const NeuroTensor *left, const NeuroTensor *right);
bool neuro_tensor_is_finite(const NeuroTensor *tensor);

#endif
