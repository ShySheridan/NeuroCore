#include "optimizer_internal.h"

#include <float.h>
#include <math.h>

#include "tensor_internal.h"

static double updated_value(float parameter, float gradient,
                            float learning_rate) {
  return (double)parameter - (double)learning_rate * (double)gradient;
}

NeuroStatus neuro_sgd_check_step(const struct NeuroTensor *const parameters,
                                 const struct NeuroTensor *const gradients,
                                 float learning_rate) {
  if (parameters == NULL || gradients == NULL ||
      !neuro_sgd_learning_rate_valid(learning_rate)) {
    return NEURO_STATUS_INVALID_ARGUMENT;
  }
  if (!neuro_tensor_same_shape(parameters, gradients)) {
    return NEURO_STATUS_INVALID_SHAPE;
  }

  const size_t count = neuro_tensor_element_count(parameters);
  const float *const values = neuro_tensor_const_data(parameters);
  const float *const derivatives = neuro_tensor_const_data(gradients);
  bool invalid = false;
  for (size_t index = 0; index < count; ++index) {
    const double next =
        updated_value(values[index], derivatives[index], learning_rate);
    invalid |= !(fabs(next) <= (double)FLT_MAX);
  }
  return invalid ? NEURO_STATUS_INVALID_DATA : NEURO_STATUS_OK;
}

void neuro_sgd_apply_step(struct NeuroTensor *const parameters,
                          const struct NeuroTensor *const gradients,
                          float learning_rate) {
  const size_t count = neuro_tensor_element_count(parameters);
  float *const values = neuro_tensor_data(parameters);
  const float *const derivatives = neuro_tensor_const_data(gradients);
  for (size_t index = 0; index < count; ++index) {
    values[index] =
        (float)updated_value(values[index], derivatives[index], learning_rate);
  }
}

NeuroStatus neuro_sgd_step(struct NeuroTensor *const parameters,
                           const struct NeuroTensor *const gradients,
                           float learning_rate) {
  const NeuroStatus status =
      neuro_sgd_check_step(parameters, gradients, learning_rate);
  if (status == NEURO_STATUS_OK) {
    neuro_sgd_apply_step(parameters, gradients, learning_rate);
  }
  return status;
}
