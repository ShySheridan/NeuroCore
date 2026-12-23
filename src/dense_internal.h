#ifndef NEUROCORE_DENSE_INTERNAL_H
#define NEUROCORE_DENSE_INTERNAL_H

#include "dense.h"

struct DenseWorkspace {
    struct NeuroTensor *inputs_transposed;
    struct NeuroTensor *weights_transposed;
};

struct CategoricalGradient {
    const struct NeuroTensor *targets;
    const double *non_target;
};

void neuro_dense_workspace_destroy(struct DenseWorkspace *workspace);

/* При ошибке добавления смещения out уже содержит произведение матриц. */
NeuroStatus neuro_dense_compute(struct NeuroTensor *out, const struct NeuroTensor *inputs,
                                const struct NeuroTensor *weights, const struct NeuroTensor *bias);
/* Для Softmax передаются проверенные one-hot метки и нецелевые dZ
 * до округления в float, в остальных случаях NULL. */
NeuroStatus neuro_dense_gradients(struct DenseWorkspace *workspace,
                                  struct NeuroTensor *grad_inputs,
                                  struct NeuroTensor *grad_weights,
                                  struct NeuroTensor *grad_bias,
                                  const struct NeuroTensor *upstream,
                                  const struct NeuroTensor *inputs,
                                  const struct NeuroTensor *weights,
                                  const struct CategoricalGradient *categorical);

#endif
