#ifndef NEUROCORE_NETWORK_INTERNAL_H
#define NEUROCORE_NETWORK_INTERNAL_H

#include "network.h"

struct NeuroNetworkParameters {
    struct NeuroTensor *hidden_weights;
    struct NeuroTensor *hidden_bias;
    struct NeuroTensor *output_weights;
    struct NeuroTensor *output_bias;
};

/* Выделяет градиенты в наборе параметров, инициализированном нулями.
 * При успехе вызывающий освобождает их через neuro_network_parameters_destroy. */
NeuroStatus neuro_network_compute_gradients(struct NeuroNetworkParameters *out_gradients,
                                           float *out_loss,
                                           const struct NeuroNetwork *network,
                                           const struct NeuroTensor *inputs,
                                           const struct NeuroTensor *targets);
void neuro_network_parameters_destroy(struct NeuroNetworkParameters *parameters);

#endif
