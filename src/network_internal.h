#ifndef NEUROCORE_NETWORK_INTERNAL_H
#define NEUROCORE_NETWORK_INTERNAL_H

#include "network.h"

typedef struct {
    NeuroTensor *hidden_weights;
    NeuroTensor *hidden_bias;
    NeuroTensor *output_weights;
    NeuroTensor *output_bias;
} NeuroNetworkParameters;

/* Выделяет градиенты в наборе параметров, инициализированном нулями.
 * При успехе вызывающий освобождает их через neuro_network_parameters_destroy. */
NeuroStatus neuro_network_compute_gradients(NeuroNetworkParameters *out_gradients,
                                           float *out_loss,
                                           const NeuroNetwork *network,
                                           const NeuroTensor *inputs,
                                           const NeuroTensor *targets);
void neuro_network_parameters_destroy(NeuroNetworkParameters *parameters);

#endif
