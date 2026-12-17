#ifndef NEUROCORE_NETWORK_TEST_HELPERS_H
#define NEUROCORE_NETWORK_TEST_HELPERS_H

#include "network.h"
#include "tensor_test_helpers.h"

static inline NeuroNetwork *create_network(NeuroNetworkConfig config)
{
    NeuroNetwork *network = NULL;
    CHECK(neuro_network_create(&network, config) == NEURO_STATUS_OK);
    CHECK(network != NULL);
    return network;
}

static inline void set_parameters(NeuroNetwork *network, NeuroNetworkConfig config,
                                  const float *weights1, const float *bias1,
                                  const float *weights2, const float *bias2)
{
    const NeuroTensorShape w1_shape = {
        .rank = 2, .dimensions = {config.input_size, config.hidden_size},
    };
    const NeuroTensorShape b1_shape = {.rank = 1, .dimensions = {config.hidden_size}};
    const NeuroTensorShape w2_shape = {
        .rank = 2, .dimensions = {config.hidden_size, config.output_size},
    };
    const NeuroTensorShape b2_shape = {.rank = 1, .dimensions = {config.output_size}};
    NeuroTensor *w1 = tensor_from_values(w1_shape, weights1, config.input_size * config.hidden_size);
    NeuroTensor *b1 = tensor_from_values(b1_shape, bias1, config.hidden_size);
    NeuroTensor *w2 = tensor_from_values(w2_shape, weights2, config.hidden_size * config.output_size);
    NeuroTensor *b2 = tensor_from_values(b2_shape, bias2, config.output_size);

    CHECK(neuro_network_set_parameters(network, w1, b1, w2, b2) == NEURO_STATUS_OK);
    neuro_tensor_destroy(&b2);
    neuro_tensor_destroy(&w2);
    neuro_tensor_destroy(&b1);
    neuro_tensor_destroy(&w1);
}

#endif
