#ifndef NEUROCORE_NETWORK_TEST_HELPERS_H
#define NEUROCORE_NETWORK_TEST_HELPERS_H

#include "network.h"
#include "tensor_test_helpers.h"

static inline struct NeuroNetwork *
create_network(struct NeuroNetworkConfig config) {
  struct NeuroNetwork *network = NULL;
  CHECK(neuro_network_create(&network, config) == NEURO_STATUS_OK);
  CHECK(network != NULL);
  return network;
}

static inline struct NeuroTensor *matrix_parameter(size_t rows, size_t columns,
                                                   const float *const values) {
  const struct NeuroTensorShape shape = {.rank = 2,
                                         .dimensions = {rows, columns}};
  return tensor_from_values(shape, values, rows * columns);
}

static inline struct NeuroTensor *vector_parameter(size_t length,
                                                   const float *const values) {
  const struct NeuroTensorShape shape = {.rank = 1, .dimensions = {length}};
  return tensor_from_values(shape, values, length);
}

static inline void set_parameters(struct NeuroNetwork *const network,
                                  struct NeuroNetworkConfig config,
                                  const float *const hidden_weights,
                                  const float *const hidden_bias,
                                  const float *const output_weights,
                                  const float *const output_bias) {
  struct NeuroTensor *w1 =
      matrix_parameter(config.input_size, config.hidden_size, hidden_weights);
  struct NeuroTensor *b1 = vector_parameter(config.hidden_size, hidden_bias);
  struct NeuroTensor *w2 =
      matrix_parameter(config.hidden_size, config.output_size, output_weights);
  struct NeuroTensor *b2 = vector_parameter(config.output_size, output_bias);

  CHECK(neuro_network_set_parameters(network, w1, b1, w2, b2) ==
        NEURO_STATUS_OK);
  neuro_tensor_destroy(&b2);
  neuro_tensor_destroy(&w2);
  neuro_tensor_destroy(&b1);
  neuro_tensor_destroy(&w1);
}

#endif
