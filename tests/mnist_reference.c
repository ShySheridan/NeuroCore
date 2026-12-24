#include "mnist_reference.h"

#include <math.h>

#include "dataset.h"
#include "network_test_helpers.h"

static struct NeuroTensor *matrix(size_t rows, size_t columns) {
  return create_tensor(
      (struct NeuroTensorShape){.rank = 2, .dimensions = {rows, columns}});
}

static void train_reference(struct NeuroNetwork *const network,
                            float *const losses) {
  const struct NeuroTrainingConfig epoch = {
      .epochs = 1, .batch_size = 64, .learning_rate = 0.1f};
  struct NeuroDataset *data = NULL;
  CHECK(neuro_dataset_load_mnist(&data, "train-images-idx3-ubyte",
                                 "train-labels-idx1-ubyte") == NEURO_STATUS_OK);
  struct NeuroTensor *inputs = matrix(TRAIN_ROWS, NEURO_MNIST_PIXELS);
  struct NeuroTensor *targets = matrix(TRAIN_ROWS, NEURO_MNIST_CLASSES);
  size_t permutation[TRAIN_ROWS];
  for (size_t row = 0; row < TRAIN_ROWS; ++row) {
    permutation[row] = row;
  }
  uint64_t state = 1;
  for (size_t i = 0; i < TEST_EPOCHS; ++i) {
    CHECK(neuro_dataset_shuffle_indices(permutation, TRAIN_ROWS, &state) ==
          NEURO_STATUS_OK);
    CHECK(neuro_dataset_copy_batch(inputs, targets, data, permutation,
                                   TRAIN_ROWS) == NEURO_STATUS_OK);
    CHECK(neuro_network_train(&losses[i], network, inputs, targets, epoch) ==
          NEURO_STATUS_OK);
  }
  neuro_tensor_destroy(&targets);
  neuro_tensor_destroy(&inputs);
  neuro_dataset_destroy(&data);
}

static double reference_loss(const float *const probabilities,
                             const float *const targets) {
  double total = 0.0;
  for (size_t row = 0; row < TEST_ROWS; ++row) {
    for (size_t digit = 0; digit < NEURO_MNIST_CLASSES; ++digit) {
      const size_t index = row * NEURO_MNIST_CLASSES + digit;
      if (targets[index] == 1.0f) {
        CHECK(probabilities[index] > 0.0f);
        total -= log((double)probabilities[index]);
      }
    }
  }
  return total / (double)TEST_ROWS;
}

static double evaluate_reference(const struct NeuroNetwork *const network) {
  struct NeuroDataset *data = NULL;
  CHECK(neuro_dataset_load_mnist(&data, "t10k-images-idx3-ubyte",
                                 "t10k-labels-idx1-ubyte") == NEURO_STATUS_OK);
  struct NeuroTensor *inputs = matrix(TEST_ROWS, NEURO_MNIST_PIXELS);
  struct NeuroTensor *targets = matrix(TEST_ROWS, NEURO_MNIST_CLASSES);
  struct NeuroTensor *predictions = matrix(TEST_ROWS, NEURO_MNIST_CLASSES);
  size_t order[TEST_ROWS];
  for (size_t row = 0; row < TEST_ROWS; ++row) {
    order[row] = row;
  }
  CHECK(neuro_dataset_copy_batch(inputs, targets, data, order, TEST_ROWS) ==
        NEURO_STATUS_OK);
  CHECK(neuro_network_predict(predictions, network, inputs) == NEURO_STATUS_OK);
  const double loss = reference_loss(neuro_tensor_const_data(predictions),
                                     neuro_tensor_const_data(targets));
  neuro_tensor_destroy(&predictions);
  neuro_tensor_destroy(&targets);
  neuro_tensor_destroy(&inputs);
  neuro_dataset_destroy(&data);
  return loss;
}

struct MnistReference mnist_reference(void) {
  const struct NeuroNetworkConfig model = {
      .input_size = NEURO_MNIST_PIXELS,
      .hidden_size = 128,
      .output_size = NEURO_MNIST_CLASSES,
      .loss = NEURO_LOSS_CATEGORICAL_CROSS_ENTROPY,
      .seed = 1,
  };
  struct NeuroNetwork *network = create_network(model);
  struct MnistReference reference;
  train_reference(network, reference.train_losses);
  reference.test_loss = evaluate_reference(network);
  neuro_network_destroy(&network);
  return reference;
}
