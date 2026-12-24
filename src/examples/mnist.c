#include <errno.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "dataset.h"
#include "network.h"

#ifdef NEUROCORE_ENABLE_PROFILING
#include "profile_report.h"
#endif

struct MnistBatch {
  struct NeuroTensor *inputs;
  struct NeuroTensor *targets;
  struct NeuroTensor *probabilities;
  size_t rows;
};

struct MnistSplit {
  struct NeuroDataset *data;
  size_t count;
  size_t *indices;
  struct MnistBatch full;
  struct MnistBatch tail;
};

struct MnistMetrics {
  NeuroStatus status;
  double loss;
  size_t correct;
  double accuracy;
};

static char *dataset_path(const char *const directory,
                          const char *const filename) {
  const size_t directory_length = strlen(directory);
  const size_t filename_length = strlen(filename);
  if (directory_length > SIZE_MAX - filename_length - 2) {
    return NULL;
  }
  char *const path = malloc(directory_length + filename_length + 2);
  if (path != NULL) {
    memcpy(path, directory, directory_length);
    path[directory_length] = '/';
    memcpy(path + directory_length + 1, filename, filename_length + 1);
  }
  return path;
}

static NeuroStatus create_batch(struct MnistBatch *const batch, size_t rows,
                                bool testing) {
  const struct NeuroTensorShape inputs = {
      .rank = 2, .dimensions = {rows, NEURO_MNIST_PIXELS}};
  const struct NeuroTensorShape targets = {
      .rank = 2, .dimensions = {rows, NEURO_MNIST_CLASSES}};
  batch->rows = rows;
  NeuroStatus status = neuro_tensor_create(&batch->inputs, inputs);
  if (status == NEURO_STATUS_OK) {
    status = neuro_tensor_create(&batch->targets, targets);
  }
  if (status == NEURO_STATUS_OK && testing) {
    status = neuro_tensor_create(&batch->probabilities, targets);
  }
  return status;
}

static NeuroStatus prepare_batches(struct MnistSplit *const split,
                                   size_t batch_size, bool testing) {
  split->count = neuro_dataset_size(split->data);
  if (split->count == 0) {
    return NEURO_STATUS_INVALID_DATA;
  }
  if (split->count > SIZE_MAX / sizeof(*split->indices)) {
    return NEURO_STATUS_SIZE_OVERFLOW;
  }
  split->indices = malloc(split->count * sizeof(*split->indices));
  if (split->indices == NULL) {
    return NEURO_STATUS_OUT_OF_MEMORY;
  }
  for (size_t row = 0; row < split->count; ++row) {
    split->indices[row] = row;
  }
  const size_t rows = split->count < batch_size ? split->count : batch_size;
  const size_t tail = split->count % rows;
  const NeuroStatus status = create_batch(&split->full, rows, testing);
  if (status != NEURO_STATUS_OK || tail == 0) {
    return status;
  }
  return create_batch(&split->tail, tail, testing);
}

static NeuroStatus load_split(struct MnistSplit *const split,
                              const char *const directory, size_t batch_size,
                              bool testing) {
  char *const images =
      dataset_path(directory, testing ? "t10k-images-idx3-ubyte"
                                      : "train-images-idx3-ubyte");
  char *const labels =
      dataset_path(directory, testing ? "t10k-labels-idx1-ubyte"
                                      : "train-labels-idx1-ubyte");
  NeuroStatus status = NEURO_STATUS_OUT_OF_MEMORY;
  if (images != NULL && labels != NULL) {
    status = neuro_dataset_load_mnist(&split->data, images, labels);
  }
  free(labels);
  free(images);
  return status == NEURO_STATUS_OK ? prepare_batches(split, batch_size, testing)
                                   : status;
}

static void destroy_batch(struct MnistBatch *const batch) {
  neuro_tensor_destroy(&batch->probabilities);
  neuro_tensor_destroy(&batch->targets);
  neuro_tensor_destroy(&batch->inputs);
}

static void destroy_split(struct MnistSplit *const split) {
  destroy_batch(&split->tail);
  destroy_batch(&split->full);
  free(split->indices);
  neuro_dataset_destroy(&split->data);
}

static const struct MnistBatch *batch_at(const struct MnistSplit *const split,
                                         size_t start) {
  return split->count - start < split->full.rows ? &split->tail : &split->full;
}

static NeuroStatus copy_batch(const struct MnistBatch *const batch,
                              const struct MnistSplit *const split,
                              size_t start) {
  return neuro_dataset_copy_batch(batch->inputs, batch->targets, split->data,
                                  split->indices + start, batch->rows);
}

static struct MnistMetrics train_epoch(struct NeuroNetwork *const network,
                                       const struct MnistSplit *const split,
                                       float learning_rate,
                                       uint64_t *const state) {
  NeuroStatus status =
      neuro_dataset_shuffle_indices(split->indices, split->count, state);
  if (status != NEURO_STATUS_OK) {
    return (struct MnistMetrics){.status = status};
  }
  double total = 0.0;
  for (size_t start = 0; start < split->count;) {
    const struct MnistBatch *const batch = batch_at(split, start);
    status = copy_batch(batch, split, start);
    float loss = 0.0f;
    if (status == NEURO_STATUS_OK) {
      status = neuro_network_train_batch(&loss, network, batch->inputs,
                                         batch->targets, learning_rate);
    }
    if (status != NEURO_STATUS_OK) {
      return (struct MnistMetrics){.status = status};
    }
    total += (double)loss * (double)batch->rows;
    start += batch->rows;
  }
  return (struct MnistMetrics){.status = NEURO_STATUS_OK,
                               .loss = total / (double)split->count};
}

static size_t argmax(const float *const row) {
  size_t best = 0;
  for (size_t digit = 1; digit < NEURO_MNIST_CLASSES; ++digit) {
    if (row[digit] > row[best]) {
      best = digit;
    }
  }
  return best;
}

static size_t count_correct(const struct MnistBatch *const batch) {
  const float *const probabilities =
      neuro_tensor_const_data(batch->probabilities);
  const float *const targets = neuro_tensor_const_data(batch->targets);
  size_t correct = 0;
  for (size_t row = 0; row < batch->rows; ++row) {
    const size_t offset = row * NEURO_MNIST_CLASSES;
    if (argmax(probabilities + offset) == argmax(targets + offset)) {
      ++correct;
    }
  }
  return correct;
}

static struct MnistMetrics
evaluate_batches(const struct NeuroNetwork *const network,
                 const struct MnistSplit *const split,
                 struct NeuroEvaluation *const evaluation) {
  double total = 0.0;
  size_t correct = 0;
  for (size_t start = 0; start < split->count;) {
    const struct MnistBatch *const batch = batch_at(split, start);
    NeuroStatus status = copy_batch(batch, split, start);
    float loss = 0.0f;
    if (status == NEURO_STATUS_OK) {
      status = neuro_network_evaluate_batch(batch->probabilities, &loss,
                                            network, batch->inputs,
                                            batch->targets, evaluation);
    }
    if (status != NEURO_STATUS_OK) {
      return (struct MnistMetrics){.status = status};
    }
    total += (double)loss * (double)batch->rows;
    correct += count_correct(batch);
    start += batch->rows;
  }
  return (struct MnistMetrics){
      .status = NEURO_STATUS_OK,
      .loss = total / (double)split->count,
      .correct = correct,
      .accuracy = 100.0 * (double)correct / (double)split->count,
  };
}

static struct MnistMetrics evaluate(const struct NeuroNetwork *const network,
                                    const struct MnistSplit *const split) {
  struct NeuroEvaluation *evaluation = NULL;
  const NeuroStatus status = neuro_evaluation_create(&evaluation);
  if (status != NEURO_STATUS_OK) {
    return (struct MnistMetrics){.status = status};
  }
  const struct MnistMetrics metrics =
      evaluate_batches(network, split, evaluation);
  neuro_evaluation_destroy(&evaluation);
  return metrics;
}

static bool print_progress(size_t epoch, size_t epochs, double loss) {
  return fprintf(stderr, "Эпоха %zu/%zu, train loss %.6f\n", epoch, epochs,
                 loss) >= 0 &&
         fflush(stderr) == 0;
}

static NeuroStatus run_epochs(struct NeuroNetwork *const network,
                              const struct MnistSplit *const split,
                              const struct NeuroTrainingConfig training,
                              uint64_t seed) {
  uint64_t state = seed;
  for (size_t epoch = 0; epoch < training.epochs; ++epoch) {
#ifdef NEUROCORE_ENABLE_PROFILING
    const uint64_t start = neuro_profile_start_epochs(network);
#endif
    const struct MnistMetrics result =
        train_epoch(network, split, training.learning_rate, &state);
    if (result.status != NEURO_STATUS_OK) {
      return result.status;
    }
#ifdef NEUROCORE_ENABLE_PROFILING
    const struct EpochTimes times = finish_profile(network, 1, start);
    if (!print_profile("MNIST", 1, times)) {
      return NEURO_STATUS_IO_ERROR;
    }
#endif
    if (!print_progress(epoch + 1, training.epochs, result.loss)) {
      return NEURO_STATUS_IO_ERROR;
    }
  }
  return NEURO_STATUS_OK;
}

static size_t parse_epochs(const char *const text) {
  if (text[0] < '0' || text[0] > '9') {
    return 0;
  }
  char *end = NULL;
  errno = 0;
  const uintmax_t value = strtoumax(text, &end, 10);
  if (errno == ERANGE || *end != '\0' || (uintmax_t)(size_t)value != value) {
    return 0;
  }
  return (size_t)value;
}

static bool print_intro(const struct NeuroNetworkConfig model,
                        size_t train_rows, size_t test_rows) {
  return fprintf(stderr,
                 "MNIST %zu → %zu → %zu, обучение %zu примеров, тест %zu "
                 "примеров\n",
                 model.input_size, model.hidden_size, model.output_size,
                 train_rows, test_rows) >= 0 &&
         fflush(stderr) == 0;
}

static bool print_result(const struct MnistMetrics metrics, size_t count) {
  return printf("Тест MNIST — loss %.6f, accuracy %.4f%% (%zu/%zu)\n",
                metrics.loss, metrics.accuracy, metrics.correct, count) >= 0 &&
         fflush(stdout) == 0;
}

static NeuroStatus load_image(unsigned char pixels[NEURO_MNIST_PIXELS],
                              const char *path) {
  FILE *const file = fopen(path, "rb");
  if (file == NULL) {
    return NEURO_STATUS_IO_ERROR;
  }
  const size_t count = fread(pixels, 1, NEURO_MNIST_PIXELS, file);
  const int extra = fgetc(file);
  const bool read_failed = ferror(file) != 0;
  if (fclose(file) != 0 || read_failed) {
    return NEURO_STATUS_IO_ERROR;
  }
  return count == NEURO_MNIST_PIXELS && extra == EOF
             ? NEURO_STATUS_OK
             : NEURO_STATUS_INVALID_DATA;
}

static NeuroStatus
predict_image(const struct NeuroNetwork *network,
              const unsigned char pixels[NEURO_MNIST_PIXELS]) {
  struct MnistBatch batch = {0};
  NeuroStatus status = create_batch(&batch, 1, true);
  if (status == NEURO_STATUS_OK) {
    float *const inputs = neuro_tensor_data(batch.inputs);
    for (size_t i = 0; i < NEURO_MNIST_PIXELS; ++i) {
      inputs[i] = (float)pixels[i] / 255.0f;
    }
    status = neuro_network_predict(batch.probabilities, network, batch.inputs);
  }
  if (status == NEURO_STATUS_OK) {
    const float *const probabilities =
        neuro_tensor_const_data(batch.probabilities);
    const size_t digit = argmax(probabilities);
    if (printf("Цифра на изображении — %zu (оценка модели %.2f%%)\n", digit,
               100.0 * probabilities[digit]) < 0 ||
        fflush(stdout) != 0) {
      status = NEURO_STATUS_IO_ERROR;
    }
  }
  destroy_batch(&batch);
  return status;
}

static NeuroStatus run(struct NeuroNetwork *const network,
                       const struct MnistSplit *const training,
                       const struct MnistSplit *const testing,
                       const struct NeuroNetworkConfig model,
                       const struct NeuroTrainingConfig config) {
  if (!print_intro(model, training->count, testing->count)) {
    return NEURO_STATUS_IO_ERROR;
  }
  const NeuroStatus status = run_epochs(network, training, config, model.seed);
  if (status != NEURO_STATUS_OK) {
    return status;
  }
  const struct MnistMetrics metrics = evaluate(network, testing);
  if (metrics.status != NEURO_STATUS_OK) {
    return metrics.status;
  }
  return print_result(metrics, testing->count) ? NEURO_STATUS_OK
                                               : NEURO_STATUS_IO_ERROR;
}

static int run_mnist(const char *const directory,
                     const struct NeuroNetworkConfig model,
                     const struct NeuroTrainingConfig config,
                     const char *const image) {
  struct MnistSplit training = {0};
  struct MnistSplit testing = {0};
  struct NeuroNetwork *network = NULL;
  unsigned char pixels[NEURO_MNIST_PIXELS];
  if (image != NULL) {
    const NeuroStatus status = load_image(pixels, image);
    if (status != NEURO_STATUS_OK) {
      fprintf(stderr,
              "Ошибка чтения изображения %s (код %d, ожидается 784 байта).\n",
              image, (int)status);
      return EXIT_FAILURE;
    }
  }
  const char *stage = "загрузке обучающей выборки";
  NeuroStatus status =
      load_split(&training, directory, config.batch_size, false);
  if (status == NEURO_STATUS_OK) {
    stage = "загрузке тестовой выборки";
    status = load_split(&testing, directory, config.batch_size, true);
  }
  if (status == NEURO_STATUS_OK) {
    stage = "создании сети";
    status = neuro_network_create(&network, model);
  }
  if (status == NEURO_STATUS_OK) {
    stage = "обучении, оценке или выводе";
    status = run(network, &training, &testing, model, config);
  }
  if (status == NEURO_STATUS_OK && image != NULL) {
    stage = "распознавании изображения";
    status = predict_image(network, pixels);
  }
  if (status != NEURO_STATUS_OK) {
    fprintf(stderr, "Ошибка при %s (код %d, каталог %s).\n", stage, (int)status,
            directory);
  }
  neuro_network_destroy(&network);
  destroy_split(&testing);
  destroy_split(&training);
  return status == NEURO_STATUS_OK ? EXIT_SUCCESS : EXIT_FAILURE;
}

int main(int argc, char **const argv) {
  const char *const directory = argc > 1 ? argv[1] : "data/mnist";
  const struct NeuroNetworkConfig model = {
      .input_size = NEURO_MNIST_PIXELS,
      .hidden_size = 128,
      .output_size = NEURO_MNIST_CLASSES,
      .loss = NEURO_LOSS_CATEGORICAL_CROSS_ENTROPY,
      .seed = 1,
  };
  const struct NeuroTrainingConfig config = {
      .epochs = argc > 2 ? parse_epochs(argv[2]) : 5,
      .batch_size = 64,
      .learning_rate = 0.1f,
  };
  if (argc > 4 || directory[0] == '\0' || config.epochs == 0) {
    fputs("Запуск: neurocore_mnist [каталог IDX] [положительное число эпох] "
          "[файл 784 байта]\n",
          stderr);
    return EXIT_FAILURE;
  }
  return run_mnist(directory, model, config, argc > 3 ? argv[3] : NULL);
}
