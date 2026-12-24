#if (defined(__unix__) || defined(__APPLE__)) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <direct.h>
#else
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "dataset.h"
#include "mnist_reference.h"
#include "tensor_test_helpers.h"

enum { IMAGE_MAGIC = 2051, LABEL_MAGIC = 2049 };

enum FixtureKind {
  TRAINING_SET,
  TEST_SET,
  TEST_SET_WRONG_LAST,
};

struct LossRange {
  double low;
  double high;
};

static void write_be32(FILE *const file, uint32_t value) {
  const unsigned char bytes[] = {
      (unsigned char)(value >> 24),
      (unsigned char)(value >> 16),
      (unsigned char)(value >> 8),
      (unsigned char)value,
  };
  CHECK(fwrite(bytes, 1, sizeof(bytes), file) == sizeof(bytes));
}

static void write_images(const char *const path, uint32_t magic, uint32_t count,
                         uint32_t height, uint32_t width,
                         const unsigned char *const pixels, size_t bytes) {
  FILE *const file = fopen(path, "wbx");
  CHECK(file != NULL);
  write_be32(file, magic);
  write_be32(file, count);
  write_be32(file, height);
  write_be32(file, width);
  CHECK(fwrite(pixels, 1, bytes, file) == bytes);
  CHECK(fclose(file) == 0);
}

static void write_labels(const char *const path, uint32_t magic, uint32_t count,
                         const unsigned char *const labels, size_t bytes) {
  FILE *const file = fopen(path, "wbx");
  CHECK(file != NULL);
  write_be32(file, magic);
  write_be32(file, count);
  CHECK(fwrite(labels, 1, bytes, file) == bytes);
  CHECK(fclose(file) == 0);
}

static void
check_normalization(const struct NeuroTensor *const inputs,
                    const struct NeuroTensor *const targets,
                    const unsigned char pixels[const][NEURO_MNIST_PIXELS],
                    const unsigned char *const labels,
                    const size_t *const order) {
  const float *const features = neuro_tensor_const_data(inputs);
  const float *const expected = neuro_tensor_const_data(targets);
  for (size_t row = 0; row < 3; ++row) {
    for (size_t pixel = 0; pixel < NEURO_MNIST_PIXELS; ++pixel) {
      check_close(features[row * NEURO_MNIST_PIXELS + pixel],
                  (double)pixels[order[row]][pixel] / 255.0, 1e-7);
    }
    for (size_t digit = 0; digit < NEURO_MNIST_CLASSES; ++digit) {
      CHECK(expected[row * NEURO_MNIST_CLASSES + digit] ==
            (digit == labels[order[row]] ? 1.0f : 0.0f));
    }
  }
}

static void test_invalid_batch(struct NeuroTensor *const inputs,
                               struct NeuroTensor *const targets,
                               const struct NeuroDataset *const dataset,
                               const size_t *const order) {
  struct NeuroTensor *wrong_inputs = create_tensor((struct NeuroTensorShape){
      .rank = 2, .dimensions = {NEURO_MNIST_PIXELS, 3}});
  const float *const features = neuro_tensor_const_data(inputs);
  const float *const expected = neuro_tensor_const_data(targets);
  CHECK(neuro_tensor_fill(inputs, 7.0f) == NEURO_STATUS_OK);
  CHECK(neuro_tensor_fill(targets, 8.0f) == NEURO_STATUS_OK);
  const size_t invalid_order[] = {1, 0, 2};
  CHECK(neuro_dataset_copy_batch(inputs, targets, dataset, invalid_order, 3) ==
        NEURO_STATUS_INVALID_ARGUMENT);
  CHECK(neuro_dataset_copy_batch(inputs, targets, dataset, NULL, 3) ==
        NEURO_STATUS_INVALID_ARGUMENT);
  CHECK(neuro_dataset_copy_batch(wrong_inputs, targets, dataset, order, 3) ==
        NEURO_STATUS_INVALID_SHAPE);
  CHECK(neuro_dataset_copy_batch(inputs, targets, dataset, order, 2) ==
        NEURO_STATUS_INVALID_SHAPE);
  for (size_t element = 0; element < neuro_tensor_element_count(inputs);
       ++element) {
    CHECK(features[element] == 7.0f);
  }
  for (size_t element = 0; element < neuro_tensor_element_count(targets);
       ++element) {
    CHECK(expected[element] == 8.0f);
  }

  neuro_tensor_destroy(&wrong_inputs);
}

static void test_load_and_copy_batch(const char *const image_path,
                                     const char *const label_path) {
  const unsigned char pixels[][NEURO_MNIST_PIXELS] = {
      {[0] = 255, [1] = 128, [NEURO_MNIST_PIXELS - 1] = 32},
      {[0] = 127, [NEURO_MNIST_SIDE] = 255, [NEURO_MNIST_PIXELS - 1] = 64},
  };
  const unsigned char labels[] = {7, 3};
  write_images(image_path, IMAGE_MAGIC, 2, 28, 28,
               (const unsigned char *)&pixels, sizeof(pixels));
  write_labels(label_path, LABEL_MAGIC, 2, labels, sizeof(labels));

  struct NeuroDataset *dataset = NULL;
  CHECK(neuro_dataset_load_mnist(&dataset, image_path, label_path) ==
        NEURO_STATUS_OK);
  CHECK(neuro_dataset_size(dataset) == 2);
  const struct NeuroDataset *const original = dataset;
  CHECK(neuro_dataset_load_mnist(&dataset, image_path, label_path) ==
        NEURO_STATUS_INVALID_ARGUMENT);
  CHECK(dataset == original);

  struct NeuroTensor *inputs = create_tensor((struct NeuroTensorShape){
      .rank = 2, .dimensions = {3, NEURO_MNIST_PIXELS}});
  struct NeuroTensor *targets = create_tensor((struct NeuroTensorShape){
      .rank = 2, .dimensions = {3, NEURO_MNIST_CLASSES}});
  const size_t order[] = {1, 0, 1};
  CHECK(neuro_dataset_copy_batch(inputs, targets, dataset, order, 3) ==
        NEURO_STATUS_OK);
  check_normalization(inputs, targets, pixels, labels, order);
  test_invalid_batch(inputs, targets, dataset, order);

  neuro_tensor_destroy(&targets);
  neuro_tensor_destroy(&inputs);
  neuro_dataset_destroy(&dataset);
  CHECK(dataset == NULL);
  neuro_dataset_destroy(&dataset);
  CHECK(remove(image_path) == 0);
  CHECK(remove(label_path) == 0);
}

static void expect_load_error(const char *const image_path,
                              const char *const label_path,
                              NeuroStatus expected) {
  struct NeuroDataset *dataset = NULL;
  CHECK(neuro_dataset_load_mnist(&dataset, image_path, label_path) == expected);
  CHECK(dataset == NULL);
}

#if defined(__unix__) || defined(__APPLE__)
static void test_fifo(const char *const image_path,
                      const char *const label_path) {
  CHECK(mkfifo(image_path, 0600) == 0);
  expect_load_error(image_path, label_path, NEURO_STATUS_IO_ERROR);
  CHECK(remove(image_path) == 0);

  const unsigned char pixels[NEURO_MNIST_PIXELS] = {0};
  write_images(image_path, IMAGE_MAGIC, 1, 28, 28, pixels, sizeof(pixels));
  CHECK(mkfifo(label_path, 0600) == 0);
  expect_load_error(image_path, label_path, NEURO_STATUS_IO_ERROR);
  CHECK(remove(label_path) == 0);
  CHECK(remove(image_path) == 0);
}
#endif

static void test_invalid_images(const char *const image_path,
                                const char *const label_path) {
  const unsigned char pixels[NEURO_MNIST_PIXELS + 1] = {0};
  const unsigned char label = 9;
  const struct {
    uint32_t magic;
    uint32_t width;
    size_t bytes;
  } cases[] = {
      {LABEL_MAGIC, 28, NEURO_MNIST_PIXELS},
      {IMAGE_MAGIC, 27, NEURO_MNIST_PIXELS},
      {IMAGE_MAGIC, 28, NEURO_MNIST_PIXELS - 1},
      {IMAGE_MAGIC, 28, NEURO_MNIST_PIXELS + 1},
  };
  write_labels(label_path, LABEL_MAGIC, 1, &label, 1);
  for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
    write_images(image_path, cases[i].magic, 1, 28, cases[i].width, pixels,
                 cases[i].bytes);
    expect_load_error(image_path, label_path, NEURO_STATUS_INVALID_DATA);
    CHECK(remove(image_path) == 0);
  }
  FILE *const short_header = fopen(image_path, "wbx");
  CHECK(short_header != NULL);
  write_be32(short_header, IMAGE_MAGIC);
  CHECK(fclose(short_header) == 0);
  expect_load_error(image_path, label_path, NEURO_STATUS_INVALID_DATA);
  CHECK(remove(image_path) == 0);
  CHECK(remove(label_path) == 0);
}

static void test_invalid_labels(const char *const image_path,
                                const char *const label_path) {
  const unsigned char pixels[NEURO_MNIST_PIXELS] = {0};
  const unsigned char labels[] = {9, 10};
  const struct {
    uint32_t magic;
    uint32_t count;
    const unsigned char *data;
    size_t bytes;
  } cases[] = {
      {IMAGE_MAGIC, 1, labels, 1},     {LABEL_MAGIC, 2, labels, 2},
      {LABEL_MAGIC, 1, labels, 0},     {LABEL_MAGIC, 1, labels, 2},
      {LABEL_MAGIC, 1, labels + 1, 1},
  };
  write_images(image_path, IMAGE_MAGIC, 1, 28, 28, pixels, sizeof(pixels));
  for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
    write_labels(label_path, cases[i].magic, cases[i].count, cases[i].data,
                 cases[i].bytes);
    expect_load_error(image_path, label_path, NEURO_STATUS_INVALID_DATA);
    CHECK(remove(label_path) == 0);
  }
  CHECK(remove(image_path) == 0);
}

static void test_invalid_count(const char *const image_path,
                               const char *const label_path) {
  const unsigned char pixels[NEURO_MNIST_PIXELS] = {0};
  const unsigned char label = 9;
  write_images(image_path, IMAGE_MAGIC, 0, 28, 28, pixels, 0);
  write_labels(label_path, LABEL_MAGIC, 0, &label, 0);
  expect_load_error(image_path, label_path, NEURO_STATUS_INVALID_DATA);
  CHECK(remove(image_path) == 0);
  CHECK(remove(label_path) == 0);

  write_images(image_path, IMAGE_MAGIC, UINT32_MAX, 28, 28, pixels,
               sizeof(pixels));
  write_labels(label_path, LABEL_MAGIC, UINT32_MAX, &label, 1);
  const uintmax_t max_count = (SIZE_MAX - 16) / NEURO_MNIST_PIXELS;
  const NeuroStatus expected = max_count < UINT32_MAX
                                   ? NEURO_STATUS_SIZE_OVERFLOW
                                   : NEURO_STATUS_INVALID_DATA;
  expect_load_error(image_path, label_path, expected);

  struct NeuroDataset *dataset = NULL;
  CHECK(neuro_dataset_size(NULL) == 0);
  CHECK(neuro_dataset_load_mnist(NULL, image_path, label_path) ==
        NEURO_STATUS_INVALID_ARGUMENT);
  CHECK(neuro_dataset_load_mnist(&dataset, NULL, label_path) ==
        NEURO_STATUS_INVALID_ARGUMENT);
  CHECK(neuro_dataset_load_mnist(&dataset, image_path,
                                 "absent-labels-idx1-ubyte") ==
        NEURO_STATUS_IO_ERROR);
  CHECK(dataset == NULL);
  CHECK(remove(label_path) == 0);
  CHECK(remove(image_path) == 0);
}

static void test_shuffle(void) {
  size_t first[16];
  size_t second[16];
  bool seen[16] = {false};
  for (size_t index = 0; index < 16; ++index) {
    first[index] = index;
    second[index] = index;
  }
  uint64_t first_state = 1;
  uint64_t second_state = 1;
  CHECK(neuro_dataset_shuffle_indices(first, 16, &first_state) ==
        NEURO_STATUS_OK);
  CHECK(neuro_dataset_shuffle_indices(second, 16, &second_state) ==
        NEURO_STATUS_OK);
  CHECK(first_state == second_state);

  bool moved = false;
  for (size_t index = 0; index < 16; ++index) {
    CHECK(first[index] == second[index]);
    CHECK(first[index] < 16);
    CHECK(!seen[first[index]]);
    seen[first[index]] = true;
    moved = moved || first[index] != index;
  }
  CHECK(moved);
  const size_t next_epoch[] = {10, 12, 3,  6, 0, 15, 1, 5,
                               14, 7,  11, 4, 8, 13, 2, 9};
  CHECK(neuro_dataset_shuffle_indices(first, 16, &first_state) ==
        NEURO_STATUS_OK);
  for (size_t i = 0; i < 16; ++i) {
    CHECK(first[i] == next_epoch[i]);
  }
  const uint64_t saved_state = first_state;
  CHECK(neuro_dataset_shuffle_indices(NULL, 0, &first_state) ==
        NEURO_STATUS_OK);
  CHECK(neuro_dataset_shuffle_indices(first, 1, &first_state) ==
        NEURO_STATUS_OK);
  CHECK(first_state == saved_state);
  CHECK(neuro_dataset_shuffle_indices(NULL, 16, &first_state) ==
        NEURO_STATUS_INVALID_ARGUMENT);
  CHECK(neuro_dataset_shuffle_indices(first, 16, NULL) ==
        NEURO_STATUS_INVALID_ARGUMENT);
}

static void test_shuffle_across_batches(void) {
  /* Контрольные позиции для Fisher–Yates с SplitMix64, seed = 1.
   * Вторую эпоху начинаем с перестановки и состояния первой. */
  const struct {
    size_t rows;
    size_t expected[2][4];
  } cases[] = {
      {65, {{53, 39, 45, 45}, {37, 1, 47, 47}}},
      {128, {{71, 113, 58, 65}, {78, 49, 79, 91}}},
      {129, {{1, 72, 28, 107}, {128, 12, 92, 35}}},
  };
  for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
    size_t indices[129];
    const size_t rows = cases[i].rows;
    const size_t positions[] = {0, 63, 64, rows - 1};
    for (size_t row = 0; row < rows; ++row) {
      indices[row] = row;
    }
    uint64_t state = 1;
    for (size_t epoch = 0; epoch < 2; ++epoch) {
      CHECK(neuro_dataset_shuffle_indices(indices, rows, &state) ==
            NEURO_STATUS_OK);
      for (size_t j = 0; j < sizeof(positions) / sizeof(positions[0]); ++j) {
        CHECK(indices[positions[j]] == cases[i].expected[epoch][j]);
      }
    }
  }
}

static void write_mnist_fixture(const char *const images,
                                const char *const labels, uint32_t count,
                                enum FixtureKind kind) {
  enum { DIGIT_PIXELS = 64 };
  _Static_assert(DIGIT_PIXELS * NEURO_MNIST_CLASSES < NEURO_MNIST_PIXELS,
                 "Image too small");
  unsigned char *const pixels = calloc(count, NEURO_MNIST_PIXELS);
  unsigned char *const digits = malloc(count);
  CHECK(pixels != NULL && digits != NULL);
  for (size_t row = 0; row < count; ++row) {
    const unsigned char digit = (unsigned char)(row % NEURO_MNIST_CLASSES);
    unsigned char *const image = pixels + row * NEURO_MNIST_PIXELS;
    memset(image + (size_t)digit * DIGIT_PIXELS, 255, DIGIT_PIXELS);
    digits[row] = digit;
    if (kind != TRAINING_SET) {
      image[NEURO_MNIST_PIXELS - 1] = 32;
    }
  }
  if (kind == TEST_SET_WRONG_LAST) {
    digits[count - 1] =
        (unsigned char)((digits[count - 1] + 1) % NEURO_MNIST_CLASSES);
  }
  write_images(images, IMAGE_MAGIC, count, 28, 28, pixels,
               (size_t)count * NEURO_MNIST_PIXELS);
  write_labels(labels, LABEL_MAGIC, count, digits, count);
  free(digits);
  free(pixels);
}

static struct LossRange loss_range(double loss) {
  /* Допуск учитывает округление CLI до шести знаков и вычисление
   * эталонной тестовой потери по float-вероятностям. */
  const double tolerance = 2e-6;
  return (struct LossRange){.low = loss - tolerance, .high = loss + tolerance};
}

static void print_loss_range(const struct LossRange range) {
  CHECK(printf("%.9f %.9f\n", range.low, range.high) >= 0);
}

static void make_fixture(enum FixtureKind test_kind) {
  write_mnist_fixture("train-images-idx3-ubyte", "train-labels-idx1-ubyte",
                      TRAIN_ROWS, TRAINING_SET);
  write_mnist_fixture("t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte",
                      TEST_ROWS, test_kind);
  const struct MnistReference reference = mnist_reference();
  for (size_t epoch = 0; epoch < TEST_EPOCHS; ++epoch) {
    print_loss_range(loss_range((double)reference.train_losses[epoch]));
  }
  print_loss_range(loss_range(reference.test_loss));
  CHECK(fflush(stdout) == 0);
}

static bool enter_new_directory(const char *const path) {
#ifdef _WIN32
  return _mkdir(path) == 0 && _chdir(path) == 0;
#else
  return mkdir(path, 0700) == 0 && chdir(path) == 0;
#endif
}

int main(int argc, char **const argv) {
  const bool fixture = argc == 3 && strcmp(argv[2], "--fixture") == 0;
  const bool correct_last =
      argc == 3 && strcmp(argv[2], "--fixture-correct") == 0;
  if ((argc != 2 && !fixture && !correct_last) || argv[1][0] == '-' ||
      !enter_new_directory(argv[1])) {
    fputs("Укажите новый каталог для теста IDX. Существующие каталоги "
          "запрещены.\n",
          stderr);
    return EXIT_FAILURE;
  }
  if (fixture || correct_last) {
    make_fixture(correct_last ? TEST_SET : TEST_SET_WRONG_LAST);
  } else {
    const char image_path[] = "dataset-test-images-idx3-ubyte";
    const char label_path[] = "dataset-test-labels-idx1-ubyte";
    test_load_and_copy_batch(image_path, label_path);
#if defined(__unix__) || defined(__APPLE__)
    test_fifo(image_path, label_path);
#endif
    test_invalid_images(image_path, label_path);
    test_invalid_labels(image_path, label_path);
    test_invalid_count(image_path, label_path);
    test_shuffle();
    test_shuffle_across_batches();
  }
  return EXIT_SUCCESS;
}
