#include "dataset.h"
#include "tensor_test_helpers.h"

#include <stdbool.h>

enum { IMAGE_MAGIC = 2051, LABEL_MAGIC = 2049 };

static const char image_file[] = "dataset-test-images-idx3-ubyte";
static const char label_file[] = "dataset-test-labels-idx1-ubyte";

static void write_be32(FILE *file, uint32_t value)
{
    const unsigned char bytes[] = {
        (unsigned char)(value >> 24), (unsigned char)(value >> 16),
        (unsigned char)(value >> 8), (unsigned char)value,
    };
    CHECK(fwrite(bytes, 1, sizeof(bytes), file) == sizeof(bytes));
}

static void write_images(const char *path, uint32_t magic, uint32_t count,
                         uint32_t height, uint32_t width,
                         const unsigned char *pixels, size_t bytes)
{
    FILE *file = fopen(path, "wb");
    CHECK(file != NULL);
    write_be32(file, magic);
    write_be32(file, count);
    write_be32(file, height);
    write_be32(file, width);
    CHECK(fwrite(pixels, 1, bytes, file) == bytes);
    CHECK(fclose(file) == 0);
}

static void write_labels(const char *path, uint32_t magic, uint32_t count,
                         const unsigned char *labels, size_t bytes)
{
    FILE *file = fopen(path, "wb");
    CHECK(file != NULL);
    write_be32(file, magic);
    write_be32(file, count);
    CHECK(fwrite(labels, 1, bytes, file) == bytes);
    CHECK(fclose(file) == 0);
}

static void test_load_and_copy_batch(void)
{
    const unsigned char pixels[][NEURO_MNIST_PIXELS] = {
        {[0] = 255, [1] = 128, [NEURO_MNIST_PIXELS - 1] = 32},
        {[0] = 127, [NEURO_MNIST_SIDE] = 255, [NEURO_MNIST_PIXELS - 1] = 64},
    };
    const unsigned char labels[] = {7, 3};
    write_images(image_file, IMAGE_MAGIC, 2, 28, 28, (const unsigned char *)&pixels, sizeof(pixels));
    write_labels(label_file, LABEL_MAGIC, 2, labels, sizeof(labels));

    NeuroDataset *dataset = NULL;
    CHECK(neuro_dataset_load_mnist(&dataset, image_file, label_file) == NEURO_STATUS_OK);
    CHECK(neuro_dataset_size(dataset) == 2);
    NeuroDataset *original = dataset;
    CHECK(neuro_dataset_load_mnist(&dataset, image_file, label_file) == NEURO_STATUS_INVALID_ARGUMENT);
    CHECK(dataset == original);

    NeuroTensor *inputs = create_tensor((NeuroTensorShape){.rank = 2, .dimensions = {3, 784}});
    NeuroTensor *targets = create_tensor((NeuroTensorShape){.rank = 2, .dimensions = {3, 10}});
    NeuroTensor *wrong_inputs = create_tensor((NeuroTensorShape){.rank = 2, .dimensions = {784, 3}});
    const size_t order[] = {1, 0, 1};
    CHECK(neuro_dataset_copy_batch(inputs, targets, dataset, order, 3) == NEURO_STATUS_OK);

    const float *features = neuro_tensor_const_data(inputs);
    const float *expected = neuro_tensor_const_data(targets);
    for (size_t row = 0; row < 3; ++row) {
        for (size_t pixel = 0; pixel < 784; ++pixel) {
            check_close(features[row * 784 + pixel], (double)pixels[order[row]][pixel] / 255.0, 1e-7);
        }
        for (size_t digit = 0; digit < 10; ++digit) {
            CHECK(expected[row * 10 + digit] == (digit == labels[order[row]] ? 1.0f : 0.0f));
        }
    }

    CHECK(neuro_tensor_fill(inputs, 7.0f) == NEURO_STATUS_OK);
    CHECK(neuro_tensor_fill(targets, 8.0f) == NEURO_STATUS_OK);
    const size_t invalid_order[] = {1, 0, 2};
    CHECK(neuro_dataset_copy_batch(inputs, targets, dataset, invalid_order, 3)
          == NEURO_STATUS_INVALID_ARGUMENT);
    CHECK(neuro_dataset_copy_batch(inputs, targets, dataset, NULL, 3) == NEURO_STATUS_INVALID_ARGUMENT);
    CHECK(neuro_dataset_copy_batch(wrong_inputs, targets, dataset, order, 3)
          == NEURO_STATUS_INVALID_SHAPE);
    CHECK(neuro_dataset_copy_batch(inputs, targets, dataset, order, 2) == NEURO_STATUS_INVALID_SHAPE);
    for (size_t element = 0; element < 3 * 784; ++element) {
        CHECK(features[element] == 7.0f);
    }
    for (size_t element = 0; element < 3 * 10; ++element) {
        CHECK(expected[element] == 8.0f);
    }

    neuro_tensor_destroy(&wrong_inputs);
    neuro_tensor_destroy(&targets);
    neuro_tensor_destroy(&inputs);
    neuro_dataset_destroy(&dataset);
    CHECK(dataset == NULL);
    neuro_dataset_destroy(&dataset);
}

static void expect_load_error(NeuroStatus expected)
{
    NeuroDataset *dataset = NULL;
    CHECK(neuro_dataset_load_mnist(&dataset, image_file, label_file) == expected);
    CHECK(dataset == NULL);
}

static void test_invalid_idx(void)
{
    const unsigned char pixels[NEURO_MNIST_PIXELS + 1] = {0};
    const unsigned char labels[] = {9, 10};
    write_labels(label_file, LABEL_MAGIC, 1, labels, 1);
    write_images(image_file, LABEL_MAGIC, 1, 28, 28, pixels, NEURO_MNIST_PIXELS);
    expect_load_error(NEURO_STATUS_INVALID_DATA);
    write_images(image_file, IMAGE_MAGIC, 1, 28, 27, pixels, NEURO_MNIST_PIXELS);
    expect_load_error(NEURO_STATUS_INVALID_DATA);
    write_images(image_file, IMAGE_MAGIC, 1, 28, 28, pixels, NEURO_MNIST_PIXELS - 1);
    expect_load_error(NEURO_STATUS_INVALID_DATA);
    write_images(image_file, IMAGE_MAGIC, 1, 28, 28, pixels, sizeof(pixels));
    expect_load_error(NEURO_STATUS_INVALID_DATA);

    FILE *short_header = fopen(image_file, "wb");
    CHECK(short_header != NULL);
    write_be32(short_header, IMAGE_MAGIC);
    CHECK(fclose(short_header) == 0);
    expect_load_error(NEURO_STATUS_INVALID_DATA);

    write_images(image_file, IMAGE_MAGIC, 1, 28, 28, pixels, NEURO_MNIST_PIXELS);
    write_labels(label_file, IMAGE_MAGIC, 1, labels, 1);
    expect_load_error(NEURO_STATUS_INVALID_DATA);
    write_labels(label_file, LABEL_MAGIC, 2, labels, 2);
    expect_load_error(NEURO_STATUS_INVALID_DATA);
    write_labels(label_file, LABEL_MAGIC, 1, labels, 0);
    expect_load_error(NEURO_STATUS_INVALID_DATA);
    write_labels(label_file, LABEL_MAGIC, 1, labels, 2);
    expect_load_error(NEURO_STATUS_INVALID_DATA);
    write_labels(label_file, LABEL_MAGIC, 1, labels + 1, 1);
    expect_load_error(NEURO_STATUS_INVALID_DATA);

    write_images(image_file, IMAGE_MAGIC, 0, 28, 28, pixels, 0);
    write_labels(label_file, LABEL_MAGIC, 0, labels, 0);
    expect_load_error(NEURO_STATUS_INVALID_DATA);

    write_images(image_file, IMAGE_MAGIC, UINT32_MAX, 28, 28, pixels, NEURO_MNIST_PIXELS);
    write_labels(label_file, LABEL_MAGIC, UINT32_MAX, labels, 1);
    const uintmax_t max_count = (SIZE_MAX - 16) / NEURO_MNIST_PIXELS;
    expect_load_error(max_count < UINT32_MAX ? NEURO_STATUS_SIZE_OVERFLOW : NEURO_STATUS_INVALID_DATA);

    NeuroDataset *dataset = NULL;
    CHECK(neuro_dataset_load_mnist(NULL, image_file, label_file) == NEURO_STATUS_INVALID_ARGUMENT);
    CHECK(neuro_dataset_load_mnist(&dataset, NULL, label_file) == NEURO_STATUS_INVALID_ARGUMENT);
    CHECK(neuro_dataset_load_mnist(&dataset, image_file, "absent-labels-idx1-ubyte")
          == NEURO_STATUS_IO_ERROR);
    CHECK(dataset == NULL);
    CHECK(remove(label_file) == 0);
    CHECK(remove(image_file) == 0);
}

static void test_shuffle(void)
{
    size_t first[16];
    size_t second[16];
    bool seen[16] = {false};
    for (size_t index = 0; index < 16; ++index) {
        first[index] = index;
        second[index] = index;
    }
    uint64_t first_state = 1;
    uint64_t second_state = 1;
    CHECK(neuro_dataset_shuffle_indices(first, 16, &first_state) == NEURO_STATUS_OK);
    CHECK(neuro_dataset_shuffle_indices(second, 16, &second_state) == NEURO_STATUS_OK);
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
    CHECK(neuro_dataset_shuffle_indices(NULL, 16, &first_state) == NEURO_STATUS_INVALID_ARGUMENT);
    CHECK(neuro_dataset_shuffle_indices(first, 16, NULL) == NEURO_STATUS_INVALID_ARGUMENT);
}

static void write_mnist_fixture(const char *images, const char *labels, uint32_t count, bool testing)
{
    unsigned char *pixels = calloc(count, NEURO_MNIST_PIXELS);
    unsigned char *digits = malloc(count);
    CHECK(pixels != NULL && digits != NULL);
    for (size_t row = 0; row < count; ++row) {
        const unsigned char digit = (unsigned char)(row % 2);
        unsigned char *image = pixels + row * NEURO_MNIST_PIXELS;
        memset(image + (size_t)digit * 300, 255, 96);
        digits[row] = digit;
        if (testing) {
            image[NEURO_MNIST_PIXELS - 1] = 32;
        }
    }
    /* Последний тестовый пример имеет метку отсутствующего в обучении класса. */
    if (testing) {
        digits[count - 1] = 2;
    }
    write_images(images, IMAGE_MAGIC, count, 28, 28, pixels, (size_t)count * NEURO_MNIST_PIXELS);
    write_labels(labels, LABEL_MAGIC, count, digits, count);
    free(digits);
    free(pixels);
}

int main(void)
{
    test_load_and_copy_batch();
    test_invalid_idx();
    test_shuffle();
    write_mnist_fixture("train-images-idx3-ubyte", "train-labels-idx1-ubyte", 65, false);
    write_mnist_fixture("t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte", 67, true);
    return EXIT_SUCCESS;
}
