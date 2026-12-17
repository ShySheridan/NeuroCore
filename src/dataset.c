#include "dataset.h"

#include <stdio.h>
#include <stdlib.h>

#include "random_internal.h"

enum {
    IDX_IMAGE_MAGIC = 2051,
    IDX_LABEL_MAGIC = 2049,
};

struct NeuroDataset {
    size_t count;
    unsigned char *images;
    unsigned char *labels;
};

static uint32_t read_be32(const unsigned char *bytes)
{
    return ((uint32_t)bytes[0] << 24) | ((uint32_t)bytes[1] << 16) |
           ((uint32_t)bytes[2] << 8) | (uint32_t)bytes[3];
}

static NeuroStatus read_exact(FILE *file, void *out, size_t size)
{
    if (fread(out, 1, size, file) == size) {
        return NEURO_STATUS_OK;
    }
    return ferror(file) ? NEURO_STATUS_IO_ERROR : NEURO_STATUS_INVALID_DATA;
}

/* Проверяет размер до выделения памяти по значениям из заголовка IDX. */
static NeuroStatus check_file_size(FILE *file, size_t header_size, size_t payload_size)
{
    if (fseek(file, 0, SEEK_END) != 0) {
        return NEURO_STATUS_IO_ERROR;
    }
    const long length = ftell(file);
    if (length < 0 || fseek(file, (long)header_size, SEEK_SET) != 0) {
        return NEURO_STATUS_IO_ERROR;
    }
    return (uintmax_t)length == header_size + payload_size
        ? NEURO_STATUS_OK
        : NEURO_STATUS_INVALID_DATA;
}

static NeuroStatus load_records(NeuroDataset **out, FILE *image_file, FILE *label_file)
{
    unsigned char image_header[16];
    unsigned char label_header[8];
    NeuroStatus status = read_exact(image_file, image_header, sizeof(image_header));
    if (status == NEURO_STATUS_OK) {
        status = read_exact(label_file, label_header, sizeof(label_header));
    }
    if (status != NEURO_STATUS_OK) {
        return status;
    }

    const uint32_t count = read_be32(image_header + 4);
    if (read_be32(image_header) != IDX_IMAGE_MAGIC || read_be32(label_header) != IDX_LABEL_MAGIC ||
        count == 0 || read_be32(label_header + 4) != count ||
        read_be32(image_header + 8) != NEURO_MNIST_SIDE ||
        read_be32(image_header + 12) != NEURO_MNIST_SIDE) {
        return NEURO_STATUS_INVALID_DATA;
    }

    const uintmax_t max_count = (SIZE_MAX - sizeof(image_header)) / NEURO_MNIST_PIXELS;
    if ((uintmax_t)count > max_count) {
        return NEURO_STATUS_SIZE_OVERFLOW;
    }
    const size_t rows = (size_t)count;
    const size_t image_bytes = rows * NEURO_MNIST_PIXELS;
    status = check_file_size(image_file, sizeof(image_header), image_bytes);
    if (status == NEURO_STATUS_OK) {
        status = check_file_size(label_file, sizeof(label_header), rows);
    }
    if (status != NEURO_STATUS_OK) {
        return status;
    }

    NeuroDataset *dataset = malloc(sizeof(*dataset));
    if (dataset == NULL) {
        return NEURO_STATUS_OUT_OF_MEMORY;
    }
    *dataset = (NeuroDataset){.count = rows};
    dataset->images = malloc(image_bytes);
    dataset->labels = malloc(rows);
    if (dataset->images == NULL || dataset->labels == NULL) {
        neuro_dataset_destroy(&dataset);
        return NEURO_STATUS_OUT_OF_MEMORY;
    }

    status = read_exact(image_file, dataset->images, image_bytes);
    if (status == NEURO_STATUS_OK) {
        status = read_exact(label_file, dataset->labels, rows);
    }
    if (status != NEURO_STATUS_OK) {
        neuro_dataset_destroy(&dataset);
        return status;
    }
    for (size_t row = 0; row < rows; ++row) {
        if (dataset->labels[row] >= NEURO_MNIST_CLASSES) {
            neuro_dataset_destroy(&dataset);
            return NEURO_STATUS_INVALID_DATA;
        }
    }

    *out = dataset;
    return NEURO_STATUS_OK;
}

NeuroStatus neuro_dataset_load_mnist(NeuroDataset **out,
                                     const char *images_path,
                                     const char *labels_path)
{
    if (out == NULL || *out != NULL || images_path == NULL || labels_path == NULL) {
        return NEURO_STATUS_INVALID_ARGUMENT;
    }

    FILE *images = fopen(images_path, "rb");
    if (images == NULL) {
        return NEURO_STATUS_IO_ERROR;
    }
    FILE *labels = fopen(labels_path, "rb");
    if (labels == NULL) {
        fclose(images);
        return NEURO_STATUS_IO_ERROR;
    }

    NeuroDataset *dataset = NULL;
    NeuroStatus status = load_records(&dataset, images, labels);
    const int labels_close = fclose(labels);
    const int images_close = fclose(images);
    if (status == NEURO_STATUS_OK && (labels_close != 0 || images_close != 0)) {
        neuro_dataset_destroy(&dataset);
        status = NEURO_STATUS_IO_ERROR;
    }
    if (status == NEURO_STATUS_OK) {
        *out = dataset;
    }
    return status;
}

void neuro_dataset_destroy(NeuroDataset **dataset)
{
    if (dataset == NULL || *dataset == NULL) {
        return;
    }

    free((*dataset)->labels);
    free((*dataset)->images);
    free(*dataset);
    *dataset = NULL;
}

size_t neuro_dataset_size(const NeuroDataset *dataset)
{
    return dataset == NULL ? 0 : dataset->count;
}

NeuroStatus neuro_dataset_copy_batch(NeuroTensor *out_inputs,
                                     NeuroTensor *out_targets,
                                     const NeuroDataset *dataset,
                                     const size_t *indices,
                                     size_t batch_size)
{
    if (out_inputs == NULL || out_targets == NULL || out_inputs == out_targets ||
        dataset == NULL || indices == NULL || batch_size == 0) {
        return NEURO_STATUS_INVALID_ARGUMENT;
    }

    const NeuroTensorShape inputs_shape = neuro_tensor_shape(out_inputs);
    const NeuroTensorShape targets_shape = neuro_tensor_shape(out_targets);
    if (inputs_shape.rank != 2 || targets_shape.rank != 2 ||
        inputs_shape.dimensions[0] != batch_size || targets_shape.dimensions[0] != batch_size ||
        inputs_shape.dimensions[1] != NEURO_MNIST_PIXELS ||
        targets_shape.dimensions[1] != NEURO_MNIST_CLASSES) {
        return NEURO_STATUS_INVALID_SHAPE;
    }
    for (size_t row = 0; row < batch_size; ++row) {
        if (indices[row] >= dataset->count) {
            return NEURO_STATUS_INVALID_ARGUMENT;
        }
    }

    float *inputs = neuro_tensor_data(out_inputs);
    float *targets = neuro_tensor_data(out_targets);
    for (size_t row = 0; row < batch_size; ++row) {
        const size_t index = indices[row];
        const unsigned char *image = dataset->images + index * NEURO_MNIST_PIXELS;
        float *input_row = inputs + row * NEURO_MNIST_PIXELS;
        float *target_row = targets + row * NEURO_MNIST_CLASSES;
        for (size_t pixel = 0; pixel < NEURO_MNIST_PIXELS; ++pixel) {
            input_row[pixel] = (float)image[pixel] / 255.0f;
        }
        for (size_t digit = 0; digit < NEURO_MNIST_CLASSES; ++digit) {
            target_row[digit] = digit == dataset->labels[index] ? 1.0f : 0.0f;
        }
    }
    return NEURO_STATUS_OK;
}

NeuroStatus neuro_dataset_shuffle_indices(size_t *indices, size_t count, uint64_t *state)
{
    if (state == NULL || (indices == NULL && count != 0)) {
        return NEURO_STATUS_INVALID_ARGUMENT;
    }

    for (size_t remaining = count; remaining > 1; --remaining) {
        const uint64_t bound = (uint64_t)remaining;
        /* Пропускаем неполный остаток диапазона для равномерного выбора индекса. */
        const uint64_t threshold = (UINT64_C(0) - bound) % bound;
        uint64_t value;
        do {
            value = neuro_splitmix64(state);
        } while (value < threshold);

        const size_t other = (size_t)(value % bound);
        const size_t last = remaining - 1;
        const size_t temporary = indices[last];
        indices[last] = indices[other];
        indices[other] = temporary;
    }
    return NEURO_STATUS_OK;
}
