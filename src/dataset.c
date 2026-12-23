#if defined(__unix__) || defined(__APPLE__)
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#ifndef _FILE_OFFSET_BITS
#define _FILE_OFFSET_BITS 64
#endif
#endif

#include "dataset.h"

#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>

#if defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#elif defined(_WIN32)
#include <io.h>
#include <sys/stat.h>
#endif

#include "random_internal.h"

enum {
    IDX_IMAGE_HEADER = 16,
    IDX_LABEL_HEADER = 8,
    IDX_IMAGE_MAGIC = 2051,
    IDX_LABEL_MAGIC = 2049,
};

struct NeuroDataset {
    size_t count;
    unsigned char *images;
    unsigned char *labels;
};

static uint32_t read_be32(const unsigned char *const bytes)
{
    return ((uint32_t)bytes[0] << 24) | ((uint32_t)bytes[1] << 16) |
           ((uint32_t)bytes[2] << 8) | (uint32_t)bytes[3];
}

static NeuroStatus read_exact(FILE *const file, void *const out, size_t size)
{
    if (fread(out, 1, size, file) == size) {
        return NEURO_STATUS_OK;
    }
    return ferror(file) ? NEURO_STATUS_IO_ERROR : NEURO_STATUS_INVALID_DATA;
}

static FILE *open_idx(const char *const path)
{
#if defined(__unix__) || defined(__APPLE__)
    /* FIFO без писателя блокирует обычный fopen ещё до проверки типа файла. */
    const int descriptor = open(path, O_RDONLY | O_NONBLOCK | O_NOCTTY);
    if (descriptor < 0) {
        return NULL;
    }
    struct stat info;
    if (fstat(descriptor, &info) == 0 && S_ISREG(info.st_mode)) {
        FILE *const stream = fdopen(descriptor, "rb");
        if (stream != NULL) {
            return stream;
        }
    }
    close(descriptor);
    return NULL;
#else
    return fopen(path, "rb");
#endif
}

static NeuroStatus check_file_size(FILE *const file, size_t header_size, size_t payload_size)
{
#if defined(__unix__) || defined(__APPLE__)
    struct stat info;
    if (fstat(fileno(file), &info) != 0 || info.st_size < 0) {
        return NEURO_STATUS_IO_ERROR;
    }
    return (uintmax_t)info.st_size == header_size + payload_size
        ? NEURO_STATUS_OK : NEURO_STATUS_INVALID_DATA;
#elif defined(_WIN32)
    struct _stat64 info;
    if (_fstat64(_fileno(file), &info) != 0 || (info.st_mode & _S_IFMT) != _S_IFREG ||
        info.st_size < 0) {
        return NEURO_STATUS_IO_ERROR;
    }
    return (uintmax_t)info.st_size == header_size + payload_size
        ? NEURO_STATUS_OK : NEURO_STATUS_INVALID_DATA;
#else
    /* Для бинарных потоков ISO C не гарантирует поддержку SEEK_END. */
    (void)header_size;
    unsigned char buffer[BUFSIZ];
    fpos_t position;
    if (fgetpos(file, &position) != 0) {
        return NEURO_STATUS_IO_ERROR;
    }
    size_t remaining = payload_size;
    while (remaining > 0) {
        const size_t chunk = remaining < sizeof(buffer) ? remaining : sizeof(buffer);
        const NeuroStatus status = read_exact(file, buffer, chunk);
        if (status != NEURO_STATUS_OK) {
            return status;
        }
        remaining -= chunk;
    }
    if (fgetc(file) != EOF) {
        return NEURO_STATUS_INVALID_DATA;
    }
    if (ferror(file) || fsetpos(file, &position) != 0) {
        return NEURO_STATUS_IO_ERROR;
    }
    return NEURO_STATUS_OK;
#endif
}

static NeuroStatus parse_headers(const unsigned char *const images, const unsigned char *const labels,
                                 size_t *const out_count)
{
    const uint32_t count = read_be32(images + 4);
    if (read_be32(images) != IDX_IMAGE_MAGIC || read_be32(labels) != IDX_LABEL_MAGIC ||
        count == 0 || read_be32(labels + 4) != count ||
        read_be32(images + 8) != NEURO_MNIST_SIDE || read_be32(images + 12) != NEURO_MNIST_SIDE) {
        return NEURO_STATUS_INVALID_DATA;
    }

    const uintmax_t max_count = (SIZE_MAX - IDX_IMAGE_HEADER) / NEURO_MNIST_PIXELS;
    if ((uintmax_t)count > max_count) {
        return NEURO_STATUS_SIZE_OVERFLOW;
    }
    *out_count = (size_t)count;
    return NEURO_STATUS_OK;
}

static NeuroStatus read_headers(FILE *const images, FILE *const labels, size_t *const count)
{
    unsigned char image_header[IDX_IMAGE_HEADER];
    unsigned char label_header[IDX_LABEL_HEADER];
    NeuroStatus status = read_exact(images, image_header, sizeof(image_header));
    if (status == NEURO_STATUS_OK) {
        status = read_exact(labels, label_header, sizeof(label_header));
    }
    if (status == NEURO_STATUS_OK) {
        status = parse_headers(image_header, label_header, count);
    }
    if (status == NEURO_STATUS_OK) {
        status = check_file_size(images, sizeof(image_header), *count * NEURO_MNIST_PIXELS);
    }
    if (status == NEURO_STATUS_OK) {
        status = check_file_size(labels, sizeof(label_header), *count);
    }
    return status;
}

static bool labels_valid(const unsigned char *const labels, size_t count)
{
    for (size_t row = 0; row < count; ++row) {
        if (labels[row] >= NEURO_MNIST_CLASSES) {
            return false;
        }
    }
    return true;
}

static NeuroStatus load_records(struct NeuroDataset **const out, FILE *const images, FILE *const labels)
{
    size_t count = 0;
    NeuroStatus status = read_headers(images, labels, &count);
    if (status != NEURO_STATUS_OK) {
        return status;
    }

    struct NeuroDataset *dataset = malloc(sizeof(*dataset));
    if (dataset == NULL) {
        return NEURO_STATUS_OUT_OF_MEMORY;
    }
    const size_t image_bytes = count * NEURO_MNIST_PIXELS;
    dataset->count = count;
    dataset->images = malloc(image_bytes);
    dataset->labels = malloc(count);
    if (dataset->images == NULL || dataset->labels == NULL) {
        neuro_dataset_destroy(&dataset);
        return NEURO_STATUS_OUT_OF_MEMORY;
    }

    status = read_exact(images, dataset->images, image_bytes);
    if (status == NEURO_STATUS_OK) {
        status = read_exact(labels, dataset->labels, count);
    }
    if (status == NEURO_STATUS_OK && !labels_valid(dataset->labels, count)) {
        status = NEURO_STATUS_INVALID_DATA;
    }
    if (status != NEURO_STATUS_OK) {
        neuro_dataset_destroy(&dataset);
        return status;
    }
    *out = dataset;
    return NEURO_STATUS_OK;
}

NeuroStatus neuro_dataset_load_mnist(struct NeuroDataset **const out,
                                     const char *const images_path,
                                     const char *const labels_path)
{
    if (out == NULL || *out != NULL || images_path == NULL || labels_path == NULL) {
        return NEURO_STATUS_INVALID_ARGUMENT;
    }

    FILE *const images = open_idx(images_path);
    if (images == NULL) {
        return NEURO_STATUS_IO_ERROR;
    }
    FILE *const labels = open_idx(labels_path);
    if (labels == NULL) {
        fclose(images);
        return NEURO_STATUS_IO_ERROR;
    }

    struct NeuroDataset *dataset = NULL;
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

void neuro_dataset_destroy(struct NeuroDataset **const dataset)
{
    if (dataset == NULL || *dataset == NULL) {
        return;
    }

    free((*dataset)->labels);
    free((*dataset)->images);
    free(*dataset);
    *dataset = NULL;
}

size_t neuro_dataset_size(const struct NeuroDataset *const dataset)
{
    return dataset == NULL ? 0 : dataset->count;
}

NeuroStatus neuro_dataset_copy_batch(struct NeuroTensor *const out_inputs,
                                     struct NeuroTensor *const out_targets,
                                     const struct NeuroDataset *const dataset,
                                     const size_t *const indices,
                                     size_t batch_size)
{
    if (out_inputs == NULL || out_targets == NULL || out_inputs == out_targets ||
        dataset == NULL || indices == NULL || batch_size == 0) {
        return NEURO_STATUS_INVALID_ARGUMENT;
    }

    const struct NeuroTensorShape inputs_shape = neuro_tensor_shape(out_inputs);
    const struct NeuroTensorShape targets_shape = neuro_tensor_shape(out_targets);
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

    float *const inputs = neuro_tensor_data(out_inputs);
    float *const targets = neuro_tensor_data(out_targets);
    for (size_t row = 0; row < batch_size; ++row) {
        const size_t index = indices[row];
        const unsigned char *const image = dataset->images + index * NEURO_MNIST_PIXELS;
        float *const input_row = inputs + row * NEURO_MNIST_PIXELS;
        float *const target_row = targets + row * NEURO_MNIST_CLASSES;
        for (size_t pixel = 0; pixel < NEURO_MNIST_PIXELS; ++pixel) {
            input_row[pixel] = (float)image[pixel] / 255.0f;
        }
        for (size_t digit = 0; digit < NEURO_MNIST_CLASSES; ++digit) {
            target_row[digit] = digit == dataset->labels[index] ? 1.0f : 0.0f;
        }
    }
    return NEURO_STATUS_OK;
}

NeuroStatus neuro_dataset_shuffle_indices(size_t *const indices, size_t count, uint64_t *const state)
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
