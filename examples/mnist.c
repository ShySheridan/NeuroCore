#include "dataset.h"
#include "network.h"

#include <errno.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef NEUROCORE_ENABLE_PROFILING
#include "profile_internal.h"
#endif

enum { BATCH_SIZE = 64 };

typedef struct {
    NeuroTensor *inputs;
    NeuroTensor *targets;
    NeuroTensor *probabilities;
} MnistBatch;

typedef struct {
    MnistBatch full;
    MnistBatch tail;
    size_t rows;
} MnistBatches;

typedef struct {
    double loss;
    size_t correct;
} MnistMetrics;

static NeuroStatus create_batch(MnistBatch *batch, size_t rows, bool with_predictions)
{
    const NeuroTensorShape inputs_shape = {.rank = 2, .dimensions = {rows, NEURO_MNIST_PIXELS}};
    const NeuroTensorShape targets_shape = {.rank = 2, .dimensions = {rows, NEURO_MNIST_CLASSES}};
    NeuroStatus status = neuro_tensor_create(&batch->inputs, inputs_shape);
    if (status == NEURO_STATUS_OK) {
        status = neuro_tensor_create(&batch->targets, targets_shape);
    }
    if (status == NEURO_STATUS_OK && with_predictions) {
        status = neuro_tensor_create(&batch->probabilities, targets_shape);
    }
    return status;
}

static void destroy_batch(MnistBatch *batch)
{
    neuro_tensor_destroy(&batch->probabilities);
    neuro_tensor_destroy(&batch->targets);
    neuro_tensor_destroy(&batch->inputs);
}

static NeuroStatus create_batches(MnistBatches *batches, size_t count, bool with_predictions)
{
    batches->rows = count < BATCH_SIZE ? count : BATCH_SIZE;
    const size_t tail_rows = count % batches->rows;
    NeuroStatus status = create_batch(&batches->full, batches->rows, with_predictions);
    if (status == NEURO_STATUS_OK && tail_rows != 0) {
        status = create_batch(&batches->tail, tail_rows, with_predictions);
    }
    return status;
}

static NeuroStatus train(NeuroNetwork *network, const NeuroDataset *dataset,
                         size_t epochs, uint64_t seed)
{
    const size_t count = neuro_dataset_size(dataset);
    if (count > SIZE_MAX / sizeof(size_t)) {
        return NEURO_STATUS_SIZE_OVERFLOW;
    }
    size_t *indices = malloc(count * sizeof(*indices));
    if (indices == NULL) {
        return NEURO_STATUS_OUT_OF_MEMORY;
    }
    for (size_t index = 0; index < count; ++index) {
        indices[index] = index;
    }

    MnistBatches batches = {0};
    NeuroStatus status = create_batches(&batches, count, false);
    uint64_t shuffle_state = seed;
    for (size_t epoch = 0; epoch < epochs && status == NEURO_STATUS_OK; ++epoch) {
#ifdef NEUROCORE_ENABLE_PROFILING
        const uint64_t epoch_start = neuro_profile_start_epochs();
#endif
        status = neuro_dataset_shuffle_indices(indices, count, &shuffle_state);
        double weighted_loss = 0.0;
        for (size_t start = 0; start < count && status == NEURO_STATUS_OK;) {
            const size_t remaining = count - start;
            const size_t rows = remaining < batches.rows ? remaining : batches.rows;
            MnistBatch *batch = rows == batches.rows ? &batches.full : &batches.tail;
            status = neuro_dataset_copy_batch(batch->inputs, batch->targets, dataset, indices + start, rows);
            float loss = 0.0f;
            if (status == NEURO_STATUS_OK) {
                status = neuro_network_train_batch(&loss, network, batch->inputs, batch->targets, 0.1f);
            }
            if (status == NEURO_STATUS_OK) {
                weighted_loss += (double)loss * (double)rows;
                start += rows;
            }
        }
#ifdef NEUROCORE_ENABLE_PROFILING
        if (status == NEURO_STATUS_OK && !neuro_profile_report_epochs("MNIST", 1, epoch_start)) {
            status = NEURO_STATUS_IO_ERROR;
        }
#endif
        if (status == NEURO_STATUS_OK) {
            printf("Эпоха %zu/%zu, train loss %.6f\n", epoch + 1, epochs, weighted_loss / (double)count);
            fflush(stdout);
        }
    }
    destroy_batch(&batches.tail);
    destroy_batch(&batches.full);
    free(indices);
    return status;
}

static size_t argmax(const float *row)
{
    size_t best = 0;
    for (size_t digit = 1; digit < NEURO_MNIST_CLASSES; ++digit) {
        if (row[digit] > row[best]) {
            best = digit;
        }
    }
    return best;
}

static size_t count_correct(const MnistBatch *batch, size_t rows)
{
    const float *probabilities = neuro_tensor_const_data(batch->probabilities);
    const float *targets = neuro_tensor_const_data(batch->targets);
    size_t correct = 0;
    for (size_t row = 0; row < rows; ++row) {
        const size_t offset = row * NEURO_MNIST_CLASSES;
        if (argmax(probabilities + offset) == argmax(targets + offset)) {
            ++correct;
        }
    }
    return correct;
}

static NeuroStatus evaluate(MnistMetrics *out, const NeuroNetwork *network,
                            const NeuroDataset *dataset)
{
    const size_t count = neuro_dataset_size(dataset);
    MnistBatches batches = {0};
    NeuroStatus status = create_batches(&batches, count, true);
    double weighted_loss = 0.0;
    size_t correct = 0;
    size_t indices[BATCH_SIZE];

    /* Тестовая выборка проходит в исходном порядке без обновления сети. */
    for (size_t start = 0; start < count && status == NEURO_STATUS_OK;) {
        const size_t remaining = count - start;
        const size_t rows = remaining < batches.rows ? remaining : batches.rows;
        MnistBatch *batch = rows == batches.rows ? &batches.full : &batches.tail;
        for (size_t row = 0; row < rows; ++row) {
            indices[row] = start + row;
        }
        status = neuro_dataset_copy_batch(batch->inputs, batch->targets, dataset, indices, rows);
        float loss = 0.0f;
        if (status == NEURO_STATUS_OK) {
            status = neuro_network_evaluate(batch->probabilities, &loss, network,
                                            batch->inputs, batch->targets);
        }
        if (status == NEURO_STATUS_OK) {
            weighted_loss += (double)loss * (double)rows;
            correct += count_correct(batch, rows);
            start += rows;
        }
    }
    destroy_batch(&batches.tail);
    destroy_batch(&batches.full);
    if (status == NEURO_STATUS_OK) {
        *out = (MnistMetrics){.loss = weighted_loss / (double)count, .correct = correct};
    }
    return status;
}

static char *dataset_path(const char *directory, const char *filename)
{
    const size_t directory_length = strlen(directory);
    const size_t filename_length = strlen(filename);
    if (directory_length > SIZE_MAX - filename_length - 2) {
        return NULL;
    }

    char *path = malloc(directory_length + filename_length + 2);
    if (path != NULL) {
        memcpy(path, directory, directory_length);
        path[directory_length] = '/';
        memcpy(path + directory_length + 1, filename, filename_length + 1);
    }
    return path;
}

static NeuroStatus load_split(NeuroDataset **out, const char *directory,
                              const char *images_name, const char *labels_name)
{
    char *images = dataset_path(directory, images_name);
    char *labels = dataset_path(directory, labels_name);
    NeuroStatus status = NEURO_STATUS_OUT_OF_MEMORY;
    if (images != NULL && labels != NULL) {
        status = neuro_dataset_load_mnist(out, images, labels);
    }
    free(labels);
    free(images);
    return status;
}

static bool parse_epochs(const char *text, size_t *out)
{
    if (text[0] < '0' || text[0] > '9') {
        return false;
    }
    char *end = NULL;
    errno = 0;
    const uintmax_t value = strtoumax(text, &end, 10);
    const size_t epochs = (size_t)value;
    if (errno == ERANGE || *end != '\0' || epochs == 0 || (uintmax_t)epochs != value) {
        return false;
    }
    *out = epochs;
    return true;
}

int main(int argc, char **argv)
{
    const char *directory = argc > 1 ? argv[1] : "data/mnist";
    size_t epochs = 5;
    if (argc > 3 || directory[0] == '\0' || (argc > 2 && !parse_epochs(argv[2], &epochs))) {
        fputs("Запуск: neurocore_mnist [каталог IDX] [положительное число эпох]\n", stderr);
        return EXIT_FAILURE;
    }

    const NeuroNetworkConfig model = {
        .input_size = NEURO_MNIST_PIXELS, .hidden_size = 128, .output_size = NEURO_MNIST_CLASSES,
        .loss = NEURO_LOSS_CATEGORICAL_CROSS_ENTROPY, .seed = 1,
    };
    NeuroDataset *training = NULL;
    NeuroDataset *testing = NULL;
    NeuroNetwork *network = NULL;
    MnistMetrics metrics = {0};

    const char *stage = "загрузке обучающей выборки";
    NeuroStatus status = load_split(&training, directory, "train-images-idx3-ubyte", "train-labels-idx1-ubyte");
    if (status == NEURO_STATUS_OK) {
        stage = "загрузке тестовой выборки";
        status = load_split(&testing, directory, "t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte");
    }
    if (status == NEURO_STATUS_OK) {
        stage = "создании сети";
        status = neuro_network_create(&network, model);
    }
    if (status == NEURO_STATUS_OK) {
        printf("MNIST 784 → 128 → 10, обучение %zu примеров, тест %zu примеров\n",
               neuro_dataset_size(training), neuro_dataset_size(testing));
        fflush(stdout);
        stage = "обучении";
        status = train(network, training, epochs, model.seed);
    }
    if (status == NEURO_STATUS_OK) {
        stage = "оценке тестовой выборки";
        status = evaluate(&metrics, network, testing);
    }
    if (status == NEURO_STATUS_OK) {
        const size_t count = neuro_dataset_size(testing);
        const double accuracy = 100.0 * (double)metrics.correct / (double)count;
        printf("Тест MNIST — loss %.6f, accuracy %.4f%% (%zu/%zu)\n",
               metrics.loss, accuracy, metrics.correct, count);
    } else {
        fprintf(stderr, "Ошибка при %s (код %d, каталог %s).\n", stage, (int)status, directory);
    }

    neuro_network_destroy(&network);
    neuro_dataset_destroy(&testing);
    neuro_dataset_destroy(&training);
    return status == NEURO_STATUS_OK ? EXIT_SUCCESS : EXIT_FAILURE;
}
