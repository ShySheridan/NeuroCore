#include "network.h"

#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>

#ifdef NEUROCORE_ENABLE_PROFILING
#include "profile_internal.h"
#endif

int main(void)
{
    const struct {
        int left;
        int right;
        int expected;
    } examples[] = {{0, 0, 0}, {0, 1, 1}, {1, 0, 1}, {1, 1, 0}};
    const size_t rows = sizeof(examples) / sizeof(examples[0]);
    const NeuroTensorShape input_shape = {.rank = 2, .dimensions = {rows, 2}};
    const NeuroTensorShape output_shape = {.rank = 2, .dimensions = {rows, 1}};
    const NeuroNetworkConfig model = {
        .input_size = 2, .hidden_size = 4, .output_size = 1,
        .loss = NEURO_LOSS_BINARY_CROSS_ENTROPY, .seed = 1,
    };
    /* Каждый шаг градиентного спуска использует всю таблицу истинности. */
    const NeuroTrainingConfig training = {
        .epochs = 1000, .batch_size = rows, .learning_rate = 0.25f,
    };

    NeuroNetwork *network = NULL;
    NeuroTensor *inputs = NULL;
    NeuroTensor *targets = NULL;
    NeuroTensor *predictions = NULL;
    float initial_loss = 0.0f;
    float training_loss = 0.0f;
    float final_loss = 0.0f;
    int result = EXIT_FAILURE;

    NeuroStatus status = neuro_network_create(&network, model);
    if (status == NEURO_STATUS_OK) {
        status = neuro_tensor_create(&inputs, input_shape);
    }
    if (status == NEURO_STATUS_OK) {
        status = neuro_tensor_create(&targets, output_shape);
    }
    if (status == NEURO_STATUS_OK) {
        status = neuro_tensor_create(&predictions, output_shape);
    }
    if (status == NEURO_STATUS_OK) {
        float *features = neuro_tensor_data(inputs);
        float *labels = neuro_tensor_data(targets);
        for (size_t row = 0; row < rows; ++row) {
            features[2 * row] = (float)examples[row].left;
            features[2 * row + 1] = (float)examples[row].right;
            labels[row] = (float)examples[row].expected;
        }
        status = neuro_network_evaluate(predictions, &initial_loss, network, inputs, targets);
    }
    if (status == NEURO_STATUS_OK) {
#ifdef NEUROCORE_ENABLE_PROFILING
        const uint64_t epoch_start = neuro_profile_start_epochs();
#endif
        status = neuro_network_train(&training_loss, network, inputs, targets, training);
#ifdef NEUROCORE_ENABLE_PROFILING
        if (status == NEURO_STATUS_OK && !neuro_profile_report_epochs("XOR", training.epochs, epoch_start)) {
            status = NEURO_STATUS_IO_ERROR;
        }
#endif
    }
    if (status == NEURO_STATUS_OK) {
        status = neuro_network_evaluate(predictions, &final_loss, network, inputs, targets);
    }
    if (status != NEURO_STATUS_OK) {
        fprintf(stderr, "Ошибка выполнения XOR (код %d).\n", (int)status);
        goto cleanup;
    }

    printf("BCE до обучения %.6f, после обучения %.6f.\n", (double)initial_loss, (double)final_loss);
    const float *probabilities = neuro_tensor_const_data(predictions);
    bool all_correct = true;
    for (size_t row = 0; row < rows; ++row) {
        const int predicted = probabilities[row] >= 0.5f ? 1 : 0;
        printf("%d XOR %d = %d (p(1) = %.6f, ожидаемый класс %d)\n",
               examples[row].left, examples[row].right,
               predicted, (double)probabilities[row], examples[row].expected);
        all_correct = all_correct && predicted == examples[row].expected;
    }

    const bool loss_decreased = final_loss < initial_loss;
    if (!loss_decreased) {
        fputs("Средняя BCE после обучения должна быть ниже начальной.\n", stderr);
    }
    if (!all_correct) {
        fputs("Неверное предсказание для одного или нескольких входов XOR.\n", stderr);
    }
    result = loss_decreased && all_correct ? EXIT_SUCCESS : EXIT_FAILURE;

cleanup:
    neuro_tensor_destroy(&predictions);
    neuro_tensor_destroy(&targets);
    neuro_tensor_destroy(&inputs);
    neuro_network_destroy(&network);
    return result;
}
