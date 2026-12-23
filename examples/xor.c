#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>

#include "network.h"
#ifdef NEUROCORE_ENABLE_PROFILING
#include "profile_report.h"
#endif

enum { XOR_ROWS = 4 };

struct XorExample {
    bool left;
    bool right;
    bool expected;
};

struct XorRun {
    struct NeuroNetwork *network;
    struct NeuroTensor *inputs;
    struct NeuroTensor *targets;
    struct NeuroTensor *probabilities;
    float initial_loss;
    float final_loss;
#ifdef NEUROCORE_ENABLE_PROFILING
    struct EpochTimes times;
#endif
};

struct XorResult {
    bool predictions[XOR_ROWS];
    bool passed;
};

static NeuroStatus prepare(struct XorRun *const run, const struct XorExample *const examples)
{
    const struct NeuroNetworkConfig model = {
        .input_size = 2, .hidden_size = 4, .output_size = 1,
        .loss = NEURO_LOSS_BINARY_CROSS_ENTROPY, .seed = 1,
    };
    const struct NeuroTensorShape inputs = {.rank = 2, .dimensions = {XOR_ROWS, model.input_size}};
    const struct NeuroTensorShape outputs = {.rank = 2, .dimensions = {XOR_ROWS, model.output_size}};
    NeuroStatus status = neuro_network_create(&run->network, model);
    if (status == NEURO_STATUS_OK) {
        status = neuro_tensor_create(&run->inputs, inputs);
    }
    if (status == NEURO_STATUS_OK) {
        status = neuro_tensor_create(&run->targets, outputs);
    }
    if (status != NEURO_STATUS_OK) {
        return status;
    }
    float *const features = neuro_tensor_data(run->inputs);
    float *const labels = neuro_tensor_data(run->targets);
    for (size_t row = 0; row < XOR_ROWS; ++row) {
        features[2 * row] = (float)examples[row].left;
        features[2 * row + 1] = (float)examples[row].right;
        labels[row] = (float)examples[row].expected;
    }
    return neuro_tensor_create(&run->probabilities, outputs);
}

static NeuroStatus train(struct XorRun *const run, const struct NeuroTrainingConfig training)
{
    const NeuroStatus initial = neuro_network_evaluate(run->probabilities, &run->initial_loss,
                                                       run->network, run->inputs, run->targets);
    if (initial != NEURO_STATUS_OK) {
        return initial;
    }
#ifdef NEUROCORE_ENABLE_PROFILING
    const uint64_t start = neuro_profile_start_epochs(run->network);
#endif
    float loss = 0.0f;
    const NeuroStatus status = neuro_network_train(&loss, run->network, run->inputs, run->targets, training);
    if (status != NEURO_STATUS_OK) {
        return status;
    }
#ifdef NEUROCORE_ENABLE_PROFILING
    run->times = finish_profile(run->network, training.epochs, start);
#endif
    return neuro_network_evaluate(run->probabilities, &run->final_loss,
                                  run->network, run->inputs, run->targets);
}

static struct XorResult evaluate_result(const struct XorRun *const run,
                                       const struct XorExample *const examples)
{
    const float *const probabilities = neuro_tensor_const_data(run->probabilities);
    struct XorResult result = {.passed = run->final_loss < run->initial_loss};
    for (size_t row = 0; row < XOR_ROWS; ++row) {
        result.predictions[row] = probabilities[row] >= 0.5f;
        result.passed = result.passed && result.predictions[row] == examples[row].expected;
    }
    return result;
}

static bool print_result(const struct XorRun *const run, const struct XorExample *const examples,
                         const struct XorResult *const result)
{
    if (printf("BCE до обучения %.6f, после обучения %.6f.\n",
               (double)run->initial_loss, (double)run->final_loss) < 0) {
        return false;
    }
    const float *const probabilities = neuro_tensor_const_data(run->probabilities);
    for (size_t row = 0; row < XOR_ROWS; ++row) {
        if (printf("%d XOR %d = %d (p(1) = %.6f, ожидаемый класс %d)\n",
                   examples[row].left, examples[row].right, result->predictions[row],
                   (double)probabilities[row], examples[row].expected) < 0) {
            return false;
        }
    }
    return fflush(stdout) == 0;
}

static bool print_report(const struct XorRun *const run, const struct XorExample *const examples,
                         const struct XorResult *const result)
{
    if (!print_result(run, examples, result)) {
        fputs("Не удалось записать результат XOR.\n", stderr);
        return false;
    }
    if (!result->passed) {
        return fputs("Проверка XOR требует снижения BCE и четырёх правильных ответов.\n", stderr) != EOF;
    }
    return true;
}

int main(void)
{
    const struct XorExample examples[XOR_ROWS] = {
        {false, false, false},
        {false, true, true},
        {true, false, true},
        {true, true, false},
    };
    const struct NeuroTrainingConfig training = {
        .epochs = 1000, .batch_size = XOR_ROWS, .learning_rate = 0.25f,
    };
    struct XorRun run = {0};
    NeuroStatus status = prepare(&run, examples);
    if (status == NEURO_STATUS_OK) {
        status = train(&run, training);
    }
    bool passed = false;
    if (status == NEURO_STATUS_OK) {
        const struct XorResult result = evaluate_result(&run, examples);
        passed = print_report(&run, examples, &result) && result.passed;
#ifdef NEUROCORE_ENABLE_PROFILING
        passed = print_profile("XOR", training.epochs, run.times) && passed;
#endif
    } else {
        fprintf(stderr, "Ошибка выполнения XOR (код %d).\n", (int)status);
    }
    neuro_tensor_destroy(&run.probabilities);
    neuro_tensor_destroy(&run.targets);
    neuro_tensor_destroy(&run.inputs);
    neuro_network_destroy(&run.network);
    return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}
