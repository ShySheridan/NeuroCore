#include <stdint.h>
#include <stdio.h>

#include "network_test_helpers.h"
#include "tensor_internal.h"
#ifdef NEUROCORE_ENABLE_PROFILING
#include "profile_internal.h"
#endif

/* В тестовой сборке CTest отклоняет выдачу «reuse:alloc». */
void neuro_trace_tensor_allocation(void)
{
    fputs("alloc ", stderr);
}

static void test_buffer_capacity(void)
{
    struct NeuroTensor *matrix = NULL;
    const struct NeuroTensorShape full = {2, {64, 10}};
    const struct NeuroTensorShape tail = {2, {1, 10}};
    CHECK(neuro_tensor_prepare(&matrix, full) == NEURO_STATUS_OK);
    const float *const storage = neuro_tensor_const_data(matrix);
#ifdef UINTPTR_MAX
    CHECK((uintptr_t)storage % NEURO_TENSOR_ALIGNMENT == 0);
#endif
    CHECK(neuro_tensor_prepare(&matrix, tail) == NEURO_STATUS_OK);
    CHECK(neuro_tensor_const_data(matrix) == storage);
    CHECK(neuro_tensor_element_count(matrix) == 10);
    CHECK(neuro_tensor_prepare(&matrix, full) == NEURO_STATUS_OK);
    CHECK(neuro_tensor_const_data(matrix) == storage);
    CHECK(neuro_tensor_element_count(matrix) == 640);
    CHECK(neuro_tensor_fill(matrix, 3.0f) == NEURO_STATUS_OK);
    const struct NeuroTensorShape invalid = {2, {SIZE_MAX, 8}};
    CHECK(neuro_tensor_prepare(&matrix, invalid) == NEURO_STATUS_SIZE_OVERFLOW);
    CHECK(neuro_tensor_const_data(matrix) == storage);
    CHECK(neuro_tensor_element_count(matrix) == 640);
    CHECK(storage[639] == 3.0f);
    neuro_tensor_destroy(&matrix);
}

/* У второй сети между шагами размеры буферов не меняются. Дублирование
 * одной и той же строки степенью двойки сохраняет средний градиент. */
static void test_batch_resize(void)
{
    const struct NeuroNetworkConfig model = {
        .input_size = 1, .hidden_size = 5, .output_size = 2,
        .loss = NEURO_LOSS_CATEGORICAL_CROSS_ENTROPY, .seed = 9,
    };
    struct NeuroNetwork *varying = create_network(model);
    struct NeuroNetwork *fixed = create_network(model);
    struct NeuroTensor *one = tensor_from_values((struct NeuroTensorShape){2, {1, 1}}, (const float[]){1}, 1);
    struct NeuroTensor *target = tensor_from_values((struct NeuroTensorShape){2, {1, 2}},
                                                  (const float[]){0, 1}, 2);
    const size_t sizes[] = {1, 32, 2, 8, 64, 1, 64};
#ifdef NEUROCORE_ENABLE_PROFILING
    (void)neuro_profile_start_epochs(varying);
#endif
    for (size_t i = 0; i < sizeof(sizes) / sizeof(sizes[0]); ++i) {
        const size_t rows = sizes[i];
        struct NeuroTensor *x = create_tensor((struct NeuroTensorShape){2, {rows, 1}});
        struct NeuroTensor *y = create_tensor((struct NeuroTensorShape){2, {rows, 2}});
        CHECK(neuro_tensor_fill(x, 1.0f) == NEURO_STATUS_OK);
        for (size_t row = 0; row < rows; ++row) {
            neuro_tensor_data(y)[2 * row + 1] = 1;
        }
        float actual = 0;
        float expected = 0;
        CHECK(neuro_network_train_batch(&actual, varying, x, y, 0.1f) == NEURO_STATUS_OK);
#ifdef NEUROCORE_ENABLE_PROFILING
        (void)neuro_profile_start_epochs(fixed);
#endif
        CHECK(neuro_network_train_batch(&expected, fixed, one, target, 0.1f) == NEURO_STATUS_OK);
        check_close(actual, (double)expected, 1e-6);
#ifdef NEUROCORE_ENABLE_PROFILING
        CHECK(neuro_network_profile(varying)->batches == i + 1);
        CHECK(neuro_network_profile(fixed)->batches == 1);
#endif
        neuro_tensor_destroy(&y);
        neuro_tensor_destroy(&x);
    }
    neuro_tensor_destroy(&target);
    neuro_tensor_destroy(&one);
    neuro_network_destroy(&fixed);
    neuro_network_destroy(&varying);
}

static void check_reuse_step(struct NeuroNetwork *const network, struct NeuroEvaluation *const evaluation,
                             size_t rows, size_t capacity)
{
    const struct NeuroTensorShape shape = {2, {rows, 2}};
    struct NeuroTensor *inputs = create_tensor(shape);
    struct NeuroTensor *targets = create_tensor(shape);
    struct NeuroTensor *out = create_tensor(shape);
    struct NeuroTensor *expected = create_tensor(shape);
    for (size_t i = 0; i < rows; ++i) {
        neuro_tensor_data(inputs)[2 * i] = 1.0f;
        neuro_tensor_data(targets)[2 * i + i % 2] = 1.0f;
    }

    float loss = -1;
    float reference = -1;
    fputs(rows > capacity ? "grow:" : "reuse:", stderr);
    CHECK(neuro_network_train_batch(&loss, network, inputs, targets, 0.1f) == NEURO_STATUS_OK);
    CHECK(neuro_network_evaluate_batch(out, &loss, network, inputs, targets, evaluation) == NEURO_STATUS_OK);
    fputs("done\n", stderr);

    CHECK(neuro_network_evaluate(expected, &reference, network, inputs, targets) == NEURO_STATUS_OK);
    CHECK(loss == reference);
    CHECK(neuro_network_predict(expected, network, inputs) == NEURO_STATUS_OK);
    check_values(out, neuro_tensor_const_data(expected), 2 * rows);
    neuro_tensor_destroy(&expected);
    neuro_tensor_destroy(&out);
    neuro_tensor_destroy(&targets);
    neuro_tensor_destroy(&inputs);
}

static void test_evaluation_retry(const struct NeuroNetwork *const network,
                                  struct NeuroEvaluation *const evaluation)
{
    const struct NeuroTensorShape shape = {2, {2, 2}};
    struct NeuroTensor *inputs = create_tensor(shape);
    struct NeuroTensor *targets = tensor_from_values(shape, (const float[]){1, 0, 0, 0}, 4);
    struct NeuroTensor *out = create_tensor(shape);
    CHECK(neuro_tensor_fill(out, 17.0f) == NEURO_STATUS_OK);
    float loss = -1;
    CHECK(neuro_network_evaluate_batch(out, &loss, network, inputs, targets, NULL)
          == NEURO_STATUS_INVALID_ARGUMENT);
    CHECK(neuro_network_evaluate_batch(out, neuro_tensor_data(out), network, inputs, targets, evaluation)
          == NEURO_STATUS_INVALID_ARGUMENT);
    CHECK(neuro_network_evaluate_batch(out, &loss, network, inputs, targets, evaluation)
          == NEURO_STATUS_INVALID_DATA);
    CHECK(loss == -1);
    check_values(out, (const float[]){17, 17, 17, 17}, 4);
    neuro_tensor_data(targets)[3] = 1;
    CHECK(neuro_network_evaluate_batch(out, &loss, network, inputs, targets, evaluation) == NEURO_STATUS_OK);
    CHECK(loss > 0 && isfinite(loss));
    neuro_tensor_destroy(&out);
    neuro_tensor_destroy(&targets);
    neuro_tensor_destroy(&inputs);
}

static void test_workspace_reuse(void)
{
    const struct NeuroNetworkConfig model = {
        .input_size = 2, .hidden_size = 5, .output_size = 2,
        .loss = NEURO_LOSS_CATEGORICAL_CROSS_ENTROPY, .seed = 1,
    };
    struct NeuroNetwork *network = create_network(model);
    struct NeuroEvaluation *evaluation = NULL;
    CHECK(neuro_evaluation_create(NULL) == NEURO_STATUS_INVALID_ARGUMENT);
    CHECK(neuro_evaluation_create(&evaluation) == NEURO_STATUS_OK);
    CHECK(neuro_evaluation_create(&evaluation) == NEURO_STATUS_INVALID_ARGUMENT);
    const size_t sizes[] = {64, 32, 64, 65, 1, 65};
    size_t capacity = 0;
    for (size_t i = 0; i < sizeof(sizes) / sizeof(sizes[0]); ++i) {
        check_reuse_step(network, evaluation, sizes[i], capacity);
        if (sizes[i] > capacity) {
            capacity = sizes[i];
        }
    }
    test_evaluation_retry(network, evaluation);
    neuro_network_destroy(&network);
    neuro_evaluation_destroy(&evaluation);
    CHECK(evaluation == NULL);
    neuro_evaluation_destroy(&evaluation);
    neuro_evaluation_destroy(NULL);
}

int main(void)
{
    test_buffer_capacity();
    test_workspace_reuse();
    test_batch_resize();
    return EXIT_SUCCESS;
}
