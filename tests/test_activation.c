#include <float.h>
#include <math.h>

#include "activation.h"
#include "tensor_test_helpers.h"

static void test_relu(void)
{
    const struct NeuroTensorShape shape = {.rank = 1, .dimensions = {5}};
    const float values[] = {-1000.0f, -0.5f, 0.0f, 1.25f, 2.0f};
    const float expected[] = {0.0f, 0.0f, 0.0f, 1.25f, 2.0f};
    struct NeuroTensor *input = tensor_from_values(shape, values, 5);
    struct NeuroTensor *out = create_tensor(shape);

    CHECK(neuro_relu(out, input) == NEURO_STATUS_OK);
    check_values(out, expected, 5);
    check_values(input, values, 5);
    CHECK(neuro_relu(input, input) == NEURO_STATUS_OK);
    check_values(input, expected, 5);

    neuro_tensor_destroy(&out);
    neuro_tensor_destroy(&input);
}

static void test_sigmoid(void)
{
    const struct NeuroTensorShape shape = {.rank = 2, .dimensions = {2, 3}};
    const float values[] = {-1000.0f, -2.0f, 0.0f, 2.0f, 1000.0f, -80.0f};
    struct NeuroTensor *input = tensor_from_values(shape, values, 6);

    CHECK(neuro_sigmoid(input, input) == NEURO_STATUS_OK);
    const float *const out = neuro_tensor_const_data(input);
    CHECK(out[0] == 0.0f);
    check_close(out[1], 0.1192029220, 1e-7);
    CHECK(out[2] == 0.5f);
    check_close(out[3], 0.8807970780, 1e-7);
    CHECK(out[4] == 1.0f);
    check_close(out[5], exp(-80.0), 1e-41);

    neuro_tensor_destroy(&input);
}

static void test_softmax(void)
{
    const struct NeuroTensorShape shape = {.rank = 2, .dimensions = {4, 3}};
    const float values[] = {
        1000.0f, 1001.0f, 1002.0f,
        -1000.0f, -999.0f, -998.0f,
        10.0f, 10.0f, 10.0f,
        FLT_MAX, -FLT_MAX, 0.0f,
    };
    const double expected[] = {0.0900305732, 0.2447284711, 0.6652409558};
    struct NeuroTensor *input = tensor_from_values(shape, values, 12);
    struct NeuroTensor *out = create_tensor(shape);

    CHECK(neuro_softmax(out, input) == NEURO_STATUS_OK);
    const float *const probabilities = neuro_tensor_const_data(out);
    for (size_t column = 0; column < 3; ++column) {
        check_close(probabilities[column], expected[column], 1e-7);
        check_close(probabilities[3 + column], expected[column], 1e-7);
        check_close(probabilities[6 + column], 1.0 / 3.0, 1e-7);
    }
    CHECK(probabilities[9] == 1.0f);
    CHECK(probabilities[10] == 0.0f);
    CHECK(probabilities[11] == 0.0f);
    check_values(input, values, 12);
    CHECK(neuro_softmax(input, input) == NEURO_STATUS_OK);
    check_values(input, probabilities, 12);

    neuro_tensor_destroy(&out);
    neuro_tensor_destroy(&input);
}

static void test_softmax_single_column(void)
{
    const struct NeuroTensorShape shape = {.rank = 2, .dimensions = {2, 1}};
    struct NeuroTensor *input = tensor_from_values(shape, (const float[]){-FLT_MAX, FLT_MAX}, 2);

    CHECK(neuro_softmax(input, input) == NEURO_STATUS_OK);
    check_values(input, (const float[]){1.0f, 1.0f}, 2);
    neuro_tensor_destroy(&input);
}

static void test_softmax_saturated_row(void)
{
    const struct NeuroTensorShape shape = {.rank = 2, .dimensions = {1, 3}};
    struct NeuroTensor *values = tensor_from_values(shape, (const float[]){-62, 18, 0}, 3);
    CHECK(neuro_softmax(values, values) == NEURO_STATUS_OK);

    const float *const probabilities = neuro_tensor_const_data(values);
    CHECK(probabilities[1] == 1.0f);
    check_close(probabilities[0], exp(-80.0), 1e-41);
    check_close(probabilities[2], exp(-18.0), 2e-15);
    neuro_tensor_destroy(&values);
}

static void test_activation_errors(void)
{
    const struct NeuroTensorShape shape = {.rank = 2, .dimensions = {2, 2}};
    const float original[] = {7.0f, 8.0f, 9.0f, 10.0f};
    struct NeuroTensor *out = tensor_from_values(shape, original, 4);
    struct NeuroTensor *input = tensor_from_values(shape, (const float[]){1.0f, -1.0f, 2.0f, NAN}, 4);
    struct NeuroTensor *wrong_shape = create_tensor((struct NeuroTensorShape){.rank = 2, .dimensions = {1, 4}});
    struct NeuroTensor *vector = create_tensor((struct NeuroTensorShape){.rank = 1, .dimensions = {4}});
    NeuroStatus (*const activations[])(struct NeuroTensor *, const struct NeuroTensor *) = {
        neuro_relu, neuro_sigmoid, neuro_softmax,
    };

    for (size_t index = 0; index < sizeof(activations) / sizeof(activations[0]); ++index) {
        CHECK(activations[index](NULL, input) == NEURO_STATUS_INVALID_ARGUMENT);
        CHECK(activations[index](out, NULL) == NEURO_STATUS_INVALID_ARGUMENT);
        CHECK(activations[index](out, wrong_shape) == NEURO_STATUS_INVALID_SHAPE);
        CHECK(activations[index](out, input) == NEURO_STATUS_INVALID_DATA);
    }
    neuro_tensor_data(input)[3] = INFINITY;
    CHECK(neuro_softmax(out, input) == NEURO_STATUS_INVALID_DATA);
    CHECK(neuro_softmax(vector, vector) == NEURO_STATUS_INVALID_SHAPE);
    check_values(out, original, 4);

    neuro_tensor_destroy(&vector);
    neuro_tensor_destroy(&wrong_shape);
    neuro_tensor_destroy(&input);
    neuro_tensor_destroy(&out);
}

int main(void)
{
    test_relu();
    test_sigmoid();
    test_softmax();
    test_softmax_single_column();
    test_softmax_saturated_row();
    test_activation_errors();
    return EXIT_SUCCESS;
}
