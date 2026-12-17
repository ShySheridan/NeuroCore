#include "loss.h"
#include "tensor_test_helpers.h"

#include <float.h>

static void test_binary_loss(void)
{
    const NeuroTensorShape shape = {.rank = 2, .dimensions = {3, 1}};
    const float log_three = (float)log(3.0);
    NeuroTensor *logits = tensor_from_values(shape, (float[]){0.0f, log_three, -log_three}, 3);
    NeuroTensor *targets = tensor_from_values(shape, (float[]){0.0f, 1.0f, 0.0f}, 3);

    float loss = 0.0f;
    CHECK(neuro_loss_from_logits(&loss, NEURO_LOSS_BINARY_CROSS_ENTROPY, logits, targets)
          == NEURO_STATUS_OK);
    check_close(loss, (log(2.0) + 2.0 * log(4.0 / 3.0)) / 3.0, 1e-7);

    neuro_tensor_destroy(&targets);
    neuro_tensor_destroy(&logits);
}

static void test_binary_loss_large_logits(void)
{
    const NeuroTensorShape shape = {.rank = 2, .dimensions = {4, 1}};
    NeuroTensor *logits = tensor_from_values(shape, (float[]){1000.0f, -1000.0f, 1000.0f, -1000.0f}, 4);
    NeuroTensor *targets = tensor_from_values(shape, (float[]){1.0f, 0.0f, 0.0f, 1.0f}, 4);

    float loss = 0.0f;
    CHECK(neuro_loss_from_logits(&loss, NEURO_LOSS_BINARY_CROSS_ENTROPY, logits, targets)
          == NEURO_STATUS_OK);
    CHECK(loss == 500.0f);

    neuro_tensor_destroy(&targets);
    neuro_tensor_destroy(&logits);
}

static void test_categorical_loss(void)
{
    const NeuroTensorShape shape = {.rank = 2, .dimensions = {2, 3}};
    NeuroTensor *logits = tensor_from_values(
        shape, (float[]){1000.0f, 1001.0f, 1002.0f, -1000.0f, -999.0f, -998.0f}, 6);
    NeuroTensor *targets = tensor_from_values(shape, (float[]){0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f}, 6);

    float loss = 0.0f;
    CHECK(neuro_loss_from_logits(&loss, NEURO_LOSS_CATEGORICAL_CROSS_ENTROPY, logits, targets)
          == NEURO_STATUS_OK);
    check_close(loss, -(log(0.24472847105479764) + log(0.6652409557748219)) / 2.0, 1e-7);

    neuro_tensor_destroy(&targets);
    neuro_tensor_destroy(&logits);
}

static void test_small_losses(void)
{
    const NeuroTensorShape binary_shape = {.rank = 2, .dimensions = {1, 1}};
    const NeuroTensorShape categorical_shape = {.rank = 2, .dimensions = {1, 2}};
    NeuroTensor *bin_logits = tensor_from_values(binary_shape, (float[]){80.0f}, 1);
    NeuroTensor *bin_targets = tensor_from_values(binary_shape, (float[]){1.0f}, 1);
    NeuroTensor *cat_logits = tensor_from_values(categorical_shape, (float[]){0.0f, -80.0f}, 2);
    NeuroTensor *cat_targets = tensor_from_values(categorical_shape, (float[]){1.0f, 0.0f}, 2);

    float loss = 0.0f;
    CHECK(neuro_loss_from_logits(&loss, NEURO_LOSS_BINARY_CROSS_ENTROPY, bin_logits, bin_targets)
          == NEURO_STATUS_OK);
    check_close(loss, exp(-80.0), 1e-41);
    CHECK(neuro_loss_from_logits(&loss, NEURO_LOSS_CATEGORICAL_CROSS_ENTROPY, cat_logits, cat_targets)
          == NEURO_STATUS_OK);
    check_close(loss, exp(-80.0), 1e-41);

    neuro_tensor_destroy(&cat_targets);
    neuro_tensor_destroy(&cat_logits);
    neuro_tensor_destroy(&bin_targets);
    neuro_tensor_destroy(&bin_logits);
}

static void test_categorical_loss_float_range(void)
{
    const NeuroTensorShape shape = {.rank = 2, .dimensions = {2, 2}};
    NeuroTensor *logits = tensor_from_values(shape, (float[]){FLT_MAX, -FLT_MAX, FLT_MAX, -FLT_MAX}, 4);
    NeuroTensor *targets = tensor_from_values(shape, (float[]){1.0f, 0.0f, 0.0f, 1.0f}, 4);
    const NeuroLossKind kind = NEURO_LOSS_CATEGORICAL_CROSS_ENTROPY;

    float loss = 0.0f;
    CHECK(neuro_loss_from_logits(&loss, kind, logits, targets) == NEURO_STATUS_OK);
    CHECK(loss == FLT_MAX);

    float *labels = neuro_tensor_data(targets);
    labels[0] = 0.0f;
    labels[1] = 1.0f;
    loss = 7.0f;
    CHECK(neuro_loss_from_logits(&loss, kind, logits, targets) == NEURO_STATUS_INVALID_DATA);
    CHECK(loss == 7.0f);

    neuro_tensor_destroy(&targets);
    neuro_tensor_destroy(&logits);
}

static void test_loss_errors(void)
{
    const NeuroLossKind bce = NEURO_LOSS_BINARY_CROSS_ENTROPY;
    const NeuroLossKind cce = NEURO_LOSS_CATEGORICAL_CROSS_ENTROPY;
    const NeuroTensorShape binary_shape = {.rank = 2, .dimensions = {2, 1}};
    const NeuroTensorShape categorical_shape = {.rank = 2, .dimensions = {1, 2}};
    NeuroTensor *bin_logits = create_tensor(binary_shape);
    NeuroTensor *bin_targets = tensor_from_values(binary_shape, (float[]){0.0f, 0.5f}, 2);
    NeuroTensor *cat_logits = create_tensor(categorical_shape);
    NeuroTensor *cat_targets = tensor_from_values(categorical_shape, (float[]){1.0f, 1.0f}, 2);
    NeuroTensor *vector = create_tensor((NeuroTensorShape){.rank = 1, .dimensions = {2}});
    float loss = 7.0f;

    CHECK(neuro_loss_from_logits(NULL, bce, bin_logits, bin_targets) == NEURO_STATUS_INVALID_ARGUMENT);
    CHECK(neuro_loss_from_logits(&loss, bce, NULL, bin_targets) == NEURO_STATUS_INVALID_ARGUMENT);
    CHECK(neuro_loss_from_logits(&loss, bce, bin_logits, NULL) == NEURO_STATUS_INVALID_ARGUMENT);
    CHECK(neuro_loss_from_logits(&loss, (NeuroLossKind)42, bin_logits, bin_targets)
          == NEURO_STATUS_INVALID_ARGUMENT);
    CHECK(neuro_loss_from_logits(&loss, bce, bin_logits, vector) == NEURO_STATUS_INVALID_SHAPE);
    CHECK(neuro_loss_from_logits(&loss, bce, vector, vector) == NEURO_STATUS_INVALID_SHAPE);
    CHECK(neuro_loss_from_logits(&loss, bce, cat_logits, cat_targets) == NEURO_STATUS_INVALID_SHAPE);
    CHECK(neuro_loss_from_logits(&loss, cce, bin_logits, bin_targets) == NEURO_STATUS_INVALID_SHAPE);
    CHECK(neuro_loss_from_logits(&loss, bce, bin_logits, bin_targets) == NEURO_STATUS_INVALID_DATA);
    CHECK(neuro_loss_from_logits(&loss, cce, cat_logits, cat_targets) == NEURO_STATUS_INVALID_DATA);
    CHECK(neuro_tensor_fill(cat_targets, 0.0f) == NEURO_STATUS_OK);
    CHECK(neuro_loss_from_logits(&loss, cce, cat_logits, cat_targets) == NEURO_STATUS_INVALID_DATA);

    neuro_tensor_data(bin_targets)[1] = 1.0f;
    neuro_tensor_data(bin_logits)[1] = INFINITY;
    CHECK(neuro_loss_from_logits(&loss, bce, bin_logits, bin_targets) == NEURO_STATUS_INVALID_DATA);
    neuro_tensor_data(cat_targets)[0] = 1.0f;
    neuro_tensor_data(cat_logits)[1] = NAN;
    CHECK(neuro_loss_from_logits(&loss, cce, cat_logits, cat_targets) == NEURO_STATUS_INVALID_DATA);
    CHECK(loss == 7.0f);

    neuro_tensor_destroy(&vector);
    neuro_tensor_destroy(&cat_targets);
    neuro_tensor_destroy(&cat_logits);
    neuro_tensor_destroy(&bin_targets);
    neuro_tensor_destroy(&bin_logits);
}

int main(void)
{
    test_binary_loss();
    test_binary_loss_large_logits();
    test_categorical_loss();
    test_small_losses();
    test_categorical_loss_float_range();
    test_loss_errors();
    return EXIT_SUCCESS;
}
