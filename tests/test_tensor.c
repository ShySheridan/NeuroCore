#include <stdint.h>

#include "tensor_test_helpers.h"

static void test_scalar(void)
{
    struct NeuroTensor *tensor = create_tensor((struct NeuroTensorShape){.rank = 0, .dimensions = {7, 9}});
    const struct NeuroTensorShape actual = neuro_tensor_shape(tensor);
    CHECK(actual.rank == 0);
    CHECK(actual.dimensions[0] == 0);
    CHECK(actual.dimensions[1] == 0);
    check_values(tensor, (const float[]){0.0f}, 1);

    CHECK(neuro_tensor_fill(tensor, 2.5f) == NEURO_STATUS_OK);
    check_values(tensor, (const float[]){2.5f}, 1);
    neuro_tensor_destroy(&tensor);
    CHECK(tensor == NULL);
}

static void test_vector(void)
{
    struct NeuroTensor *tensor = create_tensor((struct NeuroTensorShape){.rank = 1, .dimensions = {3, 9}});
    const struct NeuroTensorShape actual = neuro_tensor_shape(tensor);
    CHECK(actual.rank == 1);
    CHECK(actual.dimensions[0] == 3);
    CHECK(actual.dimensions[1] == 0);
    check_values(tensor, (const float[]){0.0f, 0.0f, 0.0f}, 3);

    CHECK(neuro_tensor_fill(tensor, -2.0f) == NEURO_STATUS_OK);
    check_values(tensor, (const float[]){-2.0f, -2.0f, -2.0f}, 3);
    neuro_tensor_destroy(&tensor);
}

static void test_matrix(void)
{
    struct NeuroTensor *tensor = create_tensor((struct NeuroTensorShape){.rank = 2, .dimensions = {2, 3}});
    const struct NeuroTensorShape actual = neuro_tensor_shape(tensor);
    CHECK(actual.rank == 2);
    CHECK(actual.dimensions[0] == 2);
    CHECK(actual.dimensions[1] == 3);
    check_values(tensor, (const float[]){0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}, 6);

    float *const data = neuro_tensor_data(tensor);
    data[1 * actual.dimensions[1] + 2] = 4.0f;
    check_values(tensor, (const float[]){0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 4.0f}, 6);
    neuro_tensor_destroy(&tensor);
}

static void test_clone(void)
{
    struct NeuroTensor *source = create_tensor((struct NeuroTensorShape){.rank = 1, .dimensions = {2}});
    CHECK(neuro_tensor_fill(source, 1.0f) == NEURO_STATUS_OK);

    struct NeuroTensor *clone = NULL;
    CHECK(neuro_tensor_clone(&clone, source) == NEURO_STATUS_OK);
    CHECK(neuro_tensor_shape(clone).rank == 1);
    CHECK(neuro_tensor_shape(clone).dimensions[0] == 2);
    check_values(clone, (const float[]){1.0f, 1.0f}, 2);

    neuro_tensor_data(clone)[1] = 3.0f;
    check_values(source, (const float[]){1.0f, 1.0f}, 2);
    neuro_tensor_destroy(&source);
    check_values(clone, (const float[]){1.0f, 3.0f}, 2);
    neuro_tensor_destroy(&clone);
}

static void test_copy(void)
{
    const struct NeuroTensorShape shape = {.rank = 2, .dimensions = {2, 2}};
    const float expected[] = {1.0f, 2.0f, -3.0f, 4.0f};
    struct NeuroTensor *source = tensor_from_values(shape, expected, 4);
    struct NeuroTensor *destination = create_tensor(shape);

    CHECK(neuro_tensor_copy(destination, source) == NEURO_STATUS_OK);
    neuro_tensor_data(source)[0] = 0.0f;
    check_values(destination, expected, 4);
    CHECK(neuro_tensor_copy(destination, destination) == NEURO_STATUS_OK);
    check_values(destination, expected, 4);

    neuro_tensor_destroy(&destination);
    neuro_tensor_destroy(&source);
}

static void test_incompatible_copy_shapes(void)
{
    const struct NeuroTensorShape shapes[] = {
        {.rank = 1, .dimensions = {6}},
        {.rank = 2, .dimensions = {3, 2}},
        {.rank = 2, .dimensions = {2, 2}},
    };
    struct NeuroTensor *source = create_tensor((struct NeuroTensorShape){.rank = 2, .dimensions = {2, 3}});

    for (size_t index = 0; index < sizeof(shapes) / sizeof(shapes[0]); ++index) {
        struct NeuroTensor *destination = create_tensor(shapes[index]);
        CHECK(neuro_tensor_fill(destination, 4.0f) == NEURO_STATUS_OK);
        CHECK(neuro_tensor_copy(destination, source) == NEURO_STATUS_INVALID_SHAPE);

        const float *const data = neuro_tensor_const_data(destination);
        for (size_t element = 0; element < neuro_tensor_element_count(destination); ++element) {
            CHECK(data[element] == 4.0f);
        }

        neuro_tensor_destroy(&destination);
    }

    neuro_tensor_destroy(&source);
}

static void test_invalid_shapes(void)
{
    const struct NeuroTensorShape shapes[] = {
        {.rank = NEURO_TENSOR_MAX_RANK + 1, .dimensions = {1, 1}},
        {.rank = 1, .dimensions = {0}},
        {.rank = 2, .dimensions = {0, 3}},
        {.rank = 2, .dimensions = {2, 0}},
    };
    struct NeuroTensor *tensor = NULL;

    for (size_t index = 0; index < sizeof(shapes) / sizeof(shapes[0]); ++index) {
        CHECK(neuro_tensor_create(&tensor, shapes[index]) == NEURO_STATUS_INVALID_SHAPE);
        CHECK(tensor == NULL);
    }

    CHECK(neuro_tensor_create(&tensor, (struct NeuroTensorShape){.rank = 0}) == NEURO_STATUS_OK);
    neuro_tensor_destroy(&tensor);
}

static void test_size_overflow(void)
{
    const struct NeuroTensorShape shapes[] = {
        {.rank = 2, .dimensions = {SIZE_MAX, 2}},
        {.rank = 1, .dimensions = {SIZE_MAX / sizeof(float) + 1}},
        {.rank = 1, .dimensions = {SIZE_MAX / sizeof(float)}},
        {.rank = 1, .dimensions = {(SIZE_MAX - 64) / sizeof(float)}},
    };
    struct NeuroTensor *tensor = NULL;

    for (size_t index = 0; index < sizeof(shapes) / sizeof(shapes[0]); ++index) {
        CHECK(neuro_tensor_create(&tensor, shapes[index]) == NEURO_STATUS_SIZE_OVERFLOW);
        CHECK(tensor == NULL);
    }
}

static void test_invalid_arguments_and_destroy(void)
{
    const struct NeuroTensorShape shape = {.rank = 0};
    struct NeuroTensor *owner = NULL;
    CHECK(neuro_tensor_create(NULL, shape) == NEURO_STATUS_INVALID_ARGUMENT);
    CHECK(neuro_tensor_clone(&owner, NULL) == NEURO_STATUS_INVALID_ARGUMENT);
    CHECK(owner == NULL);
    CHECK(neuro_tensor_fill(NULL, 1.0f) == NEURO_STATUS_INVALID_ARGUMENT);

    owner = create_tensor(shape);
    const struct NeuroTensor *const original = owner;
    CHECK(neuro_tensor_fill(owner, 3.0f) == NEURO_STATUS_OK);
    CHECK(neuro_tensor_create(&owner, shape) == NEURO_STATUS_INVALID_ARGUMENT);
    CHECK(neuro_tensor_clone(&owner, original) == NEURO_STATUS_INVALID_ARGUMENT);
    CHECK(neuro_tensor_clone(NULL, original) == NEURO_STATUS_INVALID_ARGUMENT);
    CHECK(neuro_tensor_copy(NULL, original) == NEURO_STATUS_INVALID_ARGUMENT);
    CHECK(neuro_tensor_copy(owner, NULL) == NEURO_STATUS_INVALID_ARGUMENT);
    CHECK(owner == original);
    check_values(owner, (const float[]){3.0f}, 1);

    neuro_tensor_destroy(&owner);
    CHECK(owner == NULL);
    neuro_tensor_destroy(&owner);
    neuro_tensor_destroy(NULL);
}

int main(void)
{
    CHECK(neuro_tensor_data(NULL) == NULL);
    CHECK(neuro_tensor_const_data(NULL) == NULL);
    CHECK(neuro_tensor_element_count(NULL) == 0);
    CHECK(neuro_tensor_shape(NULL).rank > NEURO_TENSOR_MAX_RANK);
    test_scalar();
    test_vector();
    test_matrix();
    test_clone();
    test_copy();
    test_incompatible_copy_shapes();
    test_invalid_shapes();
    test_size_overflow();
    test_invalid_arguments_and_destroy();
    return EXIT_SUCCESS;
}
