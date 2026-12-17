#ifndef NEUROCORE_TENSOR_TEST_HELPERS_H
#define NEUROCORE_TENSOR_TEST_HELPERS_H

#include "tensor.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(condition)                                                     \
    do {                                                                     \
        if (!(condition)) {                                                  \
            fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__,    \
                    #condition);                                             \
            exit(EXIT_FAILURE);                                              \
        }                                                                    \
    } while (0)

static inline NeuroTensor *create_tensor(NeuroTensorShape shape)
{
    NeuroTensor *tensor = NULL;
    CHECK(neuro_tensor_create(&tensor, shape) == NEURO_STATUS_OK);
    CHECK(tensor != NULL);
    return tensor;
}

static inline NeuroTensor *tensor_from_values(NeuroTensorShape shape,
                                              const float *values,
                                              size_t count)
{
    NeuroTensor *tensor = create_tensor(shape);
    CHECK(neuro_tensor_element_count(tensor) == count);
    memcpy(neuro_tensor_data(tensor), values, count * sizeof(*values));
    return tensor;
}

static inline void check_values(const NeuroTensor *tensor,
                                const float *expected,
                                size_t count)
{
    CHECK(neuro_tensor_element_count(tensor) == count);
    const float *data = neuro_tensor_const_data(tensor);
    CHECK(data != NULL);

    for (size_t index = 0; index < count; ++index) {
        CHECK(data[index] == expected[index]);
    }
}

static inline void check_close(float actual, double expected, double tolerance)
{
    if (!(fabs((double)actual - expected) <= tolerance)) {
        fprintf(stderr, "Ожидалось %.12g, получено %.12g (допуск %.6g)\n",
                expected, (double)actual, tolerance);
        exit(EXIT_FAILURE);
    }
}

#endif
