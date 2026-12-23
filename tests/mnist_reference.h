#ifndef NEUROCORE_MNIST_REFERENCE_H
#define NEUROCORE_MNIST_REFERENCE_H

#include <stddef.h>

enum {
    TRAIN_ROWS = 65,
    TEST_ROWS = 67,
    TEST_EPOCHS = 4,
};

struct MnistReference {
    float train_losses[TEST_EPOCHS];
    double test_loss;
};

/* Вызывает обучение для целой матрицы и считает тестовую потерю по каждому
 * прогнозу отдельно, независимо от разбиения на батчи в примере. */
struct MnistReference mnist_reference(void);

#endif
