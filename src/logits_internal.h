#ifndef NEUROCORE_LOGITS_INTERNAL_H
#define NEUROCORE_LOGITS_INTERNAL_H

#include <math.h>
#include <stddef.h>

/* Вычитает максимум перед вычислением экспонент. Один максимальный элемент
 * исключается из суммы, чтобы log1p сохранял малый вклад остальных логитов. */
static inline double neuro_shifted_exp_tail(const float *logits, size_t columns,
                                            double *out_maximum)
{
    size_t max_column = 0;
    for (size_t column = 1; column < columns; ++column) {
        if (logits[column] > logits[max_column]) {
            max_column = column;
        }
    }

    const double maximum = (double)logits[max_column];
    double tail = 0.0;
    for (size_t column = 0; column < columns; ++column) {
        if (column != max_column) {
            tail += exp((double)logits[column] - maximum);
        }
    }

    *out_maximum = maximum;
    return tail;
}

#endif
