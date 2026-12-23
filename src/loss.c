#include "loss.h"

#include <float.h>
#include <math.h>
#include <stdbool.h>

#include "logits_internal.h"
#include "loss_internal.h"
#include "tensor_internal.h"

enum LossMode {
    LOSS_ONLY,
    LOSS_WITH_GRADIENT,
    LOSS_WITH_PROBABILITIES,
};

struct LossOutput {
    enum LossMode mode;
    float *values;
    double *non_target;
};

/* Два места на каждые DBL_MANT_DIG разрядов диапазона binary64,
 * включая субнормальные значения и перенос. */
enum { LOSS_PARTS = 2 * ((DBL_MAX_EXP - DBL_MIN_EXP) / DBL_MANT_DIG + 2) };

struct LossSum {
    size_t count;
    double parts[LOSS_PARTS];
};

static NeuroStatus validate_loss_operands(NeuroLossKind loss, const struct NeuroTensor *const values,
                                          const struct NeuroTensor *const targets)
{
    if (values == NULL || targets == NULL ||
        (loss != NEURO_LOSS_BINARY_CROSS_ENTROPY && loss != NEURO_LOSS_CATEGORICAL_CROSS_ENTROPY)) {
        return NEURO_STATUS_INVALID_ARGUMENT;
    }

    const struct NeuroTensorShape shape = neuro_tensor_shape(values);
    const size_t columns = shape.dimensions[1];
    const bool binary = loss == NEURO_LOSS_BINARY_CROSS_ENTROPY;
    if (shape.rank != 2 || !neuro_tensor_same_shape(values, targets) ||
        (binary ? columns != 1 : columns < 2)) {
        return NEURO_STATUS_INVALID_SHAPE;
    }
    return NEURO_STATUS_OK;
}

static bool is_binary_target(float value)
{
    return value == 0.0f || value == 1.0f;
}

static size_t categorical_target_column(const float *const row, size_t columns)
{
    size_t target_column = columns;
    for (size_t column = 0; column < columns; ++column) {
        if (row[column] == 1.0f && target_column == columns) {
            target_column = column;
        } else if (row[column] != 0.0f) {
            return columns;
        }
    }
    return target_column;
}

/* FastTwoSum сохраняет каждую ошибку округления. Одной поправки
 * недостаточно для суммы FLT_MAX, 2^63, единицы и −2^63. */
static void add_term(struct LossSum *const sum, double value)
{
    size_t kept = 0;
    for (size_t i = 0; i < sum->count; ++i) {
        double other = sum->parts[i];
        if (fabs(value) < fabs(other)) {
            const double temporary = value;
            value = other;
            other = temporary;
        }
        const double high = value + other;
        const double low = other - (high - value);
        if (low != 0.0) {
            sum->parts[kept++] = low;
        }
        value = high;
    }
    if (value != 0.0) {
        if (kept == LOSS_PARTS) {
            sum->parts[0] = NAN;
            sum->count = 1;
            return;
        }
        sum->parts[kept++] = value;
    }
    sum->count = kept;
}

static double leading_term(const struct LossSum *const sum)
{
    return sum->count == 0 ? 0.0 : sum->parts[sum->count - 1];
}

static NeuroStatus mean_loss(float *const out, struct LossSum *const sum, size_t rows)
{
    const double mean = leading_term(sum) / (double)rows;
    const double limit = (double)rows * (double)FLT_MAX;
    /* Сравниваем с точным произведением до округления среднего. */
    add_term(sum, -limit);
    add_term(sum, fma(-(double)rows, (double)FLT_MAX, limit));
    if (!(leading_term(sum) <= 0.0)) {
        return NEURO_STATUS_INVALID_DATA;
    }
    *out = (float)fmin(mean, (double)FLT_MAX);
    return NEURO_STATUS_OK;
}

static double binary_loss(double logit, float target, double scale, enum LossMode mode, float *const out)
{
    const double margin = target == 1.0f ? logit : -logit;
    const double decay = exp(-fabs(margin));
    if (mode == LOSS_WITH_GRADIENT) {
        /* При y = 1 вычисляем −sigmoid(−z), чтобы не вычитать единицу из sigmoid(z). */
        const double error = neuro_sigmoid_from_decay(-margin, decay);
        *out = (float)((target == 1.0f ? -error : error) * scale);
    } else if (mode == LOSS_WITH_PROBABILITIES) {
        *out = (float)neuro_sigmoid_from_decay(logit, decay);
    }
    return fmax(-margin, 0.0) + log1p(decay);
}

static void categorical_gradient(struct LossOutput out, const float *const logits, size_t columns,
                                 size_t target, double scale, const struct NeuroLogitSum *const sum)
{
    const double factor = scale / (1.0 + sum->tail);
    double other_weights = 0.0;
    for (size_t column = 0; column < columns; ++column) {
        if (column != target) {
            const double weight = neuro_logit_weight(sum, logits, column);
            other_weights += weight;
            const double gradient = weight * factor;
            out.values[column] = (float)gradient;
            if (out.non_target != NULL) {
                out.non_target[column < target ? column : column - 1] = gradient;
            }
        }
    }
    out.values[target] = (float)(-other_weights * factor);
}

static void categorical_loss(struct LossSum *const loss, const float *const logits, size_t columns,
                             size_t target, double scale, struct LossOutput out)
{
    struct NeuroLogitSum sum;
    neuro_shifted_exponentials(&sum, logits, columns);
    /* Вычитание целевого логита до накопления теряет малую поправку к FLT_MAX. */
    add_term(loss, sum.maximum);
    add_term(loss, -(double)logits[target]);
    add_term(loss, log1p(sum.tail));
    if (out.mode == LOSS_WITH_GRADIENT) {
        categorical_gradient(out, logits, columns, target, scale, &sum);
    } else if (out.mode == LOSS_WITH_PROBABILITIES) {
        neuro_normalize_logits(out.values, logits, columns, &sum);
    }
}

static NeuroStatus validate_logits(const float *const out_loss, NeuroLossKind loss,
                                   const struct NeuroTensor *const logits,
                                   const struct NeuroTensor *const targets)
{
    if (out_loss == NULL) {
        return NEURO_STATUS_INVALID_ARGUMENT;
    }
    const NeuroStatus validation = validate_loss_operands(loss, logits, targets);
    if (validation != NEURO_STATUS_OK) {
        return validation;
    }
    if (neuro_tensor_contains(logits, out_loss) || neuro_tensor_contains(targets, out_loss)) {
        return NEURO_STATUS_INVALID_ARGUMENT;
    }
    return neuro_tensor_is_finite(logits) ? NEURO_STATUS_OK : NEURO_STATUS_INVALID_DATA;
}

static NeuroStatus loss_from_logits(float *const out_loss, NeuroLossKind loss,
                                    const struct NeuroTensor *const logits,
                                    const struct NeuroTensor *const targets, struct LossOutput output)
{
    if (output.mode != LOSS_ONLY && output.values == NULL) {
        return NEURO_STATUS_INVALID_ARGUMENT;
    }
    const NeuroStatus validation = validate_logits(out_loss, loss, logits, targets);
    if (validation != NEURO_STATUS_OK) {
        return validation;
    }

    const struct NeuroTensorShape shape = neuro_tensor_shape(logits);
    const size_t rows = shape.dimensions[0];
    const size_t columns = shape.dimensions[1];
    const double scale = 1.0 / (double)rows;
    const float *const values = neuro_tensor_const_data(logits);
    const float *const labels = neuro_tensor_const_data(targets);
    struct LossSum sum = {0};
    for (size_t row = 0; row < rows; ++row) {
        const size_t offset = row * columns;
        const struct LossOutput row_output = {
            .mode = output.mode,
            .values = output.values == NULL ? NULL : output.values + offset,
            .non_target = output.non_target == NULL ? NULL : output.non_target + row * (columns - 1),
        };
        if (loss == NEURO_LOSS_BINARY_CROSS_ENTROPY) {
            if (!is_binary_target(labels[row])) {
                return NEURO_STATUS_INVALID_DATA;
            }
            const double term = binary_loss((double)values[row], labels[row], scale, output.mode, row_output.values);
            add_term(&sum, term);
        } else {
            const size_t target = categorical_target_column(labels + offset, columns);
            if (target == columns) {
                return NEURO_STATUS_INVALID_DATA;
            }
            categorical_loss(&sum, values + offset, columns, target, scale, row_output);
        }
    }

    return mean_loss(out_loss, &sum, rows);
}

NeuroStatus neuro_loss_from_logits(float *const out_loss,
                                   NeuroLossKind loss,
                                   const struct NeuroTensor *const logits,
                                   const struct NeuroTensor *const targets)
{
    return loss_from_logits(out_loss, loss, logits, targets, (struct LossOutput){.mode = LOSS_ONLY});
}

NeuroStatus neuro_loss_backward_from_logits(float *const out_loss,
                                            NeuroLossKind loss,
                                            struct NeuroTensor *const logits,
                                            const struct NeuroTensor *const targets,
                                            double *const non_target)
{
    if (logits == NULL || logits == targets) {
        return NEURO_STATUS_INVALID_ARGUMENT;
    }
    const struct LossOutput output = {
        .mode = LOSS_WITH_GRADIENT,
        .values = neuro_tensor_data(logits),
        .non_target = non_target,
    };
    return loss_from_logits(out_loss, loss, logits, targets, output);
}

NeuroStatus neuro_loss_evaluate_from_logits(float *const out_loss,
                                            NeuroLossKind loss,
                                            struct NeuroTensor *const logits,
                                            const struct NeuroTensor *const targets)
{
    if (logits == NULL || logits == targets) {
        return NEURO_STATUS_INVALID_ARGUMENT;
    }
    const struct LossOutput output = {.mode = LOSS_WITH_PROBABILITIES, .values = neuro_tensor_data(logits)};
    return loss_from_logits(out_loss, loss, logits, targets, output);
}

static bool valid_probability_row(const float *const probabilities, const float *const targets, size_t columns)
{
    if (columns == 1) {
        return is_binary_target(targets[0]) &&
               probabilities[0] >= 0.0f && probabilities[0] <= 1.0f;
    }
    if (categorical_target_column(targets, columns) == columns) {
        return false;
    }

    double sum = 0.0;
    for (size_t column = 0; column < columns; ++column) {
        const float probability = probabilities[column];
        if (!(probability >= 0.0f && probability <= 1.0f)) {
            return false;
        }
        sum += (double)probability;
    }
    const double tolerance = 8.0 * (double)FLT_EPSILON;
    return fabs(sum - 1.0) <= tolerance;
}

static void gradient_from_probabilities(float *const gradient, const float *const probabilities,
                                        const float *const targets, size_t columns, double scale)
{
    if (columns == 1) {
        gradient[0] = (float)(((double)probabilities[0] - (double)targets[0]) * scale);
        return;
    }
    size_t target = 0;
    double others = 0.0;
    for (size_t column = 0; column < columns; ++column) {
        if (targets[column] == 1.0f) {
            target = column;
        } else {
            const double probability = (double)probabilities[column];
            others += probability;
            gradient[column] = (float)(probability * scale);
        }
    }
    gradient[target] = (float)(-others * scale);
}

NeuroStatus neuro_loss_logits_gradient(struct NeuroTensor *const out,
                                       NeuroLossKind loss,
                                       const struct NeuroTensor *const probabilities,
                                       const struct NeuroTensor *const targets)
{
    if (out == NULL) {
        return NEURO_STATUS_INVALID_ARGUMENT;
    }
    const NeuroStatus validation = validate_loss_operands(loss, probabilities, targets);
    if (validation != NEURO_STATUS_OK) {
        return validation;
    }
    if (!neuro_tensor_same_shape(out, probabilities)) {
        return NEURO_STATUS_INVALID_SHAPE;
    }

    const struct NeuroTensorShape shape = neuro_tensor_shape(probabilities);
    const size_t rows = shape.dimensions[0];
    const size_t columns = shape.dimensions[1];
    const float *const values = neuro_tensor_const_data(probabilities);
    const float *const labels = neuro_tensor_const_data(targets);
    for (size_t row = 0; row < rows; ++row) {
        const size_t offset = row * columns;
        if (!valid_probability_row(values + offset, labels + offset, columns)) {
            return NEURO_STATUS_INVALID_DATA;
        }
    }

    float *const gradient = neuro_tensor_data(out);
    const double scale = 1.0 / (double)rows;
    for (size_t row = 0; row < rows; ++row) {
        const size_t offset = row * columns;
        gradient_from_probabilities(gradient + offset, values + offset, labels + offset, columns, scale);
    }
    return NEURO_STATUS_OK;
}
