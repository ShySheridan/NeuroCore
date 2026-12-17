#ifndef NEUROCORE_PROFILE_INTERNAL_H
#define NEUROCORE_PROFILE_INTERNAL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

uint64_t neuro_profile_now_ns(void);
uint64_t neuro_profile_start_epochs(void);

/* Добавляет время прямого и обратного проходов текущего батча. */
void neuro_profile_record_passes(uint64_t forward_start, uint64_t backward_start);

/* Печатает время в секундах в среднем за одну из измеренных эпох. */
bool neuro_profile_report_epochs(const char *workload, size_t epochs, uint64_t epoch_start);

#endif
