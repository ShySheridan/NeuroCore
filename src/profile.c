#define _POSIX_C_SOURCE 200809L

#include "profile_internal.h"

#include <stdio.h>

#include "monotonic_internal.h"

typedef struct {
    uint64_t forward_ns;
    uint64_t backward_ns;
    size_t batches;
    bool clock_failed;
} EpochProfile;

static _Thread_local EpochProfile profile;

uint64_t neuro_profile_now_ns(void)
{
    return neuro_monotonic_ns();
}

uint64_t neuro_profile_start_epochs(void)
{
    profile = (EpochProfile){0};
    return neuro_monotonic_ns();
}

void neuro_profile_record_passes(uint64_t forward_start, uint64_t backward_start)
{
    const uint64_t backward_end = neuro_monotonic_ns();
    if (forward_start == 0 || backward_start < forward_start || backward_end < backward_start) {
        profile.clock_failed = true;
        return;
    }
    profile.forward_ns += backward_start - forward_start;
    profile.backward_ns += backward_end - backward_start;
    ++profile.batches;
}

bool neuro_profile_report_epochs(const char *workload, size_t epochs, uint64_t epoch_start)
{
    const uint64_t epoch_end = neuro_monotonic_ns();
    if (profile.clock_failed || profile.batches == 0 || epochs == 0 ||
        epoch_start == 0 || epoch_end < epoch_start) {
        fputs("Не удалось измерить время обучения.\n", stderr);
        return false;
    }

    const double seconds_per_epoch = 1e-9 / (double)epochs;
    printf("Профиль %s, эпох %zu, батчей %zu, forward %.9f с, backward %.9f с, epoch %.9f с\n",
           workload, epochs, profile.batches, (double)profile.forward_ns * seconds_per_epoch,
           (double)profile.backward_ns * seconds_per_epoch,
           (double)(epoch_end - epoch_start) * seconds_per_epoch);
    return true;
}
