#define _POSIX_C_SOURCE 200809L

#include "profile_internal.h"

#include "monotonic_internal.h"

uint64_t neuro_profile_now_ns(void) { return neuro_monotonic_ns(); }

uint64_t neuro_profile_start_epochs(struct NeuroNetwork *const network) {
  *neuro_network_profile(network) = (struct EpochProfile){0};
  return neuro_monotonic_ns();
}

void neuro_profile_record_passes(struct EpochProfile *const profile,
                                 uint64_t forward_start,
                                 uint64_t backward_start) {
  const uint64_t backward_end = neuro_monotonic_ns();
  if (forward_start == 0 || backward_start < forward_start ||
      backward_end < backward_start) {
    profile->clock_failed = true;
    return;
  }
  profile->forward_ns += backward_start - forward_start;
  profile->backward_ns += backward_end - backward_start;
  ++profile->batches;
}

struct EpochTimes neuro_profile_mean(const struct EpochProfile *const profile,
                                     size_t epochs, uint64_t start,
                                     uint64_t end) {
  if (profile->clock_failed || epochs == 0 || start == 0 || end < start) {
    return (struct EpochTimes){0};
  }
  const double seconds_per_epoch = 1e-9 / (double)epochs;
  return (struct EpochTimes){
      .forward = (double)profile->forward_ns * seconds_per_epoch,
      .backward = (double)profile->backward_ns * seconds_per_epoch,
      .epoch = (double)(end - start) * seconds_per_epoch,
      .batches = profile->batches,
  };
}
