#ifndef NEUROCORE_PROFILE_INTERNAL_H
#define NEUROCORE_PROFILE_INTERNAL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

struct NeuroNetwork;

struct EpochProfile {
  uint64_t forward_ns;
  uint64_t backward_ns;
  size_t batches;
  bool clock_failed;
};

struct EpochTimes {
  double forward;
  double backward;
  double epoch;
  size_t batches;
};

struct EpochProfile *neuro_network_profile(struct NeuroNetwork *network);
uint64_t neuro_profile_now_ns(void);
uint64_t neuro_profile_start_epochs(struct NeuroNetwork *network);
void neuro_profile_record_passes(struct EpochProfile *profile,
                                 uint64_t forward_start,
                                 uint64_t backward_start);

struct EpochTimes neuro_profile_mean(const struct EpochProfile *profile,
                                     size_t epochs, uint64_t start,
                                     uint64_t end);

#endif
