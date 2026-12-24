#include "profile_report.h"

#include <stdio.h>

struct EpochTimes finish_profile(struct NeuroNetwork *const network,
                                 size_t epochs, uint64_t start) {
  const uint64_t end = neuro_profile_now_ns();
  return neuro_profile_mean(neuro_network_profile(network), epochs, start, end);
}

bool print_profile(const char *const workload, size_t epochs,
                   const struct EpochTimes times) {
  if (times.batches == 0) {
    fputs("Не удалось измерить время обучения.\n", stderr);
    return false;
  }
  return fprintf(stderr,
                 "Профиль %s, эпох %zu, батчей %zu, forward %.9f с, backward "
                 "%.9f с, epoch %.9f с\n",
                 workload, epochs, times.batches, times.forward, times.backward,
                 times.epoch) >= 0 &&
         fflush(stderr) == 0;
}
