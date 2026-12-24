#ifndef NEUROCORE_PROFILE_REPORT_H
#define NEUROCORE_PROFILE_REPORT_H

#include "profile_internal.h"

struct EpochTimes finish_profile(struct NeuroNetwork *network, size_t epochs,
                                 uint64_t start);
bool print_profile(const char *workload, size_t epochs,
                   struct EpochTimes times);

#endif
