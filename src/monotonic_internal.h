#ifndef NEUROCORE_MONOTONIC_INTERNAL_H
#define NEUROCORE_MONOTONIC_INTERNAL_H

#include <stdint.h>
#include <time.h>

static inline uint64_t neuro_monotonic_ns(void)
{
    struct timespec time;
    if (clock_gettime(CLOCK_MONOTONIC, &time) != 0) {
        return 0;
    }
    return (uint64_t)time.tv_sec * UINT64_C(1000000000) + (uint64_t)time.tv_nsec;
}

#endif
