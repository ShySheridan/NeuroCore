#ifndef NEUROCORE_RANDOM_INTERNAL_H
#define NEUROCORE_RANDOM_INTERNAL_H

#include <stdint.h>

static inline uint64_t neuro_splitmix64(uint64_t *const state)
{
    *state += UINT64_C(0x9e3779b97f4a7c15);
    uint64_t value = *state;
    value = (value ^ (value >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    value = (value ^ (value >> 27)) * UINT64_C(0x94d049bb133111eb);
    return value ^ (value >> 31);
}

#endif
