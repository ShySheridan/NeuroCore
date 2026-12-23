#include "../src/matmul_internal.h"

int main(void)
{
#if NEUROCORE_HAS_ARM64_MATMUL
    const float one = 1.0f;
    float out = 0.0f;
    neuro_matmul_neon_kernel(&out, &one, &one, 1, 1, 1);
    neuro_matmul_arm64_kernel(&out, &one, &one, 1, 1, 1);
    return out != one;
#else
    return 0;
#endif
}
