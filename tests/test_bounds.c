#if defined(__APPLE__)
#define _DARWIN_C_SOURCE
#elif defined(__linux__)
#define _DEFAULT_SOURCE
#endif

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <sys/mman.h>
#include <unistd.h>

#include "matmul_internal.h"
#include "tensor_test_helpers.h"

struct GuardedBuffer {
    unsigned char *base;
    float *data;
    size_t page;
};

/* У ассемблерных загрузок нет инструментирования ASan. С каждой стороны
 * рабочей страницы оставляем по странице без прав чтения и записи. */
static struct GuardedBuffer allocate_buffer(size_t count, bool at_end)
{
    const long bytes = sysconf(_SC_PAGESIZE);
    CHECK(bytes > 0);
    const size_t page = (size_t)bytes;
    CHECK(page % _Alignof(float) == 0);
    CHECK(count <= page / sizeof(float));
    unsigned char *const base = mmap(NULL, 3 * page, PROT_NONE, MAP_ANON | MAP_PRIVATE, -1, 0);
    CHECK(base != MAP_FAILED);
    CHECK(mprotect(base + page, page, PROT_READ | PROT_WRITE) == 0);
    const size_t offset = at_end ? 2 * page - count * sizeof(float) : page;
    void *const data = base + offset;
    return (struct GuardedBuffer){base, data, page};
}

static void check_product(const float *const out, const float *const left, const float *const right,
                          size_t rows, size_t inner_size, size_t columns)
{
    for (size_t row = 0; row < rows; ++row) {
        for (size_t col = 0; col < columns; ++col) {
            int_fast32_t sum = 0;
            for (size_t k = 0; k < inner_size; ++k) {
                sum += (int_fast32_t)left[row * inner_size + k] * (int_fast32_t)right[k * columns + col];
            }
            CHECK(out[row * columns + col] == (float)sum);
        }
    }
}

static void check_shape(size_t rows, size_t inner_size, size_t columns, bool at_end)
{
    const struct GuardedBuffer left = allocate_buffer(rows * inner_size, at_end);
    const struct GuardedBuffer right = allocate_buffer(inner_size * columns, at_end);
    const struct GuardedBuffer out = allocate_buffer(rows * columns, at_end);
    for (size_t i = 0; i < rows * inner_size; ++i) {
        left.data[i] = (float)((int_fast32_t)(i % 7) - 3);
    }
    for (size_t i = 0; i < inner_size * columns; ++i) {
        right.data[i] = (float)((int_fast32_t)(i % 11) - 5);
    }
    CHECK(mprotect(left.base + left.page, left.page, PROT_READ) == 0);
    CHECK(mprotect(right.base + right.page, right.page, PROT_READ) == 0);
    const NeuroMatmulBackend types[] = {NEURO_MATMUL_C, NEURO_MATMUL_NEON, NEURO_MATMUL_ARM64_ASM};
    for (size_t t = 0; t < sizeof(types) / sizeof(types[0]); ++t) {
        const NeuroMatmulKernel kernel = neuro_matmul_select_kernel(types[t]);
        if (kernel == NULL) {
            continue;
        }
        for (size_t i = 0; i < rows * columns; ++i) {
            out.data[i] = NAN;
        }
        kernel(out.data, left.data, right.data, rows, inner_size, columns);
        check_product(out.data, left.data, right.data, rows, inner_size, columns);
    }
    CHECK(munmap(out.base, 3 * out.page) == 0);
    CHECK(munmap(right.base, 3 * right.page) == 0);
    CHECK(munmap(left.base, 3 * left.page) == 0);
}

int main(void)
{
    for (size_t rows = 1; rows <= 9; ++rows) {
        for (size_t inner_size = 1; inner_size <= 9; ++inner_size) {
            for (size_t columns = 1; columns <= 33; ++columns) {
                check_shape(rows, inner_size, columns, false);
                check_shape(rows, inner_size, columns, true);
            }
        }
    }
    return EXIT_SUCCESS;
}
