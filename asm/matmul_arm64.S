#if defined(__aarch64__) && defined(__ARM_NEON)
#if defined(__APPLE__)
#define MATMUL_SYMBOL _neuro_matmul_arm64_kernel
#else
#define MATMUL_SYMBOL neuro_matmul_arm64_kernel
#endif

    .text
    .p2align 2
    .globl MATMUL_SYMBOL
#if !defined(__APPLE__)
    .type MATMUL_SYMBOL, %function
#endif
MATMUL_SYMBOL:
    .cfi_startproc
    /* x0 — выход, x1 — левая матрица, x2 — правая, x3–x5 — M, K, N. */
    lsl     x6, x4, #2
    lsl     x7, x5, #2
    lsr     x8, x5, #2
    and     x9, x5, #3

L_matmul_row:
    mov     x10, x8
    mov     x11, x2
    mov     x12, x0
    cbz     x10, L_matmul_tail_start

L_matmul_vector_column:
    /* x13 проходит по строке слева, x14 идёт по строкам справа с шагом N*4. */
    mov     x13, x1
    mov     x14, x11
    mov     x15, x4
    movi    v0.4s, #0
L_matmul_vector_dot:
    ldr     s1, [x13], #4
    ldr     q2, [x14]
    fmla    v0.4s, v2.4s, v1.s[0]
    add     x14, x14, x7
    subs    x15, x15, #1
    b.ne    L_matmul_vector_dot

    str     q0, [x12], #16
    add     x11, x11, #16
    subs    x10, x10, #1
    b.ne    L_matmul_vector_column

L_matmul_tail_start:
    mov     x10, x9
    cbz     x10, L_matmul_next_row

L_matmul_scalar_column:
    /* Скалярные загрузки и записи покрывают оставшиеся 1–3 столбца. */
    mov     x13, x1
    mov     x14, x11
    mov     x15, x4
    fmov    s0, wzr
L_matmul_scalar_dot:
    ldr     s1, [x13], #4
    ldr     s2, [x14]
    fmadd   s0, s2, s1, s0
    add     x14, x14, x7
    subs    x15, x15, #1
    b.ne    L_matmul_scalar_dot

    str     s0, [x12], #4
    add     x11, x11, #4
    subs    x10, x10, #1
    b.ne    L_matmul_scalar_column

L_matmul_next_row:
    add     x0, x0, x7
    add     x1, x1, x6
    subs    x3, x3, #1
    b.ne    L_matmul_row
    ret
    .cfi_endproc

#if !defined(__APPLE__)
    .size MATMUL_SYMBOL, .-MATMUL_SYMBOL
    .section .note.GNU-stack,"",%progbits
#endif
#endif
