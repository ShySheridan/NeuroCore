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
    cmp     x5, #10
    b.eq    L_ten_columns

    cmp     x5, #16
    b.lo    L_matmul_rows
    cmp     x3, #4
    b.lo    L_matmul_rows

L_tile_rows:
    mov     x9, #0
L_tile_columns:

    mov     x10, x1
    add     x11, x10, x6
    add     x12, x11, x6
    add     x13, x12, x6
    add     x14, x2, x9
    mov     x15, x4
    movi    v16.4s, #0
    movi    v17.4s, #0
    movi    v18.4s, #0
    movi    v19.4s, #0
    movi    v20.4s, #0
    movi    v21.4s, #0
    movi    v22.4s, #0
    movi    v23.4s, #0
    movi    v24.4s, #0
    movi    v25.4s, #0
    movi    v26.4s, #0
    movi    v27.4s, #0
    movi    v28.4s, #0
    movi    v29.4s, #0
    movi    v30.4s, #0
    movi    v31.4s, #0
L_tile_dot:
    ldr     s0, [x10], #4
    ldr     s1, [x11], #4
    ldr     s2, [x12], #4
    ldr     s3, [x13], #4
    ldp     q4, q5, [x14]
    ldp     q6, q7, [x14, #32]
    fmla    v16.4s, v4.4s, v0.s[0]
    fmla    v17.4s, v5.4s, v0.s[0]
    fmla    v18.4s, v6.4s, v0.s[0]
    fmla    v19.4s, v7.4s, v0.s[0]
    fmla    v20.4s, v4.4s, v1.s[0]
    fmla    v21.4s, v5.4s, v1.s[0]
    fmla    v22.4s, v6.4s, v1.s[0]
    fmla    v23.4s, v7.4s, v1.s[0]
    fmla    v24.4s, v4.4s, v2.s[0]
    fmla    v25.4s, v5.4s, v2.s[0]
    fmla    v26.4s, v6.4s, v2.s[0]
    fmla    v27.4s, v7.4s, v2.s[0]
    fmla    v28.4s, v4.4s, v3.s[0]
    fmla    v29.4s, v5.4s, v3.s[0]
    fmla    v30.4s, v6.4s, v3.s[0]
    fmla    v31.4s, v7.4s, v3.s[0]
    add     x14, x14, x7
    subs    x15, x15, #1
    b.ne    L_tile_dot

    add     x8, x0, x9
    stp     q16, q17, [x8]
    stp     q18, q19, [x8, #32]
    add     x8, x8, x7
    stp     q20, q21, [x8]
    stp     q22, q23, [x8, #32]
    add     x8, x8, x7
    stp     q24, q25, [x8]
    stp     q26, q27, [x8, #32]
    add     x8, x8, x7
    stp     q28, q29, [x8]
    stp     q30, q31, [x8, #32]

    sub     x8, x7, #64
    cmp     x9, x8
    b.eq    L_tile_next_rows
    add     x9, x9, #64
    cmp     x9, x8
    csel    x9, x9, x8, lo
    b       L_tile_columns
L_tile_next_rows:
    subs    x3, x3, #4
    b.eq    L_matmul_done
    cmp     x3, #4
    b.lo    L_tile_last_rows
    add     x0, x0, x7, lsl #2
    add     x1, x1, x6, lsl #2
    b       L_tile_rows

L_tile_last_rows:
    madd    x0, x3, x7, x0
    madd    x1, x3, x6, x1
    mov     x3, #4
    b       L_tile_rows

L_matmul_rows:
    lsr     x8, x5, #2
    and     x9, x5, #3

L_matmul_row:
    mov     x10, x8
    mov     x11, x2
    mov     x12, x0
    cbz     x10, L_matmul_tail_start

L_matmul_vector_column:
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
L_matmul_done:
    ret

    /* N = 10. Два вектора и два скаляра считаются за один проход по K. */
L_ten_columns:
    movi    v0.4s, #0
    movi    v1.4s, #0
    fmov    s2, wzr
    fmov    s3, wzr
    mov     x14, x2
    mov     x15, x4
L_ten_dot:
    ldr     s16, [x1], #4
    ldp     q4, q5, [x14]
    ldp     s6, s7, [x14, #32]
    fmla    v0.4s, v4.4s, v16.s[0]
    fmla    v1.4s, v5.4s, v16.s[0]
    fmadd   s2, s6, s16, s2
    fmadd   s3, s7, s16, s3
    add     x14, x14, x7
    subs    x15, x15, #1
    b.ne    L_ten_dot
    stp     q0, q1, [x0]
    stp     s2, s3, [x0, #32]
    add     x0, x0, x7
    subs    x3, x3, #1
    b.ne    L_ten_columns
    ret
    .cfi_endproc

#if !defined(__APPLE__)
    .size MATMUL_SYMBOL, .-MATMUL_SYMBOL
    .section .note.GNU-stack,"",%progbits
#endif
#endif
