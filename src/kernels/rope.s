# ============================================================================
# rope.s
# RVV-Forge: Pure RVV 1.0 assembly RoPE (Rotary Position Embedding) kernel
#
# Target: rv64gcv, RVV 1.0 ratified instructions only
# License: MIT
# ============================================================================
#
# Implements Rotary Position Embedding used in LLaMA, Mistral, and other
# transformer attention layers. Given precomputed cos/sin tables:
#
#   For each pair (x[2i], x[2i+1]):
#     out[2i]   = x[2i] * cos[i] - x[2i+1] * sin[i]
#     out[2i+1] = x[2i] * sin[i] + x[2i+1] * cos[i]
#
# The cos/sin tables are precomputed on the host side from:
#   theta_i = pos * freq_i, where freq_i = 1.0 / (base^(2i/dim))
#   cos_tab[i] = cos(theta_i)
#   sin_tab[i] = sin(theta_i)
#
# Strategy:
#   Use strided loads (vlse32.v with stride=8) to separate even and odd
#   elements from the interleaved input. Load cos/sin contiguously (N/2
#   elements each). Compute the rotation with vfmul + vfmacc/vfnmsac.
#   Use strided stores (vsse32.v with stride=8) to write back interleaved.
#
# All arithmetic is FP32 (SEW=32, LMUL=1). No Zvfh dependency.
#
# Parameters (RISC-V C ABI):
#   a0 = N         number of elements (must be even)
#   a1 = input     pointer to FP32 input vector (N elements)
#   a2 = cos_tab   pointer to FP32 cos values (N/2 elements)
#   a3 = sin_tab   pointer to FP32 sin values (N/2 elements)
#   a4 = output    pointer to FP32 output vector (N elements)
#
# Register allocation:
#   v0 : x_even (loaded with stride-2 from input[0], input[2], ...)
#   v1 : x_odd  (loaded with stride-2 from input[1], input[3], ...)
#   v2 : cos values
#   v3 : sin values
#   v4 : out_even = x_even * cos - x_odd * sin
#   v5 : out_odd  = x_odd * cos + x_even * sin
#
# Scalar registers:
#   a0 = N (total elements, must be even)
#   a1 = input ptr
#   a2 = cos_tab ptr
#   a3 = sin_tab ptr
#   a4 = output ptr
#   t0 = remaining pairs (N/2)
#   t1 = stride in bytes (8, for skipping one FP32 element)
#   t2 = vl returned by vsetvli
#   t3 = scratch (pointer to odd elements: input + 4)
#   t4 = scratch (pointer to odd output: output + 4)
#   t5 = byte advance for cos/sin pointers (vl * 4)
#   t6 = byte advance for input/output pointers (vl * 8)
# ============================================================================

    .text
    .balign 4
    .global rope_rvv
    .type   rope_rvv, @function

rope_rvv:
    # ---- Compute number of pairs ----
    # N/2 pairs to process
    srli    t0, a0, 1               # t0 = N / 2 (remaining pairs)

    # ---- Set stride for interleaved access ----
    # Stride = 8 bytes (skip one FP32 = 4 bytes, land on next pair element)
    li      t1, 8                   # t1 = stride = 2 * sizeof(float)

    # ---- Pointers to odd elements (offset by 4 bytes from even) ----
    addi    t3, a1, 4               # t3 = &input[1]  (odd elements)
    addi    t4, a4, 4               # t4 = &output[1] (odd elements)

.Lrope_loop:
    blez    t0, .Lrope_done         # if no pairs remaining, exit

    # ---- Set vector length for FP32 (SEW=32, LMUL=1) ----
    # Process up to VLMAX pairs per iteration
    vsetvli t2, t0, e32, m1, ta, ma # t2 = vl = min(remaining_pairs, VLMAX)

    # ---- Load even elements with stride-2 (x[0], x[2], x[4], ...) ----
    vlse32.v v0, (a1), t1           # v0 = x_even

    # ---- Load odd elements with stride-2 (x[1], x[3], x[5], ...) ----
    vlse32.v v1, (t3), t1           # v1 = x_odd

    # ---- Load cos and sin values (contiguous, N/2 elements) ----
    vle32.v v2, (a2)                # v2 = cos[i]
    vle32.v v3, (a3)                # v3 = sin[i]

    # ---- Compute out_even = x_even * cos - x_odd * sin ----
    # Step 1: v4 = x_even * cos
    vfmul.vv v4, v0, v2             # v4 = x_even * cos
    # Step 2: v4 = v4 - x_odd * sin  (using vfnmsac: vd = vd - vs1 * vs2)
    vfnmsac.vv v4, v1, v3           # v4 = x_even*cos - x_odd*sin

    # ---- Compute out_odd = x_even * sin + x_odd * cos ----
    # Step 1: v5 = x_odd * cos
    vfmul.vv v5, v1, v2             # v5 = x_odd * cos
    # Step 2: v5 = v5 + x_even * sin  (using vfmacc: vd = vd + vs1 * vs2)
    vfmacc.vv v5, v0, v3            # v5 = x_odd*cos + x_even*sin

    # ---- Store even results with stride-2 ----
    vsse32.v v4, (a4), t1           # output[0], output[2], output[4], ...

    # ---- Store odd results with stride-2 ----
    vsse32.v v5, (t4), t1           # output[1], output[3], output[5], ...

    # ---- Advance pointers ----
    # cos/sin pointers advance by vl * 4 bytes (contiguous FP32)
    slli    t5, t2, 2               # t5 = vl * 4
    add     a2, a2, t5              # advance cos pointer
    add     a3, a3, t5              # advance sin pointer

    # input/output pointers advance by vl * 8 bytes (stride-2 FP32 pairs)
    slli    t6, t2, 3               # t6 = vl * 8
    add     a1, a1, t6              # advance input even pointer
    add     t3, t3, t6              # advance input odd pointer
    add     a4, a4, t6              # advance output even pointer
    add     t4, t4, t6              # advance output odd pointer

    # ---- Decrement remaining pair count ----
    sub     t0, t0, t2              # remaining_pairs -= vl
    j       .Lrope_loop

.Lrope_done:
    ret

    .size   rope_rvv, .-rope_rvv
