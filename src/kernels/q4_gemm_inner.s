# ============================================================================
# q4_gemm_inner_rvv_q4_0.s
# RVV-Forge: Pure RVV 1.0 assembly Q4_0 quantized GEMM inner kernel
#
# Target: rv64gcv, VLEN >= 256, RVV 1.0 ratified instructions only
# License: MIT
# ============================================================================
#
# This kernel implements the INNER K-REDUCTION LOOP only.
# The C wrapper (quant_gemm.c) handles outer M/N tiling.
#
# Algorithm (per row m, per N-tile of vl columns):
#   acc[0..vl-1] = 0.0  (FP32 accumulator)
#   For k_pair in [0, K/2):
#     Load packed byte: b[0..vl-1] = B_packed[k_pair * N + n..n+vl-1]
#     Unpack: w_lo = (b & 0x0F) - 8,  w_hi = (b >> 4) - 8
#     Convert w_lo, w_hi to FP32
#     Load scales as FP32: s = fp32(scales[n..n+vl-1])
#     Dequant: w_lo *= s,  w_hi *= s
#     Load activations: a0 = fp32(A[m,k]),  a1 = fp32(A[m,k+1])
#     FMA: acc += a0 * w_lo + a1 * w_hi
#   Narrow acc to FP16, add to C[m, n..n+vl-1]
#
# All vector FP arithmetic is done at SEW=32 (FP32) to avoid Zvfh
# dependency. This ensures compatibility with QEMU and hardware that
# only supports Zvfhmin (FP16 load/store but not FP16 arithmetic).
#
# Register allocation (LMUL=1 at SEW=32 -> 8 elements at VLEN=256):
#   v0       : FP32 accumulator (SEW=32, LMUL=1)
#   v1       : packed bytes from B (SEW=8, used at mf4)
#   v2       : low nibble (uint8)
#   v3       : high nibble (uint8)
#   v4       : dequantized low weights (FP32)
#   v5       : dequantized high weights (FP32)
#   v6       : per-column scales widened to FP32
#   v7       : scratch (FP16 loads, narrowing)
#   v8-v31   : available for future LMUL expansion
#
# Scalar registers:
#   a0 = M, a1 = N, a2 = K
#   a3 = A, a4 = B_packed, a5 = scales, a6 = C, a7 = max_lmul
#   t0 = m loop counter
#   t1 = n loop counter (column offset)
#   t2 = k_pair loop counter
#   t3 = vl (number of columns per tile, at SEW=32)
#   t4-t6 = scratch
#   s0 = (unused, saved for ABI)
#   s1 = K/2
#   s2 = pointer to A[m, 0]
#   s3 = N (stride for B_packed)
#   s4 = (unused)
# ============================================================================

    .text
    .balign 4
    .global q4_gemm_inner_rvv_q4_0
    .type   q4_gemm_inner_rvv_q4_0, @function

q4_gemm_inner_rvv_q4_0:
    # ---- Prologue ----
    addi    sp, sp, -48
    sd      s0, 0(sp)
    sd      s1, 8(sp)
    sd      s2, 16(sp)
    sd      s3, 24(sp)
    sd      s4, 32(sp)
    sd      ra, 40(sp)

    # ---- Precompute constants ----
    srli    s1, a2, 1           # s1 = K / 2
    mv      s3, a1              # s3 = N (byte stride in B_packed)

    # Zero-point subtraction (8) is done in integer domain before FP conversion,
    # so no FP constant needed here.

    # ---- Outer loop over M rows ----
    li      t0, 0               # t0 = m = 0
.Lm_loop:
    bge     t0, a0, .Lm_done

    # s2 = &A[m, 0]
    mul     t4, t0, a2          # t4 = m * K
    slli    t4, t4, 1           # byte offset (FP16 = 2 bytes)
    add     s2, a3, t4

    # s4 = &C[m, 0]
    mul     t4, t0, a1          # t4 = m * N
    slli    t4, t4, 1           # byte offset (FP16 = 2 bytes)
    add     s4, a6, t4

    # ---- N-tile loop: process vl columns per iteration ----
    li      t1, 0               # t1 = n = 0
.Ln_loop:
    bge     t1, a1, .Ln_done

    # Set vl for FP32 elements (SEW=32, LMUL=1)
    # At VLEN=256: VLMAX = 256/32 = 8 elements per iteration
    sub     t4, a1, t1          # remaining columns
    vsetvli t3, t4, e32, m1, ta, ma
    # t3 = vl = min(remaining, VLMAX)

    # ---- Zero the FP32 accumulator ----
    vmv.v.i v0, 0               # v0 = 0.0 (integer 0 -> FP32 +0.0)

    # ---- Load and widen per-column scales to FP32 ----
    # scales are FP16, we need FP32 for arithmetic
    # First load FP16 scales into v7 at SEW=16
    slli    t4, t1, 1           # n * 2 bytes
    add     t4, a5, t4          # &scales[n]
    vsetvli zero, t3, e16, mf2, ta, ma
    vle16.v v7, (t4)            # v7 = scales[n..n+vl-1] (FP16)

    # Widen FP16 -> FP32: vfwcvt at SEW=16 writes 2x-wide (FP32) destination
    # Source v7 is LMUL=mf2 at SEW=16, dest v6 becomes LMUL=1 at SEW=32
    vfwcvt.f.f.v v6, v7         # v6 = fp32(scales[n..n+vl-1])

    # ---- K-reduction loop ----
    li      t2, 0               # t2 = k_pair = 0
.Lk_loop:
    bge     t2, s1, .Lk_done

    # ---- Load packed weight bytes ----
    mul     t4, t2, s3          # k_pair * N
    add     t4, t4, t1          # + n
    add     t4, a4, t4          # &B_packed[k_pair * N + n]

    # Load t3 bytes at SEW=8, LMUL=mf4
    # (mf4 at SEW=8 gives same element count as m1 at SEW=32: VLEN/32)
    vsetvli zero, t3, e8, mf4, ta, ma
    vle8.v  v1, (t4)            # v1 = packed bytes

    # ---- Unpack nibbles ----
    li      t6, 0x0F
    vand.vx v2, v1, t6          # v2 = low nibble  (0..15)
    vsrl.vi v3, v1, 4           # v3 = high nibble (0..15)

    # ---- Subtract zero-point in integer domain, then widen to FP32 ----
    # Subtract 8 from each nibble while still u8 (result is signed: -8..+7)
    li      t6, 8
    vsub.vx v2, v2, t6          # v2 = int8(low_nibble - 8),  range -8..+7
    vsub.vx v3, v3, t6          # v3 = int8(high_nibble - 8), range -8..+7

    # Widen i8 -> i16 (sign-extend)
    vsetvli zero, t3, e16, mf2, ta, ma
    vsext.vf2 v4, v2            # v4 = i16(low  - 8)
    vsext.vf2 v5, v3            # v5 = i16(high - 8)

    # Widen i16 -> i32 (sign-extend)
    vsetvli zero, t3, e32, m1, ta, ma
    vsext.vf2 v2, v4            # v2 = i32(low  - 8)
    vsext.vf2 v3, v5            # v3 = i32(high - 8)

    # Convert signed i32 -> FP32
    vfcvt.f.x.v v4, v2          # v4 = fp32(low  - 8)  [-8.0 .. +7.0]
    vfcvt.f.x.v v5, v3          # v5 = fp32(high - 8)  [-8.0 .. +7.0]

    # ---- Multiply by per-column scale ----
    vfmul.vv v4, v4, v6         # v4 = dequantized_low  = (lo - 8) * scale
    vfmul.vv v5, v5, v6         # v5 = dequantized_high = (hi - 8) * scale

    # ---- Load activation scalars A[m, k] and A[m, k+1] ----
    # These are FP16 in memory; widen to FP32 for the FMA
    slli    t4, t2, 2           # k_pair * 4 (byte offset for 2 FP16 values)
    add     t4, s2, t4          # &A[m, k_pair*2]

    # Load FP16 activations and widen to FP32 (Zfhmin: flh + fcvt.s.h)
    flh     ft1, 0(t4)          # ft1 = A[m, k]   (FP16, NaN-boxed)
    flh     ft2, 2(t4)          # ft2 = A[m, k+1] (FP16, NaN-boxed)
    fcvt.s.h ft1, ft1           # ft1 = fp32(A[m, k])
    fcvt.s.h ft2, ft2           # ft2 = fp32(A[m, k+1])

    # ---- FMA into FP32 accumulator ----
    vfmacc.vf v0, ft1, v4       # acc += a_lo * dequant_low
    vfmacc.vf v0, ft2, v5       # acc += a_hi * dequant_high

    # ---- Next k_pair ----
    addi    t2, t2, 1
    j       .Lk_loop

.Lk_done:
    # ---- Narrow FP32 accumulator to FP16 and add to C ----
    # Load existing C[m, n..n+vl-1] as FP16
    slli    t4, t1, 1           # n * 2
    add     t4, s4, t4          # &C[m, n]

    vsetvli zero, t3, e16, mf2, ta, ma
    vle16.v v7, (t4)            # v7 = C[m, n..n+vl-1] (FP16)

    # Widen C to FP32, add accumulator, narrow back
    vfwcvt.f.f.v v2, v7         # v2 = fp32(C_old)
    vsetvli zero, t3, e32, m1, ta, ma
    vfadd.vv v0, v0, v2         # v0 = acc + C_old (FP32)

    # Narrow FP32 -> FP16 for store
    # vfncvt.f.f.w: narrow from SEW=32 to SEW=16
    vsetvli zero, t3, e16, mf2, ta, ma
    vfncvt.f.f.w v7, v0         # v7 = fp16(acc + C_old)

    vse16.v v7, (t4)            # store back to C

    # ---- Advance n by vl ----
    add     t1, t1, t3
    j       .Ln_loop

.Ln_done:
    addi    t0, t0, 1
    j       .Lm_loop

.Lm_done:
    # ---- Epilogue ----
    ld      s0, 0(sp)
    ld      s1, 8(sp)
    ld      s2, 16(sp)
    ld      s3, 24(sp)
    ld      s4, 32(sp)
    ld      ra, 40(sp)
    addi    sp, sp, 48
    ret

    .size   q4_gemm_inner_rvv_q4_0, .-q4_gemm_inner_rvv_q4_0
