# ============================================================================
# q4_gemm_inner_rvv_q4_0_v3.s
# RVV-Forge: Optimized v3 RVV 1.0 assembly Q4_0 quantized GEMM inner kernel
#
# Target: rv64gcv, VLEN >= 256, RVV 1.0 ratified instructions only
# License: MIT
# ============================================================================
#
# Optimization over v2: FACTOR OUT SCALE MULTIPLICATION
#
# Mathematical insight:
#   result[n] = scale[n] * sum_k( A[m,k] * w_int[k,n] )
#   Since scale[n] is constant across K, we can compute the unscaled
#   sum first, then multiply by scale once at the end.
#
# In v2, the inner K-loop does per k_pair:
#   vfcvt.f.x.v    (int -> fp32)
#   vfmul.vv       (weight * scale)     <-- REMOVED in v3
#   vfmacc.vf      (acc += act * scaled_weight)
#
# In v3, we skip the vfmul.vv in the loop and instead:
#   vfcvt.f.x.v    (int -> fp32)
#   vfmacc.vf      (acc += act * unscaled_weight)
#   ... after K-loop ...
#   vfmul.vv       (acc *= scale, applied ONCE)
#
# This saves 2 vfmul.vv per k_pair (4 per unrolled pair of k_pairs).
# For K=4096, that eliminates 4096 vector multiplies total.
#
# Same structure as v2 otherwise:
#   - 2x K-pair unrolled, with cleanup for odd K/2
#   - vsext.vf4 for direct i8 -> i32 widening
#   - Only 2 vsetvli transitions per unrolled body (e8/mf4, e32/m1)
#   - Activation prefetch for next k_pair during FP compute
#
# Register allocation (LMUL=1 at SEW=32, 8 elements at VLEN=256):
#
#   Vector registers:
#     v0       : FP32 accumulator (UNSCALED, scale applied after K-loop)
#     v1       : packed bytes for k_pair A (SEW=8 context)
#     v2       : low nibble scratch (k_pair A), then i32 result
#     v3       : high nibble scratch (k_pair A), then i32 result
#     v4       : converted low weights FP32 (k_pair A, NO scale multiply)
#     v5       : converted high weights FP32 (k_pair A, NO scale multiply)
#     v6       : per-column scales widened to FP32 (hoisted, applied after K-loop)
#     v7       : scratch for FP16 loads, narrowing, C read/write
#     v8       : packed bytes for k_pair B (SEW=8 context)
#     v9       : low nibble scratch (k_pair B)
#     v10      : high nibble scratch (k_pair B)
#     v11      : converted low weights FP32 (k_pair B, NO scale multiply)
#     v12      : converted high weights FP32 (k_pair B, NO scale multiply)
#     v13-v31  : available for future LMUL expansion
#
#   Scalar registers (RISC-V C ABI):
#     a0 = M, a1 = N, a2 = K
#     a3 = A, a4 = B_packed, a5 = scales, a6 = C, a7 = max_lmul
#     t0 = m loop counter
#     t1 = n loop counter (column offset)
#     t2 = k_pair loop counter
#     t3 = vl (element count at SEW=32)
#     t4-t6 = scratch
#     s0 = K/2 (number of k_pairs total)
#     s1 = K/2 rounded down to even (unrolled loop bound)
#     s2 = pointer to A[m, 0]
#     s3 = N (stride for B_packed row advance)
#     s4 = pointer to C[m, 0]
#
#   FP scalar registers:
#     ft0      : scratch
#     ft1, ft2 : activation pair for current k_pair (fp32)
#     ft3, ft4 : activation pair for next k_pair (fp32, prefetched)
# ============================================================================

    .text
    .balign 4
    .global q4_gemm_inner_rvv_q4_0_v3
    .type   q4_gemm_inner_rvv_q4_0_v3, @function

q4_gemm_inner_rvv_q4_0_v3:
    # ---- Prologue: save callee-saved registers ----
    addi    sp, sp, -48
    sd      s0, 0(sp)
    sd      s1, 8(sp)
    sd      s2, 16(sp)
    sd      s3, 24(sp)
    sd      s4, 32(sp)
    sd      ra, 40(sp)

    # ---- Precompute constants ----
    srli    s0, a2, 1           # s0 = K/2 (total number of k_pairs)
    andi    t4, s0, ~1          # round down to even
    mv      s1, t4              # s1 = K/2 & ~1 (unrolled loop bound, even)
    mv      s3, a1              # s3 = N (byte stride per k_pair row in B_packed)

    # ---- Outer loop over M rows ----
    li      t0, 0               # t0 = m = 0
.Lv3_m_loop:
    bge     t0, a0, .Lv3_m_done

    # Compute pointer to A[m, 0]
    mul     t4, t0, a2          # t4 = m * K
    slli    t4, t4, 1           # byte offset (FP16 = 2 bytes per element)
    add     s2, a3, t4          # s2 = &A[m, 0]

    # Compute pointer to C[m, 0]
    mul     t4, t0, a1          # t4 = m * N
    slli    t4, t4, 1           # byte offset (FP16 = 2 bytes per element)
    add     s4, a6, t4          # s4 = &C[m, 0]

    # ---- N-tile loop: process vl columns per iteration ----
    li      t1, 0               # t1 = n = 0
.Lv3_n_loop:
    bge     t1, a1, .Lv3_n_done

    # Set vl for SEW=32, LMUL=1 (determines how many columns we process)
    sub     t4, a1, t1          # remaining columns = N - n
    vsetvli t3, t4, e32, m1, ta, ma
    # t3 = vl = min(remaining, VLMAX)

    # ---- Zero the FP32 accumulator ----
    # This accumulator is UNSCALED. Scale is applied after the K-loop.
    vmv.v.i v0, 0               # v0 = 0.0 (all-zero bits = +0.0 in FP32)

    # ---- Hoist per-column scales: load FP16, widen to FP32 ----
    # Scales are constant across K. We load them now but only use them
    # AFTER the K-loop to multiply the final unscaled accumulator.
    slli    t4, t1, 1           # n * 2 bytes
    add     t4, a5, t4          # &scales[n]
    vsetvli zero, t3, e16, mf2, ta, ma
    vle16.v v7, (t4)            # v7 = scales[n..n+vl-1] (FP16)
    vfwcvt.f.f.v v6, v7         # v6 = fp32(scales) (LMUL=1 at SEW=32)

    # ---- K-reduction loop (2x unrolled) ----
    # Process 2 k_pairs per iteration. If K/2 is odd, the last k_pair
    # is handled by a cleanup block after the main loop.
    li      t2, 0               # t2 = k_pair index

    # Skip the unrolled loop entirely if fewer than 2 k_pairs
    li      t4, 2
    blt     s0, t4, .Lv3_k_cleanup_check

.Lv3_k_unrolled_loop:
    bge     t2, s1, .Lv3_k_cleanup_check

    # ==================================================================
    # K-PAIR A (index t2): load bytes, unpack, subtract zero-point
    # ==================================================================

    # Compute address of B_packed for k_pair A
    mul     t4, t2, s3          # k_pair * N
    add     t4, t4, t1          # + n (column offset)
    add     t4, a4, t4          # &B_packed[k_pair*N + n]

    # Also compute address for k_pair B (= k_pair A + 1)
    add     t5, t4, s3          # &B_packed[(k_pair+1)*N + n]

    # Switch to e8/mf4 for byte loads and integer nibble ops
    vsetvli zero, t3, e8, mf4, ta, ma

    # Load packed bytes for both k_pairs
    vle8.v  v1, (t4)            # v1 = packed bytes, k_pair A
    vle8.v  v8, (t5)            # v8 = packed bytes, k_pair B

    # Unpack nibbles for k_pair A
    li      t6, 0x0F
    vand.vx v2, v1, t6          # v2 = low nibble A (0..15)
    vsrl.vi v3, v1, 4           # v3 = high nibble A (0..15)

    # Subtract zero-point (8) in integer domain. Result is signed: -8..+7.
    li      t6, 8
    vsub.vx v2, v2, t6          # v2 = int8(lo_A - 8)
    vsub.vx v3, v3, t6          # v3 = int8(hi_A - 8)

    # Unpack nibbles for k_pair B (still at e8/mf4)
    li      t6, 0x0F
    vand.vx v9, v8, t6          # v9 = low nibble B (0..15)
    vsrl.vi v10, v8, 4          # v10 = high nibble B (0..15)
    li      t6, 8
    vsub.vx v9, v9, t6          # v9 = int8(lo_B - 8)
    vsub.vx v10, v10, t6        # v10 = int8(hi_B - 8)

    # ==================================================================
    # Load activations for k_pair A now (scalar FP16 -> FP32)
    # ==================================================================
    slli    t4, t2, 2           # k_pair_A * 4 bytes (2 FP16 values per k_pair)
    add     t4, s2, t4          # &A[m, k_pair_A * 2]
    flh     ft1, 0(t4)          # ft1 = A[m, 2*k_pair_A]     (FP16)
    flh     ft2, 2(t4)          # ft2 = A[m, 2*k_pair_A + 1] (FP16)
    fcvt.s.h ft1, ft1           # ft1 = fp32(A[m, 2*k_pair_A])
    fcvt.s.h ft2, ft2           # ft2 = fp32(A[m, 2*k_pair_A + 1])

    # Prefetch activations for k_pair B (hide latency during FP compute below)
    addi    t4, t4, 4           # &A[m, 2*(k_pair_A+1)]
    flh     ft3, 0(t4)          # ft3 = A[m, 2*k_pair_B]     (FP16)
    flh     ft4, 2(t4)          # ft4 = A[m, 2*k_pair_B + 1] (FP16)
    fcvt.s.h ft3, ft3           # ft3 = fp32
    fcvt.s.h ft4, ft4           # ft4 = fp32

    # ==================================================================
    # Switch to e32/m1 for all FP work (both k_pairs)
    # This is the second (and last) vsetvli in the unrolled loop body.
    # ==================================================================
    vsetvli zero, t3, e32, m1, ta, ma

    # ---- Process k_pair A ----

    # Sign-extend i8 -> i32 directly (vsext.vf4, 4x widening)
    vsext.vf4 v4, v2            # v4 = i32(lo_A - 8)
    vsext.vf4 v5, v3            # v5 = i32(hi_A - 8)

    # Convert signed i32 -> FP32
    vfcvt.f.x.v v4, v4          # v4 = fp32(lo_A - 8)
    vfcvt.f.x.v v5, v5          # v5 = fp32(hi_A - 8)

    # NOTE: No vfmul.vv by scale here. This is the v3 optimization.
    # The accumulator stays unscaled throughout the K-loop.

    # FMA into accumulator with activation scalars (unscaled weights)
    vfmacc.vf v0, ft1, v4       # acc += a_lo_A * fp32(w_lo_A)
    vfmacc.vf v0, ft2, v5       # acc += a_hi_A * fp32(w_hi_A)

    # ---- Process k_pair B ----
    # Activations for B are already in ft3, ft4 (prefetched above).
    # Nibble data is in v9, v10 (unpacked above at e8/mf4).
    # We are already at e32/m1 from k_pair A processing.

    # Sign-extend i8 -> i32 directly
    vsext.vf4 v11, v9           # v11 = i32(lo_B - 8)
    vsext.vf4 v12, v10          # v12 = i32(hi_B - 8)

    # Convert signed i32 -> FP32
    vfcvt.f.x.v v11, v11        # v11 = fp32(lo_B - 8)
    vfcvt.f.x.v v12, v12        # v12 = fp32(hi_B - 8)

    # NOTE: No vfmul.vv by scale here (v3 optimization).

    # FMA into accumulator (unscaled weights)
    vfmacc.vf v0, ft3, v11      # acc += a_lo_B * fp32(w_lo_B)
    vfmacc.vf v0, ft4, v12      # acc += a_hi_B * fp32(w_hi_B)

    # ---- Advance k_pair by 2 (unrolled step) ----
    addi    t2, t2, 2
    j       .Lv3_k_unrolled_loop

    # ==================================================================
    # Cleanup: handle the last k_pair if K/2 is odd
    # ==================================================================
.Lv3_k_cleanup_check:
    bge     t2, s0, .Lv3_k_done

    # Exactly one k_pair remains. Process it without unrolling.

    # Compute address of B_packed for this k_pair
    mul     t4, t2, s3          # k_pair * N
    add     t4, t4, t1          # + n
    add     t4, a4, t4          # &B_packed[k_pair*N + n]

    # Switch to e8/mf4 for byte load and nibble ops
    vsetvli zero, t3, e8, mf4, ta, ma
    vle8.v  v1, (t4)            # v1 = packed bytes

    # Unpack nibbles
    li      t6, 0x0F
    vand.vx v2, v1, t6          # v2 = low nibble (0..15)
    vsrl.vi v3, v1, 4           # v3 = high nibble (0..15)

    # Subtract zero-point
    li      t6, 8
    vsub.vx v2, v2, t6          # v2 = int8(lo - 8)
    vsub.vx v3, v3, t6          # v3 = int8(hi - 8)

    # Load activation scalars for this k_pair
    slli    t4, t2, 2           # k_pair * 4
    add     t4, s2, t4          # &A[m, 2*k_pair]
    flh     ft1, 0(t4)          # ft1 = A[m, 2*k_pair] (FP16)
    flh     ft2, 2(t4)          # ft2 = A[m, 2*k_pair+1] (FP16)
    fcvt.s.h ft1, ft1           # ft1 = fp32
    fcvt.s.h ft2, ft2           # ft2 = fp32

    # Switch to e32/m1 for widening and FP work
    vsetvli zero, t3, e32, m1, ta, ma

    # Sign-extend i8 -> i32 directly
    vsext.vf4 v4, v2            # v4 = i32(lo - 8)
    vsext.vf4 v5, v3            # v5 = i32(hi - 8)

    # Convert i32 -> FP32
    vfcvt.f.x.v v4, v4          # v4 = fp32(lo - 8)
    vfcvt.f.x.v v5, v5          # v5 = fp32(hi - 8)

    # NOTE: No vfmul.vv by scale here (v3 optimization).

    # FMA into accumulator (unscaled weights)
    vfmacc.vf v0, ft1, v4       # acc += a_lo * fp32(w_lo)
    vfmacc.vf v0, ft2, v5       # acc += a_hi * fp32(w_hi)

.Lv3_k_done:
    # ==================================================================
    # APPLY SCALE ONCE: multiply the unscaled accumulator by per-column scale.
    # This is the key v3 optimization. v6 holds fp32(scales[n..n+vl-1]),
    # loaded before the K-loop. We apply it once here instead of per k_pair.
    # ==================================================================
    vsetvli zero, t3, e32, m1, ta, ma
    vfmul.vv v0, v0, v6         # v0 = acc * scale (now fully dequantized)

    # ==================================================================
    # Store result: narrow FP32 accumulator to FP16, add to C[m, n..n+vl-1]
    # ==================================================================

    # Load existing C values as FP16
    slli    t4, t1, 1           # n * 2 bytes
    add     t4, s4, t4          # &C[m, n]

    vsetvli zero, t3, e16, mf2, ta, ma
    vle16.v v7, (t4)            # v7 = C[m, n..n+vl-1] (FP16)

    # Widen C from FP16 to FP32, add accumulator
    vfwcvt.f.f.v v2, v7         # v2 = fp32(C_old)
    vsetvli zero, t3, e32, m1, ta, ma
    vfadd.vv v0, v0, v2         # v0 = scaled_acc + C_old (FP32)

    # Narrow FP32 -> FP16 for store (vfncvt.f.f.w)
    vsetvli zero, t3, e16, mf2, ta, ma
    vfncvt.f.f.w v7, v0         # v7 = fp16(result)

    vse16.v v7, (t4)            # store to C[m, n..n+vl-1]

    # ---- Advance n by vl ----
    add     t1, t1, t3
    j       .Lv3_n_loop

.Lv3_n_done:
    addi    t0, t0, 1
    j       .Lv3_m_loop

.Lv3_m_done:
    # ---- Epilogue: restore callee-saved registers ----
    ld      s0, 0(sp)
    ld      s1, 8(sp)
    ld      s2, 16(sp)
    ld      s3, 24(sp)
    ld      s4, 32(sp)
    ld      ra, 40(sp)
    addi    sp, sp, 48
    ret

    .size   q4_gemm_inner_rvv_q4_0_v3, .-q4_gemm_inner_rvv_q4_0_v3
