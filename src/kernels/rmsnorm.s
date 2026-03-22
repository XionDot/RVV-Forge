# ============================================================================
# rmsnorm.s
# RVV-Forge: Pure RVV 1.0 assembly RMSNorm kernel
#
# Target: rv64gcv, RVV 1.0 ratified instructions only
# License: MIT
# ============================================================================
#
# Implements RMSNorm used in LLaMA, Mistral, and other transformer models:
#   output[i] = (input[i] / rms) * weight[i]
#   where rms = sqrt(mean(input[j]^2 for j in 0..N) + epsilon)
#
# Equivalent to:
#   sum_sq = sum(input[j]^2 for j in 0..N)
#   rms = sqrt(sum_sq / N + epsilon)
#   inv_rms = 1.0 / rms
#   output[i] = input[i] * inv_rms * weight[i]
#
# Three phases:
#   Phase 1: Vectorized sum-of-squares using vfmacc + vfredosum
#   Phase 2: Scalar compute: rms = sqrt(sum_sq/N + eps), inv_rms = 1/rms
#   Phase 3: Vectorized normalize: output[i] = input[i] * inv_rms * weight[i]
#
# All arithmetic is FP32 (SEW=32, LMUL=1). No Zvfh dependency.
#
# Parameters (RISC-V C ABI):
#   a0 = N         number of elements
#   a1 = input     pointer to FP32 input vector
#   a2 = weight    pointer to FP32 weight vector (gamma)
#   a3 = output    pointer to FP32 output vector
#   fa0 = epsilon  FP32 epsilon (e.g., 1e-6)
#
# Register allocation:
#   v0  : partial sum-of-squares accumulator / scratch
#   v1  : loaded input elements
#   v2  : loaded weight elements
#   v3  : scratch (normalized output)
#   v4  : scalar zero for vfredosum initial value
#
# Scalar registers:
#   a0 = N
#   a1 = input ptr
#   a2 = weight ptr
#   a3 = output ptr
#   t0 = remaining element count (phase 1)
#   t1 = remaining element count (phase 3)
#   t2 = vl returned by vsetvli
#   t3 = scratch
#   fa0 = epsilon (input), then reused
#   fa1 = sum_sq accumulator (scalar)
#   fa2 = scratch
#   fa3 = inv_rms (broadcast scalar)
#   ft0-ft2 = scratch
# ============================================================================

    .text
    .balign 4
    .global rmsnorm_rvv
    .type   rmsnorm_rvv, @function

rmsnorm_rvv:
    # ---- Prologue ----
    # Save callee-saved registers we will use
    addi    sp, sp, -32
    sd      s0, 0(sp)
    sd      s1, 8(sp)
    sd      s2, 16(sp)
    sd      ra, 24(sp)

    # Save input arguments that we need across phases
    mv      s0, a1              # s0 = input pointer (saved for phase 3)
    mv      s1, a2              # s1 = weight pointer (saved for phase 3)
    mv      s2, a3              # s2 = output pointer (saved for phase 3)
    # a0 = N is preserved across all phases

    # ========================================================================
    # Phase 1: Compute sum of squares
    #   sum_sq = sum(input[j]^2 for j in 0..N)
    #   Uses vector FMA (vfmacc) to compute partial x^2 sums,
    #   then vfredosum to reduce each partial vector to a scalar.
    # ========================================================================

    # Initialize scalar sum accumulator to 0.0
    fmv.w.x fa1, zero          # fa1 = 0.0 (running sum of squares)

    mv      t0, a0              # t0 = remaining = N
    mv      t3, a1              # t3 = current input pointer

.Lphase1_loop:
    blez    t0, .Lphase1_done   # if remaining <= 0, done

    # Set vector length for FP32 elements (SEW=32, LMUL=1)
    vsetvli t2, t0, e32, m1, ta, ma
    # t2 = vl = min(remaining, VLMAX)

    # Load input[j..j+vl-1]
    vle32.v v1, (t3)            # v1 = input chunk

    # Compute partial sum of squares: v0 = input * input
    # First zero v0, then accumulate: v0 += v1 * v1
    vmv.v.i v0, 0               # v0 = 0.0
    vfmacc.vv v0, v1, v1        # v0[k] = input[k]^2

    # Reduce v0 to scalar using ordered floating-point sum
    # vfredosum.vs v_dst, v_src, v_scalar
    # Result goes to v4[0] = v_scalar[0] + sum(v0[k])
    # First, put current running sum (fa1) into v4[0]
    vfmv.s.f v4, fa1            # v4[0] = fa1 (current sum)
    vfredosum.vs v4, v0, v4     # v4[0] = fa1 + sum(v0[k])
    vfmv.f.s fa1, v4            # fa1 = updated running sum

    # Advance pointer and decrement remaining count
    slli    t4, t2, 2           # t4 = vl * 4 (byte stride for FP32)
    add     t3, t3, t4          # advance input pointer
    sub     t0, t0, t2          # remaining -= vl
    j       .Lphase1_loop

.Lphase1_done:

    # ========================================================================
    # Phase 2: Scalar computation
    #   rms = sqrt(sum_sq / N + epsilon)
    #   inv_rms = 1.0 / rms
    # ========================================================================

    # Convert N (integer) to FP32
    fcvt.s.w ft0, a0            # ft0 = (float)N

    # sum_sq / N
    fdiv.s  ft1, fa1, ft0       # ft1 = sum_sq / N

    # sum_sq / N + epsilon
    fadd.s  ft1, ft1, fa0       # ft1 = sum_sq / N + epsilon

    # rms = sqrt(sum_sq / N + epsilon)
    fsqrt.s ft1, ft1            # ft1 = rms

    # inv_rms = 1.0 / rms
    # Load 1.0 constant: use integer bit pattern 0x3F800000
    li      t3, 0x3F800000      # IEEE 754 FP32 1.0
    fmv.w.x ft2, t3             # ft2 = 1.0f
    fdiv.s  fa3, ft2, ft1       # fa3 = inv_rms = 1.0 / rms

    # ========================================================================
    # Phase 3: Vectorized normalize
    #   output[i] = input[i] * inv_rms * weight[i]
    #   Two vfmul operations:
    #     1) v1 = input[i] * inv_rms  (broadcast scalar multiply)
    #     2) v3 = v1 * weight[i]      (element-wise multiply)
    # ========================================================================

    mv      t1, a0              # t1 = remaining = N
    mv      t3, s0              # t3 = input pointer (restored)
    mv      t4, s1              # t4 = weight pointer (restored)
    mv      t5, s2              # t5 = output pointer (restored)

.Lphase3_loop:
    blez    t1, .Lphase3_done   # if remaining <= 0, done

    # Set vector length for FP32
    vsetvli t2, t1, e32, m1, ta, ma

    # Load input chunk
    vle32.v v1, (t3)            # v1 = input[i..i+vl-1]

    # Multiply by inv_rms (scalar broadcast)
    vfmul.vf v1, v1, fa3        # v1 = input[i] * inv_rms

    # Load weight chunk
    vle32.v v2, (t4)            # v2 = weight[i..i+vl-1]

    # Multiply by weight (element-wise)
    vfmul.vv v3, v1, v2         # v3 = (input[i] * inv_rms) * weight[i]

    # Store result
    vse32.v v3, (t5)            # output[i..i+vl-1] = v3

    # Advance pointers and decrement remaining count
    slli    t6, t2, 2           # t6 = vl * 4 bytes
    add     t3, t3, t6          # advance input pointer
    add     t4, t4, t6          # advance weight pointer
    add     t5, t5, t6          # advance output pointer
    sub     t1, t1, t2          # remaining -= vl
    j       .Lphase3_loop

.Lphase3_done:

    # ---- Epilogue ----
    ld      s0, 0(sp)
    ld      s1, 8(sp)
    ld      s2, 16(sp)
    ld      ra, 24(sp)
    addi    sp, sp, 32
    ret

    .size   rmsnorm_rvv, .-rmsnorm_rvv
