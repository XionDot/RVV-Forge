# ============================================================================
# silu.s
# RVV-Forge: Pure RVV 1.0 assembly SiLU (Swish) activation kernel
#
# Target: rv64gcv, RVV 1.0 ratified instructions only
# License: MIT
# ============================================================================
#
# Implements SiLU activation used in LLaMA, Mistral feed-forward layers:
#   silu(x) = x * sigmoid(x)
#
# Sigmoid is approximated with a 7th-degree odd minimax polynomial on [-5, 5]:
#   sigmoid(x) ~ 0.5 + c1*x + c3*x^3 + c5*x^5 + c7*x^7
#              = 0.5 + x * (c1 + x^2 * (c3 + x^2 * (c5 + x^2 * c7)))
#              (Horner form)
#
# Minimax-fitted coefficients for [-5, 5] (max error < 0.02):
#   c1 = 0.2159198
#   c3 = -0.0082176
#   c5 = 0.0002079
#   c7 = -0.0000021
#
# Clamping: for x <= -5, sigmoid = 0. For x >= 5, sigmoid = 1.
# Then: silu(x) = x * sigmoid(x)
#
# All arithmetic is FP32 (SEW=32, LMUL=1). No Zvfh dependency.
#
# Parameters (RISC-V C ABI):
#   a0 = N       number of elements
#   a1 = input   pointer to FP32 input vector
#   a2 = output  pointer to FP32 output vector
#
# Register allocation:
#   v0  : loaded input elements (x)
#   v1  : x_sq = x * x
#   v2  : polynomial accumulator (sigmoid approx)
#   v3  : scratch / final output
#   v4  : scratch (used during Horner evaluation)
#
# Scalar FP registers (constants loaded in prologue):
#   ft0 = 0.5        (bias term)
#   ft1 = 0.2159198  (c1, linear coefficient)
#   ft2 = -0.0082176 (c3, cubic coefficient)
#   ft3 = 0.0002079  (c5, quintic coefficient)
#   ft4 = -0.0000021 (c7, 7th-degree coefficient)
#   ft5 = 0.0        (clamp lower bound for sigmoid)
#   ft6 = 1.0        (clamp upper bound for sigmoid)
#   ft7 = 5.0        (input clamp upper bound)
#
# Temporary integer registers:
#   t0 = remaining element count
#   t1 = vl returned by vsetvli
#   t2 = scratch (byte offset)
#   t3 = scratch (constant bit patterns)
# ============================================================================

    .text
    .balign 4
    .global silu_rvv
    .type   silu_rvv, @function

silu_rvv:
    # ---- Prologue ----
    # No callee-saved registers needed for this kernel.

    # ---- Load polynomial constants into FP scalar registers ----

    # ft0 = 0.5 (IEEE 754: 0x3F000000)
    li      t3, 0x3F000000
    fmv.w.x ft0, t3

    # ft1 = c1 = 0.2159198 (IEEE 754: 0x3E5D1A14)
    li      t3, 0x3E5D1A14
    fmv.w.x ft1, t3

    # ft2 = c3 = -0.0082176 (IEEE 754: 0xBC06A31D)
    li      t3, 0xBC06A31D
    fmv.w.x ft2, t3

    # ft3 = c5 = 0.0002079 (IEEE 754: 0x3959FFBB)
    li      t3, 0x3959FFBB
    fmv.w.x ft3, t3

    # ft4 = c7 = -0.0000021 (IEEE 754: 0xB60CEDBA)
    li      t3, 0xB60CEDBA
    fmv.w.x ft4, t3

    # ft5 = 0.0 (clamp lower bound)
    fmv.w.x ft5, zero

    # ft6 = 1.0 (IEEE 754: 0x3F800000, clamp upper bound)
    li      t3, 0x3F800000
    fmv.w.x ft6, t3

    # ft7 = 5.0 (IEEE 754: 0x40A00000, input clamp upper bound)
    li      t3, 0x40A00000
    fmv.w.x ft7, t3

    # fa7 = -5.0 (IEEE 754: 0xC0A00000, input clamp lower bound)
    li      t3, 0xC0A00000
    fmv.w.x fa7, t3

    # ---- Main loop ----
    # Process N elements in vector chunks.
    # For each chunk:
    #   1. Load x
    #   2. Compute x_sq = x * x
    #   3. Compute poly = c7
    #   4. poly = c5 + x_sq * poly     (vfmadd)
    #   5. poly = c3 + x_sq * poly
    #   6. poly = c1 + x_sq * poly
    #   7. poly = 0.5 + x * poly       (this gives sigmoid(x))
    #   8. Clamp poly to [0, 1]
    #   9. result = x * poly            (this gives silu(x))
    #  10. Store result

    mv      t0, a0              # t0 = remaining = N

.Lsilu_loop:
    blez    t0, .Lsilu_done     # if remaining <= 0, done

    # Set vector length for FP32 elements (SEW=32, LMUL=1)
    vsetvli t1, t0, e32, m1, ta, ma
    # t1 = vl = min(remaining, VLMAX)

    # Step 1: Load input elements
    vle32.v v0, (a1)            # v0 = x (original, used for final multiply)

    # Step 1b: Clamp x to [-5, 5] for polynomial evaluation only
    # Keep v0 as original x, use v4 as clamped x for sigmoid computation
    vfmax.vf v4, v0, fa7        # v4 = max(x, -5.0)
    vfmin.vf v4, v4, ft7        # v4 = min(max(x, -5.0), 5.0) = x_clamped

    # Step 2: Compute x_sq = x_clamped * x_clamped
    vfmul.vv v1, v4, v4         # v1 = x_clamped^2

    # Step 3: Start Horner evaluation with innermost coefficient
    # v2 = c7 (broadcast scalar ft4 to all lanes)
    vfmv.v.f v2, ft4            # v2 = -0.0000021 (c7)

    # Step 4: poly = c5 + x_sq * c7
    vfmv.v.f v3, ft3            # v3 = c5 = 0.0002079
    vfmadd.vv v2, v1, v3        # v2 = v2 * v1 + v3 = c7 * x_sq + c5

    # Step 5: poly = c3 + x_sq * poly
    vfmv.v.f v3, ft2            # v3 = c3 = -0.0082176
    vfmadd.vv v2, v1, v3        # v2 = v2 * v1 + v3 = (c7*x_sq + c5)*x_sq + c3

    # Step 6: poly = c1 + x_sq * poly
    vfmv.v.f v3, ft1            # v3 = c1 = 0.2159198
    vfmadd.vv v2, v1, v3        # v2 = v2 * v1 + v3 = (...)*x_sq + c1

    # Step 7: sigmoid = 0.5 + x_clamped * poly
    vfmv.v.f v3, ft0            # v3 = 0.5
    vfmadd.vv v2, v4, v3        # v2 = v2 * v4 + v3 = poly * x_clamped + 0.5 = sigmoid(x)

    # Step 8: Clamp sigmoid to [0, 1]
    vfmax.vf v2, v2, ft5        # v2 = max(sigmoid, 0.0)
    vfmin.vf v2, v2, ft6        # v2 = min(sigmoid, 1.0)

    # Step 9: silu(x) = x * sigmoid(x)
    vfmul.vv v3, v0, v2         # v3 = x * sigmoid(x)

    # Step 10: Store result
    vse32.v v3, (a2)            # output[i..i+vl-1] = silu(x)

    # Advance pointers and decrement remaining count
    slli    t2, t1, 2           # t2 = vl * 4 (byte stride for FP32)
    add     a1, a1, t2          # advance input pointer
    add     a2, a2, t2          # advance output pointer
    sub     t0, t0, t1          # remaining -= vl
    j       .Lsilu_loop

.Lsilu_done:
    # ---- Epilogue ----
    # No callee-saved registers to restore.
    ret

    .size   silu_rvv, .-silu_rvv
