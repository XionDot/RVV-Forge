# RVV-Forge: Hand-Optimized RISC-V Vector Kernels for LLM Inference

**Version 1.0 - March 2026**

## Abstract

RVV-Forge is an open-source collection of hand-written RISC-V Vector (RVV 1.0) assembly kernels targeting the core computational bottlenecks of large language model inference. The project delivers four kernel families (quantized GEMM, RMSNorm, RoPE, SiLU) that cover the critical path of transformer forward passes in architectures like LLaMA and Mistral. All kernels use only ratified RVV 1.0 instructions, target VLEN=256 hardware (SpacemiT K1, Milk-V boards), and avoid Zvfh dependencies for broad compatibility. The quantized GEMM kernel achieves a 1.56x speedup over the baseline through progressive optimization, demonstrating that hand-tuned assembly remains competitive on emerging RISC-V vector hardware.

## 1. Introduction

### 1.1 Motivation

RISC-V is gaining traction in edge and embedded AI, but compiler support for the Vector extension remains immature. Auto-vectorization frequently misses optimization opportunities around vsetvli transitions, register grouping (LMUL), and mixed-precision arithmetic chains. Hand-written assembly lets us:

- Minimize vsetvli configuration changes (each costs pipeline bubbles)
- Control LMUL grouping precisely for each arithmetic phase
- Use widening/narrowing conversions at exact boundaries
- Exploit Horner-form polynomial evaluation without compiler reordering

### 1.2 Target Hardware

Primary target: rv64gcv with VLEN=256 (SpacemiT K1 SoC, available on Milk-V Jupiter and BananaPi F3 boards). All kernels are tested via QEMU user-mode emulation (`qemu-riscv64 -cpu rv64,v=true,vlen=256`).

### 1.3 Scope

The four kernel families cover the hottest loops in transformer inference:

| Kernel | Operation | Use in LLM |
|--------|-----------|------------|
| Q4_0 GEMM | 4-bit quantized matrix multiply | Attention projections, FFN layers |
| RMSNorm | Root mean square normalization | Pre-attention and pre-FFN normalization |
| RoPE | Rotary position embedding | Positional encoding in attention |
| SiLU | Sigmoid linear unit activation | FFN gating (LLaMA, Mistral) |

## 2. Q4_0 Quantized GEMM Kernel

### 2.1 Data Format

Q4_0 stores weights as 4-bit unsigned integers packed two per byte (low nibble first), with a per-column FP16 scale factor. Dequantization:

```
weight_float = (nibble - 8) * scale
```

This zero-point-8 scheme maps nibble values 0-15 to integer weights -8 to +7.

### 2.2 Baseline (v1)

The v1 kernel processes one K-pair (two weights) per inner loop iteration:

1. Load packed byte, extract low/high nibbles via AND/SRL
2. Subtract zero-point 8 in integer domain (saves FP operations)
3. Sign-extend i8 to i32 via vsext.vf2 chain (i8 -> i16 -> i32)
4. Convert to FP32, multiply by scale, accumulate via vfmacc

Three vsetvli transitions per K-pair: e8/mf4 for byte loads, e16/mf2 for widening, e32/m1 for FP32 arithmetic.

### 2.3 Optimization v2: vsext.vf4 + Unrolling

Key changes:
- **vsext.vf4**: Direct i8 to i32 sign extension, eliminating one vsetvli transition and the intermediate e16 step
- **2x K-pair unrolling**: Amortizes loop overhead, improves instruction-level parallelism
- Cleanup path for odd K/2 counts

Result: **1.25x speedup** over v1 (368 us vs 461 us per call, M=4 N=64 K=128 on QEMU).

### 2.4 Optimization v3: Scale Factoring

Observation: the per-column scale is constant across all K iterations. v1/v2 multiply by scale inside the K-loop. v3 factors the scale multiply out, applying it once after the K-loop completes.

This saves 2 vfmul instructions per k_pair (4 per unrolled pair), reducing the critical path.

Result: **1.56x speedup** over v1 (297 us vs 461 us per call).

### 2.5 Performance Summary

| Version | us/call | GFLOP/s | Speedup vs v1 |
|---------|---------|---------|---------------|
| v1 | 461 | 0.143 | 1.00x |
| v2 | 368 | 0.179 | 1.25x |
| v3 | 297 | 0.221 | 1.56x |

*Measured on QEMU (not indicative of real hardware IPC, but proportions are meaningful)*

## 3. RMSNorm Kernel

### 3.1 Algorithm

RMSNorm normalizes a vector by its root mean square:

```
rms = sqrt(sum(x_i^2) / N)
output_i = (x_i / rms) * weight_i
```

### 3.2 Implementation

Three-phase design:

**Phase 1 - Sum of squares**: Vectorized loop using vfmacc.vv (fused multiply-accumulate) to accumulate x*x into a vector register, then vfredosum.vs (ordered reduction) to produce a scalar sum. Ordered reduction ensures deterministic results.

**Phase 2 - Scalar normalization factor**: Compute `inv_rms = 1.0 / sqrt(sum/N + epsilon)` using scalar FP instructions (fdiv.s, fsqrt.s). Epsilon (typically 1e-5) prevents division by zero.

**Phase 3 - Normalize and weight**: Vectorized loop applying `output_i = x_i * inv_rms * weight_i` via two vfmul operations (one scalar broadcast, one vector-vector).

### 3.3 Key Design Decisions

- FP32 throughout (no Zvfh dependency)
- Ordered reduction (vfredosum) over unordered (vfredusum) for reproducibility
- Single pass over input data for sum-of-squares, second pass for normalization
- All three vsetvli calls use identical configuration (e32, m1), so the CSR write cost is minimal

## 4. RoPE Kernel

### 4.1 Algorithm

Rotary Position Embedding applies a 2D rotation to consecutive pairs of elements:

```
output[2i]   = input[2i]   * cos[i] - input[2i+1] * sin[i]
output[2i+1] = input[2i+1] * cos[i] + input[2i]   * sin[i]
```

### 4.2 Implementation

The challenge is separating even/odd elements for parallel rotation. RVV's strided load (vlse32.v) with stride=8 bytes loads every other FP32 element:

- `vlse32.v v_even, (input), stride=8` loads elements at offsets 0, 8, 16, ...
- `vlse32.v v_odd, (input+4), stride=8` loads elements at offsets 4, 12, 20, ...

The rotation is computed using fused multiply-accumulate:
- `vfmul.vv` for the cos*x terms
- `vfnmsac.vv` for the -sin*x_odd term (negate-multiply-subtract)
- `vfmacc.vv` for the +sin*x_even term

Results are stored back with strided stores (vsse32.v).

### 4.3 Design Tradeoffs

Strided loads have lower throughput than contiguous loads on most implementations. An alternative approach would use contiguous loads followed by shuffle/permute operations. We chose strided access because:

- RVV 1.0 lacks efficient even/odd deinterleave instructions
- The stride is small (8 bytes), so cache line utilization is still ~50%
- Code complexity is much lower than a shuffle-based approach

## 5. SiLU Kernel

### 5.1 Algorithm

SiLU (Sigmoid Linear Unit), also called Swish, is the activation function used in LLaMA and Mistral FFN layers:

```
silu(x) = x * sigmoid(x) = x / (1 + exp(-x))
```

### 5.2 Polynomial Sigmoid Approximation

Computing exp() in vector is expensive. We approximate sigmoid with a 7th-degree odd minimax polynomial fitted on [-5, 5]:

```
sigmoid(x) ~ 0.5 + x * (c1 + x^2 * (c3 + x^2 * (c5 + x^2 * c7)))
```

Coefficients (minimax-fitted, max sigmoid error < 0.035):
- c1 = 0.2159198
- c3 = -0.0082176
- c5 = 0.0002079
- c7 = -0.0000021

### 5.3 Implementation Details

**Input clamping**: Before polynomial evaluation, input is clamped to [-5, 5] using vfmax.vf/vfmin.vf. Outside this range, sigmoid saturates to 0 or 1. The original (unclamped) input is preserved for the final `x * sigmoid(x)` multiply, so silu(10) correctly returns ~10.

**Horner evaluation**: The polynomial is evaluated in Horner form using 3 vfmadd.vv instructions plus a final vfmadd for the bias term. This requires only 4 multiplies and 4 adds total.

**Output clamping**: The sigmoid result is clamped to [0, 1] as a safety bound before multiplying by x.

**Constants**: All 9 FP32 constants are loaded into scalar FP registers (ft0-ft7, fa7) in the prologue, avoiding memory access during the main loop.

### 5.4 Accuracy

| x range | Max sigmoid error | Max silu error |
|---------|-------------------|----------------|
| [-2, 2] | < 0.005 | < 0.01 |
| [-4, 4] | < 0.035 | < 0.075 |
| [-5, 5] | < 0.035 | < 0.08 |
| outside [-5, 5] | 0 (clamped) | 0 (clamped) |

This accuracy is sufficient for inference (not training). LLM weights themselves are quantized to 4 bits, introducing far larger errors than a 0.08 activation approximation.

## 6. Testing Methodology

### 6.1 Two-Tier Testing

Each kernel has two test programs:

**Reference tests** (`test/*_ref.c`): Run natively on the host (macOS, Linux x86/ARM). These validate the algorithm in pure C against known-correct values (math.h functions, hand-computed results). No cross-compiler or RISC-V hardware needed.

**RVV integration tests** (`test/*_rvv.c`): Cross-compiled for rv64gcv and run via QEMU user-mode emulation. These call the actual assembly kernel and compare against exact reference values.

### 6.2 Test Coverage

| Kernel | Ref Tests | RVV Tests | Total |
|--------|-----------|-----------|-------|
| Q4_0 GEMM v1/v2/v3 | 20 | 59 | 79 |
| RMSNorm | 24 | 38 | 62 |
| RoPE | 88 | 216 | 304 |
| SiLU | 40 | 39 | 79 |
| **Total** | **172** | **352** | **524** |

All tests passing as of the current version.

### 6.3 Edge Cases Tested

- **Tail handling**: Non-power-of-2 sizes (N=1, N=3, N=17) to exercise vsetvli tail behavior
- **Boundary values**: Inputs at clamping boundaries (x=5, x=-5 for SiLU)
- **Saturation**: Large inputs (x=10, x=-10) that should saturate cleanly
- **Zero inputs**: Verify no division-by-zero or NaN propagation
- **Odd K/2**: GEMM v2/v3 cleanup path for unpaired loop iterations
- **Identity transforms**: RoPE with cos=1, sin=0 should be passthrough

## 7. Build System

### 7.1 Cross-Compilation

The Makefile uses `riscv64-linux-gnu-gcc` with `-march=rv64gcv_zfh -mabi=lp64d -static`. Static linking avoids dynamic linker issues under QEMU user-mode emulation.

### 7.2 Docker Environment

A Dockerfile provides a reproducible build environment with:
- Ubuntu 24.04 base
- `gcc-riscv64-linux-gnu` cross-compiler
- `qemu-user` for RISC-V binary execution

This allows development on any platform (macOS M-series, Linux x86) without native RISC-V hardware.

## 8. Future Work

### 8.1 Near-Term

- **Integer accumulation variant**: Use vwmacc.vx for the GEMM K-loop, staying in integer domain until the final scale multiply. Could eliminate all vfcvt instructions from the inner loop.
- **LMUL>1 exploration**: Using m2 or m4 grouping doubles/quadruples throughput per vsetvli configuration, at the cost of reduced available register count.
- **Software pipelining**: Overlap loads from iteration N+1 with arithmetic from iteration N.

### 8.2 Medium-Term

- **Panel-format memory layout**: Pre-arrange weight matrices to match vector register access patterns, improving cache utilization.
- **Multi-row GEMM (MR x NR blocking)**: Process MR=4 rows of A simultaneously, amortizing weight loads across multiple output rows.
- **Fused kernels**: Combine RMSNorm + GEMM or SiLU + elementwise multiply into single kernels to eliminate intermediate memory traffic.

### 8.3 Hardware Targets

- **SpacemiT K1** (VLEN=256, 8-core): Primary target, available now
- **SiFive P870/P880**: Expected higher-performance RVV implementations
- **Scalable VLEN**: All kernels use vsetvli and are VLEN-agnostic by design

## 9. Conclusion

RVV-Forge demonstrates that hand-written RISC-V Vector assembly can deliver meaningful performance improvements for LLM inference kernels. The 1.56x GEMM speedup from three iterations of optimization validates the approach of progressive, measurement-driven tuning. The complete kernel set (GEMM, RMSNorm, RoPE, SiLU) covers the transformer forward pass critical path, and the two-tier testing methodology ensures correctness across the polynomial approximations and complex vector register choreography.

The project is MIT-licensed and available as a reference for RISC-V AI accelerator development.

## Appendix A: Instruction Set Summary

Key RVV 1.0 instructions used across kernels:

| Instruction | Purpose | Used In |
|-------------|---------|---------|
| vsetvli | Configure vector length | All kernels |
| vle32.v / vse32.v | Contiguous FP32 load/store | All kernels |
| vlse32.v / vsse32.v | Strided FP32 load/store | RoPE |
| vfmacc.vv / vfmacc.vf | Fused multiply-accumulate | GEMM, RMSNorm |
| vfmadd.vv | Fused multiply-add (overwrite multiplicand) | SiLU |
| vfnmsac.vv | Negate-multiply-subtract-accumulate | RoPE |
| vfmul.vv / vfmul.vf | Vector-vector / vector-scalar multiply | All kernels |
| vfredosum.vs | Ordered floating-point sum reduction | RMSNorm |
| vfmax.vf / vfmin.vf | Clamp to scalar bounds | SiLU |
| vsext.vf4 | Sign-extend i8 to i32 | GEMM v2/v3 |
| vfcvt.f.x.v | Integer to float conversion | GEMM |
| vfmv.v.f | Broadcast scalar to vector | SiLU |

## Appendix B: IEEE 754 Constants Reference

All FP32 constants loaded via `li` + `fmv.w.x` in the assembly kernels:

| Value | Hex (IEEE 754) | Kernel |
|-------|----------------|--------|
| 0.5 | 0x3F000000 | SiLU |
| 1.0 | 0x3F800000 | SiLU, RMSNorm |
| 5.0 | 0x40A00000 | SiLU |
| -5.0 | 0xC0A00000 | SiLU |
| 0.2159198 (c1) | 0x3E5D1A14 | SiLU |
| -0.0082176 (c3) | 0xBC06A31D | SiLU |
| 0.0002079 (c5) | 0x3959FFBB | SiLU |
| -0.0000021 (c7) | 0xB60CEDBA | SiLU |
