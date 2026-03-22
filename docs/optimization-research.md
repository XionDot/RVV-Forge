# RVV Q4_0 GEMM Kernel Optimization Research

## 1. How llama.cpp handles Q4_0 on RVV

llama.cpp's RVV Q4_0 dot product lives in `ggml-cpu-quants.c` behind `#ifdef __riscv_v` guards.
Key patterns from their implementation:

### Dequantization approach
- They use `__riscv_vle8_v_u8m1` to load packed bytes
- Nibble split: `vand` + `vsrl` (same as ours)
- They subtract zero-point as integer (`vsub`) before widening (we now do this too)
- They use `__riscv_vreinterpret_v_u8m1_i8m1` to reinterpret as signed

### Accumulation strategy
- **Critical insight**: llama.cpp accumulates in **integer** for Q4_0 dot products where possible
- They use `vwmul` (widening multiply) and `vwredsum` (widening reduction) to stay in integer domain
- FP conversion happens only once per block, not per element
- This eliminates the expensive `vfcvt` from the inner loop entirely

### LMUL usage
- Typically LMUL=1 or LMUL=2 depending on available register pressure
- They process one Q4_0 block (32 weights) per iteration
- The block-of-32 structure aligns with Q4_0's "one scale per 32 weights" format

### Key difference from our layout
- llama.cpp Q4_0 uses **block format**: `{ fp16 scale, uint8[16] }` per block of 32 weights
- Our layout uses separate `scales[]` array and contiguous `B_packed[]`
- Their layout is more cache-friendly for dot products (scale + data co-located)

## 2. Hardware microarchitecture details

### SpacemiT K1 (X60 cores, most common VLEN=256 board)
- VLEN = 256 bits
- In-order dual-issue pipeline
- Vector unit: 1 vector ALU, 1 vector load/store port
- Estimated latencies:
  - Vector integer ALU (vadd, vand, vsrl): 1-2 cycles
  - Vector FP multiply (vfmul): ~4-6 cycles
  - Vector FP FMA (vfmacc): ~4-6 cycles
  - Vector load (vle): ~4 cycles (L1 hit)
  - vfcvt (int->float): ~3-4 cycles
  - vzext/vsext (widening): ~1-2 cycles
  - vsetvli: ~1 cycle (but can cause pipeline stall if config changes)
- L1D: 32KB, 4-way, 64-byte cache lines
- L2: 512KB shared per cluster (4 cores)
- Memory bandwidth: limited (LPDDR4, ~6-8 GB/s shared)

### SiFive P670 (higher-end, not widely available)
- VLEN = 256 bits
- Dual-issue out-of-order
- 2 vector ALU pipes, 1 vector memory pipe
- Better OOO scheduling hides latency automatically
- L1D: 32KB
- L2: 2MB shared

### Key performance insights
- **vsetvli is cheap** (~1 cycle) but changing SEW/LMUL can stall the pipeline
  if there are in-flight vector ops with different configurations
- **Minimize vsetvli transitions** in the inner loop
- **Vector chaining**: output of one vector op can feed the next without waiting
  for the full vector to complete (common in in-order implementations)
- **Memory bound**: at VLEN=256 with LMUL=1, one load brings 32 bytes (16 FP16
  or 32 bytes). The compute-to-load ratio matters a lot.
- **Higher LMUL reduces loop overhead** but doesn't increase throughput per element
  on single-ALU implementations (K1). It helps by amortizing vsetvli and branch costs.

## 3. Optimization strategies ranked by impact

### Strategy A: Integer accumulation (HIGH IMPACT)
**Current**: unpack nibble -> widen u8->u16->u32 -> convert to FP32 -> FP multiply -> FP FMA
**Better**: unpack nibble -> subtract 8 (int8) -> widening int multiply with activation (converted to int) -> accumulate in int32 -> convert to FP only at end

Problem: activations are FP16, not integer. We can't trivially do integer dot product
unless we also quantize the activations. llama.cpp's Q4_0 dot product works because
it's computing `sum(a_i * w_i)` where both can be treated as fixed-point when the
activation is also quantized per-block.

For our use case (FP16 activations, Q4_0 weights), we're stuck with FP math.
But we can still optimize the conversion path.

### Strategy B: Reduce widening chain (HIGH IMPACT)
**Current**: u8 -> u16 -> u32 -> FP32 (3 widening steps + 1 convert)
**Better**: u8 -> i32 directly using vzext.vf4 (if available in RVV 1.0)

RVV 1.0 supports vzext.vf4 (4x widening)! This collapses two steps into one:
- `vzext.vf4 v_dst, v_src` at SEW=32 reads SEW=8 source, writes SEW=32 dest
- Eliminates the intermediate u16 step entirely
- Saves 2 instructions and 1 vsetvli transition per nibble pair

### Strategy C: Minimize vsetvli in inner K-loop (HIGH IMPACT)
Current inner loop has 3 vsetvli calls:
1. e8/mf4 for byte load
2. e16/mf2 for intermediate widening
3. e32/m1 for FP arithmetic

With vzext.vf4 (Strategy B), we can reduce to 2:
1. e8/mf4 for byte load + nibble unpack
2. e32/m1 for everything else (vzext.vf4, vfcvt, vfmul, vfmacc)

### Strategy D: LMUL=2 for more columns per iteration (MEDIUM IMPACT)
- LMUL=1 at SEW=32, VLEN=256: 8 elements per iteration
- LMUL=2 at SEW=32, VLEN=256: 16 elements per iteration
- Halves the number of N-tile iterations
- Doubles register usage (v0-v1 for acc, v2-v3 for temps, etc.)
- Trade-off: fewer free registers for unrolling

### Strategy E: K-pair unrolling (MEDIUM IMPACT)
Process 2 or 4 k_pairs per loop iteration:
- Load byte[k] and byte[k+1] before processing byte[k]
- Interleave loads with arithmetic to hide memory latency
- On in-order cores (K1), this is critical for hiding load latency
- Register pressure: need 2x the temp registers

### Strategy F: Fuse scale multiply into FMA (LOW IMPACT)
Instead of:
```
v4 = (nibble - 8) * scale    # vfmul
acc += activation * v4        # vfmacc
```
We could pre-multiply activation by scale:
```
ft_scaled = activation * scale   # scalar fmul
acc += ft_scaled * (nibble - 8)  # vfmacc
```
But this only works if scale is scalar (it's not, it's per-column vector).
Could work if we reorganize to process one column at a time. Not beneficial.

### Strategy G: Packed weight relayout (LOW IMPACT for MVP)
Rearrange B_packed so that bytes for the same N-tile are contiguous in memory.
Panel format: B_panel[k_pair][n_tile][vl] instead of B_packed[k_pair][N].
This improves spatial locality when N >> VLMAX.
Worth doing later for large N, not critical for MVP.

## 4. Recommended v2 kernel design

Based on the analysis, the v2 kernel should apply strategies B, C, and E:

### Inner K-loop instruction sequence (per k_pair):

```
# -- Already at SEW=32, LMUL=1 from N-tile setup --

# 1. Switch to SEW=8 for byte load (1 vsetvli)
vsetvli zero, t3, e8, mf4, ta, ma

# 2. Load packed byte
vle8.v  v1, (addr)

# 3. Unpack nibbles (still at SEW=8)
vand.vx v2, v1, 0x0F
vsrl.vi v3, v1, 4

# 4. Subtract zero-point in integer domain (still at SEW=8)
vsub.vx v2, v2, 8
vsub.vx v3, v3, 8

# 5. Switch to SEW=32 for all FP work (1 vsetvli)
vsetvli zero, t3, e32, m1, ta, ma

# 6. Widen i8 -> i32 directly (vzext.vf4 replaced by vsext.vf4 for signed)
vsext.vf4 v4, v2        # signed extend: preserves -8..+7
vsext.vf4 v5, v3

# 7. Convert i32 -> FP32
vfcvt.f.x.v v4, v4
vfcvt.f.x.v v5, v5

# 8. Multiply by scale
vfmul.vv v4, v4, v6     # v6 = fp32 scales (hoisted)
vfmul.vv v5, v5, v6

# 9. FMA with activation scalars
vfmacc.vf v0, ft1, v4   # ft1 = fp32(A[m,k])
vfmacc.vf v0, ft2, v5   # ft2 = fp32(A[m,k+1])

# Total: 2 vsetvli, 12 vector instructions per k_pair
# (down from 3 vsetvli, 14 vector instructions in v1)
```

### With 2x K-pair unrolling:

Load bytes for k_pair+1 while computing k_pair, interleave:

```
# Load k_pair[0] bytes
vle8.v v1, (addr0)
# Unpack k_pair[0]
vand/vsrl/vsub for v2, v3

# Load k_pair[1] bytes (overlapped with above)
vle8.v v8, (addr1)

# Switch to SEW=32
vsetvli ...

# Process k_pair[0]: vsext, vfcvt, vfmul, vfmacc
# Unpack k_pair[1] (integer ops, interleaved with FP)
# Process k_pair[1]: vsext, vfcvt, vfmul, vfmacc
```

This amortizes the vsetvli transitions: 2 transitions for 2 k_pairs instead of 4.

## 5. Accumulator precision analysis

For K=4096 (typical large model):
- Each accumulation adds a value in range [-8*scale, +7*scale]
- With scale ~ 0.01-1.0 and K/2 = 2048 k_pairs
- Worst case: 2048 * 2 * 8 * 1.0 = 32768 (fits in FP32 with full precision)
- FP32 has 24 bits of mantissa, so values up to 2^24 ~ 16M are exact
- Conclusion: FP32 accumulation is sufficient for any K we'd encounter

## 6. Next kernel families to implement

After Q4_0 GEMM, high-value targets for LLM inference:
1. **Q8_0 GEMM** - 8-bit quantized weights, simpler dequant
2. **Q4_1 GEMM** - Q4 with per-block min (offset), slightly different formula
3. **FP16 GEMV** - Matrix-vector for attention score computation
4. **RMSNorm** - RMS normalization (embarrassingly parallel, good RVV target)
5. **RoPE** - Rotary position embeddings (sin/cos with vector ops)
6. **SiLU/GELU activation** - Element-wise, straightforward vectorization
7. **Softmax** - Reduction + exp + normalization
