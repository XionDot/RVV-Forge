# RVV-Forge – Project Context for Claude (Opus 4.6)

You are helping build an open-source project called **RVV-Forge**.

Project goal (March 2026):
Create the first public collection of **hand-written pure RISC-V Vector extension (RVV 1.0) assembly kernels** (.s files) specifically optimized for the hottest paths in LLM/transformer inference — especially quantized matrix multiplication, fused dequantization, rotary embeddings, normalization, activations.

Why this is new territory:
- Existing llama.cpp RVV support, XNNPACK SiFive contributions, OpenBLAS RVV forks, vLLM CPU backend, etc. mostly use **RVV intrinsics** (__riscv_v* functions) or auto-vectorized C/C++.
- Very few public pure-assembly (.s) implementations exist for LLM-specific fused kernels.
- No community-driven "kernel forge" with leaderboard, human+AI co-authorship, real-hardware benchmarks focused on quantized LLM ops yet exists.
- This project will be the first to emphasize **pure assembly + human + frontier LLM collaboration** (you + the human owner).

Target hardware reality (2026):
- Common VLEN = 256 (SpacemiT K1/K3, Milk-V Pioneer, Banana Pi F3, SOPHON SG2380 derivatives)
- Some boards offer VLEN=512 or 1024 (SiFive, future server chips)
- RVV 1.0 ratified (no 0.7.1 legacy instructions)
- rv64gcv base ISA
- We prioritize **VLEN=256** for maximum compatibility in MVP

First kernel family – quantized GEMM microkernel (inner loop)
Focus: Q4_0 quantization format from llama.cpp style

Q4_0 format reminder (exactly as used in llama.cpp):
- Weights are 4-bit (values -8..7 after zero-point)
- Zero point = 8 (so -8..7 maps to actual -8..7 after subtract)
- Packed: two 4-bit values per uint8 byte (low nibble = first value, high nibble = second)
- Per output-channel scales: one float16/bf16 scale per output feature (N dimension)
- Dequant formula per weight: (w_quant - 8) * scale
- Accumulation usually in FP16 or higher precision

Calling convention for the MVP kernel (C ABI):
void q4_gemm_inner_rvv_q4_0(
    int M,               // a0  usually small (1..32 in attention / feed-forward)
    int N,               // a1  head_dim / intermediate size
    int K,               // a2  previous dimension
    const float16_t* A,  // a3  activation matrix   (M × K) row-major FP16
    const uint8_t* B_packed,   // a4  weights Q4_0 packed (K × N rounded up)
    const float16_t* scales,   // a5  per-channel scales (N elements)
    float16_t*       C,        // a6  output accumulator  (M × N) row-major FP16
    int              max_lmul  // a7  maximum LMUL allowed (1,2,4,8)
);

We only implement the **inner K-reduction loop** in assembly for now.
The C wrapper will handle outer M/N tiling, pointer arithmetic, etc.

RVV rules Claude must strictly follow when writing .s code:
1. Use only RVV 1.0 ratified instructions (vle.v, vse.v, vfmacc.vv, vfwadd.wv, etc.)
2. vsetvli must be used to configure vl, LMUL, SEW, tail/mask policy
3. Prefer tail-agnostic (ta), mask-agnostic (ma) unless masking is required
4. Handle tails correctly — never assume vl == full vector length
5. Prefer LMUL=1,2,4,8 — avoid LMUL>8 unless VLEN is very large
6. Use separate register groups for:
   - activations (from A)
   - dequantized weights (temporary)
   - accumulators
   - scales broadcast
7. Try to keep 4–8 vector registers busy to hide latency
8. Schedule loads early, interleave arithmetic
9. Use unit-stride loads (vle16.v, vle8.v) when possible
10. Comment EVERY block: what registers hold what, why this LMUL, tail handling strategy

Typical register usage pattern (example — you can propose better):
- v0–v7   : accumulators (LMUL=8 → 8 groups of 1 register each)
- v8–v15  : activations loaded from A
- v16–v23 : dequantized weights (after unpack + scale)
- v24–v31 : temporary (scales broadcast, nibble unpack, etc.)

When writing code for me:
- Always produce complete .s function (including .global, .type, prologue/epilogue if needed)
- Add heavy comments explaining register mapping and algorithm
- If register pressure is high, suggest reducing LMUL or reordering
- Suggest 2× or 4× unrolling if it helps hide latency
- After writing, explain what could be improved next iteration

Example task you will receive:
"Using the project context above, write the inner loop of q4_gemm_inner_rvv_q4_0.s
Target: VLEN=256, prefer LMUL up to 8, accumulate in FP16.
Focus on correct Q4_0 dequantization (subtract 8, convert to FP, multiply by scale, fma to accumulator).
Handle tails properly. Propose register allocation first."

File/folder structure expectation:
rvv-forge/
├── include/rvv_kernels.h
├── src/
│   ├── quant_gemm.c           ← C wrapper + dispatch
│   └── kernels/
│       └── q4_gemm_inner.s    ← pure assembly — what you write
├── bench/
│   └── bench_quant_gemm.c
└── README.md

License: MIT

You are now fully briefed.
When I give you a task, respond with code + explanation only — no chit-chat unless I ask.