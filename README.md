# RVV-Forge

Hand-written pure RISC-V Vector (RVV 1.0) assembly kernels optimized for LLM/transformer inference.

## What is this?

RVV-Forge provides drop-in assembly kernels for the hottest operations in transformer models like LLaMA and Mistral. Every kernel is written in pure `.s` assembly (not intrinsics, not auto-vectorized C) targeting the ratified RVV 1.0 spec.

## Kernels

| Kernel | File | Operation | LLM Use Case |
|--------|------|-----------|--------------|
| Q4_0 GEMM v1 | `src/kernels/q4_gemm_inner.s` | 4-bit quantized matrix multiply | Attention projections, FFN |
| Q4_0 GEMM v2 | `src/kernels/q4_gemm_inner_v2.s` | Optimized (vsext.vf4, 2x unroll) | 1.25x faster |
| Q4_0 GEMM v3 | `src/kernels/q4_gemm_inner_v3.s` | Scale factoring out of K-loop | 1.56x faster |
| RMSNorm | `src/kernels/rmsnorm.s` | Root mean square normalization | Pre-attention/FFN norm |
| RoPE | `src/kernels/rope.s` | Rotary position embedding | Positional encoding |
| SiLU | `src/kernels/silu.s` | Sigmoid linear unit activation | FFN gating |

## Quick Start

### Prerequisites

- Docker (recommended) or `riscv64-linux-gnu-gcc` + `qemu-riscv64`

### Build and Test with Docker

```bash
# Build the Docker image
docker build -t rvv-forge .

# Build all binaries
docker run --rm -v $(pwd):/workspace -w /workspace rvv-forge make all

# Run all tests via QEMU
docker run --rm -v $(pwd):/workspace -w /workspace rvv-forge make test-rvv

# Run host-native reference tests (no Docker needed)
make test-ref
```

### Build without Docker

```bash
# Requires riscv64-linux-gnu-gcc and qemu-riscv64 installed
make all
make test-rvv
```

## Test Results

All 352 RVV integration tests passing via QEMU (VLEN=256):

```
Q4_0 GEMM v1/v2/v3:  59/59   PASS
RMSNorm:              38/38   PASS
RoPE:                216/216  PASS
SiLU:                 39/39   PASS
```

## Target Hardware

- **Primary**: VLEN=256 (SpacemiT K1, Milk-V Jupiter, BananaPi F3)
- **ISA**: rv64gcv (RVV 1.0 ratified only)
- **Arithmetic**: FP32 accumulation (no Zvfh dependency)
- All kernels are VLEN-agnostic via vsetvli

## Documentation

- [`docs/beginners-guide.md`](docs/beginners-guide.md) - Explains LLMs, RISC-V vectors, quantization, and the project from scratch
- [`docs/whitepaper.md`](docs/whitepaper.md) - Technical whitepaper with implementation details and benchmarks
- [`docs/optimization-research.md`](docs/optimization-research.md) - Deep dive into optimization strategies

## Project Structure

```
rvv-forge/
├── src/kernels/          # Pure RVV assembly kernels (.s)
├── src/quant_gemm.c      # C wrapper for GEMM dispatch
├── include/rvv_kernels.h # Header with all kernel prototypes
├── test/                 # Reference tests (*_ref.c) + RVV integration tests (*_rvv.c)
├── bench/                # Benchmark harness
├── docs/                 # Documentation and whitepaper
├── Dockerfile            # Reproducible build environment
└── Makefile              # Cross-compilation build system
```

## License

MIT
