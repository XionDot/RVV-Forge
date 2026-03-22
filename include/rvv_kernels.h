#ifndef RVV_KERNELS_H
#define RVV_KERNELS_H

#include <stdint.h>
#include <stddef.h>

/*
 * FP16 type - use _Float16 where available, otherwise unsigned short storage.
 * Most RVV-capable toolchains (GCC 14+, Clang 17+) support _Float16 on rv64gcv.
 */
#ifdef __riscv
typedef _Float16 float16_t;
#else
typedef unsigned short float16_t;
#endif

/*
 * q4_gemm_inner_rvv_q4_0
 *
 * Quantized Q4_0 GEMM inner kernel (K-reduction loop).
 *
 * Computes C[M x N] += A[M x K] * dequant(B_packed[K x N])
 * where B is in Q4_0 format (4-bit weights, 2 per byte, zero-point=8).
 *
 * Parameters (RISC-V C ABI):
 *   a0 = M         number of rows in A and C (1..32 typical)
 *   a1 = N         number of columns in B and C
 *   a2 = K         reduction dimension (must be even, since 2 nibbles per byte)
 *   a3 = A         pointer to FP16 activation matrix, row-major (M x K)
 *   a4 = B_packed  pointer to Q4_0 packed weights (K/2 bytes per column, N columns)
 *   a5 = scales    pointer to FP16 per-column scales (N elements)
 *   a6 = C         pointer to FP16 output matrix, row-major (M x N)
 *   a7 = max_lmul  maximum LMUL allowed (1, 2, 4, or 8)
 */
void q4_gemm_inner_rvv_q4_0(
    int M,
    int N,
    int K,
    const float16_t *A,
    const uint8_t   *B_packed,
    const float16_t *scales,
    float16_t       *C,
    int              max_lmul
);

/*
 * q4_gemm_inner_rvv_q4_0_v2
 *
 * V2 of the quantized Q4_0 GEMM inner kernel.
 * Same interface as v1, with improved inner loop scheduling.
 */
void q4_gemm_inner_rvv_q4_0_v2(
    int M,
    int N,
    int K,
    const float16_t *A,
    const uint8_t   *B_packed,
    const float16_t *scales,
    float16_t       *C,
    int              max_lmul
);

/*
 * q4_gemm_inner_rvv_q4_0_v3
 *
 * V3 of the quantized Q4_0 GEMM inner kernel.
 * Factors out scale multiplication from the inner K-loop, applying it once
 * after the K-reduction completes. Saves 2 vfmul.vv per k_pair vs v2.
 * Same interface as v1/v2.
 */
void q4_gemm_inner_rvv_q4_0_v3(
    int M,
    int N,
    int K,
    const float16_t *A,
    const uint8_t   *B_packed,
    const float16_t *scales,
    float16_t       *C,
    int              max_lmul
);

/*
 * rmsnorm_rvv
 *
 * RMSNorm kernel for transformer inference (LLaMA, Mistral, etc.).
 *
 *   output[i] = (input[i] / rms) * weight[i]
 *   where rms = sqrt(mean(input[j]^2 for j in 0..N) + epsilon)
 *
 * All arithmetic is FP32. No Zvfh dependency.
 *
 * Parameters (RISC-V C ABI):
 *   a0 = N         number of elements
 *   a1 = input     pointer to FP32 input vector
 *   a2 = weight    pointer to FP32 weight vector (gamma)
 *   a3 = output    pointer to FP32 output vector
 *   fa0 = epsilon  FP32 epsilon (e.g., 1e-6)
 */
void rmsnorm_rvv(
    int N,
    const float *input,
    const float *weight,
    float *output,
    float epsilon
);

/*
 * rope_rvv
 *
 * Rotary Position Embedding (RoPE) kernel for transformer attention layers
 * (LLaMA, Mistral, etc.).
 *
 * Applies a 2D rotation to each consecutive pair of elements using
 * precomputed cos/sin tables:
 *   out[2i]   = x[2i] * cos[i] - x[2i+1] * sin[i]
 *   out[2i+1] = x[2i] * sin[i] + x[2i+1] * cos[i]
 *
 * All arithmetic is FP32. No Zvfh dependency.
 *
 * Parameters (RISC-V C ABI):
 *   a0 = N         number of elements (must be even)
 *   a1 = input     pointer to FP32 input vector (N elements)
 *   a2 = cos_tab   pointer to FP32 precomputed cos values (N/2 elements)
 *   a3 = sin_tab   pointer to FP32 precomputed sin values (N/2 elements)
 *   a4 = output    pointer to FP32 output vector (N elements)
 */
void rope_rvv(
    int N,
    const float *input,
    const float *cos_tab,
    const float *sin_tab,
    float *output
);

/*
 * silu_rvv
 *
 * SiLU (Swish) activation kernel for transformer inference (LLaMA, Mistral).
 *
 *   output[i] = input[i] * sigmoid(input[i])
 *             = input[i] / (1 + exp(-input[i]))
 *
 * Sigmoid is approximated with a 7th-degree odd minimax polynomial on [-5, 5]:
 *   sigmoid(x) ~ 0.5 + 0.2159198*x - 0.0082176*x^3 + 0.0002079*x^5 - 0.0000021*x^7
 * Input clamped to [-5, 5], sigmoid result clamped to [0, 1].
 *
 * All arithmetic is FP32. No Zvfh dependency.
 *
 * Parameters (RISC-V C ABI):
 *   a0 = N       number of elements
 *   a1 = input   pointer to FP32 input vector
 *   a2 = output  pointer to FP32 output vector
 */
void silu_rvv(
    int N,
    const float *input,
    float *output
);

#endif /* RVV_KERNELS_H */
