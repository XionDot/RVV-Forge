/*
 * quant_gemm.c - C wrapper and dispatch for Q4_0 quantized GEMM
 *
 * This file provides the outer M/N tiling logic and calls the
 * pure-assembly inner kernel for the K-reduction loop.
 *
 * RVV-Forge, MIT License
 */

#include "rvv_kernels.h"
#include <string.h>

/*
 * q4_gemm_rvv_q4_0
 *
 * Full Q4_0 GEMM: C[M x N] = A[M x K] * dequant(B_packed[K x N])
 *
 * This wrapper zeroes C, then delegates to the assembly inner kernel
 * which accumulates into C. For MVP, the assembly kernel handles
 * everything (all M rows, N columns, K reduction) in a single call.
 *
 * Future: add tiling here for L1/L2 cache blocking.
 */
void q4_gemm_rvv_q4_0(
    int M,
    int N,
    int K,
    const float16_t *A,
    const uint8_t   *B_packed,
    const float16_t *scales,
    float16_t       *C,
    int              max_lmul
)
{
    /* Zero the output matrix before accumulation */
    memset(C, 0, (size_t)M * N * sizeof(float16_t));

    /* Call the assembly inner kernel for full K-reduction */
    q4_gemm_inner_rvv_q4_0(M, N, K, A, B_packed, scales, C, max_lmul);
}
