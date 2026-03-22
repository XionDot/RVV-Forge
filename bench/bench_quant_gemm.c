/*
 * bench_quant_gemm.c - Benchmark harness for Q4_0 quantized GEMM kernel
 *
 * Generates random test data, runs the kernel, prints timing results.
 * Intended to run on real RISC-V hardware with RVV support.
 *
 * Build (cross-compile example):
 *   riscv64-linux-gnu-gcc -march=rv64gcv -O2 \
 *     -I../include \
 *     bench_quant_gemm.c ../src/quant_gemm.c ../src/kernels/q4_gemm_inner.s \
 *     -o bench_quant_gemm -lm
 *
 * RVV-Forge, MIT License
 */

#include "rvv_kernels.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Simple pseudo-random for reproducible test data */
static uint32_t xorshift32(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

/*
 * Convert float to FP16 (IEEE 754 half-precision).
 * Minimal implementation for test data generation.
 */
static float16_t float_to_fp16(float f) {
    /* Use compiler built-in if available */
    _Float16 h = (_Float16)f;
    float16_t result;
    memcpy(&result, &h, sizeof(result));
    return result;
}

static float fp16_to_float(float16_t h) {
    _Float16 tmp;
    memcpy(&tmp, &h, sizeof(tmp));
    return (float)tmp;
}

/*
 * Fill activation matrix A[M x K] with small random FP16 values.
 */
static void fill_random_activations(float16_t *A, int M, int K, uint32_t *rng) {
    for (int i = 0; i < M * K; i++) {
        float val = ((float)(xorshift32(rng) % 1000) - 500.0f) / 500.0f;
        A[i] = float_to_fp16(val);
    }
}

/*
 * Fill packed Q4_0 weight matrix B_packed[(K/2) x N] with random nibbles.
 * Each byte = (high_nibble << 4) | low_nibble, values 0..15.
 */
static void fill_random_weights_q4(uint8_t *B, int K, int N, uint32_t *rng) {
    int k_pairs = K / 2;
    for (int i = 0; i < k_pairs * N; i++) {
        uint32_t r = xorshift32(rng);
        B[i] = (uint8_t)(r & 0xFF);  /* both nibbles random 0..15 */
    }
}

/*
 * Fill per-column scales with small positive FP16 values.
 */
static void fill_random_scales(float16_t *scales, int N, uint32_t *rng) {
    for (int i = 0; i < N; i++) {
        float val = ((float)(xorshift32(rng) % 100) + 1.0f) / 100.0f;
        scales[i] = float_to_fp16(val);
    }
}

/*
 * Naive reference implementation for correctness checking.
 * C[m][n] += sum_k( A[m][k] * ((nibble(B, k, n) - 8) * scales[n]) )
 */
static void reference_q4_gemm(
    int M, int N, int K,
    const float16_t *A,
    const uint8_t   *B_packed,
    const float16_t *scales,
    float           *C_ref
) {
    memset(C_ref, 0, (size_t)M * N * sizeof(float));

    for (int m = 0; m < M; m++) {
        for (int n = 0; n < N; n++) {
            float acc = 0.0f;
            float scale = fp16_to_float(scales[n]);

            for (int k_pair = 0; k_pair < K / 2; k_pair++) {
                int k = k_pair * 2;
                uint8_t packed = B_packed[k_pair * N + n];
                int w_lo = (packed & 0x0F) - 8;
                int w_hi = (packed >> 4)   - 8;

                float a_lo = fp16_to_float(A[m * K + k]);
                float a_hi = fp16_to_float(A[m * K + k + 1]);

                acc += a_lo * (float)w_lo * scale;
                acc += a_hi * (float)w_hi * scale;
            }
            C_ref[m * N + n] = acc;
        }
    }
}

static double get_time_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
    /* Default problem size: small for correctness, larger for perf */
    int M = 4;
    int N = 64;
    int K = 128;
    int warmup = 10;
    int iters  = 100;

    if (argc >= 4) {
        M = atoi(argv[1]);
        N = atoi(argv[2]);
        K = atoi(argv[3]);
    }
    if (argc >= 5) iters = atoi(argv[4]);

    /* K must be even for Q4_0 packing */
    if (K % 2 != 0) {
        fprintf(stderr, "K must be even (got %d)\n", K);
        return 1;
    }

    printf("RVV-Forge Q4_0 GEMM Benchmark\n");
    printf("M=%d, N=%d, K=%d, iters=%d\n", M, N, K, iters);

    /* Allocate aligned buffers */
    float16_t *A       = (float16_t *)aligned_alloc(64, (size_t)M * K * sizeof(float16_t));
    uint8_t   *B       = (uint8_t   *)aligned_alloc(64, (size_t)(K / 2) * N);
    float16_t *scales  = (float16_t *)aligned_alloc(64, (size_t)N * sizeof(float16_t));
    float16_t *C       = (float16_t *)aligned_alloc(64, (size_t)M * N * sizeof(float16_t));
    float     *C_ref   = (float     *)malloc((size_t)M * N * sizeof(float));

    if (!A || !B || !scales || !C || !C_ref) {
        fprintf(stderr, "Allocation failed\n");
        return 1;
    }

    /* Fill test data */
    uint32_t rng = 42;
    fill_random_activations(A, M, K, &rng);
    fill_random_weights_q4(B, K, N, &rng);
    fill_random_scales(scales, N, &rng);

    /* ---- Correctness check ---- */
    printf("\nRunning correctness check...\n");
    reference_q4_gemm(M, N, K, A, B, scales, C_ref);

    memset(C, 0, (size_t)M * N * sizeof(float16_t));
    q4_gemm_inner_rvv_q4_0(M, N, K, A, B, scales, C, 1);

    float max_err = 0.0f;
    float max_rel_err = 0.0f;
    for (int i = 0; i < M * N; i++) {
        float got = fp16_to_float(C[i]);
        float ref = C_ref[i];
        float err = (got > ref) ? (got - ref) : (ref - got);
        float rel = (ref != 0.0f) ? err / ((ref > 0) ? ref : -ref) : err;
        if (err > max_err) max_err = err;
        if (rel > max_rel_err) max_rel_err = rel;
    }
    printf("Max absolute error: %.6f\n", max_err);
    printf("Max relative error: %.6f\n", max_rel_err);

    /* FP16 has ~0.1%% precision, so allow generous tolerance */
    if (max_rel_err > 0.05f) {
        printf("WARNING: relative error exceeds 5%%, possible bug!\n");
    } else {
        printf("PASS: correctness within FP16 tolerance\n");
    }

    /* ---- Performance benchmark ---- */
    printf("\nWarming up (%d iterations)...\n", warmup);
    for (int i = 0; i < warmup; i++) {
        memset(C, 0, (size_t)M * N * sizeof(float16_t));
        q4_gemm_inner_rvv_q4_0(M, N, K, A, B, scales, C, 1);
    }

    printf("Benchmarking (%d iterations)...\n", iters);
    double t0 = get_time_sec();
    for (int i = 0; i < iters; i++) {
        memset(C, 0, (size_t)M * N * sizeof(float16_t));
        q4_gemm_inner_rvv_q4_0(M, N, K, A, B, scales, C, 1);
    }
    double t1 = get_time_sec();

    double total_sec = t1 - t0;
    double per_call_us = (total_sec / iters) * 1e6;

    /* 2*M*N*K FLOPs per GEMM (multiply + add per element) */
    double flops_per_call = 2.0 * M * N * K;
    double gflops = (flops_per_call * iters) / total_sec / 1e9;

    double v1_per_call_us = per_call_us;
    double v1_gflops = gflops;

    printf("\nv1: %.1f us/call, %.3f GFLOP/s\n", v1_per_call_us, v1_gflops);

    /* ---- V2 correctness check ---- */
    printf("\nRunning v2 correctness check...\n");

    memset(C, 0, (size_t)M * N * sizeof(float16_t));
    q4_gemm_inner_rvv_q4_0_v2(M, N, K, A, B, scales, C, 1);

    max_err = 0.0f;
    max_rel_err = 0.0f;
    for (int i = 0; i < M * N; i++) {
        float got = fp16_to_float(C[i]);
        float ref = C_ref[i];
        float err = (got > ref) ? (got - ref) : (ref - got);
        float rel = (ref != 0.0f) ? err / ((ref > 0) ? ref : -ref) : err;
        if (err > max_err) max_err = err;
        if (rel > max_rel_err) max_rel_err = rel;
    }
    printf("Max absolute error: %.6f\n", max_err);
    printf("Max relative error: %.6f\n", max_rel_err);

    if (max_rel_err > 0.05f) {
        printf("WARNING: relative error exceeds 5%%, possible bug!\n");
    } else {
        printf("PASS: v2 correctness within FP16 tolerance\n");
    }

    /* ---- V2 performance benchmark ---- */
    printf("\nWarming up v2 (%d iterations)...\n", warmup);
    for (int i = 0; i < warmup; i++) {
        memset(C, 0, (size_t)M * N * sizeof(float16_t));
        q4_gemm_inner_rvv_q4_0_v2(M, N, K, A, B, scales, C, 1);
    }

    printf("Benchmarking v2 (%d iterations)...\n", iters);
    t0 = get_time_sec();
    for (int i = 0; i < iters; i++) {
        memset(C, 0, (size_t)M * N * sizeof(float16_t));
        q4_gemm_inner_rvv_q4_0_v2(M, N, K, A, B, scales, C, 1);
    }
    t1 = get_time_sec();

    double v2_total_sec = t1 - t0;
    double v2_per_call_us = (v2_total_sec / iters) * 1e6;
    double v2_gflops = (flops_per_call * iters) / v2_total_sec / 1e9;
    double speedup = v1_per_call_us / v2_per_call_us;

    /* ---- V3 correctness check ---- */
    printf("\nRunning v3 correctness check...\n");

    memset(C, 0, (size_t)M * N * sizeof(float16_t));
    q4_gemm_inner_rvv_q4_0_v3(M, N, K, A, B, scales, C, 1);

    max_err = 0.0f;
    max_rel_err = 0.0f;
    for (int i = 0; i < M * N; i++) {
        float got = fp16_to_float(C[i]);
        float ref = C_ref[i];
        float err = (got > ref) ? (got - ref) : (ref - got);
        float rel = (ref != 0.0f) ? err / ((ref > 0) ? ref : -ref) : err;
        if (err > max_err) max_err = err;
        if (rel > max_rel_err) max_rel_err = rel;
    }
    printf("Max absolute error: %.6f\n", max_err);
    printf("Max relative error: %.6f\n", max_rel_err);

    if (max_rel_err > 0.05f) {
        printf("WARNING: relative error exceeds 5%%, possible bug!\n");
    } else {
        printf("PASS: v3 correctness within FP16 tolerance\n");
    }

    /* ---- V3 performance benchmark ---- */
    printf("\nWarming up v3 (%d iterations)...\n", warmup);
    for (int i = 0; i < warmup; i++) {
        memset(C, 0, (size_t)M * N * sizeof(float16_t));
        q4_gemm_inner_rvv_q4_0_v3(M, N, K, A, B, scales, C, 1);
    }

    printf("Benchmarking v3 (%d iterations)...\n", iters);
    t0 = get_time_sec();
    for (int i = 0; i < iters; i++) {
        memset(C, 0, (size_t)M * N * sizeof(float16_t));
        q4_gemm_inner_rvv_q4_0_v3(M, N, K, A, B, scales, C, 1);
    }
    t1 = get_time_sec();

    double v3_total_sec = t1 - t0;
    double v3_per_call_us = (v3_total_sec / iters) * 1e6;
    double v3_gflops = (flops_per_call * iters) / v3_total_sec / 1e9;
    double v3_speedup = v1_per_call_us / v3_per_call_us;

    printf("\nResults:\n");
    printf("v1: %.1f us/call, %.3f GFLOP/s\n", v1_per_call_us, v1_gflops);
    printf("v2: %.1f us/call, %.3f GFLOP/s  (%.3fx vs v1)\n",
           v2_per_call_us, v2_gflops, speedup);
    printf("v3: %.1f us/call, %.3f GFLOP/s  (%.3fx vs v1)\n",
           v3_per_call_us, v3_gflops, v3_speedup);

    free(A);
    free(B);
    free(scales);
    free(C);
    free(C_ref);

    return 0;
}
