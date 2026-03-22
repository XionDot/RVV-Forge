/*
 * test_q4_gemm_rvv.c - Integration test for the RVV assembly kernel
 *
 * Cross-compile for RISC-V, run under QEMU user-mode emulation.
 * Compares assembly kernel output against a scalar reference.
 *
 * Build:
 *   make test
 *
 * Run:
 *   qemu-riscv64 -cpu rv64,v=true,vlen=256,zfh=true build/test_q4_gemm_rvv
 *
 * RVV-Forge, MIT License
 */

#include "rvv_kernels.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

/* ---- Test framework ---- */

static int tests_run = 0;
static int tests_passed = 0;
static int tests_failed = 0;

#define ASSERT_NEAR_F16(got_f16, expect_f32, tol, msg) do { \
    tests_run++; \
    float _g = fp16_to_float(got_f16); \
    float _e = (expect_f32); \
    float _t = (tol); \
    float _d = (_g > _e) ? (_g - _e) : (_e - _g); \
    if (_d <= _t) { tests_passed++; } \
    else { \
        tests_failed++; \
        printf("  FAIL: %s: got=%.4f expected=%.4f diff=%.6f\n", \
               msg, _g, _e, _d); \
    } \
} while(0)

/* ---- FP16 conversion helpers ---- */

static float16_t f32_to_f16(float f) {
    _Float16 h = (_Float16)f;
    float16_t r;
    __builtin_memcpy(&r, &h, 2);
    return r;
}

static float fp16_to_float(float16_t h) {
    _Float16 tmp;
    __builtin_memcpy(&tmp, &h, 2);
    return (float)tmp;
}

/* ---- Scalar reference (f32 accumulation for ground truth) ---- */

static void ref_q4_gemm(
    int M, int N, int K,
    const float16_t *A,
    const uint8_t *B_packed,
    const float16_t *scales,
    float *C_ref
) {
    memset(C_ref, 0, (size_t)M * N * sizeof(float));
    for (int m = 0; m < M; m++) {
        for (int n = 0; n < N; n++) {
            float acc = 0.0f;
            float scale = fp16_to_float(scales[n]);
            for (int kp = 0; kp < K / 2; kp++) {
                uint8_t packed = B_packed[kp * N + n];
                int w_lo = (packed & 0x0F) - 8;
                int w_hi = (packed >> 4)   - 8;
                float a0 = fp16_to_float(A[m * K + kp * 2]);
                float a1 = fp16_to_float(A[m * K + kp * 2 + 1]);
                acc += a0 * (float)w_lo * scale;
                acc += a1 * (float)w_hi * scale;
            }
            C_ref[m * N + n] = acc;
        }
    }
}

/* ---- Test cases ---- */

/*
 * Test 1: M=1, N=1, K=2 (minimal, single packed byte)
 */
void test_1x1x2(void) {
    printf("test_1x1x2:\n");
    int M=1, N=1, K=2;

    float16_t A[] = { f32_to_f16(2.0f), f32_to_f16(3.0f) };
    uint8_t B[] = { 0x9A };  /* lo=10-8=2, hi=9-8=1 */
    float16_t scales[] = { f32_to_f16(0.5f) };
    float16_t C[1];
    float C_ref[1];

    memset(C, 0, sizeof(C));
    q4_gemm_inner_rvv_q4_0(M, N, K, A, B, scales, C, 1);
    ref_q4_gemm(M, N, K, A, B, scales, C_ref);

    ASSERT_NEAR_F16(C[0], C_ref[0], 0.1f, "[0]");
}

/*
 * Test 2: M=2, N=2, K=4 (multi-row, multi-col, two k-pairs)
 */
void test_2x2x4(void) {
    printf("test_2x2x4:\n");
    int M=2, N=2, K=4;

    float16_t A[] = {
        f32_to_f16(1.0f), f32_to_f16(1.0f), f32_to_f16(1.0f), f32_to_f16(1.0f),
        f32_to_f16(2.0f), f32_to_f16(2.0f), f32_to_f16(2.0f), f32_to_f16(2.0f)
    };
    uint8_t B[] = { 0x9A, 0x9A, 0x9A, 0x9A };
    float16_t scales[] = { f32_to_f16(1.0f), f32_to_f16(0.5f) };
    float16_t C[4];
    float C_ref[4];

    memset(C, 0, sizeof(C));
    q4_gemm_inner_rvv_q4_0(M, N, K, A, B, scales, C, 1);
    ref_q4_gemm(M, N, K, A, B, scales, C_ref);

    for (int i = 0; i < M*N; i++) {
        char label[32];
        snprintf(label, sizeof(label), "[%d,%d]", i/N, i%N);
        ASSERT_NEAR_F16(C[i], C_ref[i], 0.2f, label);
    }
}

/*
 * Test 3: N=3 (odd, tests tail handling for non-VLEN-aligned columns)
 */
void test_1x3x2_tail(void) {
    printf("test_1x3x2_tail (N not aligned):\n");
    int M=1, N=3, K=2;

    float16_t A[] = { f32_to_f16(1.0f), f32_to_f16(1.0f) };
    uint8_t B[] = { 0x9A, 0x9A, 0x9A };
    float16_t scales[] = { f32_to_f16(1.0f), f32_to_f16(2.0f), f32_to_f16(0.25f) };
    float16_t C[3];
    float C_ref[3];

    memset(C, 0, sizeof(C));
    q4_gemm_inner_rvv_q4_0(M, N, K, A, B, scales, C, 1);
    ref_q4_gemm(M, N, K, A, B, scales, C_ref);

    for (int i = 0; i < N; i++) {
        char label[32];
        snprintf(label, sizeof(label), "col %d", i);
        ASSERT_NEAR_F16(C[i], C_ref[i], 0.1f, label);
    }
}

/*
 * Test 4: Larger random-ish test (M=4, N=32, K=64)
 * Uses deterministic pattern, not true random.
 */
void test_4x32x64(void) {
    printf("test_4x32x64 (larger):\n");
    int M=4, N=32, K=64;

    float16_t *A = (float16_t *)aligned_alloc(64, M * K * sizeof(float16_t));
    uint8_t *B = (uint8_t *)aligned_alloc(64, (K/2) * N);
    float16_t *scales = (float16_t *)aligned_alloc(64, N * sizeof(float16_t));
    float16_t *C = (float16_t *)aligned_alloc(64, M * N * sizeof(float16_t));
    float *C_ref = (float *)malloc(M * N * sizeof(float));

    /* Fill with deterministic pattern */
    for (int i = 0; i < M*K; i++)
        A[i] = f32_to_f16(((float)(i % 17) - 8.0f) / 8.0f);
    for (int i = 0; i < (K/2)*N; i++)
        B[i] = (uint8_t)((i * 7 + 3) & 0xFF);
    for (int i = 0; i < N; i++)
        scales[i] = f32_to_f16(((float)(i % 5) + 1.0f) / 10.0f);

    memset(C, 0, M * N * sizeof(float16_t));
    q4_gemm_inner_rvv_q4_0(M, N, K, A, B, scales, C, 1);
    ref_q4_gemm(M, N, K, A, B, scales, C_ref);

    /* FP16 accumulation over K=64 can diverge more from f32 reference */
    float max_err = 0;
    int fail_count = 0;
    for (int i = 0; i < M*N; i++) {
        float got = fp16_to_float(C[i]);
        float ref = C_ref[i];
        float err = (got > ref) ? (got - ref) : (ref - got);
        if (err > max_err) max_err = err;
        /* Generous tolerance: FP16 has ~10-bit mantissa, K=64 accumulation */
        if (err > 2.0f) {
            if (fail_count < 5)
                printf("  FAIL [%d,%d]: got=%.4f ref=%.4f diff=%.4f\n",
                       i/N, i%N, got, ref, err);
            fail_count++;
        }
    }
    tests_run++;
    if (fail_count == 0) {
        tests_passed++;
        printf("  PASS (max_err=%.4f)\n", max_err);
    } else {
        tests_failed++;
        printf("  %d/%d elements failed (max_err=%.4f)\n", fail_count, M*N, max_err);
    }

    free(A); free(B); free(scales); free(C); free(C_ref);
}

/*
 * Test 5: Zero weights (all nibbles = 8, so weight = 0 after -8)
 */
void test_zero_weights(void) {
    printf("test_zero_weights:\n");
    int M=2, N=4, K=4;

    float16_t A[8];
    for (int i = 0; i < 8; i++) A[i] = f32_to_f16((float)(i+1));
    uint8_t B[8];
    memset(B, 0x88, sizeof(B));  /* 0x88 -> lo=8, hi=8 -> both zero after -8 */
    float16_t scales[] = { f32_to_f16(1.0f), f32_to_f16(1.0f),
                           f32_to_f16(1.0f), f32_to_f16(1.0f) };
    float16_t C[8];
    memset(C, 0, sizeof(C));

    q4_gemm_inner_rvv_q4_0(M, N, K, A, B, scales, C, 1);

    for (int i = 0; i < M*N; i++) {
        char label[32];
        snprintf(label, sizeof(label), "zero[%d]", i);
        ASSERT_NEAR_F16(C[i], 0.0f, 0.01f, label);
    }
}

/* ---- V2 test cases ---- */

void test_1x1x2_v2(void) {
    printf("test_1x1x2_v2:\n");
    int M=1, N=1, K=2;

    float16_t A[] = { f32_to_f16(2.0f), f32_to_f16(3.0f) };
    uint8_t B[] = { 0x9A };  /* lo=10-8=2, hi=9-8=1 */
    float16_t scales[] = { f32_to_f16(0.5f) };
    float16_t C[1];
    float C_ref[1];

    memset(C, 0, sizeof(C));
    q4_gemm_inner_rvv_q4_0_v2(M, N, K, A, B, scales, C, 1);
    ref_q4_gemm(M, N, K, A, B, scales, C_ref);

    ASSERT_NEAR_F16(C[0], C_ref[0], 0.1f, "[0]");
}

void test_2x2x4_v2(void) {
    printf("test_2x2x4_v2:\n");
    int M=2, N=2, K=4;

    float16_t A[] = {
        f32_to_f16(1.0f), f32_to_f16(1.0f), f32_to_f16(1.0f), f32_to_f16(1.0f),
        f32_to_f16(2.0f), f32_to_f16(2.0f), f32_to_f16(2.0f), f32_to_f16(2.0f)
    };
    uint8_t B[] = { 0x9A, 0x9A, 0x9A, 0x9A };
    float16_t scales[] = { f32_to_f16(1.0f), f32_to_f16(0.5f) };
    float16_t C[4];
    float C_ref[4];

    memset(C, 0, sizeof(C));
    q4_gemm_inner_rvv_q4_0_v2(M, N, K, A, B, scales, C, 1);
    ref_q4_gemm(M, N, K, A, B, scales, C_ref);

    for (int i = 0; i < M*N; i++) {
        char label[32];
        snprintf(label, sizeof(label), "[%d,%d]", i/N, i%N);
        ASSERT_NEAR_F16(C[i], C_ref[i], 0.2f, label);
    }
}

void test_1x3x2_tail_v2(void) {
    printf("test_1x3x2_tail_v2 (N not aligned):\n");
    int M=1, N=3, K=2;

    float16_t A[] = { f32_to_f16(1.0f), f32_to_f16(1.0f) };
    uint8_t B[] = { 0x9A, 0x9A, 0x9A };
    float16_t scales[] = { f32_to_f16(1.0f), f32_to_f16(2.0f), f32_to_f16(0.25f) };
    float16_t C[3];
    float C_ref[3];

    memset(C, 0, sizeof(C));
    q4_gemm_inner_rvv_q4_0_v2(M, N, K, A, B, scales, C, 1);
    ref_q4_gemm(M, N, K, A, B, scales, C_ref);

    for (int i = 0; i < N; i++) {
        char label[32];
        snprintf(label, sizeof(label), "col %d", i);
        ASSERT_NEAR_F16(C[i], C_ref[i], 0.1f, label);
    }
}

void test_4x32x64_v2(void) {
    printf("test_4x32x64_v2 (larger):\n");
    int M=4, N=32, K=64;

    float16_t *A = (float16_t *)aligned_alloc(64, M * K * sizeof(float16_t));
    uint8_t *B = (uint8_t *)aligned_alloc(64, (K/2) * N);
    float16_t *scales = (float16_t *)aligned_alloc(64, N * sizeof(float16_t));
    float16_t *C = (float16_t *)aligned_alloc(64, M * N * sizeof(float16_t));
    float *C_ref = (float *)malloc(M * N * sizeof(float));

    for (int i = 0; i < M*K; i++)
        A[i] = f32_to_f16(((float)(i % 17) - 8.0f) / 8.0f);
    for (int i = 0; i < (K/2)*N; i++)
        B[i] = (uint8_t)((i * 7 + 3) & 0xFF);
    for (int i = 0; i < N; i++)
        scales[i] = f32_to_f16(((float)(i % 5) + 1.0f) / 10.0f);

    memset(C, 0, M * N * sizeof(float16_t));
    q4_gemm_inner_rvv_q4_0_v2(M, N, K, A, B, scales, C, 1);
    ref_q4_gemm(M, N, K, A, B, scales, C_ref);

    float max_err = 0;
    int fail_count = 0;
    for (int i = 0; i < M*N; i++) {
        float got = fp16_to_float(C[i]);
        float ref = C_ref[i];
        float err = (got > ref) ? (got - ref) : (ref - got);
        if (err > max_err) max_err = err;
        if (err > 2.0f) {
            if (fail_count < 5)
                printf("  FAIL [%d,%d]: got=%.4f ref=%.4f diff=%.4f\n",
                       i/N, i%N, got, ref, err);
            fail_count++;
        }
    }
    tests_run++;
    if (fail_count == 0) {
        tests_passed++;
        printf("  PASS (max_err=%.4f)\n", max_err);
    } else {
        tests_failed++;
        printf("  %d/%d elements failed (max_err=%.4f)\n", fail_count, M*N, max_err);
    }

    free(A); free(B); free(scales); free(C); free(C_ref);
}

void test_zero_weights_v2(void) {
    printf("test_zero_weights_v2:\n");
    int M=2, N=4, K=4;

    float16_t A[8];
    for (int i = 0; i < 8; i++) A[i] = f32_to_f16((float)(i+1));
    uint8_t B[8];
    memset(B, 0x88, sizeof(B));
    float16_t scales[] = { f32_to_f16(1.0f), f32_to_f16(1.0f),
                           f32_to_f16(1.0f), f32_to_f16(1.0f) };
    float16_t C[8];
    memset(C, 0, sizeof(C));

    q4_gemm_inner_rvv_q4_0_v2(M, N, K, A, B, scales, C, 1);

    for (int i = 0; i < M*N; i++) {
        char label[32];
        snprintf(label, sizeof(label), "zero[%d]", i);
        ASSERT_NEAR_F16(C[i], 0.0f, 0.01f, label);
    }
}

/*
 * Test v2 with K=6 (K/2=3, odd) to exercise the cleanup path for odd K/2.
 */
void test_2x2x6_odd_khalf_v2(void) {
    printf("test_2x2x6_odd_khalf_v2 (K/2=3, odd cleanup path):\n");
    int M=2, N=2, K=6;

    float16_t A[] = {
        f32_to_f16(1.0f), f32_to_f16(2.0f), f32_to_f16(3.0f),
        f32_to_f16(0.5f), f32_to_f16(1.5f), f32_to_f16(2.5f),
        f32_to_f16(4.0f), f32_to_f16(1.0f), f32_to_f16(0.5f),
        f32_to_f16(2.0f), f32_to_f16(3.0f), f32_to_f16(1.0f)
    };
    /* K/2=3 rows, N=2 cols */
    uint8_t B[] = { 0x9A, 0xAB, 0x78, 0xCD, 0x56, 0xEF };
    float16_t scales[] = { f32_to_f16(0.5f), f32_to_f16(0.25f) };
    float16_t C[4];
    float C_ref[4];

    memset(C, 0, sizeof(C));
    q4_gemm_inner_rvv_q4_0_v2(M, N, K, A, B, scales, C, 1);
    ref_q4_gemm(M, N, K, A, B, scales, C_ref);

    for (int i = 0; i < M*N; i++) {
        char label[32];
        snprintf(label, sizeof(label), "[%d,%d]", i/N, i%N);
        ASSERT_NEAR_F16(C[i], C_ref[i], 0.5f, label);
    }
}

/* ---- V3 test cases ---- */

void test_1x1x2_v3(void) {
    printf("test_1x1x2_v3:\n");
    int M=1, N=1, K=2;

    float16_t A[] = { f32_to_f16(2.0f), f32_to_f16(3.0f) };
    uint8_t B[] = { 0x9A };  /* lo=10-8=2, hi=9-8=1 */
    float16_t scales[] = { f32_to_f16(0.5f) };
    float16_t C[1];
    float C_ref[1];

    memset(C, 0, sizeof(C));
    q4_gemm_inner_rvv_q4_0_v3(M, N, K, A, B, scales, C, 1);
    ref_q4_gemm(M, N, K, A, B, scales, C_ref);

    ASSERT_NEAR_F16(C[0], C_ref[0], 0.1f, "[0]");
}

void test_2x2x4_v3(void) {
    printf("test_2x2x4_v3:\n");
    int M=2, N=2, K=4;

    float16_t A[] = {
        f32_to_f16(1.0f), f32_to_f16(1.0f), f32_to_f16(1.0f), f32_to_f16(1.0f),
        f32_to_f16(2.0f), f32_to_f16(2.0f), f32_to_f16(2.0f), f32_to_f16(2.0f)
    };
    uint8_t B[] = { 0x9A, 0x9A, 0x9A, 0x9A };
    float16_t scales[] = { f32_to_f16(1.0f), f32_to_f16(0.5f) };
    float16_t C[4];
    float C_ref[4];

    memset(C, 0, sizeof(C));
    q4_gemm_inner_rvv_q4_0_v3(M, N, K, A, B, scales, C, 1);
    ref_q4_gemm(M, N, K, A, B, scales, C_ref);

    for (int i = 0; i < M*N; i++) {
        char label[32];
        snprintf(label, sizeof(label), "[%d,%d]", i/N, i%N);
        ASSERT_NEAR_F16(C[i], C_ref[i], 0.2f, label);
    }
}

void test_1x3x2_tail_v3(void) {
    printf("test_1x3x2_tail_v3 (N not aligned):\n");
    int M=1, N=3, K=2;

    float16_t A[] = { f32_to_f16(1.0f), f32_to_f16(1.0f) };
    uint8_t B[] = { 0x9A, 0x9A, 0x9A };
    float16_t scales[] = { f32_to_f16(1.0f), f32_to_f16(2.0f), f32_to_f16(0.25f) };
    float16_t C[3];
    float C_ref[3];

    memset(C, 0, sizeof(C));
    q4_gemm_inner_rvv_q4_0_v3(M, N, K, A, B, scales, C, 1);
    ref_q4_gemm(M, N, K, A, B, scales, C_ref);

    for (int i = 0; i < N; i++) {
        char label[32];
        snprintf(label, sizeof(label), "col %d", i);
        ASSERT_NEAR_F16(C[i], C_ref[i], 0.1f, label);
    }
}

void test_4x32x64_v3(void) {
    printf("test_4x32x64_v3 (larger):\n");
    int M=4, N=32, K=64;

    float16_t *A = (float16_t *)aligned_alloc(64, M * K * sizeof(float16_t));
    uint8_t *B = (uint8_t *)aligned_alloc(64, (K/2) * N);
    float16_t *scales = (float16_t *)aligned_alloc(64, N * sizeof(float16_t));
    float16_t *C = (float16_t *)aligned_alloc(64, M * N * sizeof(float16_t));
    float *C_ref = (float *)malloc(M * N * sizeof(float));

    for (int i = 0; i < M*K; i++)
        A[i] = f32_to_f16(((float)(i % 17) - 8.0f) / 8.0f);
    for (int i = 0; i < (K/2)*N; i++)
        B[i] = (uint8_t)((i * 7 + 3) & 0xFF);
    for (int i = 0; i < N; i++)
        scales[i] = f32_to_f16(((float)(i % 5) + 1.0f) / 10.0f);

    memset(C, 0, M * N * sizeof(float16_t));
    q4_gemm_inner_rvv_q4_0_v3(M, N, K, A, B, scales, C, 1);
    ref_q4_gemm(M, N, K, A, B, scales, C_ref);

    float max_err = 0;
    int fail_count = 0;
    for (int i = 0; i < M*N; i++) {
        float got = fp16_to_float(C[i]);
        float ref = C_ref[i];
        float err = (got > ref) ? (got - ref) : (ref - got);
        if (err > max_err) max_err = err;
        if (err > 2.0f) {
            if (fail_count < 5)
                printf("  FAIL [%d,%d]: got=%.4f ref=%.4f diff=%.4f\n",
                       i/N, i%N, got, ref, err);
            fail_count++;
        }
    }
    tests_run++;
    if (fail_count == 0) {
        tests_passed++;
        printf("  PASS (max_err=%.4f)\n", max_err);
    } else {
        tests_failed++;
        printf("  %d/%d elements failed (max_err=%.4f)\n", fail_count, M*N, max_err);
    }

    free(A); free(B); free(scales); free(C); free(C_ref);
}

void test_zero_weights_v3(void) {
    printf("test_zero_weights_v3:\n");
    int M=2, N=4, K=4;

    float16_t A[8];
    for (int i = 0; i < 8; i++) A[i] = f32_to_f16((float)(i+1));
    uint8_t B[8];
    memset(B, 0x88, sizeof(B));
    float16_t scales[] = { f32_to_f16(1.0f), f32_to_f16(1.0f),
                           f32_to_f16(1.0f), f32_to_f16(1.0f) };
    float16_t C[8];
    memset(C, 0, sizeof(C));

    q4_gemm_inner_rvv_q4_0_v3(M, N, K, A, B, scales, C, 1);

    for (int i = 0; i < M*N; i++) {
        char label[32];
        snprintf(label, sizeof(label), "zero[%d]", i);
        ASSERT_NEAR_F16(C[i], 0.0f, 0.01f, label);
    }
}

void test_2x2x6_odd_khalf_v3(void) {
    printf("test_2x2x6_odd_khalf_v3 (K/2=3, odd cleanup path):\n");
    int M=2, N=2, K=6;

    float16_t A[] = {
        f32_to_f16(1.0f), f32_to_f16(2.0f), f32_to_f16(3.0f),
        f32_to_f16(0.5f), f32_to_f16(1.5f), f32_to_f16(2.5f),
        f32_to_f16(4.0f), f32_to_f16(1.0f), f32_to_f16(0.5f),
        f32_to_f16(2.0f), f32_to_f16(3.0f), f32_to_f16(1.0f)
    };
    /* K/2=3 rows, N=2 cols */
    uint8_t B[] = { 0x9A, 0xAB, 0x78, 0xCD, 0x56, 0xEF };
    float16_t scales[] = { f32_to_f16(0.5f), f32_to_f16(0.25f) };
    float16_t C[4];
    float C_ref[4];

    memset(C, 0, sizeof(C));
    q4_gemm_inner_rvv_q4_0_v3(M, N, K, A, B, scales, C, 1);
    ref_q4_gemm(M, N, K, A, B, scales, C_ref);

    for (int i = 0; i < M*N; i++) {
        char label[32];
        snprintf(label, sizeof(label), "[%d,%d]", i/N, i%N);
        ASSERT_NEAR_F16(C[i], C_ref[i], 0.5f, label);
    }
}

/* ---- Main ---- */

int main(void) {
    printf("RVV-Forge Q4_0 GEMM Assembly Integration Tests\n");
    printf("================================================\n\n");

    printf("--- v1 tests ---\n");
    test_1x1x2();
    test_2x2x4();
    test_1x3x2_tail();
    test_4x32x64();
    test_zero_weights();

    printf("\n--- v2 tests ---\n");
    test_1x1x2_v2();
    test_2x2x4_v2();
    test_1x3x2_tail_v2();
    test_4x32x64_v2();
    test_zero_weights_v2();
    test_2x2x6_odd_khalf_v2();

    printf("\n--- v3 tests ---\n");
    test_1x1x2_v3();
    test_2x2x4_v3();
    test_1x3x2_tail_v3();
    test_4x32x64_v3();
    test_zero_weights_v3();
    test_2x2x6_odd_khalf_v3();

    printf("\n================================================\n");
    printf("%d/%d tests passed", tests_passed, tests_run);
    if (tests_failed > 0)
        printf(" (%d FAILED)", tests_failed);
    printf("\n");

    return (tests_failed == 0) ? 0 : 1;
}
