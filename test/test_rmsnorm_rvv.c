/*
 * test_rmsnorm_rvv.c - Integration test for RMSNorm RVV assembly kernel
 *
 * Compares the RVV assembly kernel output against a scalar reference
 * implementation. Runs on RISC-V via QEMU or real hardware.
 *
 * Build (cross-compile):
 *   riscv64-linux-gnu-gcc -march=rv64gcv_zfh -mabi=lp64d -O2 -Iinclude \
 *       -c test/test_rmsnorm_rvv.c -o build/test_rmsnorm_rvv.o
 *   riscv64-linux-gnu-gcc -march=rv64gcv_zfh -mabi=lp64d \
 *       build/test_rmsnorm_rvv.o build/rmsnorm.o -o build/test_rmsnorm_rvv -lm -static
 *
 * Run via QEMU:
 *   qemu-riscv64 -cpu rv64,v=true,vlen=256,zfh=true ./build/test_rmsnorm_rvv
 *
 * RVV-Forge, MIT License
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

/* Declare the RVV assembly function */
extern void rmsnorm_rvv(
    int N,
    const float *input,
    const float *weight,
    float *output,
    float epsilon
);

/* ---- Test helpers ---- */

static int tests_run = 0;
static int tests_passed = 0;

#define ASSERT_NEAR(got, expect, tol, msg) do { \
    tests_run++; \
    float _g = (got), _e = (expect), _t = (tol); \
    float _d = (_g > _e) ? (_g - _e) : (_e - _g); \
    if (_d <= _t) { tests_passed++; } \
    else { \
        printf("FAIL: %s: got=%.8f expected=%.8f diff=%.8f tol=%.6f\n", \
               msg, _g, _e, _d, _t); \
    } \
} while(0)

/* ---- Scalar reference implementation ---- */

static void rmsnorm_ref(
    int N,
    const float *input,
    const float *weight,
    float *output,
    float epsilon
) {
    float sum_sq = 0.0f;
    for (int j = 0; j < N; j++) {
        sum_sq += input[j] * input[j];
    }
    float rms = sqrtf(sum_sq / (float)N + epsilon);
    float inv_rms = 1.0f / rms;
    for (int i = 0; i < N; i++) {
        output[i] = input[i] * inv_rms * weight[i];
    }
}

/* ---- Compare RVV output against reference ---- */

static void compare_rvv_ref(
    const char *label,
    int N,
    const float *input,
    const float *weight,
    float epsilon,
    float tol
) {
    float *out_ref = (float *)malloc(N * sizeof(float));
    float *out_rvv = (float *)malloc(N * sizeof(float));

    /* Clear output buffers */
    memset(out_ref, 0, N * sizeof(float));
    memset(out_rvv, 0, N * sizeof(float));

    /* Run reference */
    rmsnorm_ref(N, input, weight, out_ref, epsilon);

    /* Run RVV assembly kernel */
    rmsnorm_rvv(N, input, weight, out_rvv, epsilon);

    /* Compare element by element */
    for (int i = 0; i < N; i++) {
        char msg[64];
        snprintf(msg, sizeof(msg), "%s [%d]", label, i);
        ASSERT_NEAR(out_rvv[i], out_ref[i], tol, msg);
    }

    free(out_ref);
    free(out_rvv);
}

/* ---- Test cases ---- */

void test_known_values_n4(void) {
    printf("test_known_values_n4:\n");
    float input[]  = {1.0f, 2.0f, 3.0f, 4.0f};
    float weight[] = {1.0f, 1.0f, 1.0f, 1.0f};
    compare_rvv_ref("n4", 4, input, weight, 1e-6f, 1e-5f);
}

void test_known_values_n4_weighted(void) {
    printf("test_known_values_n4_weighted:\n");
    float input[]  = {1.0f, 2.0f, 3.0f, 4.0f};
    float weight[] = {0.5f, 2.0f, 0.1f, 1.0f};
    compare_rvv_ref("n4w", 4, input, weight, 1e-6f, 1e-5f);
}

void test_n1_edge(void) {
    printf("test_n1_edge:\n");
    float input[]  = {3.0f};
    float weight[] = {2.0f};
    compare_rvv_ref("n1", 1, input, weight, 1e-6f, 1e-5f);
}

void test_n17_odd(void) {
    printf("test_n17_odd:\n");
    float input[17], weight[17];
    for (int i = 0; i < 17; i++) {
        input[i]  = (float)(i + 1);
        weight[i] = 1.0f;
    }
    compare_rvv_ref("n17", 17, input, weight, 1e-6f, 1e-4f);
}

void test_all_ones(void) {
    printf("test_all_ones:\n");
    float input[8], weight[8];
    for (int i = 0; i < 8; i++) {
        input[i]  = 1.0f;
        weight[i] = 1.0f;
    }
    compare_rvv_ref("ones", 8, input, weight, 1e-6f, 1e-5f);
}

void test_all_zeros(void) {
    printf("test_all_zeros:\n");
    float input[4], weight[4];
    for (int i = 0; i < 4; i++) {
        input[i]  = 0.0f;
        weight[i] = 1.0f;
    }
    compare_rvv_ref("zeros", 4, input, weight, 1e-6f, 1e-6f);
}

int main(void) {
    printf("RVV-Forge RMSNorm RVV Integration Tests\n");
    printf("========================================\n\n");

    test_known_values_n4();
    test_known_values_n4_weighted();
    test_n1_edge();
    test_n17_odd();
    test_all_ones();
    test_all_zeros();

    printf("\n========================================\n");
    printf("%d/%d tests passed\n", tests_passed, tests_run);
    return (tests_passed == tests_run) ? 0 : 1;
}
