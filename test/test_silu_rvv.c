/*
 * test_silu_rvv.c - Integration test for SiLU RVV assembly kernel
 *
 * Compares the RVV assembly kernel output against the exact SiLU
 * computed with math.h expf. Runs on RISC-V via QEMU or real hardware.
 *
 * Build (cross-compile):
 *   riscv64-linux-gnu-gcc -march=rv64gcv_zfh -mabi=lp64d -O2 -Iinclude \
 *       -c test/test_silu_rvv.c -o build/test_silu_rvv.o
 *   riscv64-linux-gnu-gcc -march=rv64gcv_zfh -mabi=lp64d \
 *       build/test_silu_rvv.o build/silu.o -o build/test_silu_rvv -lm -static
 *
 * Run via QEMU:
 *   qemu-riscv64 -cpu rv64,v=true,vlen=256,zfh=true ./build/test_silu_rvv
 *
 * RVV-Forge, MIT License
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

/* Declare the RVV assembly function */
extern void silu_rvv(
    int N,
    const float *input,
    float *output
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

/* ---- Exact SiLU reference ---- */

static float silu_exact(float x) {
    return x / (1.0f + expf(-x));
}

/* ---- Compare RVV output against exact reference ---- */

static void compare_rvv_ref(
    const char *label,
    int N,
    const float *input,
    float tol
) {
    float *out_rvv = (float *)malloc(N * sizeof(float));
    memset(out_rvv, 0, N * sizeof(float));

    /* Run RVV assembly kernel */
    silu_rvv(N, input, out_rvv);

    /* Compare element by element against exact silu */
    for (int i = 0; i < N; i++) {
        float expected = silu_exact(input[i]);
        char msg[64];
        snprintf(msg, sizeof(msg), "%s [%d] x=%.2f", label, i, input[i]);
        ASSERT_NEAR(out_rvv[i], expected, tol, msg);
    }

    free(out_rvv);
}

/* ---- Test cases ---- */

void test_silu_zero(void) {
    printf("test_silu_zero:\n");
    float input[] = {0.0f};
    compare_rvv_ref("zero", 1, input, 1e-6f);
}

void test_silu_positive(void) {
    printf("test_silu_positive:\n");
    float input[] = {1.0f, 2.0f, 3.0f, 4.0f};
    compare_rvv_ref("pos", 4, input, 0.08f);
}

void test_silu_negative(void) {
    printf("test_silu_negative:\n");
    float input[] = {-1.0f, -2.0f, -3.0f, -4.0f};
    compare_rvv_ref("neg", 4, input, 0.08f);
}

void test_silu_boundary(void) {
    printf("test_silu_boundary:\n");
    float input[] = {5.0f, -5.0f};
    compare_rvv_ref("boundary", 2, input, 0.08f);
}

void test_silu_saturated(void) {
    printf("test_silu_saturated:\n");
    float input[] = {10.0f, -10.0f, 8.0f, -8.0f};
    compare_rvv_ref("saturated", 4, input, 0.08f);
}

void test_silu_n1(void) {
    printf("test_silu_n1:\n");
    float input[] = {1.5f};
    compare_rvv_ref("n1", 1, input, 0.08f);
}

void test_silu_n17(void) {
    printf("test_silu_n17:\n");
    /* N=17: non-power-of-2, tests tail handling */
    float input[17];
    for (int i = 0; i < 17; i++) {
        input[i] = (float)(i - 8);  /* -8, -7, ..., 0, ..., 7, 8 */
    }
    compare_rvv_ref("n17", 17, input, 0.08f);
}

void test_silu_small_values(void) {
    printf("test_silu_small_values:\n");
    float input[] = {0.1f, -0.1f, 0.5f, -0.5f, 0.01f, -0.01f};
    compare_rvv_ref("small", 6, input, 0.08f);
}

int main(void) {
    printf("RVV-Forge SiLU RVV Integration Tests\n");
    printf("=====================================\n\n");

    test_silu_zero();
    test_silu_positive();
    test_silu_negative();
    test_silu_boundary();
    test_silu_saturated();
    test_silu_n1();
    test_silu_n17();
    test_silu_small_values();

    printf("\n=====================================\n");
    printf("%d/%d tests passed\n", tests_passed, tests_run);
    return (tests_passed == tests_run) ? 0 : 1;
}
