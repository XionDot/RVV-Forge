/*
 * test_rope_rvv.c - Integration test for RoPE RVV assembly kernel
 *
 * Compares the RVV assembly kernel output against a scalar reference
 * implementation. Runs on RISC-V via QEMU or real hardware.
 *
 * Build (cross-compile):
 *   riscv64-linux-gnu-gcc -march=rv64gcv_zfh -mabi=lp64d -O2 -Iinclude \
 *       -c test/test_rope_rvv.c -o build/test_rope_rvv.o
 *   riscv64-linux-gnu-gcc -march=rv64gcv_zfh -mabi=lp64d \
 *       build/test_rope_rvv.o build/rope.o -o build/test_rope_rvv -lm -static
 *
 * Run via QEMU:
 *   qemu-riscv64 -cpu rv64,v=true,vlen=256,zfh=true ./build/test_rope_rvv
 *
 * RVV-Forge, MIT License
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

/* Declare the RVV assembly function */
extern void rope_rvv(
    int N,
    const float *input,
    const float *cos_tab,
    const float *sin_tab,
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

/* ---- Scalar reference implementation ---- */

static void rope_ref(
    int N,
    const float *input,
    const float *cos_tab,
    const float *sin_tab,
    float *output
) {
    int pairs = N / 2;
    for (int i = 0; i < pairs; i++) {
        float x_even = input[2 * i];
        float x_odd  = input[2 * i + 1];
        float c = cos_tab[i];
        float s = sin_tab[i];
        output[2 * i]     = x_even * c - x_odd * s;
        output[2 * i + 1] = x_even * s + x_odd * c;
    }
}

/* ---- Compare RVV output against reference ---- */

static void compare_rvv_ref(
    const char *label,
    int N,
    const float *input,
    const float *cos_tab,
    const float *sin_tab,
    float tol
) {
    float *out_ref = (float *)malloc(N * sizeof(float));
    float *out_rvv = (float *)malloc(N * sizeof(float));

    /* Clear output buffers */
    memset(out_ref, 0, N * sizeof(float));
    memset(out_rvv, 0, N * sizeof(float));

    /* Run reference */
    rope_ref(N, input, cos_tab, sin_tab, out_ref);

    /* Run RVV assembly kernel */
    rope_rvv(N, input, cos_tab, sin_tab, out_rvv);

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

void test_single_pair_n2(void) {
    printf("test_single_pair_n2:\n");
    float c = cosf((float)M_PI / 4.0f);
    float s = sinf((float)M_PI / 4.0f);
    float input[]   = {1.0f, 0.0f};
    float cos_tab[] = {c};
    float sin_tab[] = {s};
    compare_rvv_ref("n2", 2, input, cos_tab, sin_tab, 1e-6f);
}

void test_two_pairs_n4(void) {
    printf("test_two_pairs_n4:\n");
    float input[]   = {3.0f, 4.0f, 1.0f, -2.0f};
    float cos_tab[] = {0.5f, 0.0f};
    float sin_tab[] = {0.866025f, 1.0f};
    compare_rvv_ref("n4", 4, input, cos_tab, sin_tab, 1e-4f);
}

void test_identity_rotation_n8(void) {
    printf("test_identity_rotation_n8:\n");
    float input[8], cos_tab[4], sin_tab[4];
    for (int i = 0; i < 8; i++) input[i] = (float)(i + 1);
    for (int i = 0; i < 4; i++) { cos_tab[i] = 1.0f; sin_tab[i] = 0.0f; }
    compare_rvv_ref("identity", 8, input, cos_tab, sin_tab, 1e-6f);
}

void test_90deg_rotation_n8(void) {
    printf("test_90deg_rotation_n8:\n");
    float input[8], cos_tab[4], sin_tab[4];
    for (int i = 0; i < 8; i++) input[i] = (float)(i + 1);
    for (int i = 0; i < 4; i++) { cos_tab[i] = 0.0f; sin_tab[i] = 1.0f; }
    compare_rvv_ref("90deg", 8, input, cos_tab, sin_tab, 1e-6f);
}

void test_large_n64(void) {
    printf("test_large_n64:\n");
    int N = 64;
    int pairs = N / 2;
    float input[64], cos_tab[32], sin_tab[32];

    for (int i = 0; i < N; i++) input[i] = (float)(i + 1) * 0.1f;

    float base = 10000.0f;
    int pos = 7;
    for (int i = 0; i < pairs; i++) {
        float freq = 1.0f / powf(base, (float)(2 * i) / (float)N);
        float theta = (float)pos * freq;
        cos_tab[i] = cosf(theta);
        sin_tab[i] = sinf(theta);
    }

    compare_rvv_ref("n64", N, input, cos_tab, sin_tab, 1e-5f);
}

void test_180deg_rotation(void) {
    printf("test_180deg_rotation:\n");
    float input[]   = {5.0f, 3.0f};
    float cos_tab[] = {-1.0f};
    float sin_tab[] = {0.0f};
    compare_rvv_ref("180deg", 2, input, cos_tab, sin_tab, 1e-6f);
}

void test_large_n128(void) {
    printf("test_large_n128:\n");
    int N = 128;
    int pairs = N / 2;
    float *input   = (float *)malloc(N * sizeof(float));
    float *cos_tab = (float *)malloc(pairs * sizeof(float));
    float *sin_tab = (float *)malloc(pairs * sizeof(float));

    for (int i = 0; i < N; i++) input[i] = (float)(i + 1) * 0.05f;

    float base = 10000.0f;
    int pos = 42;
    for (int i = 0; i < pairs; i++) {
        float freq = 1.0f / powf(base, (float)(2 * i) / (float)N);
        float theta = (float)pos * freq;
        cos_tab[i] = cosf(theta);
        sin_tab[i] = sinf(theta);
    }

    compare_rvv_ref("n128", N, input, cos_tab, sin_tab, 1e-4f);

    free(input);
    free(cos_tab);
    free(sin_tab);
}

int main(void) {
    printf("RVV-Forge RoPE RVV Integration Tests\n");
    printf("=====================================\n\n");

    test_single_pair_n2();
    test_two_pairs_n4();
    test_identity_rotation_n8();
    test_90deg_rotation_n8();
    test_large_n64();
    test_180deg_rotation();
    test_large_n128();

    printf("\n=====================================\n");
    printf("%d/%d tests passed\n", tests_passed, tests_run);
    return (tests_passed == tests_run) ? 0 : 1;
}
