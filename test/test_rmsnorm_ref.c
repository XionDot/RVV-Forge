/*
 * test_rmsnorm_ref.c - Host-native reference test for RMSNorm
 *
 * This runs on any platform (macOS, Linux x86/ARM) to validate the
 * RMSNorm math independently of the RVV assembly.
 *
 * Build (native):
 *   cc -O2 -o test_rmsnorm_ref test/test_rmsnorm_ref.c -lm
 *
 * RVV-Forge, MIT License
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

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

/* ---- RMSNorm scalar reference (FP32) ---- */

/*
 * RMSNorm: output[i] = (input[i] / rms) * weight[i]
 * where rms = sqrt(mean(input[j]^2 for j in 0..N) + epsilon)
 */
static void rmsnorm_ref(
    int N,
    const float *input,
    const float *weight,
    float *output,
    float epsilon
) {
    /* Phase 1: sum of squares */
    float sum_sq = 0.0f;
    for (int j = 0; j < N; j++) {
        sum_sq += input[j] * input[j];
    }

    /* Phase 2: rms and inverse */
    float rms = sqrtf(sum_sq / (float)N + epsilon);
    float inv_rms = 1.0f / rms;

    /* Phase 3: normalize and scale */
    for (int i = 0; i < N; i++) {
        output[i] = input[i] * inv_rms * weight[i];
    }
}

/* ---- Test cases ---- */

void test_known_values_n4(void) {
    printf("test_known_values_n4:\n");

    /* N=4, hand-computed result */
    float input[]  = {1.0f, 2.0f, 3.0f, 4.0f};
    float weight[] = {1.0f, 1.0f, 1.0f, 1.0f};
    float output[4];
    float eps = 1e-6f;

    rmsnorm_ref(4, input, weight, output, eps);

    /*
     * sum_sq = 1 + 4 + 9 + 16 = 30
     * rms = sqrt(30/4 + 1e-6) = sqrt(7.500001) = 2.7386128...
     * inv_rms = 1/2.7386128 = 0.3651484...
     * output[0] = 1 * 0.3651484 = 0.3651484
     * output[1] = 2 * 0.3651484 = 0.7302967
     * output[2] = 3 * 0.3651484 = 1.0954451
     * output[3] = 4 * 0.3651484 = 1.4605935
     */
    float rms = sqrtf(30.0f / 4.0f + eps);
    float inv = 1.0f / rms;

    ASSERT_NEAR(output[0], 1.0f * inv, 1e-5, "n4 [0]");
    ASSERT_NEAR(output[1], 2.0f * inv, 1e-5, "n4 [1]");
    ASSERT_NEAR(output[2], 3.0f * inv, 1e-5, "n4 [2]");
    ASSERT_NEAR(output[3], 4.0f * inv, 1e-5, "n4 [3]");
}

void test_known_values_n4_weighted(void) {
    printf("test_known_values_n4_weighted:\n");

    /* N=4 with non-trivial weights */
    float input[]  = {1.0f, 2.0f, 3.0f, 4.0f};
    float weight[] = {0.5f, 2.0f, 0.1f, 1.0f};
    float output[4];
    float eps = 1e-6f;

    rmsnorm_ref(4, input, weight, output, eps);

    float rms = sqrtf(30.0f / 4.0f + eps);
    float inv = 1.0f / rms;

    ASSERT_NEAR(output[0], 1.0f * inv * 0.5f, 1e-5, "n4w [0]");
    ASSERT_NEAR(output[1], 2.0f * inv * 2.0f, 1e-5, "n4w [1]");
    ASSERT_NEAR(output[2], 3.0f * inv * 0.1f, 1e-5, "n4w [2]");
    ASSERT_NEAR(output[3], 4.0f * inv * 1.0f, 1e-5, "n4w [3]");
}

void test_n1_edge(void) {
    printf("test_n1_edge:\n");

    /* N=1: simplest case */
    float input[]  = {3.0f};
    float weight[] = {2.0f};
    float output[1];
    float eps = 1e-6f;

    rmsnorm_ref(1, input, weight, output, eps);

    /* sum_sq = 9, rms = sqrt(9/1 + 1e-6) = sqrt(9.000001) ~ 3.0 */
    float rms = sqrtf(9.0f + eps);
    float inv = 1.0f / rms;
    /* output = 3.0 * inv * 2.0 ~ 3.0 * (1/3) * 2 = 2.0 */
    ASSERT_NEAR(output[0], 3.0f * inv * 2.0f, 1e-5, "n1 [0]");
}

void test_n17_odd(void) {
    printf("test_n17_odd:\n");

    /* N=17: non-power-of-2, tests tail handling */
    float input[17], weight[17], output[17];
    float eps = 1e-6f;

    /* Fill with sequential values */
    for (int i = 0; i < 17; i++) {
        input[i]  = (float)(i + 1);  /* 1, 2, ..., 17 */
        weight[i] = 1.0f;
    }

    rmsnorm_ref(17, input, weight, output, eps);

    /* sum_sq = sum(i^2 for i=1..17) = 17*18*35/6 = 1785 */
    float sum_sq = 0.0f;
    for (int i = 0; i < 17; i++) sum_sq += input[i] * input[i];
    float rms = sqrtf(sum_sq / 17.0f + eps);
    float inv = 1.0f / rms;

    /* Spot-check a few elements */
    ASSERT_NEAR(output[0],  1.0f * inv, 1e-5, "n17 [0]");
    ASSERT_NEAR(output[8],  9.0f * inv, 1e-5, "n17 [8]");
    ASSERT_NEAR(output[16], 17.0f * inv, 1e-5, "n17 [16]");
}

void test_all_ones(void) {
    printf("test_all_ones:\n");

    /* All-ones input: rms should be ~1.0 */
    float input[8], weight[8], output[8];
    float eps = 1e-6f;

    for (int i = 0; i < 8; i++) {
        input[i]  = 1.0f;
        weight[i] = 1.0f;
    }

    rmsnorm_ref(8, input, weight, output, eps);

    /* sum_sq = 8, rms = sqrt(8/8 + eps) = sqrt(1 + eps) ~ 1.0 */
    /* output[i] ~ 1.0 / 1.0 * 1.0 = 1.0 */
    float rms = sqrtf(1.0f + eps);
    float inv = 1.0f / rms;
    for (int i = 0; i < 8; i++) {
        char msg[32];
        snprintf(msg, sizeof(msg), "ones [%d]", i);
        ASSERT_NEAR(output[i], inv, 1e-5, msg);
    }
}

void test_all_zeros(void) {
    printf("test_all_zeros:\n");

    /* All-zeros input: epsilon prevents division by zero */
    float input[4], weight[4], output[4];
    float eps = 1e-6f;

    for (int i = 0; i < 4; i++) {
        input[i]  = 0.0f;
        weight[i] = 1.0f;
    }

    rmsnorm_ref(4, input, weight, output, eps);

    /* sum_sq = 0, rms = sqrt(0 + eps) = sqrt(eps) ~ 0.001 */
    /* output[i] = 0 * inv_rms * 1.0 = 0.0 */
    for (int i = 0; i < 4; i++) {
        char msg[32];
        snprintf(msg, sizeof(msg), "zeros [%d]", i);
        ASSERT_NEAR(output[i], 0.0f, 1e-6, msg);
    }
}

int main(void) {
    printf("RVV-Forge RMSNorm Reference Tests\n");
    printf("==================================\n\n");

    test_known_values_n4();
    test_known_values_n4_weighted();
    test_n1_edge();
    test_n17_odd();
    test_all_ones();
    test_all_zeros();

    printf("\n==================================\n");
    printf("%d/%d tests passed\n", tests_passed, tests_run);
    return (tests_passed == tests_run) ? 0 : 1;
}
