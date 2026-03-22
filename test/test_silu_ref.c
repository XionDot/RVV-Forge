/*
 * test_silu_ref.c - Host-native reference test for SiLU activation
 *
 * This runs on any platform (macOS, Linux x86/ARM) to validate the
 * SiLU polynomial approximation independently of the RVV assembly.
 *
 * Build (native):
 *   cc -O2 -o test_silu_ref test/test_silu_ref.c -lm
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

/* ---- Exact SiLU using math.h ---- */

/*
 * silu_exact(x) = x * sigmoid(x) = x / (1 + exp(-x))
 */
static float silu_exact(float x) {
    return x / (1.0f + expf(-x));
}

/* ---- Polynomial sigmoid approximation (7th-degree minimax, matches assembly) ---- */

/*
 * 7th-degree odd minimax polynomial approximation of sigmoid(x) on [-5, 5]:
 *   sigmoid(x) ~ 0.5 + c1*x + c3*x^3 + c5*x^5 + c7*x^7
 *              = 0.5 + x * (c1 + x^2 * (c3 + x^2 * (c5 + x^2 * c7)))
 *
 * Minimax-fitted coefficients (max error < 0.02 on [-5, 5]).
 * Clamped to [0, 1] for stability outside [-5, 5].
 */
static float sigmoid_poly(float x) {
    /* Clamp input to [-5, 5] before polynomial evaluation.
     * For |x| > 5, sigmoid saturates to 0 or 1. */
    float xc = x;
    if (xc < -5.0f) xc = -5.0f;
    if (xc >  5.0f) xc =  5.0f;

    float c1 = 0.2159198f;
    float c3 = -0.0082176f;
    float c5 = 0.0002079f;
    float c7 = -0.0000021f;

    float x_sq = xc * xc;
    float poly = c7;
    poly = c5 + x_sq * poly;       /* c5 + x^2 * c7 */
    poly = c3 + x_sq * poly;       /* c3 + x^2 * (c5 + x^2 * c7) */
    poly = c1 + x_sq * poly;       /* c1 + x^2 * (...) */
    poly = 0.5f + xc * poly;       /* 0.5 + x_clamped * (...) */

    /* Safety clamp for any residual overshoot */
    if (poly < 0.0f) poly = 0.0f;
    if (poly > 1.0f) poly = 1.0f;

    return poly;
}

/*
 * SiLU using the polynomial sigmoid approximation.
 */
static float silu_poly(float x) {
    /* sigmoid_poly clamps internally, but silu uses the original x */
    return x * sigmoid_poly(x);
}

/*
 * Vectorized-style reference: process an array with the polynomial approx.
 */
static void silu_ref_poly(int N, const float *input, float *output) {
    for (int i = 0; i < N; i++) {
        output[i] = silu_poly(input[i]);
    }
}

/* ---- Test cases ---- */

void test_silu_at_zero(void) {
    printf("test_silu_at_zero:\n");

    /* silu(0) = 0 * sigmoid(0) = 0 * 0.5 = 0 */
    float exact = silu_exact(0.0f);
    float approx = silu_poly(0.0f);
    ASSERT_NEAR(exact, 0.0f, 1e-7, "exact silu(0)");
    ASSERT_NEAR(approx, 0.0f, 1e-7, "approx silu(0)");
}

void test_silu_positive(void) {
    printf("test_silu_positive:\n");

    /* silu(1) = 1 / (1 + exp(-1)) ~ 0.7311 */
    float exact = silu_exact(1.0f);
    float approx = silu_poly(1.0f);
    ASSERT_NEAR(approx, exact, 0.08f, "silu(1)");

    /* silu(2) = 2 / (1 + exp(-2)) ~ 1.7616 */
    exact = silu_exact(2.0f);
    approx = silu_poly(2.0f);
    ASSERT_NEAR(approx, exact, 0.08f, "silu(2)");

    /* silu(3) */
    exact = silu_exact(3.0f);
    approx = silu_poly(3.0f);
    ASSERT_NEAR(approx, exact, 0.08f, "silu(3)");
}

void test_silu_negative(void) {
    printf("test_silu_negative:\n");

    /* silu(-1) = -1 / (1 + exp(1)) ~ -0.2689 */
    float exact = silu_exact(-1.0f);
    float approx = silu_poly(-1.0f);
    ASSERT_NEAR(approx, exact, 0.08f, "silu(-1)");

    /* silu(-2) */
    exact = silu_exact(-2.0f);
    approx = silu_poly(-2.0f);
    ASSERT_NEAR(approx, exact, 0.08f, "silu(-2)");

    /* silu(-3) */
    exact = silu_exact(-3.0f);
    approx = silu_poly(-3.0f);
    ASSERT_NEAR(approx, exact, 0.08f, "silu(-3)");
}

void test_silu_at_5(void) {
    printf("test_silu_at_5:\n");

    /* Near the clamping boundary */
    float exact = silu_exact(5.0f);
    float approx = silu_poly(5.0f);
    ASSERT_NEAR(approx, exact, 0.08f, "silu(5)");

    exact = silu_exact(-5.0f);
    approx = silu_poly(-5.0f);
    ASSERT_NEAR(approx, exact, 0.08f, "silu(-5)");
}

void test_silu_saturated(void) {
    printf("test_silu_saturated:\n");

    /* For large positive x, silu(x) ~ x (sigmoid ~ 1) */
    float exact = silu_exact(10.0f);
    float approx = silu_poly(10.0f);
    /* For x=10, sigmoid should clamp to 1, so silu(10) ~ 10 */
    ASSERT_NEAR(approx, exact, 0.08f, "silu(10)");

    /* For large negative x, silu(x) ~ 0 (sigmoid ~ 0) */
    exact = silu_exact(-10.0f);
    approx = silu_poly(-10.0f);
    /* For x=-10, sigmoid should clamp to 0, so silu(-10) ~ 0 */
    ASSERT_NEAR(approx, exact, 0.08f, "silu(-10)");
}

void test_silu_array_n17(void) {
    printf("test_silu_array_n17:\n");

    /* N=17: non-power-of-2, tests tail handling */
    float input[17], output_poly[17];
    for (int i = 0; i < 17; i++) {
        input[i] = (float)(i - 8);  /* -8, -7, ..., 0, ..., 7, 8 */
    }

    silu_ref_poly(17, input, output_poly);

    for (int i = 0; i < 17; i++) {
        float exact = silu_exact(input[i]);
        char msg[64];
        snprintf(msg, sizeof(msg), "n17 x=%.1f", input[i]);
        ASSERT_NEAR(output_poly[i], exact, 0.08f, msg);
    }
}

void test_sigmoid_poly_accuracy(void) {
    printf("test_sigmoid_poly_accuracy:\n");

    /* Check polynomial sigmoid against exact sigmoid at several points */
    float test_xs[] = {-4.0f, -3.0f, -2.0f, -1.0f, -0.5f,
                        0.0f, 0.5f, 1.0f, 2.0f, 3.0f, 4.0f};
    int n = sizeof(test_xs) / sizeof(test_xs[0]);

    for (int i = 0; i < n; i++) {
        float x = test_xs[i];
        float exact_sig = 1.0f / (1.0f + expf(-x));
        float approx_sig = sigmoid_poly(x);
        char msg[64];
        snprintf(msg, sizeof(msg), "sigmoid(%.1f)", x);
        ASSERT_NEAR(approx_sig, exact_sig, 0.08f, msg);
    }
}

int main(void) {
    printf("RVV-Forge SiLU Reference Tests\n");
    printf("==============================\n\n");

    test_silu_at_zero();
    test_silu_positive();
    test_silu_negative();
    test_silu_at_5();
    test_silu_saturated();
    test_silu_array_n17();
    test_sigmoid_poly_accuracy();

    printf("\n==============================\n");
    printf("%d/%d tests passed\n", tests_passed, tests_run);
    return (tests_passed == tests_run) ? 0 : 1;
}
