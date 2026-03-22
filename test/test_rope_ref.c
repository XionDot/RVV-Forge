/*
 * test_rope_ref.c - Host-native reference test for RoPE
 *
 * This runs on any platform (macOS, Linux x86/ARM) to validate the
 * RoPE math independently of the RVV assembly.
 *
 * Build (native):
 *   cc -O2 -o test_rope_ref test/test_rope_ref.c -lm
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

/* ---- RoPE scalar reference (FP32) ---- */

/*
 * RoPE: For each pair (x[2i], x[2i+1]):
 *   out[2i]   = x[2i] * cos[i] - x[2i+1] * sin[i]
 *   out[2i+1] = x[2i] * sin[i] + x[2i+1] * cos[i]
 *
 * cos_tab and sin_tab have N/2 elements each.
 */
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

/* ---- Test cases ---- */

void test_single_pair_n2(void) {
    printf("test_single_pair_n2:\n");

    /* N=2, single pair with known cos/sin values */
    /* cos(pi/4) = sin(pi/4) = sqrt(2)/2 ~ 0.7071068 */
    float c = cosf((float)M_PI / 4.0f);
    float s = sinf((float)M_PI / 4.0f);

    float input[]   = {1.0f, 0.0f};
    float cos_tab[] = {c};
    float sin_tab[] = {s};
    float output[2];

    rope_ref(2, input, cos_tab, sin_tab, output);

    /* out[0] = 1*cos - 0*sin = cos(pi/4) */
    /* out[1] = 1*sin + 0*cos = sin(pi/4) */
    ASSERT_NEAR(output[0], c, 1e-6, "n2 [0]");
    ASSERT_NEAR(output[1], s, 1e-6, "n2 [1]");
}

void test_two_pairs_n4(void) {
    printf("test_two_pairs_n4:\n");

    float input[]   = {3.0f, 4.0f, 1.0f, -2.0f};
    float cos_tab[] = {0.5f, 0.0f};
    float sin_tab[] = {0.866025f, 1.0f};  /* sin(60 deg), sin(90 deg) */
    float output[4];

    rope_ref(4, input, cos_tab, sin_tab, output);

    /* Pair 0: (3, 4) with cos=0.5, sin=0.866025 */
    /* out[0] = 3*0.5 - 4*0.866025 = 1.5 - 3.4641 = -1.9641 */
    /* out[1] = 3*0.866025 + 4*0.5 = 2.598075 + 2.0 = 4.598075 */
    ASSERT_NEAR(output[0], 3.0f*0.5f - 4.0f*0.866025f, 1e-4, "n4 [0]");
    ASSERT_NEAR(output[1], 3.0f*0.866025f + 4.0f*0.5f, 1e-4, "n4 [1]");

    /* Pair 1: (1, -2) with cos=0.0, sin=1.0 */
    /* out[2] = 1*0 - (-2)*1 = 2.0 */
    /* out[3] = 1*1 + (-2)*0 = 1.0 */
    ASSERT_NEAR(output[2], 2.0f, 1e-6, "n4 [2]");
    ASSERT_NEAR(output[3], 1.0f, 1e-6, "n4 [3]");
}

void test_identity_rotation_n8(void) {
    printf("test_identity_rotation_n8:\n");

    /* cos=1, sin=0: identity rotation, output should equal input */
    float input[8], cos_tab[4], sin_tab[4], output[8];

    for (int i = 0; i < 8; i++) input[i] = (float)(i + 1);
    for (int i = 0; i < 4; i++) { cos_tab[i] = 1.0f; sin_tab[i] = 0.0f; }

    rope_ref(8, input, cos_tab, sin_tab, output);

    for (int i = 0; i < 8; i++) {
        char msg[32];
        snprintf(msg, sizeof(msg), "identity [%d]", i);
        ASSERT_NEAR(output[i], input[i], 1e-6, msg);
    }
}

void test_90deg_rotation_n8(void) {
    printf("test_90deg_rotation_n8:\n");

    /* cos=0, sin=1: 90-degree rotation */
    /* out[2i]   = x[2i]*0 - x[2i+1]*1 = -x[2i+1] */
    /* out[2i+1] = x[2i]*1 + x[2i+1]*0 =  x[2i]   */
    float input[8], cos_tab[4], sin_tab[4], output[8];

    for (int i = 0; i < 8; i++) input[i] = (float)(i + 1);
    for (int i = 0; i < 4; i++) { cos_tab[i] = 0.0f; sin_tab[i] = 1.0f; }

    rope_ref(8, input, cos_tab, sin_tab, output);

    for (int i = 0; i < 4; i++) {
        char msg[32];

        /* Even output = -x_odd */
        snprintf(msg, sizeof(msg), "90deg even [%d]", 2*i);
        ASSERT_NEAR(output[2*i], -input[2*i+1], 1e-6, msg);

        /* Odd output = x_even */
        snprintf(msg, sizeof(msg), "90deg odd [%d]", 2*i+1);
        ASSERT_NEAR(output[2*i+1], input[2*i], 1e-6, msg);
    }
}

void test_large_n64(void) {
    printf("test_large_n64:\n");

    /* N=64, use precomputed cos/sin from position and frequencies */
    int N = 64;
    int pairs = N / 2;
    float input[64], cos_tab[32], sin_tab[32], output[64];

    /* Fill input with sequential values */
    for (int i = 0; i < N; i++) input[i] = (float)(i + 1) * 0.1f;

    /* Precompute cos/sin tables as in real LLaMA usage */
    float base = 10000.0f;
    int pos = 7;  /* arbitrary position */
    for (int i = 0; i < pairs; i++) {
        float freq = 1.0f / powf(base, (float)(2 * i) / (float)N);
        float theta = (float)pos * freq;
        cos_tab[i] = cosf(theta);
        sin_tab[i] = sinf(theta);
    }

    rope_ref(N, input, cos_tab, sin_tab, output);

    /* Verify against inline computation */
    for (int i = 0; i < pairs; i++) {
        float x_e = input[2*i];
        float x_o = input[2*i+1];
        float c = cos_tab[i];
        float s = sin_tab[i];
        float exp_even = x_e * c - x_o * s;
        float exp_odd  = x_e * s + x_o * c;

        char msg[32];
        snprintf(msg, sizeof(msg), "n64 [%d]", 2*i);
        ASSERT_NEAR(output[2*i], exp_even, 1e-5, msg);
        snprintf(msg, sizeof(msg), "n64 [%d]", 2*i+1);
        ASSERT_NEAR(output[2*i+1], exp_odd, 1e-5, msg);
    }
}

void test_180deg_rotation(void) {
    printf("test_180deg_rotation:\n");

    /* cos=-1, sin=0: 180-degree rotation (negate both elements) */
    float input[]   = {5.0f, 3.0f};
    float cos_tab[] = {-1.0f};
    float sin_tab[] = {0.0f};
    float output[2];

    rope_ref(2, input, cos_tab, sin_tab, output);

    /* out[0] = 5*(-1) - 3*0 = -5 */
    /* out[1] = 5*0 + 3*(-1) = -3 */
    ASSERT_NEAR(output[0], -5.0f, 1e-6, "180deg [0]");
    ASSERT_NEAR(output[1], -3.0f, 1e-6, "180deg [1]");
}

int main(void) {
    printf("RVV-Forge RoPE Reference Tests\n");
    printf("==============================\n\n");

    test_single_pair_n2();
    test_two_pairs_n4();
    test_identity_rotation_n8();
    test_90deg_rotation_n8();
    test_large_n64();
    test_180deg_rotation();

    printf("\n==============================\n");
    printf("%d/%d tests passed\n", tests_passed, tests_run);
    return (tests_passed == tests_run) ? 0 : 1;
}
