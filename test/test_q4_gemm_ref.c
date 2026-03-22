/*
 * test_q4_gemm_ref.c - Host-native reference test for Q4_0 GEMM logic
 *
 * This runs on any platform (macOS, Linux x86/ARM) to validate the
 * Q4_0 dequantization math independently of the RVV assembly.
 * Use this to confirm the reference implementation is correct before
 * comparing against the assembly kernel via QEMU.
 *
 * Build (native):
 *   cc -O2 -o test_q4_gemm_ref test/test_q4_gemm_ref.c -lm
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
        printf("FAIL: %s: got=%.6f expected=%.6f diff=%.6f tol=%.6f\n", \
               msg, _g, _e, _d, _t); \
    } \
} while(0)

/* ---- Q4_0 dequant reference (float, no FP16 needed) ---- */

/*
 * Dequantize a single Q4_0 packed byte into two float weights.
 * Packed format: low nibble = w0, high nibble = w1
 * Dequant: (nibble - 8) * scale
 */
static void dequant_q4_0_byte(uint8_t packed, float scale, float *w0, float *w1) {
    int lo = (packed & 0x0F) - 8;  /* -8 .. +7 */
    int hi = (packed >> 4)   - 8;  /* -8 .. +7 */
    *w0 = (float)lo * scale;
    *w1 = (float)hi * scale;
}

/*
 * Reference Q4_0 GEMM: C[M x N] = A[M x K] * dequant(B[K x N])
 * A is row-major float[M][K]
 * B_packed is [K/2][N] bytes
 * scales is float[N]
 * C is row-major float[M][N]
 */
static void ref_q4_gemm_f32(
    int M, int N, int K,
    const float *A,
    const uint8_t *B_packed,
    const float *scales,
    float *C
) {
    memset(C, 0, (size_t)M * N * sizeof(float));

    for (int m = 0; m < M; m++) {
        for (int n = 0; n < N; n++) {
            float acc = 0.0f;
            for (int kp = 0; kp < K / 2; kp++) {
                uint8_t packed = B_packed[kp * N + n];
                float w0, w1;
                dequant_q4_0_byte(packed, scales[n], &w0, &w1);
                acc += A[m * K + kp * 2]     * w0;
                acc += A[m * K + kp * 2 + 1] * w1;
            }
            C[m * N + n] = acc;
        }
    }
}

/* ---- Test cases ---- */

void test_dequant_basic(void) {
    printf("test_dequant_basic:\n");

    float w0, w1;

    /* packed = 0x00: lo=0, hi=0 -> (0-8)*s=-8s, (0-8)*s=-8s */
    dequant_q4_0_byte(0x00, 1.0f, &w0, &w1);
    ASSERT_NEAR(w0, -8.0f, 1e-6, "0x00 lo");
    ASSERT_NEAR(w1, -8.0f, 1e-6, "0x00 hi");

    /* packed = 0xFF: lo=15, hi=15 -> (15-8)*s=7s, (15-8)*s=7s */
    dequant_q4_0_byte(0xFF, 1.0f, &w0, &w1);
    ASSERT_NEAR(w0, 7.0f, 1e-6, "0xFF lo");
    ASSERT_NEAR(w1, 7.0f, 1e-6, "0xFF hi");

    /* packed = 0x80: lo=0, hi=8 -> -8s, 0s */
    dequant_q4_0_byte(0x80, 2.0f, &w0, &w1);
    ASSERT_NEAR(w0, -16.0f, 1e-6, "0x80 lo scale=2");
    ASSERT_NEAR(w1,   0.0f, 1e-6, "0x80 hi scale=2");

    /* packed = 0x8F: lo=15, hi=8 -> 7*0.5=3.5, 0*0.5=0 */
    dequant_q4_0_byte(0x8F, 0.5f, &w0, &w1);
    ASSERT_NEAR(w0, 3.5f, 1e-6, "0x8F lo scale=0.5");
    ASSERT_NEAR(w1, 0.0f, 1e-6, "0x8F hi scale=0.5");
}

void test_gemm_1x1x2(void) {
    printf("test_gemm_1x1x2:\n");

    /* M=1, N=1, K=2: simplest case, one packed byte */
    float A[] = {2.0f, 3.0f};
    uint8_t B[] = {0x9A};  /* lo=0xA=10, hi=0x9=9 -> w0=(10-8)*s=2s, w1=(9-8)*s=1s */
    float scales[] = {0.5f};
    float C[1] = {0};

    ref_q4_gemm_f32(1, 1, 2, A, B, scales, C);
    /* C = A[0]*w0 + A[1]*w1 = 2*(2*0.5) + 3*(1*0.5) = 2*1 + 3*0.5 = 2 + 1.5 = 3.5 */
    ASSERT_NEAR(C[0], 3.5f, 1e-6, "1x1x2 result");
}

void test_gemm_2x2x4(void) {
    printf("test_gemm_2x2x4:\n");

    /* M=2, N=2, K=4: two rows, two columns, two k-pairs */
    float A[] = {
        1.0f, 1.0f, 1.0f, 1.0f,   /* row 0 */
        2.0f, 2.0f, 2.0f, 2.0f    /* row 1 */
    };
    /* B_packed[K/2][N] = [2][2], all bytes = 0x88 -> lo=8, hi=8 -> w=(8-8)*s=0 */
    /* With all-zero weights, output should be zero */
    uint8_t B_zero[] = {0x88, 0x88, 0x88, 0x88};
    float scales[] = {1.0f, 1.0f};
    float C[4] = {0};

    ref_q4_gemm_f32(2, 2, 4, A, B_zero, scales, C);
    ASSERT_NEAR(C[0], 0.0f, 1e-6, "2x2x4 zero [0,0]");
    ASSERT_NEAR(C[1], 0.0f, 1e-6, "2x2x4 zero [0,1]");
    ASSERT_NEAR(C[2], 0.0f, 1e-6, "2x2x4 zero [1,0]");
    ASSERT_NEAR(C[3], 0.0f, 1e-6, "2x2x4 zero [1,1]");

    /* Now with non-trivial weights: all bytes = 0x9A -> lo=10-8=2, hi=9-8=1 */
    uint8_t B_nz[] = {0x9A, 0x9A, 0x9A, 0x9A};
    /* scales = {1.0, 0.5} */
    float scales2[] = {1.0f, 0.5f};

    ref_q4_gemm_f32(2, 2, 4, A, B_nz, scales2, C);
    /* Row 0: all A=1.0
     *   col 0 (scale=1.0): sum over 2 k-pairs of (1*2*1 + 1*1*1) = 2*(2+1) = 6
     *   col 1 (scale=0.5): sum over 2 k-pairs of (1*2*0.5 + 1*1*0.5) = 2*(1+0.5) = 3
     * Row 1: all A=2.0
     *   col 0: 2*(2*2*1 + 2*1*1) = 2*(4+2) = 12
     *   col 1: 2*(2*2*0.5 + 2*1*0.5) = 2*(2+1) = 6
     */
    ASSERT_NEAR(C[0],  6.0f, 1e-5, "2x2x4 nz [0,0]");
    ASSERT_NEAR(C[1],  3.0f, 1e-5, "2x2x4 nz [0,1]");
    ASSERT_NEAR(C[2], 12.0f, 1e-5, "2x2x4 nz [1,0]");
    ASSERT_NEAR(C[3],  6.0f, 1e-5, "2x2x4 nz [1,1]");
}

void test_gemm_tail_handling(void) {
    printf("test_gemm_tail_handling:\n");

    /* M=1, N=3, K=2: N=3 is odd, tests that vectorized code handles tails */
    float A[] = {1.0f, 1.0f};
    /* B_packed[1][3] = 3 bytes */
    uint8_t B[] = {0x9A, 0x9A, 0x9A};  /* all same: lo=2, hi=1 after -8 */
    float scales[] = {1.0f, 2.0f, 0.25f};
    float C[3] = {0};

    ref_q4_gemm_f32(1, 3, 2, A, B, scales, C);
    /* col 0: (1*2*1 + 1*1*1) = 3.0
     * col 1: (1*2*2 + 1*1*2) = 6.0
     * col 2: (1*2*0.25 + 1*1*0.25) = 0.75
     */
    ASSERT_NEAR(C[0], 3.0f,  1e-6, "tail N=3 col0");
    ASSERT_NEAR(C[1], 6.0f,  1e-6, "tail N=3 col1");
    ASSERT_NEAR(C[2], 0.75f, 1e-6, "tail N=3 col2");
}

int main(void) {
    printf("RVV-Forge Q4_0 GEMM Reference Tests\n");
    printf("====================================\n\n");

    test_dequant_basic();
    test_gemm_1x1x2();
    test_gemm_2x2x4();
    test_gemm_tail_handling();

    printf("\n====================================\n");
    printf("%d/%d tests passed\n", tests_passed, tests_run);
    return (tests_passed == tests_run) ? 0 : 1;
}
