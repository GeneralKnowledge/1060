// ptq1_cpu_bench.c - PTQ1_0 x Q8_0 on the CPU: the PrismML fork's AVX2 vec_dot (copied verbatim from
// ggml/src/ggml-cpu/arch/x86/quants.c at prism-b12128-d7b2896, one call per row and column) vs ptq1_cpu.h (rows
// decoded once, several columns per decoded row). Checks bit-identity and reports GMAC/s and the time per token.
// Build: gcc -O3 -mavx2 -mfma -mf16c -fopenmp ptq1_cpu_bench.c -o ptq1_cpu_bench -lm
// Run:   ./ptq1_cpu_bench [threads] [ncols...]   (defaults: all cores, columns 1 4 16 64 256)
// Shapes: Bonsai-27B (Qwen3.5-27B) hidden 5120, FFN 17408: gate/up = 17408 rows x 5120, down = 5120 rows x 17408.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <omp.h>
#include "ptq1_cpu.h"

// ---------------- fork reference (verbatim AVX2 path, names prefixed) ----------------
static inline __m256i ref_mul_u8(__m256i x, __m256i c) {
    const __m256i lo = _mm256_and_si256(_mm256_mullo_epi16(x, c), _mm256_set1_epi16(0x00FF));
    const __m256i hi = _mm256_mullo_epi16(_mm256_and_si256(x, _mm256_set1_epi16((short) 0xFF00)), c);
    return _mm256_or_si256(lo, hi);
}
static inline __m256i ref_trit(__m256i v) {
    const __m256i vs = _mm256_xor_si256(v, _mm256_set1_epi8((char) 0x80));
    const __m256i m1 = _mm256_cmpgt_epi8(vs, _mm256_set1_epi8((char) (85 ^ 0x80)));
    const __m256i m2 = _mm256_cmpgt_epi8(vs, _mm256_set1_epi8((char) (170 ^ 0x80)));
    return _mm256_sub_epi8(_mm256_setzero_si256(), _mm256_add_epi8(m1, m2));
}
static inline __m256i ref_dot(__m256i t, __m256i y) {
    const __m256i s16 = _mm256_sub_epi16(_mm256_maddubs_epi16(t, y), _mm256_maddubs_epi16(_mm256_set1_epi8(1), y));
    return _mm256_madd_epi16(s16, _mm256_set1_epi16(1));
}
static void ref_vec_dot(int n, float * s, const void * vx, const void * vy) {
    const int nb = n / 128;
    const ptq1c_block * x = vx; const ptq1c_q8 * y = vy;
    const __m256i c0 = _mm256_setr_epi16( 1,  1,  1,  1,  1,  1,  1,  1,  3,  3,  3,  3,  3,  3,  3,  3);
    const __m256i c1 = _mm256_setr_epi16( 9,  9,  9,  9,  9,  9,  9,  9, 27, 27, 27, 27, 27, 27, 27, 27);
    const __m256i c2 = _mm256_setr_epi16(81, 81, 81, 81, 81, 81, 81, 81,  1,  1,  1,  1,  3,  3,  3,  3);
    const __m256i c3 = _mm256_setr_epi16( 9,  9,  9,  9, 27, 27, 27, 27, 81, 81, 81, 81,  1,  3,  9, 27);
    const __m256i sh2 = _mm256_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
                                         4, 5, 6, 7, 8, 9, 10, 11, 4, 5, 6, 7, 8, 9, 10, 11);
    const __m256i sh3 = _mm256_setr_epi8(4, 5, 6, 7, 8, 9, 10, 11, 4, 5, 6, 7, 8, 9, 10, 11,
                                         4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 12, 13, 12, 13, 12, 13);
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < nb; i++) {
        const uint8_t * xb = (const uint8_t *) &x[i];
        const __m128i a = _mm_loadu_si128((const __m128i *) xb);
        const __m128i b = _mm_loadu_si128((const __m128i *) (xb + 12));
        const __m256i aa = _mm256_broadcastsi128_si256(a);
        const __m256i ab = _mm256_shuffle_epi8(_mm256_inserti128_si256(_mm256_castsi128_si256(a), b, 1), sh2);
        const __m256i bb = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(b), sh3);
        const ptq1c_q8 * yb = &y[4*i];
        const float d0 = ptq1c_h2f(x[i].d);
        const __m256i p0 = ref_dot(ref_trit(ref_mul_u8(aa, c0)), _mm256_loadu_si256((const __m256i *) yb[0].qs));
        const __m256i p1 = ref_dot(ref_trit(ref_mul_u8(aa, c1)), _mm256_loadu_si256((const __m256i *) yb[1].qs));
        const __m256i p2 = ref_dot(ref_trit(ref_mul_u8(ab, c2)), _mm256_loadu_si256((const __m256i *) yb[2].qs));
        const __m256i p3 = ref_dot(ref_trit(ref_mul_u8(bb, c3)), _mm256_loadu_si256((const __m256i *) yb[3].qs));
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(d0*ptq1c_h2f(yb[0].d)), acc);
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(d0*ptq1c_h2f(yb[1].d)), acc);
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p2), _mm256_set1_ps(d0*ptq1c_h2f(yb[2].d)), acc);
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p3), _mm256_set1_ps(d0*ptq1c_h2f(yb[3].d)), acc);
    }
    *s = ptq1c_hsum(acc);
}

// ---------------- harness ----------------
static uint64_t rs = 88172645463325252ull;
static inline uint32_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (uint32_t) rs; }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

typedef struct { const char * name; int rows, k, per_layer; } shape_t;

int main(int argc, char ** argv) {
    int nth = argc > 1 ? atoi(argv[1]) : omp_get_max_threads();
    int cols[16] = {1, 4, 16, 64, 256}, ncols = 5;
    if (argc > 2) { ncols = 0; for (int i = 2; i < argc && ncols < 16; i++) cols[ncols++] = atoi(argv[i]); }
    omp_set_num_threads(nth);
    // per layer the FFN has gate + up (17408 x 5120) and down (5120 x 17408); time scaled to 64 layers below
    shape_t sh[] = {{"ffn_up/gate 17408x5120", 17408, 5120, 2}, {"ffn_down 5120x17408", 5120, 17408, 1}};
    int maxc = 0; for (int i = 0; i < ncols; i++) if (cols[i] > maxc) maxc = cols[i];
    printf("ptq1_cpu_bench: %d threads, AVX2 (fork vec_dot copied from prism-b12128-d7b2896)\n", nth);
    printf("%-24s %5s %10s %10s %8s %12s %12s %s\n", "shape", "cols", "fork ms", "new ms", "speedup", "fork GMAC/s", "new GMAC/s", "identical");
    int all_ok = 1;
    for (int si = 0; si < 2; si++) {
        const int R = sh[si].rows, K = sh[si].k, nb = K / 128, nq = K / 32;
        ptq1c_block * X = aligned_alloc(64, (size_t) R * nb * sizeof(ptq1c_block) + 64);
        for (size_t i = 0; i < (size_t) R * nb; i++) {
            for (int j = 0; j < 24; j++) X[i].qs[j] = rnd() % 243;
            for (int j = 0; j < 2; j++) X[i].qh[j] = rnd() % 81;
            X[i].d = _cvtss_sh(0.002f + (rnd() % 1000) * 1e-5f, 0);
        }
        ptq1c_q8 * Y = aligned_alloc(64, (size_t) maxc * nq * sizeof(ptq1c_q8) + 64);
        for (size_t i = 0; i < (size_t) maxc * nq; i++) {
            for (int j = 0; j < 32; j++) Y[i].qs[j] = (int8_t) ((int) (rnd() % 255) - 127);
            Y[i].d = _cvtss_sh(0.001f + (rnd() % 1000) * 1e-5f, 0);
        }
        float * D0 = malloc((size_t) maxc * R * sizeof(float)), * D1 = malloc((size_t) maxc * R * sizeof(float));
        const size_t xs = (size_t) nb * sizeof(ptq1c_block), ys = (size_t) nq * sizeof(ptq1c_q8);
        for (int ci = 0; ci < ncols; ci++) {
            const int N = cols[ci];
            double tf = 1e9, tn = 1e9;
            for (int rep = 0; rep < 3; rep++) {
                double t0 = now();
                #pragma omp parallel for schedule(static)
                for (int r = 0; r < R; r++)
                    for (int c = 0; c < N; c++) ref_vec_dot(K, &D0[(size_t) c * R + r], (const char *) X + r * xs, (const char *) Y + c * ys);
                double t1 = now();
                #pragma omp parallel
                {
                    int t = omp_get_thread_num(), n = omp_get_num_threads();
                    int64_t r0 = (int64_t) R * t / n, r1 = (int64_t) R * (t + 1) / n;
                    void * scr = malloc(ptq1c_scratch_bytes(K));
                    ptq1c_gemm(K, X, xs, r0, r1, Y, ys, N, D1, R, scr);
                    free(scr);
                }
                double t2 = now();
                if (t1 - t0 < tf) tf = t1 - t0;
                if (t2 - t1 < tn) tn = t2 - t1;
            }
            int ok = memcmp(D0, D1, (size_t) N * R * sizeof(float)) == 0;
            all_ok &= ok;
            const double mac = (double) R * K * N;
            printf("%-24s %5d %10.2f %10.2f %7.2fx %12.1f %12.1f %s\n", sh[si].name, N, tf * 1e3, tn * 1e3, tf / tn,
                   mac / tf * 1e-9, mac / tn * 1e-9, ok ? "yes" : "NO");
        }
        free(X); free(Y); free(D0); free(D1);
    }
    printf("RESULT: %s\n", all_ok ? "bit-identical on every shape" : "MISMATCH");
    return all_ok ? 0 : 1;
}
