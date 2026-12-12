// Kernel check + microbenchmark + memory-bandwidth probe (CPU track, experiment 1).
//   kbench check            bit-exactness of every SIMD kernel vs the scalar reference (random data)
//   kbench bw [threads]     read bandwidth (GB/s) over a 1 GiB buffer, 1..threads
//   kbench mv [threads]     mat-vec GB/s per format on the 1.7B shapes (decode, NC=1) and NC=4
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "kernels.h"

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static uint64_t rs = 88172645463325252ull;
static uint32_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (uint32_t)(rs >> 11); }
static float frnd(void) { return (rnd() % 2000001) / 1e6f - 1.f; }

static uint8_t *make_pq2(int rows, int cols, int allow3) {
    int nb = cols / 128; size_t rb = (size_t)nb * 34;
    uint8_t *w = malloc(rb * rows);
    for (int r = 0; r < rows; r++) for (int b = 0; b < nb; b++) {
        uint8_t *blk = w + r * rb + b * 34;
        uint16_t h = f32_to_f16(0.001f + (rnd() % 1000) * 1e-5f); memcpy(blk, &h, 2);
        for (int j = 0; j < 32; j++) {
            uint8_t by = 0;
            for (int s = 0; s < 4; s++) { int c = rnd() % (allow3 ? 4 : 3); by |= c << (2 * s); }
            blk[2 + j] = by;
        }
    }
    return w;
}

static uint8_t *pack(const uint8_t *pq2, int rows, int cols, int fmt, int *ntiles) {
    int nb = cols / 128, nt = (rows + 7) / 8; size_t tb = fmt == FMT_Q2T ? Q2T_TB : T1_TB;
    uint8_t *d = aligned_alloc(64, ((size_t)nt * nb * tb + 63) / 64 * 64);
    for (int t = 0; t < nt; t++) {
        if (fmt == FMT_Q2T) pack_q2t_tile(pq2, nb * 34, rows, t, nb, d + (size_t)t * nb * tb);
        else if (pack_t1_tile(pq2, nb * 34, rows, t, nb, d + (size_t)t * nb * tb)) { free(d); return NULL; }
    }
    *ntiles = nt; return d;
}

static int check(void) {
    int bad = 0;
    const int shapes[][2] = {{2048, 2048}, {1029, 6144}, {13, 256}};
    for (int si = 0; si < 3; si++) {
        int rows = shapes[si][0], cols = shapes[si][1], nb = cols / 128;
        for (int fmt = FMT_Q2T; fmt <= FMT_T1; fmt++) {
            uint8_t *pq2 = make_pq2(rows, cols, fmt == FMT_Q2T);
            int nt; uint8_t *W = pack(pq2, rows, cols, fmt, &nt);
            for (int nc = 1; nc <= 6; nc++) {
                QBlock *xa[8]; float *o[8]; const QBlock *xc[8];
                for (int c = 0; c < nc; c++) {
                    float *xf = malloc(cols * 4);
                    for (int i = 0; i < cols; i++) xf[i] = frnd() * (1 + (i % 7));
                    xa[c] = aligned_alloc(32, nb * sizeof(QBlock)); quantize_act(xf, cols, xa[c]); free(xf);
                    o[c] = malloc(nt * 8 * 4); xc[c] = xa[c];
                }
                // split tiles in two ranges to exercise t0/t1
                int mid = nt / 3;
                if (fmt == FMT_Q2T) { mv_q2t_any(W, nb, xc, nc, o, 0, mid); mv_q2t_any(W, nb, xc, nc, o, mid, nt); }
                else { mv_t1_any(W, nb, xc, nc, o, 0, mid); mv_t1_any(W, nb, xc, nc, o, mid, nt); }
                int mism = 0;
                for (int c = 0; c < nc; c++) for (int r = 0; r < rows; r++) {
                    float ref = ref_dot_pq2(pq2 + (size_t)r * nb * 34, nb, xa[c]);
                    if (memcmp(&ref, &o[c][r], 4)) { if (mism < 3) printf("  mismatch fmt %d nc %d row %d: %.9g vs %.9g\n", fmt, nc, r, ref, o[c][r]); mism++; }
                }
                printf("check %-3s %5dx%-5d nc=%d: %s\n", fmt == FMT_Q2T ? "Q2T" : "T1", rows, cols, nc, mism ? "FAIL" : "bit-exact");
                bad += mism != 0;
                for (int c = 0; c < nc; c++) { free(xa[c]); free(o[c]); }
            }
            free(W); free(pq2);
        }
    }
    printf(bad ? "CHECK FAIL\n" : "CHECK PASS\n");
    return bad != 0;
}

static void bw(int maxt) {
    size_t n = (1ull << 30) / 32;
    __m256i *buf = aligned_alloc(64, n * 32);
    memset(buf, 1, n * 32);
    for (int th = 1; th <= maxt; th++) {
        double best = 1e9; volatile int sink = 0;
        for (int rep = 0; rep < 3; rep++) {
            double t0 = now();
#pragma omp parallel num_threads(th)
            {
                __m256i acc = _mm256_setzero_si256();
#pragma omp for schedule(static)
                for (size_t i = 0; i < n; i++) acc = _mm256_xor_si256(acc, buf[i]);
                sink += _mm256_extract_epi32(acc, 0);
            }
            double dt = now() - t0; if (dt < best) best = dt;
        }
        printf("bw threads %d: %.1f GB/s\n", th, n * 32 / best / 1e9);
    }
    free(buf);
}

static void mvbench(int maxt) {
    // decode bytes of one 1.7B token: q 2048x2048, k,v 1024x2048, o 2048x2048, gate/up 6144x2048, down 2048x6144 (x28) + head 151669x2048
    const int shapes[][2] = {{6144, 2048}, {2048, 6144}, {2048, 2048}, {151669, 2048}};
    for (int fmt = FMT_Q2T; fmt <= FMT_T1; fmt++)
        for (int si = 0; si < 4; si++) {
            int rows = shapes[si][0], cols = shapes[si][1], nb = cols / 128;
            uint8_t *pq2 = make_pq2(rows, cols, 0);
            int nt; uint8_t *W = pack(pq2, rows, cols, fmt, &nt); free(pq2);
            size_t bytes = (size_t)nt * nb * (fmt == FMT_Q2T ? Q2T_TB : T1_TB);
            // replicate weights so the working set (>= 256 MB) is out of cache, like a real token
            int copies = (int)((256ull << 20) / bytes) + 1;
            uint8_t **Wc = malloc(copies * sizeof(*Wc));
            for (int i = 0; i < copies; i++) { Wc[i] = aligned_alloc(64, (bytes + 63) / 64 * 64); memcpy(Wc[i], W, bytes); }
            QBlock *xa[4]; float *o[4]; const QBlock *xc[4];
            for (int c = 0; c < 4; c++) {
                float *xf = malloc(cols * 4); for (int i = 0; i < cols; i++) xf[i] = frnd();
                xa[c] = aligned_alloc(32, nb * sizeof(QBlock)); quantize_act(xf, cols, xa[c]); free(xf);
                o[c] = malloc(nt * 32); xc[c] = xa[c];
            }
            for (int th = 1; th <= maxt; th++) {
                if (th != 1 && th != maxt && th != maxt / 2 && th != 4) continue;
                for (int nc = 1; nc <= 4; nc += 3) {
                    double best = 1e9;
                    for (int rep = 0; rep < 3; rep++) {
                        double t0 = now();
                        for (int i = 0; i < copies; i++) {
#pragma omp parallel num_threads(th)
                            {
                                int id = omp_get_thread_num(), n = omp_get_num_threads();
                                int a = (int)((long)nt * id / n), b = (int)((long)nt * (id + 1) / n);
                                if (fmt == FMT_Q2T) mv_q2t_any(Wc[i], nb, xc, nc, o, a, b);
                                else mv_t1_any(Wc[i], nb, xc, nc, o, a, b);
                            }
                        }
                        double dt = (now() - t0) / copies; if (dt < best) best = dt;
                    }
                    printf("mv %-3s %6dx%-5d threads %d nc %d: %8.1f us  %6.1f GB/s  %7.1f Gweights/s\n",
                           fmt == FMT_Q2T ? "Q2T" : "T1", rows, cols, th, nc, best * 1e6, bytes / best / 1e9,
                           (double)rows * cols * nc / best / 1e9);
                }
            }
            for (int i = 0; i < copies; i++) free(Wc[i]);
            free(Wc); free(W);
            for (int c = 0; c < 4; c++) { free(xa[c]); free(o[c]); }
        }
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: kbench check|bw [T]|mv [T]\n"); return 2; }
    int T = argc > 2 ? atoi(argv[2]) : omp_get_num_procs();
    if (!strcmp(argv[1], "check")) return check();
    if (!strcmp(argv[1], "bw")) { bw(T); return 0; }
    if (!strcmp(argv[1], "mv")) { mvbench(T); return 0; }
    return 2;
}
