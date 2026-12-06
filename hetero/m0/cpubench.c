// M0 CPU + memory microbenchmarks for the heterogeneous inference programme.
//
//   membw   : read / write / copy / triad bandwidth over large arrays, per thread count
//   int8dot : AVX2 int8 dot-product throughput (vpmaddubsw + vpmaddwd + vpaddd),
//             the inner loop of llama.cpp's Q8/Q2_0/ternary CPU kernels, per thread count
//
// Build:  gcc -O3 -march=native -fopenmp -o cpubench cpubench.c
// Usage:  ./cpubench membw   <MiB per array> <threads,...> <reps>
//         ./cpubench int8dot <seconds per point> <threads,...>
// Output: one JSON object per line (so a partial run is still usable).
#define _GNU_SOURCE
#include <immintrin.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static int parse_threads(const char *s, int *out, int max) {
    int n = 0;
    char *dup = strdup(s), *tok = strtok(dup, ",");
    while (tok && n < max) { out[n++] = atoi(tok); tok = strtok(NULL, ","); }
    free(dup);
    return n;
}

static int cmp_d(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

// ---------------------------------------------------------------- membw
static volatile double sink;

static double k_read(const float *a, size_t n) {
    double total = 0;
#pragma omp parallel reduction(+ : total)
    {
        __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
#pragma omp for schedule(static)
        for (size_t i = 0; i < n; i += 32) {
            s0 = _mm256_add_ps(s0, _mm256_load_ps(a + i));
            s1 = _mm256_add_ps(s1, _mm256_load_ps(a + i + 8));
            s2 = _mm256_add_ps(s2, _mm256_load_ps(a + i + 16));
            s3 = _mm256_add_ps(s3, _mm256_load_ps(a + i + 24));
        }
        float t[8];
        _mm256_storeu_ps(t, _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
        for (int k = 0; k < 8; k++) total += t[k];
    }
    return total;
}

static void k_write(float *a, size_t n) {  // non-temporal: what a weight-staging memcpy can reach
    __m256 v = _mm256_set1_ps(1.0f);
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; i += 8) _mm256_stream_ps(a + i, v);
    _mm_sfence();
}

static void k_copy(float *c, const float *a, size_t n) {
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; i += 8) _mm256_stream_ps(c + i, _mm256_load_ps(a + i));
    _mm_sfence();
}

static void k_triad(float *a, const float *b, const float *c, size_t n) {
    __m256 s = _mm256_set1_ps(3.0f);
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; i += 8)
        _mm256_stream_ps(a + i, _mm256_fmadd_ps(s, _mm256_load_ps(c + i), _mm256_load_ps(b + i)));
    _mm_sfence();
}

static int run_membw(size_t mib, int *threads, int nt, int reps) {
    size_t n = mib * 1024 * 1024 / sizeof(float);
    n -= n % 64;
    float *a = aligned_alloc(64, n * sizeof(float));
    float *b = aligned_alloc(64, n * sizeof(float));
    float *c = aligned_alloc(64, n * sizeof(float));
    if (!a || !b || !c) { fprintf(stderr, "alloc failed\n"); return 1; }
    omp_set_num_threads(threads[0] > 0 ? threads[0] : 1);
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; i++) { a[i] = 1; b[i] = 2; c[i] = 3; }
    const char *names[4] = {"read", "write", "copy", "triad"};
    const double bytes_per[4] = {4, 4, 8, 12};
    double *t = malloc(sizeof(double) * reps);
    for (int ti = 0; ti < nt; ti++) {
        omp_set_num_threads(threads[ti]);
        for (int k = 0; k < 4; k++) {
            for (int r = 0; r < reps; r++) {
                double t0 = now();
                switch (k) {
                    case 0: sink = k_read(a, n); break;
                    case 1: k_write(a, n); break;
                    case 2: k_copy(c, a, n); break;
                    case 3: k_triad(a, b, c, n); break;
                }
                t[r] = now() - t0;
            }
            qsort(t, reps, sizeof(double), cmp_d);
            double gb = bytes_per[k] * n / 1e9;
            printf("{\"bench\":\"membw\",\"kernel\":\"%s\",\"threads\":%d,\"mib_per_array\":%zu,"
                   "\"best_gbs\":%.2f,\"median_gbs\":%.2f}\n",
                   names[k], threads[ti], mib, gb / t[0], gb / t[reps / 2]);
            fflush(stdout);
        }
    }
    free(t); free(a); free(b); free(c);
    return 0;
}

// ---------------------------------------------------------------- int8dot
// 8 independent accumulator chains so the loop is throughput-, not latency-bound.
// Counts 1 "op" = one int8 multiply + one add, i.e. 2 ops per byte pair, as GOPS.
static uint64_t dot_loop(uint64_t iters, int seed) {
    __m256i w = _mm256_set1_epi8((char)(seed | 1)), x = _mm256_set1_epi8(3), one = _mm256_set1_epi16(1);
    __m256i acc[8];
    for (int k = 0; k < 8; k++) acc[k] = _mm256_set1_epi32(k);
    for (uint64_t i = 0; i < iters; i++) {
        for (int k = 0; k < 8; k++) {
            __m256i p = _mm256_maddubs_epi16(w, x);
            acc[k] = _mm256_add_epi32(acc[k], _mm256_madd_epi16(p, one));
        }
        x = _mm256_add_epi8(x, one);  // keep the compiler honest
    }
    uint64_t s = 0;
    for (int k = 0; k < 8; k++) s += (uint64_t)_mm256_extract_epi32(acc[k], 0);
    return s;
}

static int run_int8dot(double seconds, int *threads, int nt) {
    for (int ti = 0; ti < nt; ti++) {
        int T = threads[ti];
        omp_set_num_threads(T);
        // calibrate on one thread
        uint64_t iters = 1 << 20;
        double t0 = now();
        sink = (double)dot_loop(iters, 1);
        double dt = now() - t0;
        iters = (uint64_t)(iters * seconds / (dt > 1e-6 ? dt : 1e-6));
        t0 = now();
        uint64_t s = 0;
#pragma omp parallel reduction(+ : s)
        { s += dot_loop(iters, omp_get_thread_num()); }
        dt = now() - t0;
        sink = (double)s;
        double ops = (double)iters * 8 /*chains*/ * 32 /*bytes*/ * 2 /*mul+add*/ * T;
        printf("{\"bench\":\"int8dot\",\"threads\":%d,\"seconds\":%.2f,\"gops\":%.1f}\n", T, dt, ops / dt / 1e9);
        fflush(stdout);
    }
    return 0;
}

int main(int argc, char **argv) {
    int threads[64];
    if (argc >= 5 && !strcmp(argv[1], "membw")) {
        int nt = parse_threads(argv[3], threads, 64);
        return run_membw((size_t)atol(argv[2]), threads, nt, atoi(argv[4]));
    }
    if (argc >= 4 && !strcmp(argv[1], "int8dot")) {
        int nt = parse_threads(argv[3], threads, 64);
        return run_int8dot(atof(argv[2]), threads, nt);
    }
    fprintf(stderr, "usage: %s membw <MiB> <threads,...> <reps> | int8dot <sec> <threads,...>\n", argv[0]);
    return 2;
}
