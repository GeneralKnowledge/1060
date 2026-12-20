// SPDX-License-Identifier: GPL-3.0-or-later (written from Stockfish 18; see LICENSING.md)
// selfplay.c - R3: many concurrent self-play games whose positions are evaluated together in batches.
// Each step, every game generates its legal moves (chess_mini.h), the child positions of all games go
// to the evaluator as one batch, and each game plays the child with the best Stockfish-18-small-net
// score (10% seeded random moves for variety). It is the complete workload: move generation, feature
// building, upload, evaluation, readback and move choice are all inside the timed loop.
//
// Backends (same driver, same seeds):
//   CPU  gcc -O3 -march=native -pthread -o selfplay_cpu selfplay.c -lm
//        evaluation on T threads (portable integer code; Stockfish's own incremental eval is faster,
//        so the report also carries the 987 ns/eval Stockfish reference)
//   GPU  gcc -O2 -DSP_GPU -I$LLMASM/pascal -pthread -o selfplay_gpu selfplay.c -lm
//        k_nnue_eval through the Bonsai engine's no-CUDA driver layer (nvp.h); COHORTS=2 splits the games
//        in two halves so the CPU generates one half's moves while the GPU evaluates the other.
// Correctness: the game records (every move of every game) must hash identically on both backends,
// which needs every evaluation to be bit-identical; SP_VERIFY=k re-evaluates every k-th GPU batch on
// the CPU (outside the timing) and counts mismatches.
//
//   ./selfplay_{cpu,gpu} weights.gnue [nnue_kernels.cubin] -- games...
//   env: STEPS, SEED, THREADS (CPU eval threads), GEN_THREADS (move generation threads, default THREADS),
//        COHORTS, SP_VERIFY
// Prints one JSON object per game count. `--check inputs.bin expected.bin` tests the CPU evaluator.
#ifdef SP_GPU
#ifndef NVP_HEADER
#define NVP_HEADER "nvp.h"
#endif
#include NVP_HEADER
#ifndef NVP_QMD_SLOT
#define NVP_QMD_SLOT 768u
#endif
#else
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
typedef uint64_t u64; typedef uint32_t u32;
static double now_s(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
#endif
#include <pthread.h>
#define NNUE_HOST
#include "nnue_body.h"
#include "nnue_io.h"
#include "chess_mini.h"

// ---------------------------------------------------------------- CPU evaluation (integer, = kernel)
static gnue_t G;
static void cpu_eval1(const int *rec, int *out) {
    const int stm = rec[64], bk = rec[65];
    int aw[NNUE_L1], ab[NNUE_L1], x[NNUE_L1];
    for (int j = 0; j < NNUE_L1; j++) aw[j] = ab[j] = 2 * G.ftb[j];
    int pw = 0, pb = 0;
    for (int k = 0; k < NNUE_MAXF; k++) {
        const int fw = rec[k], fb = rec[NNUE_MAXF + k];
        if (fw >= 0) { const short *r = G.ft + (size_t)fw * NNUE_L1; for (int j = 0; j < NNUE_L1; j++) aw[j] += 2 * r[j];
                       pw += G.psqt[fw * NNUE_STACKS + bk]; }
        if (fb >= 0) { const short *r = G.ft + (size_t)fb * NNUE_L1; for (int j = 0; j < NNUE_L1; j++) ab[j] += 2 * r[j];
                       pb += G.psqt[fb * NNUE_STACKS + bk]; }
    }
    const int *us = stm ? aw : ab, *th = stm ? ab : aw;
    for (int j = 0; j < NNUE_H; j++) {
        x[j] = nnue_clamp(us[j], 0, 254) * nnue_clamp(us[j + NNUE_H], 0, 254) / 512;
        x[NNUE_H + j] = nnue_clamp(th[j], 0, 254) * nnue_clamp(th[j + NNUE_H], 0, 254) / 512;
    }
    int o[16], h[32], h1[32];
    for (int i = 0; i < 16; i++) {
        const signed char *w = G.w0 + (bk * 16 + i) * NNUE_L1;
        int acc = G.b0[bk * 16 + i];
        for (int j = 0; j < NNUE_L1; j++) acc += w[j] * x[j];
        o[i] = acc;
    }
    for (int i = 0; i < 15; i++) {
        long long q = ((long long)o[i] * o[i]) >> 19;
        h[i] = q > 127 ? 127 : (int)q;
        h[15 + i] = nnue_clamp(o[i] >> 6, 0, 127);
    }
    h[30] = h[31] = 0;
    for (int i = 0; i < 32; i++) {
        const signed char *w = G.w1 + (bk * 32 + i) * 32;
        int acc = G.b1[bk * 32 + i];
        for (int k = 0; k < 32; k++) acc += w[k] * h[k];
        h1[i] = nnue_clamp(acc >> 6, 0, 127);
    }
    int acc = G.b2[bk];
    for (int k = 0; k < 32; k++) acc += G.w2[bk * 32 + k] * h1[k];
    long long fwd = (long long)o[15] * (600 * 16) / (127 * 64);
    const int pus = stm ? pw : pb, pthem = stm ? pb : pw;
    out[0] = ((pus - pthem) / 2) / 16;
    out[1] = (int)((acc + fwd) / 16);
}

typedef struct { const int *rec; int *out; int lo, hi; } cpu_job;
static void *cpu_worker(void *a) {
    cpu_job *j = a;
    for (int i = j->lo; i < j->hi; i++) cpu_eval1(j->rec + (size_t)i * NNUE_REC, j->out + 2 * i);
    return 0;
}
static void cpu_eval(const int *rec, int *out, int n, int threads) {
    if (threads <= 1 || n < 64) { for (int i = 0; i < n; i++) cpu_eval1(rec + (size_t)i * NNUE_REC, out + 2 * i); return; }
    pthread_t t[64]; cpu_job j[64];
    if (threads > 64) threads = 64;
    for (int k = 0; k < threads; k++) {
        j[k] = (cpu_job){rec, out, (int)((long long)n * k / threads), (int)((long long)n * (k + 1) / threads)};
        pthread_create(&t[k], 0, cpu_worker, &j[k]);
    }
    for (int k = 0; k < threads; k++) pthread_join(t[k], 0);
}

// ---------------------------------------------------------------- GPU evaluation
#ifdef SP_GPU
static module_t M; static qpool_t QP; static pb_t PB; static u32 *PBMEM;
static volatile u32 *SEM; static u64 SEM_VA; static u32 SEQ, PB_START;
static kern_t *KE; static u64 A[9];
static void gpu_init(const char *cubin) {
    g_verbose = 0;
    nvp_init(0);
    mod_load(&M, cubin, nvp_vram_mapped);
    u64 lmem = nvp_vram(NVP_LMEM_BYTES);
    PBMEM = nvp_vram_mapped(2u << 20); pb_init(&PB, PBMEM, (u64)(uintptr_t)PBMEM, (2u << 20) / 4);
    QP.mem = nvp_vram_mapped(4u << 20); QP.va = (u64)(uintptr_t)QP.mem; QP.cap = 4u << 20; QP.used = 0;
    SEM = nvp_sys(4096); SEM_VA = (u64)(uintptr_t)SEM; *SEM = 0;
    nvp_compute_init(&PB, lmem, NVP_LMEM_BYTES, M.code_va);
    pb_sem_release(&PB, SEM_VA, ++SEQ); nvp_submit(&PB, 0, PB.n); nvp_wait(SEM, SEQ, 5.0, "init"); PB.n = 0;
    KE = mod_get(&M, "k_nnue_eval");
    u8 *wv = nvp_vram_mapped((G.blob_size + 4095) & ~4095ull);
    memcpy(wv, G.blob, G.blob_size); wmb();
    for (int i = 0; i < 9; i++) A[i] = (u64)(uintptr_t)wv + G.off[i];
}
// submit one batch (inputs already in VRAM at in_va, outputs to out_va); returns its semaphore value
static u32 gpu_submit(u64 in_va, u64 out_va, int n) {
    params_t p = {0};
    for (int i = 0; i < 9; i++) P_u64(&p, A[i]);
    P_u64(&p, in_va); P_u64(&p, out_va); P_u32(&p, (u32)n);
    nvp_launch(&PB, &QP, &M, KE, (u32)n, 1, NNUE_THREADS, 0, p.b, p.n);
    pb_sem_release(&PB, SEM_VA, ++SEQ);
    nvp_submit(&PB, PB_START, PB.n); PB_START = PB.n;
    if (QP.used + NVP_QMD_SLOT > QP.cap) QP.used = 0;
    return SEQ;
}
static void gpu_drain_reset(void) { nvp_wait(SEM, SEQ, 10.0, "drain"); PB.n = 0; PB_START = 0; }
#include <immintrin.h>
__attribute__((target("sse4.1")))
static void copy_vec16(void *dst, const volatile void *src, size_t n) {
    __m128i *d = dst; const __m128i *sp = (const __m128i *)src;
    // the empty asm keeps gcc from turning this loop back into a memcpy call (-O3 loop idiom recognition)
    for (size_t i = 0; i < n / 16; i++) { _mm_storeu_si128(d + i, _mm_load_si128(sp + i)); __asm__ volatile("" ::: "memory"); }
}
#endif

// ---------------------------------------------------------------- games
typedef struct { cm_board b; int nm, done; cm_move mv[256]; int row0; u64 rng; } game_t;
static inline u64 xs(u64 *s) { u64 x = *s; x ^= x << 13; x ^= x >> 7; x ^= x << 17; return *s = x; }

static void new_game(game_t *g) {
    for (;;) {
        cm_startpos(&g->b);
        const int plies = 4 + (int)(xs(&g->rng) % 5);
        int ok = 1;
        for (int i = 0; i < plies; i++) {
            cm_move m[256]; const int n = cm_legal(&g->b, m);
            if (!n) { ok = 0; break; }
            cm_board o; cm_make(&g->b, m[xs(&g->rng) % n], &o); g->b = o;
        }
        if (ok) return;
    }
}
static int game_over(const game_t *g) {
    return g->nm == 0 || g->b.ply >= 200 || g->b.halfmove >= 100 || g->b.npieces <= 2;
}

typedef struct {
    double gen, h2d, eval, d2h, pick, total; long long positions, moves, games_done; u64 hash;
    long long verify_batches, verify_mismatches;
} stats_t;

static inline u64 fnv(u64 h, u64 v) { for (int i = 0; i < 8; i++) { h ^= (v >> (8 * i)) & 255; h *= 1099511628211ull; } return h; }

// generate the children of games [g0, g1) into rec (rows from 0); returns row count. GEN_THREADS threads:
// phase 1 legal moves (+ restart finished games), serial prefix sum and hash fold, phase 2 features.
static int GEN_THREADS = 1;
typedef struct { game_t *gm; int lo, hi, phase; int *rec; } gen_job;
static void *gen_worker(void *v) {
    gen_job *j = v;
    for (int i = j->lo; i < j->hi; i++) {
        game_t *g = &j->gm[i];
        if (j->phase == 1) {
            g->nm = cm_legal(&g->b, g->mv);
            g->done = game_over(g);
            if (g->done) { new_game(g); g->nm = cm_legal(&g->b, g->mv); }
        } else {
            for (int k = 0; k < g->nm; k++) {
                cm_board o; cm_make(&g->b, g->mv[k], &o);
                cm_features(&o, j->rec + (size_t)(g->row0 + k) * NNUE_REC);
            }
        }
    }
    return 0;
}
static void gen_run(game_t *gm, int g0, int g1, int phase, int *rec) {
    int T = GEN_THREADS; if (g1 - g0 < 8 * T) T = 1;
    if (T == 1) { gen_job j = {gm, g0, g1, phase, rec}; gen_worker(&j); return; }
    pthread_t t[64]; gen_job j[64]; if (T > 64) T = 64;
    for (int k = 0; k < T; k++) { j[k] = (gen_job){gm, g0 + (g1 - g0) * k / T, g0 + (g1 - g0) * (k + 1) / T, phase, rec};
                                  pthread_create(&t[k], 0, gen_worker, &j[k]); }
    for (int k = 0; k < T; k++) pthread_join(t[k], 0);
}
static int gen_children(game_t *gm, int g0, int g1, int *rec, stats_t *st) {
    gen_run(gm, g0, g1, 1, rec);
    int rows = 0;
    for (int i = g0; i < g1; i++) {
        if (gm[i].done) { st->games_done++; st->hash = fnv(st->hash, 0xfeedull + (u64)i); }
        gm[i].row0 = rows; rows += gm[i].nm;
    }
    gen_run(gm, g0, g1, 2, rec);
    return rows;
}
static void pick_moves(game_t *gm, int g0, int g1, const int *out, stats_t *st) {
    for (int i = g0; i < g1; i++) {
        game_t *g = &gm[i];
        int best = 0;
        if (xs(&g->rng) % 10 == 0) best = (int)(xs(&g->rng) % g->nm);
        else {
            int bs = 0;
            for (int k = 0; k < g->nm; k++) {
                const int *o = out + 2 * (g->row0 + k);
                const int sc = -((125 * o[0] + 131 * o[1]) / 128);       // child is from the opponent's view
                if (k == 0 || sc > bs) { bs = sc; best = k; }
            }
        }
        const cm_move m = g->mv[best];
        st->hash = fnv(st->hash, ((u64)i << 32) | ((u64)m.from << 16) | ((u64)m.to << 8) | m.promo);
        cm_board o; cm_make(&g->b, m, &o); g->b = o;
        st->moves++;
    }
}

static int cmp_d(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }

int main(int argc, char **argv) {
    int a = 1;
    if (argc < 3) { fprintf(stderr, "usage: %s weights.gnue [cubin] -- games...\n", argv[0]); return 2; }
    gnue_load(&G, argv[a++]);
#ifdef SP_GPU
    gpu_init(argv[a++]);
    const char *backend = "gpu no-CUDA k_nnue_eval";
#else
    const char *backend = "cpu";
#endif
    if (a < argc && !strcmp(argv[a], "--")) a++;
    const int steps = getenv("STEPS") ? atoi(getenv("STEPS")) : 200;
    const u64 seed = getenv("SEED") ? strtoull(getenv("SEED"), 0, 10) : 20261220ull;
    const int threads = getenv("THREADS") ? atoi(getenv("THREADS")) : 1;
    GEN_THREADS = getenv("GEN_THREADS") ? atoi(getenv("GEN_THREADS")) : threads;
    const int cohorts = getenv("COHORTS") ? atoi(getenv("COHORTS")) : 1;
    const int verify = getenv("SP_VERIFY") ? atoi(getenv("SP_VERIFY")) : 0; (void)verify;
    if (a + 2 < argc + 0 && !strcmp(argv[a], "--check")) {     // CPU evaluator vs expected outputs
        int n, ne; int *in = read_i32(argv[a + 1], NNUE_REC, &n), *ex = read_i32(argv[a + 2], 2, &ne);
        int *o = malloc((size_t)n * 8); cpu_eval(in, o, n, threads); int bad = 0;
        for (int i = 0; i < 2 * n; i++) bad += o[i] != ex[i];
        printf("{\"check\": \"cpu evaluator vs expected\", \"positions\": %d, \"mismatches\": %d}\n", n, bad);
        return bad != 0;
    }
    for (; a < argc; a++) {
        const int N = atoi(argv[a]);
        if (N <= 0) continue;
        const int C = (cohorts == 2 && N >= 2) ? 2 : 1;
        game_t *gm = calloc(N, sizeof *gm);
        for (int i = 0; i < N; i++) { gm[i].rng = seed * 6364136223846793005ull + (u64)i * 1442695040888963407ull + 1; xs(&gm[i].rng); new_game(&gm[i]); }
        const size_t maxrows = (size_t)N * 256;
        int *rec[2], *out[2], *chk = malloc(maxrows * 8);
        for (int c = 0; c < 2; c++) { rec[c] = malloc(maxrows * NNUE_REC * 4); out[c] = malloc(maxrows * 8 + 16); }
#ifdef SP_GPU
        // GPU buffers are allocated once, for the largest game count (BAR1 is only 256 MiB)
        static u8 *gin[2]; static int *gout[2]; static size_t gcap = 0;
        if (!gcap) {
            int nmax = 0; for (int k = a; k < argc; k++) if (atoi(argv[k]) > nmax) nmax = atoi(argv[k]);
            if (nmax > 1024) DIE("at most 1024 games (BAR1 budget)");
            gcap = (size_t)nmax * 256;
            for (int c = 0; c < 2; c++) { gin[c] = nvp_vram_mapped((gcap * NNUE_REC * 4 + 4095) & ~4095ull);
                                          gout[c] = nvp_sys((gcap * 8 + 4095) & ~4095ull); }
            // warm-up (~0.5 s, untimed, on a copy of the games): the GPU starts at idle clocks, which made
            // the first sweep's rows look slow (1060 run 4: 1 game, eval wait 90% of the time)
            game_t *wg = malloc((size_t)N * sizeof *wg); memcpy(wg, gm, (size_t)N * sizeof *wg);
            stats_t ws = {0}; const int wr = gen_children(wg, 0, N, rec[0], &ws);
            memcpy(gin[0], rec[0], (size_t)wr * NNUE_REC * 4); wmb();
            for (const double tw = now_s(); now_s() - tw < 0.5; ) {
                u32 q = gpu_submit((u64)(uintptr_t)gin[0], (u64)(uintptr_t)gout[0], wr);
                nvp_wait(SEM, q, 10.0, "warm-up"); gpu_drain_reset();
            }
            free(wg);
        }
#endif
        stats_t st = {0}; st.hash = 1469598103934665603ull;
        double *lat = malloc(sizeof(double) * steps);
        const double t_start = now_s();
        for (int s = 0; s < steps; s++) {
            const double t0 = now_s(); double excl = 0;
            int g0[2], g1[2], rows[2]; u32 sq[2] = {0, 0}; (void)sq;
            for (int c = 0; c < C; c++) { g0[c] = c * N / C; g1[c] = (c + 1) * N / C; }
            for (int c = 0; c < C; c++) {               // cohort c: generate, then (GPU) submit without waiting
                double t = now_s();
                rows[c] = gen_children(gm, g0[c], g1[c], rec[c], &st);
                st.gen += now_s() - t; st.positions += rows[c];
#ifdef SP_GPU
                t = now_s();
                memcpy(gin[c], rec[c], (size_t)rows[c] * NNUE_REC * 4); wmb();
                st.h2d += now_s() - t;
                sq[c] = gpu_submit((u64)(uintptr_t)gin[c], (u64)(uintptr_t)gout[c], rows[c]);
#endif
            }
            for (int c = 0; c < C; c++) {               // collect cohort c, choose its moves
                double t = now_s();
#ifdef SP_GPU
                nvp_wait(SEM, sq[c], 10.0, "selfplay");
                double t2 = now_s(); st.eval += t2 - t;
                copy_vec16(out[c], gout[c], ((size_t)rows[c] * 8 + 15) & ~(size_t)15);
                st.d2h += now_s() - t2;
                if (verify && s % verify == 0) {        // outside the timing below
                    const double tv = now_s();
                    cpu_eval(rec[c], chk, rows[c], 1);
                    for (int i = 0; i < 2 * rows[c]; i++) st.verify_mismatches += chk[i] != out[c][i];
                    st.verify_batches++;
                    excl += now_s() - tv;                   // excluded from all timings
                }
#else
                cpu_eval(rec[c], out[c], rows[c], threads);
                st.eval += now_s() - t;
#endif
                t = now_s();
                pick_moves(gm, g0[c], g1[c], out[c], &st);
                st.pick += now_s() - t;
            }
#ifdef SP_GPU
            gpu_drain_reset();
#endif
            lat[s] = now_s() - t0 - excl; st.total -= excl;
        }
        st.total += now_s() - t_start;
        qsort(lat, steps, sizeof *lat, cmp_d);
        printf("{\"backend\": \"%s\", \"games\": %d, \"cohorts\": %d, \"threads\": %d, \"steps\": %d, \"seed\": %llu, "
               "\"gen_threads\": %d, \"positions\": %lld, \"moves\": %lld, \"games_finished\": %lld, \"mean_batch\": %.1f, "
               "\"positions_per_s\": %.0f, \"moves_per_s\": %.0f, \"step_ms_median\": %.3f, \"step_ms_p90\": %.3f, "
               "\"seconds\": {\"total\": %.4f, \"movegen_features\": %.4f, \"h2d\": %.4f, \"eval_wait\": %.4f, "
               "\"d2h\": %.4f, \"pick\": %.4f}, \"record_hash\": \"%016llx\", \"verify_batches\": %lld, "
               "\"verify_mismatches\": %lld}\n",
               backend, N, C, threads, steps, (unsigned long long)seed, GEN_THREADS, st.positions, st.moves, st.games_done,
               (double)st.positions / steps / C, st.positions / st.total, st.moves / st.total,
               lat[steps / 2] * 1e3, lat[steps * 9 / 10] * 1e3, st.total, st.gen, st.h2d, st.eval, st.d2h, st.pick,
               (unsigned long long)st.hash, st.verify_batches, st.verify_mismatches);
        fflush(stdout);
        free(lat); free(gm); free(chk);
        for (int c = 0; c < 2; c++) { free(rec[c]); free(out[c]); }
    }
    return 0;
}
