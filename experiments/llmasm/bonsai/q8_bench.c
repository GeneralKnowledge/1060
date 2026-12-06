// q8_bench.c - unit test + bandwidth benchmark of the MTP layer's Q8_0 mat-vecs (bonsai_kernels.cu k_q8c*,
// tune_kernels.cuh section 6 k_q8c*_r4/_r8) at the 9B MTP layer's shapes, through the no-CUDA driver path.
// Random weights and activations (the kernels' speed does not depend on the values). Checks: R 2 against an
// exact CPU reference on sampled rows; R 4 / R 8 bit-identical to R 2 on every row. Timing: REPS back-to-back
// launches per variant, variants interleaved over ROUNDS rounds, median per variant.
//
// Also the 4-bit path (BONSAI_MTP_Q4): the same blocks requantized to Q4_0 (q4_requant.h), k_q4c* vs a CPU reference.
//
// Usage: q8_bench bonsai_kernels.cubin
#include "../pascal/nvp.h"
#include <math.h>

static module_t M; static qpool_t QP; static pb_t PB; static u32 *PBMEM; static volatile u32 *SEM; static u64 SEM_VA; static u32 SEQ;
static u8 *STG; static u64 STG_VA; static const u64 STG_SIZE = 4u << 20;
static void run_now(u32 start, double timeout) {
    pb_sem_release(&PB, SEM_VA, ++SEQ);
    nvp_submit(&PB, start, PB.n);
    nvp_wait(SEM, SEQ, timeout, "run");
    PB.n = 0;
}
static void launch(const char *k, u32 gx, u32 bx, params_t *p) {
    if (QP.used + 768 > QP.cap) QP.used = 0;
    nvp_launch(&PB, &QP, &M, mod_get(&M, k), gx, 1, bx, 0, p->b, p->n);
}
static void copy_to_gpu(u64 dst, const void *src, u64 n) {
    for (u64 o = 0; o < n; o += STG_SIZE) {
        u64 c = n - o < STG_SIZE ? n - o : STG_SIZE;
        memcpy(STG, (const u8 *)src + o, c); wmb();
        params_t p = {0}; P_u64(&p, STG_VA); P_u64(&p, dst + o); P_u64(&p, (c + 15) / 16);
        launch("k_copy", 128, 256, &p); run_now(0, 5.0);
    }
}
static void gpu_read(void *dst, u64 src, u64 n) {
    for (u64 o = 0; o < n; o += STG_SIZE) {
        u64 c = n - o < STG_SIZE ? n - o : STG_SIZE;
        params_t p = {0}; P_u64(&p, src + o); P_u64(&p, STG_VA); P_u64(&p, (c + 15) / 16);
        launch("k_copy", 128, 256, &p); run_now(0, 5.0);
        memcpy((u8 *)dst + o, STG, c);
    }
}
static float h2f(uint16_t h) { u32 e = (h >> 10) & 31, m = h & 1023, f = ((e + 112) << 23) | (m << 13); float v; memcpy(&v, &f, 4); return v; }
#include "q4_requant.h"   // f2h, q8_block_to_q4 (MTP layer 4-bit path)
static int cmpd(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return x < y ? -1 : x > y; }

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s bonsai_kernels.cubin\n", argv[0]); return 2; }
    int reps = getenv("REPS") ? atoi(getenv("REPS")) : 50, rounds = getenv("ROUNDS") ? atoi(getenv("ROUNDS")) : 5;
    // 9B MTP layer (D 4096, 16 q heads x 256 + gate, 4 KV heads x 256, F 12288): name, rows, K
    struct { const char *n; u32 rows, K; } sh[] = {{"eh (2D -> D)", 4096, 8192}, {"qkv", 10240, 4096}, {"wo", 4096, 4096},
                                                   {"gate+up", 24576, 4096}, {"down", 4096, 12288}};
    int ns = sizeof sh / sizeof *sh;

    nvp_init(0);
    mod_load(&M, argv[1], nvp_vram_mapped);
    u64 lmem = nvp_vram(NVP_LMEM_BYTES);
    PBMEM = nvp_vram_mapped(2u << 20); pb_init(&PB, PBMEM, (u64)(uintptr_t)PBMEM, (2u << 20) / 4);
    QP.mem = nvp_vram_mapped(4u << 20); QP.va = (u64)(uintptr_t)QP.mem; QP.cap = 4u << 20; QP.used = 0;
    SEM = nvp_sys(4096); SEM_VA = (u64)(uintptr_t)SEM; *SEM = 0;
    STG = nvp_vram_mapped(STG_SIZE); STG_VA = (u64)(uintptr_t)STG;
    nvp_compute_init(&PB, lmem, NVP_LMEM_BYTES, M.code_va);
    run_now(0, 5.0);

    u64 maxw = 0; u32 maxK = 0, maxr = 0;
    for (int s = 0; s < ns; s++) { u64 w = (u64)sh[s].rows * sh[s].K; if (w > maxw) maxw = w; if (sh[s].K > maxK) maxK = sh[s].K; if (sh[s].rows > maxr) maxr = sh[s].rows; }
    u64 QS = nvp_vram((maxw + 0x1fffff) & ~0x1fffffull), DD = nvp_vram(((maxw / 32 * 2) + 0xfff) & ~0xfffull);
    u64 XQ = nvp_vram(4 * (u64)maxK + 4096), XS = nvp_vram(4 * (u64)maxK / 32 * 4 + 4096), Y = nvp_vram(4 * (u64)maxr * 4 + 4096);
    int8_t *qs = malloc(maxw); uint16_t *d = malloc(maxw / 32 * 2); int8_t *xq = malloc(4 * (u64)maxK); float *xs = malloc(4 * (u64)maxK / 32 * 4);
    float *y2 = malloc(4 * (u64)maxr * 4), *yv = malloc(4 * (u64)maxr * 4);
    srand(4321);
    int all_ok = 1;
    const int NCS[] = {1, 3};   // the tail's column counts: chain step 1, main step T = 3
    const char *suf[] = {"", "_r4", "_r8"}; const int RR[] = {2, 4, 8};
    double tot[2][3] = {{0}}, tot4[2] = {0};
    for (int s = 0; s < ns; s++) {
        u32 rows = sh[s].rows, K = sh[s].K, nb = K / 32;
        for (u64 i = 0; i < (u64)rows * K; i++) qs[i] = (int8_t)(rand() % 255 - 127);
        for (u64 i = 0; i < (u64)rows * nb; i++) d[i] = f2h(1e-2f * (1000 + rand() % 1000) / 2000.f);   // 5e-3 .. 1e-2: normal fp16 range for f2h
        for (u64 i = 0; i < 4ull * K; i++) xq[i] = (int8_t)(rand() % 255 - 127);
        for (u64 i = 0; i < 4ull * nb; i++) xs[i] = 1e-2f * (1 + rand() % 1000) / 1000.f;
        copy_to_gpu(QS, qs, (u64)rows * K); copy_to_gpu(DD, d, ((u64)rows * nb * 2 + 15) & ~15ull);
        copy_to_gpu(XQ, xq, 4ull * K); copy_to_gpu(XS, xs, (4ull * nb * 4 + 15) & ~15ull);
        double mb = ((double)rows * K + (double)rows * nb * 2) / 1e6;
        printf("%-14s %6u x %-6u %6.1f MB\n", sh[s].n, rows, K, mb);
        for (int ci = 0; ci < 2; ci++) {
            int NC = NCS[ci];
            double ts[3][64]; int bad[3] = {0}; double worst = 0;
            for (int v = 0; v < 3; v++) {   // correctness (set mode)
                char k[32]; snprintf(k, sizeof k, "k_q8c%d_set%s", NC, suf[v]);
                params_t p = {0}; P_u64(&p, QS); P_u64(&p, DD); P_u64(&p, XQ); P_u64(&p, XS); P_u64(&p, Y); P_u32(&p, rows); P_u32(&p, K);
                launch(k, (rows + 4 * RR[v] - 1) / (4 * RR[v]), 128, &p); run_now(0, 5.0);
                gpu_read(v ? yv : y2, Y, ((u64)NC * rows * 4 + 15) & ~15ull);
                if (v == 0) {
                    for (int c = 0; c < NC; c++) for (u32 r = 0; r < rows; r += 17) {
                        double acc = 0, sa = 0;
                        for (u32 b = 0; b < nb; b++) {
                            long sacc = 0;
                            for (int i = 0; i < 32; i++) sacc += (long)qs[(u64)r * K + b * 32 + i] * xq[(u64)c * K + b * 32 + i];
                            double t = (double)h2f(d[(u64)r * nb + b]) * xs[(u64)c * nb + b] * sacc; acc += t; sa += fabs(t);
                        }
                        double e = fabs(y2[(u64)c * rows + r] - acc) / (1e-12 + sa); if (e > worst) worst = e;   // vs the sum of |terms|: float accumulation
                    }
                } else bad[v] = memcmp(y2, yv, (u64)NC * rows * 4) != 0;
            }
            int ok = worst < 1e-5 && !bad[1] && !bad[2]; if (!ok) all_ok = 0;
            for (int rd = 0; rd < rounds + 1 && rd < 64; rd++)   // round 0 untimed (clocks ramp up)
                for (int vv = 0; vv < 3; vv++) {
                    int v = (rd & 1) ? 2 - vv : vv;
                    char k[32]; snprintf(k, sizeof k, "k_q8c%d_set%s", NC, suf[v]);
                    params_t p = {0}; P_u64(&p, QS); P_u64(&p, DD); P_u64(&p, XQ); P_u64(&p, XS); P_u64(&p, Y); P_u32(&p, rows); P_u32(&p, K);
                    QP.used = 0;
                    for (int i = 0; i < reps; i++) launch(k, (rows + 4 * RR[v] - 1) / (4 * RR[v]), 128, &p);
                    double t0 = now_s(); run_now(0, 30.0); if (rd) ts[v][rd - 1] = (now_s() - t0) / reps;
                }
            printf("    %d col  %s (R2 vs CPU %.1e of sum|terms|; R4 %s, R8 %s bit-identical to R2)", NC, ok ? "ok " : "BAD", worst,
                   bad[1] ? "NOT" : "", bad[2] ? "NOT" : "");
            double m2 = 0;
            for (int v = 0; v < 3; v++) {
                qsort(ts[v], rounds, sizeof(double), cmpd); double m = ts[v][rounds / 2]; if (!v) m2 = m;
                tot[ci][v] += m;
                printf("  R%d %7.1f us %6.1f GB/s%s", RR[v], m * 1e6, mb / 1e3 / m, v ? (m < m2 ? " faster" : " slower") : "");
                if (v) printf(" %.3fx", m2 / m);
            }
            printf("\n");
        }
        {   // BONSAI_MTP_Q4: the same Q8_0 blocks requantized to Q4_0; checked against a CPU reference of the Q4 weights
            u8 *q4 = malloc((u64)rows * K / 2); uint16_t *d4 = malloc((u64)rows * nb * 2 + 32);
            for (u64 r = 0; r < rows; r++) for (u32 b = 0; b < nb; b++) {
                u8 blk[34]; memcpy(blk, &d[r * nb + b], 2); memcpy(blk + 2, qs + r * K + b * 32, 32);
                q8_block_to_q4(blk, q4 + r * (K / 2) + b * 16, &d4[r * nb + b]);
            }
            copy_to_gpu(QS, q4, (u64)rows * K / 2); copy_to_gpu(DD, d4, ((u64)rows * nb * 2 + 15) & ~15ull);
            for (int ci = 0; ci < 2; ci++) {
                int NC = NCS[ci]; double worst = 0, ts4[64];
                char k[32]; snprintf(k, sizeof k, "k_q4c%d_set", NC);
                params_t p = {0}; P_u64(&p, QS); P_u64(&p, DD); P_u64(&p, XQ); P_u64(&p, XS); P_u64(&p, Y); P_u32(&p, rows); P_u32(&p, K);
                u32 gx = (rows + 15) / 16;
                launch(k, gx, 128, &p); run_now(0, 5.0);
                gpu_read(yv, Y, ((u64)NC * rows * 4 + 15) & ~15ull);
                for (int c = 0; c < NC; c++) for (u32 r = 0; r < rows; r += 17) {
                    double acc = 0, sa = 0;
                    for (u32 b = 0; b < nb; b++) {
                        long sacc = 0; const u8 *o = q4 + (u64)r * (K / 2) + b * 16;
                        for (int i = 0; i < 32; i++) sacc += (long)((i < 16 ? (o[i] & 15) : (o[i - 16] >> 4)) - 8) * xq[(u64)c * K + b * 32 + i];
                        double t = (double)h2f(d4[(u64)r * nb + b]) * xs[(u64)c * nb + b] * sacc; acc += t; sa += fabs(t);
                    }
                    double e = fabs(yv[(u64)c * rows + r] - acc) / (1e-12 + sa); if (e > worst) worst = e;
                }
                for (int rd = 0; rd < rounds + 1 && rd < 64; rd++) {
                    QP.used = 0;
                    for (int i = 0; i < reps; i++) launch(k, gx, 128, &p);
                    double t0 = now_s(); run_now(0, 30.0); if (rd) ts4[rd - 1] = (now_s() - t0) / reps;
                }
                qsort(ts4, rounds, sizeof(double), cmpd); double m = ts4[rounds / 2];
                double mb4 = ((double)rows * K / 2 + (double)rows * nb * 2) / 1e6;
                int ok = worst < 1e-5; if (!ok) all_ok = 0;
                tot4[ci] += m;
                printf("    %d col  Q4 %s (vs CPU %.1e of sum|terms|)  %7.1f us %6.1f GB/s\n", NC, ok ? "ok " : "BAD", worst, m * 1e6, mb4 / 1e3 / m);
            }
            free(q4); free(d4);
        }
    }
    for (int ci = 0; ci < 2; ci++)
        printf("MTP layer total, %d col: R2 %.1f us  R4 %.1f us (%.3fx)  R8 %.1f us (%.3fx)\n", NCS[ci], tot[ci][0] * 1e6,
               tot[ci][1] * 1e6, tot[ci][0] / tot[ci][1], tot[ci][2] * 1e6, tot[ci][0] / tot[ci][2]);
    for (int ci = 0; ci < 2; ci++)
        printf("MTP layer total, %d col: Q8 R2 %.1f us  Q4 %.1f us (%.3fx)\n", NCS[ci], tot[ci][0] * 1e6, tot4[ci] * 1e6, tot[ci][0] / tot4[ci]);
    printf("%s\n", all_ok ? "ALL OK" : "SOME CHECKS FAILED");
    return all_ok ? 0 : 1;
}
