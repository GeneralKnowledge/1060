// ternary_lab.c - bench of ternary_lab.cu (precomputed ternary execution: A control, B two planes, C 4-weight
// subset LUT, D tiled LUT with tables built once per activation, E 2-bit codes in dp4a shape) on real tensors of
// a Ternary-Bonsai PTQ1_0 GGUF, through the no-CUDA driver path.
//
// Usage: ternary_lab MODEL-PTQ1_0.gguf ternary_lab.cubin [tensor ...]       env: REPS (40), ROUNDS (3)
// Per tensor: decode every block's trits once on the host, write the five weight layouts, upload them, quantise one
// random activation with the engine's k_quant_q2act, then
//   - check A against an exact CPU integer reference (as ptq1_bench does),
//   - check every other variant BIT FOR BIT against A at the same rows-per-warp R (with K/128 % 32 == 0 all R agree),
//   - time each variant REPS launches per round, ROUNDS rounds with the variant order reversed every other round;
//     report the median, weight bytes read per call, GB/s, time relative to A_r8, registers and occupancy.
// D's table build (k_tl_build, once per activation) is timed on its own and added to D's time in "D+build".
#include "../pascal/nvp.h"
#include <math.h>
#include "../pascal/gguf_min.h"
#include "ptq1_repack.h"
static gt_t *gtn(const char *n) { for (int i = 0; i < GN; i++) if (!strcmp(GT[i].name, n)) return &GT[i]; return NULL; }

static module_t M; static qpool_t QP; static pb_t PB; static u32 *PBMEM; static volatile u32 *SEM; static u64 SEM_VA; static u32 SEQ;
static u8 *STG; static u64 STG_VA; static const u64 STG_SIZE = 4u << 20;
static void run_now(double timeout) {
    pb_sem_release(&PB, SEM_VA, ++SEQ);
    nvp_submit(&PB, 0, PB.n);
    nvp_wait(SEM, SEQ, timeout, "run");
    PB.n = 0;
}
static void launch(const char *k, u32 gx, u32 bx, u32 shb, params_t *p) {
    if (QP.used + NVP_QMD_SLOT > QP.cap) QP.used = 0;
    nvp_launch(&PB, &QP, &M, mod_get(&M, k), gx, 1, bx, shb, p->b, p->n);
}
static void copy_to_gpu(u64 dst, const void *src, u64 n) {   // n multiple of 16
    for (u64 o = 0; o < n; o += STG_SIZE) {
        u64 c = n - o < STG_SIZE ? n - o : STG_SIZE;
        memcpy(STG, (const u8 *)src + o, c); wmb();
        params_t p = {0}; P_u64(&p, STG_VA); P_u64(&p, dst + o); P_u64(&p, (c + 15) / 16);
        launch("k_copy", 128, 256, 0, &p); run_now(5.0);
    }
}
static void gpu_read(void *dst, u64 src, u64 n) {
    for (u64 o = 0; o < n; o += STG_SIZE) {
        u64 c = n - o < STG_SIZE ? n - o : STG_SIZE;
        params_t p = {0}; P_u64(&p, src + o); P_u64(&p, STG_VA); P_u64(&p, (c + 15) / 16);
        launch("k_copy", 128, 256, 0, &p); run_now(5.0);
        memcpy((u8 *)dst + o, STG, c);
    }
}
static u64 upload(const void *src, u64 n) {
    u64 pad = (n + 15) & ~15ull, va = nvp_vram((pad + 0xfff) & ~0xfffull);
    u8 *tmp = calloc(1, pad); memcpy(tmp, src, n); copy_to_gpu(va, tmp, pad); free(tmp);
    return va;
}
static float h2f(uint16_t h) {
    u32 s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023, f;
    if (e == 0) { if (!m) f = s << 31; else { float v = ldexpf((float)m, -24); return s ? -v : v; } }
    else if (e == 31) f = (s << 31) | 0x7f800000 | (m << 13);
    else f = (s << 31) | ((e + 112) << 23) | (m << 13);
    float v; memcpy(&v, &f, 4); return v;
}
#define SLOT(e) (((e) & ~15ull) + ((e) & 3) * 4 + (((e) & 15) >> 2))
static int has_kernel(const char *name) { for (int i = 0; i < M.n; i++) if (!strcmp(M.k[i].name, name)) return 1; return 0; }
static int cmpd(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return x < y ? -1 : x > y; }

// CTAs of 256 threads per SM on sm_61 (64K registers, 96 KB shared, 2048 threads, 32 CTAs); occupancy = CTAs * 8 / 64 warps
static int ctas_per_sm(const kern_t *k, u32 dyn) {
    u32 rw = ((k->regs * 32 + 255) & ~255u) * 8;                // registers per CTA (per-warp allocation unit 256)
    int a = 2048 / 256, b = rw ? (int)(65536 / rw) : 32, sm = k->shmem + dyn, c = sm ? 98304 / ((sm + 255) & ~255) : 32;
    if (c > 32) c = 32;
    return a < b ? (a < c ? a : c) : (b < c ? b : c);
}

typedef struct { const char *name; int lay; int R; int lut; } var_t;   // lay: 0 A (28 B), 1 B planes, 2 C/D nibbles, 3 E codes
static const var_t VARS[] = {
    {"k_tl_a_r8", 0, 8, 0}, {"k_tl_a_r4", 0, 4, 0},
    {"k_tl_b_r8", 1, 8, 0}, {"k_tl_b_r4", 1, 4, 0},
    {"k_tl_e_r8", 3, 8, 0}, {"k_tl_e_r4", 3, 4, 0},
    {"k_tl_c_r1", 2, 1, 1}, {"k_tl_c_r2", 2, 2, 1}, {"k_tl_c_r4", 2, 4, 1}, {"k_tl_c_r8", 2, 8, 1}, {"k_tl_c_r16", 2, 16, 1},
    {"k_tl_d_r1", 2, 1, 2}, {"k_tl_d_r2", 2, 2, 2}, {"k_tl_d_r4", 2, 4, 2}, {"k_tl_d_r8", 2, 8, 2}, {"k_tl_d_r16", 2, 16, 2},
};
#define NV ((int)(sizeof VARS / sizeof *VARS))

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s model-ptq1.gguf ternary_lab.cubin [tensor ...]\n", argv[0]); return 2; }
    if (!ptq1_init_tables()) DIE("PTQ1_0 encode tables incomplete");
    gguf_open(argv[1]);
    const char *defaults[] = {"blk.0.ffn_gate.weight", "blk.0.ffn_up.weight", "blk.0.ffn_down.weight", "blk.0.attn_qkv.weight",
                              "blk.0.ssm_out.weight", "blk.3.attn_k.weight"};
    const char **names = argc > 3 ? (const char **)argv + 3 : defaults;
    int nn = argc > 3 ? argc - 3 : (int)(sizeof defaults / sizeof *defaults);
    int reps = getenv("REPS") ? atoi(getenv("REPS")) : 40, rounds = getenv("ROUNDS") ? atoi(getenv("ROUNDS")) : 3;

    nvp_init(0);
    mod_load(&M, argv[2], nvp_vram_mapped);
    u64 lmem = nvp_vram(NVP_LMEM_BYTES);
    PBMEM = nvp_vram_mapped(2u << 20); pb_init(&PB, PBMEM, (u64)(uintptr_t)PBMEM, (2u << 20) / 4);
    QP.cap = NVP_QMD_POOL(4u << 20); QP.mem = nvp_vram_mapped(QP.cap); QP.va = (u64)(uintptr_t)QP.mem; QP.used = 0;
    SEM = nvp_sys(4096); SEM_VA = (u64)(uintptr_t)SEM; *SEM = 0;
    STG = nvp_vram_mapped(STG_SIZE); STG_VA = (u64)(uintptr_t)STG;
    nvp_compute_init(&PB, lmem, NVP_LMEM_BYTES, M.code_va);
    run_now(5.0);
    for (int v = 0; v < NV; v++) if (!has_kernel(VARS[v].name)) DIE("%s missing from %s", VARS[v].name, argv[2]);

    u64 X = nvp_vram(1 << 17), XQ = nvp_vram(1 << 17), XF = nvp_vram(1 << 16), TAB = nvp_vram(4 << 20);
    int all_ok = 1, tested = 0;
    srand(4321);
    printf("columns: variant | rows sharing one table (C/D) | regs | smem B/CTA | CTAs/SM | occupancy | bit check vs A (same R) |"
           " median us | weight+scale MB read | GB/s | time / A_r8\n");
    for (int ti = 0; ti < nn; ti++) {
        gt_t *t = gtn(names[ti]);
        if (!t) { printf("%-24s not in this model, skipped\n", names[ti]); continue; }
        if (t->type != PTQ1_TYPE) { printf("%-24s type %u, not PTQ1_0, skipped\n", names[ti], t->type); continue; }
        u64 K = t->ne[0], rows = t->ne[1], nb = K / 128;
        if (K % 128 || K > 20480) { printf("%-24s K %llu unsupported\n", names[ti], (unsigned long long)K); continue; }
        int lut_ok = nb % 32 == 0;
        tested++;
        const u8 *src = G + G_data + t->off;
        u64 nblk = rows * nb;
        // ---- layouts
        u8 *la = malloc(nblk * 28); u32 *lb = malloc(nblk * 32), *lc = malloc(nblk * 32), *le = malloc(nblk * 32); uint16_t *wd = malloc(nblk * 2 + 16);
        double t0 = now_s();
        for (u64 i = 0; i < nblk; i++) {
            const u8 *blk = src + i * PTQ1_BLOCK_BYTES;
            ptq1_repack_block(blk, la + i * 28);
            uint8_t tr[128], pt[128];
            ptq1_block_trits(blk, tr);
            for (int p = 0; p < 128; p++) pt[p] = tr[ptq1_slot_elem(p)];   // code (trit + 1) at kernel position p
            memcpy(&wd[i], blk + 26, 2);
            u32 *B = lb + i * 8, *C = lc + i * 8, *E = le + i * 8;
            memset(B, 0, 32); memset(C, 0, 32); memset(E, 0, 32);
            for (int p = 0; p < 128; p++) {
                int j = p >> 2, by = p & 3, m = j >> 3, tt = j & 7, code = pt[p];
                if (code == 2) { B[m] |= 1u << (8 * by + tt); C[m] |= 1u << (4 * tt + by); }
                if (code == 0) { B[4 + m] |= 1u << (8 * by + tt); C[4 + m] |= 1u << (4 * tt + by); }
                E[j >> 2] |= (u32)code << (8 * by + 2 * (j & 3));
            }
        }
        double tlay = now_s() - t0;
        u64 WA = upload(la, nblk * 28), WB = upload(lb, nblk * 32), WC = upload(lc, nblk * 32), WE = upload(le, nblk * 32), WD = upload(wd, nblk * 2);
        u64 Y = nvp_vram(((rows * 4 + 15) & ~15ull) + 0x1000);
        // ---- activation
        float *x = malloc(K * 4);
        for (u64 i = 0; i < K; i++) { float a = 0; for (int j = 0; j < 4; j++) a += (float)rand() / RAND_MAX - 0.5f; x[i] = a * (1 + 3 * (i % 97 == 0)); }
        copy_to_gpu(X, x, K * 4);
        { params_t p = {0}; P_u64(&p, X); P_u64(&p, XQ); P_u64(&p, XF); P_u32(&p, (u32)K); launch("k_quant_q2act", (u32)((K + 255) / 256), 256, 0, &p); run_now(5.0); }
        int8_t *xq = malloc(K); float *xf = malloc(K / 32 * 8);
        gpu_read(xq, XQ, K); gpu_read(xf, XF, K / 32 * 8);
        // ---- CPU reference for A (exact integer per sub-block, double tail)
        int step = rows > 65536 ? 7 : 1;
        double *ref = calloc(rows, 8);
        for (u64 r = 0; r < rows; r += step) {
            double acc = 0;
            for (u64 b = 0; b < nb; b++) {
                const u8 *blk = src + (r * nb + b) * PTQ1_BLOCK_BYTES; float dw = h2f(*(const uint16_t *)(blk + 26));
                uint8_t tr[128]; ptq1_block_trits(blk, tr);
                for (int k = 0; k < 4; k++) {
                    long s = 0;
                    for (int i = 0; i < 32; i++) { u64 e = b * 128 + k * 32 + i; s += (long)tr[k * 32 + i] * xq[SLOT(e)]; }
                    acc += (double)dw * xf[(b * 4 + k) * 2] * (double)s - (double)dw * xf[(b * 4 + k) * 2 + 1];
                }
            }
            ref[r] = acc;
        }
        printf("\n%-24s %6llu rows x K %-6llu  A %.1f MB, B/C/E %.1f MB (+ scales)  layouts %.1f s%s\n", t->name, (unsigned long long)rows,
               (unsigned long long)K, nblk * 28 / 1e6, nblk * 34 / 1e6, tlay, lut_ok ? "" : "  (K/128 not a multiple of 32: no C/D)");
        // ---- D table build time (once per activation)
        u32 nch = (u32)(nb / 32);
        double tbuild = 0;
        if (lut_ok) {
            params_t p = {0}; P_u64(&p, XQ); P_u64(&p, TAB); P_u32(&p, (u32)K);
            launch("k_tl_build", nch * 2, 256, 0, &p); run_now(5.0);
            QP.used = 0;
            for (int i = 0; i < reps; i++) launch("k_tl_build", nch * 2, 256, 0, &p);
            double ts = now_s(); run_now(30.0); tbuild = (now_s() - ts) / reps;
        }
        // ---- correctness: every variant once
        float *yv[NV]; int run[NV]; u64 diff[NV]; double worstA = 0;
        for (int v = 0; v < NV; v++) {
            yv[v] = NULL; run[v] = !VARS[v].lut || lut_ok; diff[v] = 0;
            if (!run[v]) continue;
            const var_t *V = &VARS[v];
            u64 w = V->lay == 0 ? WA : V->lay == 1 ? WB : V->lay == 2 ? WC : WE;
            u32 gx = (u32)((rows + 8 * V->R - 1) / (8 * V->R)), shb = V->lut ? 0 : 4 * (u32)(nb * 41 + ((nb + 31) / 32) * 16 + 1 + nb * 4);
            params_t p = {0}; P_u64(&p, w); P_u64(&p, WD); P_u64(&p, XQ); P_u64(&p, XF); P_u64(&p, TAB); P_u64(&p, Y); P_u32(&p, (u32)rows); P_u32(&p, (u32)K);
            launch(V->name, gx, 256, shb, &p); run_now(5.0);
            yv[v] = malloc(rows * 4 + 16); gpu_read(yv[v], Y, (rows * 4 + 15) & ~15ull);
        }
        for (u64 r = 0; r < rows; r += step) { double e = fabs(yv[0][r] - ref[r]) / (1e-3 + fabs(ref[r])); if (e > worstA) worstA = e; }
        if (worstA > 5e-4) all_ok = 0;
        printf("  A_r8 vs CPU integer reference: worst rel err %.1e %s\n", worstA, worstA < 5e-4 ? "ok" : "BAD");
        for (int v = 1; v < NV; v++) if (run[v]) {
            int ref_v = VARS[v].R == 4 && !VARS[v].lut ? 1 : 0;   // A_r4 for the R = 4 lane-per-block variants, else A_r8
            for (u64 r = 0; r < rows; r++) diff[v] += memcmp(&yv[v][r], &yv[ref_v][r], 4) != 0;
            if (diff[v]) all_ok = 0;
        }
        // ---- timing: rounds with alternating order (SKIP_SINGLE=1: only the multi-column section below)
        double tm[NV][16]; int nr = getenv("SKIP_SINGLE") ? 1 : rounds > 16 ? 16 : rounds;
        for (int rd = 0; rd < nr; rd++) for (int vi = 0; vi < NV; vi++) {
            int v = rd & 1 ? NV - 1 - vi : vi;
            if (!run[v]) continue;
            if (getenv("SKIP_SINGLE") && v) { tm[v][rd] = 0; continue; }
            const var_t *V = &VARS[v];
            u64 w = V->lay == 0 ? WA : V->lay == 1 ? WB : V->lay == 2 ? WC : WE;
            u32 gx = (u32)((rows + 8 * V->R - 1) / (8 * V->R)), shb = V->lut ? 0 : 4 * (u32)(nb * 41 + ((nb + 31) / 32) * 16 + 1 + nb * 4);
            params_t p = {0}; P_u64(&p, w); P_u64(&p, WD); P_u64(&p, XQ); P_u64(&p, XF); P_u64(&p, TAB); P_u64(&p, Y); P_u32(&p, (u32)rows); P_u32(&p, (u32)K);
            QP.used = 0;
            for (int i = 0; i < reps; i++) launch(V->name, gx, 256, shb, &p);
            double ts = now_s(); run_now(60.0); tm[v][rd] = (now_s() - ts) / reps;
        }
        double med[NV];
        for (int v = 0; v < NV; v++) if (run[v]) { qsort(tm[v], nr, sizeof(double), cmpd); med[v] = tm[v][nr / 2]; }
        for (int v = 0; v < NV; v++) {
            if (!run[v] || (getenv("SKIP_SINGLE") && v)) continue;
            const var_t *V = &VARS[v]; const kern_t *k = mod_get(&M, V->name);
            u32 shb = V->lut ? 0 : 4 * (u32)(nb * 41 + ((nb + 31) / 32) * 16 + 1 + nb * 4);
            int cps = ctas_per_sm(k, shb);
            double mb = (V->lay == 0 ? nblk * 28.0 : nblk * 34.0) / 1e6;
            char rt[8] = "-"; if (V->lut) snprintf(rt, sizeof rt, "%d", 8 * V->R);
            printf("  %-11s rows/table %-4s regs %3u  smem %6u  CTAs/SM %d  occ %3d%%  %s %-14s %8.1f us  %6.2f MB  %6.1f GB/s  %.3fx\n",
                   V->name, rt, k->regs, k->shmem + shb, cps, cps * 8 * 100 / 64, v == 0 ? "ref" : diff[v] ? "BAD" : "ok ",
                   v == 0 ? "(control)" : diff[v] ? "(rows differ)" : "(bit-identical)", med[v] * 1e6, mb, mb / 1e3 / med[v], med[v] / med[0]);
            if (diff[v]) printf("      %llu of %llu rows differ in bits\n", (unsigned long long)diff[v], (unsigned long long)rows);
        }
        if (lut_ok) {
            printf("  k_tl_build (D tables, once per activation, %u chunk(s) of 33 KB): %.1f us\n", nch, tbuild * 1e6);
            for (int v = 0; v < NV; v++) if (VARS[v].lut == 2) printf("  D+build %-10s %8.1f us  %.3fx A_r8\n", VARS[v].name, (med[v] + tbuild) * 1e6, (med[v] + tbuild) / med[0]);
        }
        // ---- multi-column: NC columns share each weight read; every column bit-identical to k_tl_a_r8 on that column alone
        if (lut_ok && !getenv("NO_MULTI")) {
            const int MC = 8;
            u64 XQC = nvp_vram((u64)MC * K + 4096), XFC = nvp_vram((u64)MC * K / 32 * 8 + 4096), YC = nvp_vram((u64)MC * rows * 4 + 4096);
            float *yr = malloc((u64)MC * rows * 4 + 16), *yc = malloc((u64)MC * rows * 4 + 16);
            for (int c = 0; c < MC; c++) {
                for (u64 i = 0; i < K; i++) { float a = 0; for (int j = 0; j < 4; j++) a += (float)rand() / RAND_MAX - 0.5f; x[i] = a * (1 + 3 * ((i + 5 * c) % 89 == 0)); }
                copy_to_gpu(X, x, K * 4);
                params_t p = {0}; P_u64(&p, X); P_u64(&p, XQC + (u64)c * K); P_u64(&p, XFC + (u64)c * K / 32 * 8); P_u32(&p, (u32)K);
                launch("k_quant_q2act", (u32)((K + 255) / 256), 256, 0, &p); run_now(5.0);
                p = (params_t){0}; P_u64(&p, WA); P_u64(&p, WD); P_u64(&p, XQC + (u64)c * K); P_u64(&p, XFC + (u64)c * K / 32 * 8); P_u64(&p, TAB); P_u64(&p, Y); P_u32(&p, (u32)rows); P_u32(&p, (u32)K);
                u32 shb = 4 * (u32)(nb * 41 + ((nb + 31) / 32) * 16 + 1 + nb * 4);
                launch("k_tl_a_r8", (u32)((rows + 63) / 64), 256, shb, &p); run_now(5.0);
                gpu_read(yr + (u64)c * rows, Y, (rows * 4 + 15) & ~15ull);
            }
            const char *mk[] = {"k_tl_am1_r4", "k_tl_em1_r4", "k_tl_fm1_r4", "k_tl_am2_r4", "k_tl_em2_r4", "k_tl_fm2_r4",
                                "k_tl_am4_r2", "k_tl_em4_r2", "k_tl_fm4_r2", "k_tl_am4_r4", "k_tl_em4_r4", "k_tl_fm4_r4",
                                "k_tl_am8_r1", "k_tl_em8_r1", "k_tl_fm8_r1", "k_tl_am8_r2", "k_tl_em8_r2", "k_tl_fm8_r2"};
            const int mnc[] = {1, 1, 1, 2, 2, 2, 4, 4, 4, 4, 4, 4, 8, 8, 8, 8, 8, 8}, mr[] = {4, 4, 4, 4, 4, 4, 2, 2, 2, 4, 4, 4, 1, 1, 1, 2, 2, 2};
            const int NMK = 18; double mt[18][16]; u64 mdiff[18];
            for (int v = 0; v < NMK; v++) {
                u64 w = mk[v][5] == 'a' ? WA : WE;
                params_t p = {0}; P_u64(&p, w); P_u64(&p, WD); P_u64(&p, XQC); P_u64(&p, XFC); P_u64(&p, TAB); P_u64(&p, YC); P_u32(&p, (u32)rows); P_u32(&p, (u32)K);
                launch(mk[v], (u32)((rows + 8 * mr[v] - 1) / (8 * mr[v])), 256, 0, &p); run_now(5.0);
                gpu_read(yc, YC, ((u64)mnc[v] * rows * 4 + 15) & ~15ull);
                mdiff[v] = 0; for (u64 i = 0; i < (u64)mnc[v] * rows; i++) mdiff[v] += memcmp(&yc[i], &yr[i], 4) != 0;
                if (mdiff[v]) all_ok = 0;
            }
            int mrounds = rounds > 16 ? 16 : rounds;
            for (int rd = 0; rd < mrounds; rd++) for (int vi = 0; vi < NMK; vi++) {
                int v = rd & 1 ? NMK - 1 - vi : vi;
                u64 w = mk[v][5] == 'a' ? WA : WE;
                params_t p = {0}; P_u64(&p, w); P_u64(&p, WD); P_u64(&p, XQC); P_u64(&p, XFC); P_u64(&p, TAB); P_u64(&p, YC); P_u32(&p, (u32)rows); P_u32(&p, (u32)K);
                QP.used = 0;
                for (int i = 0; i < reps; i++) launch(mk[v], (u32)((rows + 8 * mr[v] - 1) / (8 * mr[v])), 256, 0, &p);
                double ts = now_s(); run_now(60.0); mt[v][rd] = (now_s() - ts) / reps;
            }
            printf("  multi-column (columns share each weight read; check = every column bit-identical to k_tl_a_r8 alone)\n");
            double mmed[18];
            for (int v = 0; v < NMK; v++) { qsort(mt[v], mrounds, sizeof(double), cmpd); mmed[v] = mt[v][mrounds / 2]; }
            for (int v = 0; v < NMK; v++) {
                const kern_t *k = mod_get(&M, mk[v]); int cps = ctas_per_sm(k, 0);
                double mb = (mk[v][5] == 'a' ? nblk * 28.0 : nblk * 34.0) / 1e6;
                int a0 = v - (v % 3);   // the A kernel of the same (columns, R)
                printf("  %-12s cols %d  regs %3u  occ %3d%%  %s  %8.1f us  %7.1f us/col  %6.1f GB/s  vs A same cols %.3fx  vs %d x A_r8 %.3fx\n",
                       mk[v], mnc[v], k->regs, cps * 8 * 100 / 64, mdiff[v] ? "BAD" : "ok ", mmed[v] * 1e6, mmed[v] * 1e6 / mnc[v], mb / 1e3 / mmed[v],
                       mmed[v] / mmed[a0], mnc[v], mmed[v] / (mnc[v] * med[0]));
                if (mdiff[v]) printf("      %llu values differ in bits\n", (unsigned long long)mdiff[v]);
            }
            free(yr); free(yc);
        }
        for (int v = 0; v < NV; v++) free(yv[v]);
        free(la); free(lb); free(lc); free(le); free(wd); free(x); free(xq); free(xf); free(ref);
    }
    if (!tested) { printf("no PTQ1_0 tensors tested\n"); return 1; }
    printf("\n%s\n", all_ok ? "ALL OK (A matches the CPU reference; every other variant bit-identical to A)" : "SOME CHECKS FAILED");
    return all_ok ? 0 : 1;
}
