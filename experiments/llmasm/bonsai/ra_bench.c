// ra_bench.c - Stage C gate for width-specialised PTQ1_0 activation reuse (PR 36): the agent-mode kernels
// k_ptq1ra{3..8}_{set,add} (and, from a Stage B cubin, their launch-bound variants _m1/_m2/_m3) vs the solo decode
// path k_ptq1d_r8 / k_ptq1d_add_r8 run on each column alone, on real 9B PTQ1_0 tensors.
//   exactness: every stored column bit-identical to the solo kernel, for set and add (add: y preloaded with random
//              values), with 4 activation patterns per pass (random, outlier spikes, all-zero column, constant column);
//              columns >= ncol must be left untouched (ra8 run at ncol 5-7 = the old RS=2 path, padding)
//   speed: median GPU us per launch over ROUNDS interleaved rounds (forward / reverse order) of REPS launches;
//          per width also the engine's other options: GEMM k_ptq1g8w4_set (RS=0 path, other float order) and the
//          old ra8-with-padding path, and w x solo.
// Usage: ra_bench MODEL-PTQ1_0.gguf CUBIN [tensor ...]     env REPS (40), ROUNDS (5)
// Exit 0 = every exact check passed.
#include "../pascal/nvp.h"
#include <math.h>
#include "../pascal/gguf_min.h"
#include "ptq1_repack.h"
static gt_t *gtn(const char *n) { for (int i = 0; i < GN; i++) if (!strcmp(GT[i].name, n)) return &GT[i]; return NULL; }
static module_t M; static qpool_t QP; static pb_t PB; static u32 *PBMEM; static volatile u32 *SEM; static u64 SEM_VA; static u32 SEQ;
static u8 *STG; static u64 STG_VA; static const u64 STG_SIZE = 4u << 20;
static void run_now(double timeout) { pb_sem_release(&PB, SEM_VA, ++SEQ); nvp_submit(&PB, 0, PB.n); nvp_wait(SEM, SEQ, timeout, "run"); PB.n = 0; }
static void launch(const char *k, u32 gx, u32 shb, params_t *p) {
    if (QP.used + NVP_QMD_SLOT > QP.cap) QP.used = 0;
    nvp_launch(&PB, &QP, &M, mod_get(&M, k), gx, 1, 256, shb, p->b, p->n);
}
static void copy_to_gpu(u64 dst, const void *src, u64 n) {
    for (u64 o = 0; o < n; o += STG_SIZE) {
        u64 c = n - o < STG_SIZE ? n - o : STG_SIZE;
        memcpy(STG, (const u8 *)src + o, c); wmb();
        params_t p = {0}; P_u64(&p, STG_VA); P_u64(&p, dst + o); P_u64(&p, (c + 15) / 16);
        launch("k_copy", 128, 0, &p); run_now(5.0);
    }
}
static void gpu_read(void *dst, u64 src, u64 n) {
    for (u64 o = 0; o < n; o += STG_SIZE) {
        u64 c = n - o < STG_SIZE ? n - o : STG_SIZE;
        params_t p = {0}; P_u64(&p, src + o); P_u64(&p, STG_VA); P_u64(&p, (c + 15) / 16);
        launch("k_copy", 128, 0, &p); run_now(5.0);
        memcpy((u8 *)dst + o, STG, c);
    }
}
static u64 upload(const void *src, u64 n) {
    u64 pad = (n + 15) & ~15ull, va = nvp_vram((pad + 0xfff) & ~0xfffull);
    u8 *tmp = calloc(1, pad); memcpy(tmp, src, n); copy_to_gpu(va, tmp, pad); free(tmp);
    return va;
}
static int has_kernel(const char *name) { for (int i = 0; i < M.n; i++) if (!strcmp(M.k[i].name, name)) return 1; return 0; }
static int cmpd(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return x < y ? -1 : x > y; }
static int ctas_per_sm(const kern_t *k, u32 dyn) {
    u32 rw = ((k->regs * 32 + 255) & ~255u) * 8;
    int a = 8, b = rw ? (int)(65536 / rw) : 32, sm = k->shmem + dyn, c = sm ? 98304 / ((sm + 255) & ~255) : 32;
    if (c > 32) c = 32;
    return a < b ? (a < c ? a : c) : (b < c ? b : c);
}
static float frnd(void) { return (float)rand() / RAND_MAX - 0.5f; }

typedef struct { char name[40]; int W, ncol, add, exact, gemm; u32 gx; } rk_t;
#define MC 8

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s model-ptq1.gguf cubin [tensor ...]\n", argv[0]); return 2; }
    if (!ptq1_init_tables()) DIE("PTQ1_0 tables");
    gguf_open(argv[1]);
    const char *defaults[] = {"blk.0.ffn_gate.weight", "blk.0.ffn_up.weight", "blk.0.ffn_down.weight", "blk.0.attn_qkv.weight",
                              "blk.0.ssm_out.weight", "blk.3.attn_q.weight", "blk.3.attn_output.weight"};
    const char **names = argc > 3 ? (const char **)argv + 3 : defaults;
    int nn = argc > 3 ? argc - 3 : (int)(sizeof defaults / sizeof *defaults);
    int reps = getenv("REPS") ? atoi(getenv("REPS")) : 40, rounds = getenv("ROUNDS") ? atoi(getenv("ROUNDS")) : 5;
    if (rounds > 16) rounds = 16;
    nvp_init(0);
    mod_load(&M, argv[2], nvp_vram_mapped);
    u64 lmem = nvp_vram(NVP_LMEM_BYTES);
    PBMEM = nvp_vram_mapped(2u << 20); pb_init(&PB, PBMEM, (u64)(uintptr_t)PBMEM, (2u << 20) / 4);
    QP.cap = NVP_QMD_POOL(4u << 20); QP.mem = nvp_vram_mapped(QP.cap); QP.va = (u64)(uintptr_t)QP.mem; QP.used = 0;
    SEM = nvp_sys(4096); SEM_VA = (u64)(uintptr_t)SEM; *SEM = 0;
    STG = nvp_vram_mapped(STG_SIZE); STG_VA = (u64)(uintptr_t)STG;
    nvp_compute_init(&PB, lmem, NVP_LMEM_BYTES, M.code_va);
    run_now(5.0);
    if (!has_kernel("k_ptq1ra5_set")) DIE("this cubin has no k_ptq1ra5_set (build from PR 36's branch)");
    u64 X = nvp_vram(1 << 17), XQC = nvp_vram((u64)MC * 20480 + 4096), XFC = nvp_vram((u64)MC * 20480 / 32 * 8 + 4096);
    int all_ok = 1; srand(1234);
    // resources per kernel (from the cubin)
    printf("kernel resources (cubin): name regs static-smem ctas/SM spills\n");
    for (int i = 0; i < M.n; i++)
        if (!strncmp(M.k[i].name, "k_ptq1ra", 8)) printf("  %-20s regs %3u smem %6u  %d CTAs/SM (%d warps)  LDL/STL %u\n", M.k[i].name, M.k[i].regs, M.k[i].shmem,
                                                       ctas_per_sm(&M.k[i], 0), ctas_per_sm(&M.k[i], 0) * 8, M.k[i].spills);
    for (int ti = 0; ti < nn; ti++) {
        gt_t *t = gtn(names[ti]);
        if (!t || t->type != PTQ1_TYPE) { printf("%-24s missing or not PTQ1_0, skipped\n", names[ti]); continue; }
        u64 K = t->ne[0], rows = t->ne[1], nb = K / 128;
        if (K % 4096) { printf("%-24s K %llu not a multiple of 4096: ra kernels not used (host falls back), skipped\n", t->name, (unsigned long long)K); continue; }
        const u8 *src = G + G_data + t->off;
        u64 nblk = rows * nb;
        u32 *la = malloc(nblk * 28);
        for (u64 i = 0; i < nblk; i++) ptq1_repack_block(src + i * 28, (u8 *)la + i * 28);
        u64 WA = upload(la, nblk * 28), Y = nvp_vram(((u64)MC * rows * 4 + 0xfff) & ~0xfffull);
        free(la);
        // activations: column c pattern c % 4: 0 random, 1 random with 50x spikes every 61st, 2 all zero, 3 constant 0.75
        float *x = malloc(K * 4);
        for (int c = 0; c < MC; c++) {
            for (u64 i = 0; i < K; i++) {
                float a = 0; for (int j = 0; j < 4; j++) a += frnd();
                int pat = c % 4;
                x[i] = pat == 0 ? a : pat == 1 ? a * ((i * 7 + c) % 61 == 0 ? 50.f : 1.f) : pat == 2 ? 0.f : 0.75f;
            }
            copy_to_gpu(X, x, K * 4);
            params_t p = {0}; P_u64(&p, X); P_u64(&p, XQC + (u64)c * K); P_u64(&p, XFC + (u64)c * K / 32 * 8); P_u32(&p, (u32)K);
            launch("k_quant_q2act", (u32)((K + 255) / 256), 0, &p); run_now(5.0);
        }
        u64 ny = (u64)MC * rows;
        float *y0 = malloc(ny * 4 + 16), *ys = malloc(ny * 4 + 16), *ya = malloc(ny * 4 + 16), *yk = malloc(ny * 4 + 16);
        for (u64 i = 0; i < ny; i++) y0[i] = frnd() * 8.f;
        // references: solo kernels per column (set: ys; add onto y0: ya)
        u32 cw = (u32)(nb * 41 + ((nb + 31) / 32) * 16 + 1);
        for (int add = 0; add < 2; add++)
            for (int c = 0; c < MC; c++) {
                copy_to_gpu(Y, y0, (ny * 4 + 15) & ~15ull);
                // column c's own output slot (Y + c * rows): for add, its own base values y0[c * rows ...]
                u64 yc = Y + (u64)c * rows * 4;
                params_t p = {0}; P_u64(&p, WA); P_u64(&p, XQC + (u64)c * K); P_u64(&p, XFC + (u64)c * K / 32 * 8); P_u64(&p, yc); P_u32(&p, (u32)rows); P_u32(&p, (u32)K);
                launch(add ? "k_ptq1d_add_r8" : "k_ptq1d_r8", (u32)((rows + 63) / 64), 4 * cw, &p); run_now(5.0);
                gpu_read((add ? ya : ys) + (u64)c * rows, yc, (rows * 4 + 15) & ~15ull);
            }
        rk_t kv[160]; int nk = 0;
        static const char *var[] = {"", "_m1", "_m2", "_m3"};
        for (int W = 3; W <= 8; W++)
            for (int add = 0; add < 2; add++) {
                for (int v = 0; v < 4; v++) {
                    char nm[40]; snprintf(nm, sizeof nm, "k_ptq1ra%d_%s%s", W, add ? "add" : "set", var[v]);
                    if (has_kernel(nm) && mod_get(&M, nm)->spills) { printf("  %-20s skipped: %u LDL/STL (spills; refused by nvp)\n", nm, mod_get(&M, nm)->spills); continue; }
                    if (has_kernel(nm)) { rk_t *k = &kv[nk++]; snprintf(k->name, sizeof k->name, "%s", nm); k->W = W; k->ncol = W; k->add = add; k->exact = 1; k->gemm = 0; k->gx = (u32)((rows + 31) / 32); }
                }
                if (W >= 5 && W <= 7) {   // the old RS=2 path: ra8 with ncol = W
                    char nm[40]; snprintf(nm, sizeof nm, "k_ptq1ra8_%s", add ? "add" : "set");
                    rk_t *k = &kv[nk++]; snprintf(k->name, sizeof k->name, "%s", nm); k->W = 8; k->ncol = W; k->add = add; k->exact = 1; k->gemm = 0; k->gx = (u32)((rows + 31) / 32);
                }
                if (!add && has_kernel("k_ptq1g8w4_set")) {   // RS=0 path (GEMM, other float order)
                    rk_t *k = &kv[nk++]; snprintf(k->name, sizeof k->name, "k_ptq1g8w4_set"); k->W = W; k->ncol = W; k->add = 0; k->exact = 0; k->gemm = 1; k->gx = (u32)((rows + 127) / 128);
                }
            }
        u64 nd[160]; double rd[160], tm[160][16], tsolo[2][16];
        for (int v = 0; v < nk; v++) {
            copy_to_gpu(Y, y0, (ny * 4 + 15) & ~15ull);
            params_t p = {0}; P_u64(&p, WA); P_u64(&p, XQC); P_u64(&p, XFC); P_u64(&p, Y); P_u32(&p, (u32)rows); P_u32(&p, (u32)K);
            P_u32(&p, (u32)(kv[v].gemm ? kv[v].W : kv[v].ncol));
            launch(kv[v].name, kv[v].gx, 0, &p); run_now(5.0);
            gpu_read(yk, Y, (ny * 4 + 15) & ~15ull);
            const float *ref = kv[v].add ? ya : ys;
            nd[v] = 0; rd[v] = 0;
            for (u64 i = 0; i < (u64)kv[v].ncol * rows; i++) {
                nd[v] += memcmp(&yk[i], &ref[i], 4) != 0;
                double e = fabs(yk[i] - ref[i]) / (1e-3 + fabs(ref[i])); if (e > rd[v]) rd[v] = e;
            }
            if (!kv[v].gemm) for (u64 i = (u64)kv[v].ncol * rows; i < (u64)MC * rows; i++) nd[v] += memcmp(&yk[i], &y0[i], 4) != 0;   // untouched
            if (kv[v].exact && nd[v]) all_ok = 0;
        }
        for (int r = 0; r < rounds; r++) {
            for (int add = 0; add < 2; add++) {   // solo reference time (one column)
                params_t p = {0}; P_u64(&p, WA); P_u64(&p, XQC); P_u64(&p, XFC); P_u64(&p, Y); P_u32(&p, (u32)rows); P_u32(&p, (u32)K);
                QP.used = 0;
                for (int i = 0; i < reps; i++) launch(add ? "k_ptq1d_add_r8" : "k_ptq1d_r8", (u32)((rows + 63) / 64), 4 * cw, &p);
                double ts = now_s(); run_now(60.0); tsolo[add][r] = (now_s() - ts) / reps;
            }
            for (int vi = 0; vi < nk; vi++) {
                int v = r & 1 ? nk - 1 - vi : vi;
                params_t p = {0}; P_u64(&p, WA); P_u64(&p, XQC); P_u64(&p, XFC); P_u64(&p, Y); P_u32(&p, (u32)rows); P_u32(&p, (u32)K);
                P_u32(&p, (u32)(kv[v].gemm ? kv[v].W : kv[v].ncol));
                QP.used = 0;
                for (int i = 0; i < reps; i++) launch(kv[v].name, kv[v].gx, 0, &p);
                double ts = now_s(); run_now(60.0); tm[v][r] = (now_s() - ts) / reps;
            }
        }
        double med[160], ms[2];
        for (int v = 0; v < nk; v++) { qsort(tm[v], rounds, sizeof(double), cmpd); med[v] = tm[v][rounds / 2]; }
        for (int a = 0; a < 2; a++) { qsort(tsolo[a], rounds, sizeof(double), cmpd); ms[a] = tsolo[a][rounds / 2]; }
        double mb = nblk * 28.0 / 1e6;
        printf("\n%-24s %llu rows x K %llu (%.1f MB). Solo per column: set %.1f us, add %.1f us\n", t->name,
               (unsigned long long)rows, (unsigned long long)K, mb, ms[0] * 1e6, ms[1] * 1e6);
        for (int v = 0; v < nk; v++) {
            const kern_t *k = mod_get(&M, kv[v].name);
            char chk[48];
            if (kv[v].exact) snprintf(chk, sizeof chk, nd[v] ? "BAD %llu differ" : "exact", (unsigned long long)nd[v]);
            else snprintf(chk, sizeof chk, "gemm order (max rel %.0e)", rd[v]);
            int w = kv[v].ncol;
            printf("  w=%d %-20s ncol %d regs %3u %d CTA/SM  %-26s %8.1f us  %6.1f GB/s  vs %d x solo %.3f\n", w, kv[v].name, kv[v].ncol,
                   k->regs, ctas_per_sm(k, 0), chk, med[v] * 1e6, mb / 1e3 / med[v], w, med[v] / (w * ms[kv[v].add]));
        }
        free(x); free(y0); free(ys); free(ya); free(yk);
    }
    printf("\n%s\n", all_ok ? "ALL OK (ra kernels bit-identical per column to the solo kernels, set and add; padding untouched)" : "SOME CHECKS FAILED");
    return all_ok ? 0 : 1;
}
