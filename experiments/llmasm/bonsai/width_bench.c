// width_bench.c - PTQ1_0 mat-vec cost per number of columns (1/2/3/4/8 activation columns sharing one weight read: agents,
// MTP drafts, small prefill tiles) on real 9B tensors: the engine's kernels for each width vs the row-per-lane k_ptq1rt*
// (ptq1_kernels.cuh, lab only, weights in the row-tiled layout). Thread "Cut GPU work per token for ternary Bonsai".
//
// Usage: width_bench MODEL-PTQ1_0.gguf bonsai_kernels.cubin [tensor ...]      env: REPS (40), ROUNDS (3)
// Reference per column = k_ptq1d_r8 on that column alone (the solo decode path). "exact" kernels must match it bit for
// bit in every column (d / c2 / vc / vp / rt); the GEMMs (g8w4, h16r2w4) have another float order: max rel diff shown.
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
        if (QP.used + NVP_QMD_SLOT > QP.cap) QP.used = 0;
        nvp_launch(&PB, &QP, &M, mod_get(&M, "k_copy"), 128, 1, 256, 0, p.b, p.n); run_now(5.0);
    }
}
static void gpu_read(void *dst, u64 src, u64 n) {
    for (u64 o = 0; o < n; o += STG_SIZE) {
        u64 c = n - o < STG_SIZE ? n - o : STG_SIZE;
        params_t p = {0}; P_u64(&p, src + o); P_u64(&p, STG_VA); P_u64(&p, (c + 15) / 16);
        if (QP.used + NVP_QMD_SLOT > QP.cap) QP.used = 0;
        nvp_launch(&PB, &QP, &M, mod_get(&M, "k_copy"), 128, 1, 256, 0, p.b, p.n); run_now(5.0);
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

typedef struct { char name[40]; int W, exact, tiled, gemm; u32 gx, shb; } wk_t;

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s model-ptq1.gguf bonsai_kernels.cubin [tensor ...]\n", argv[0]); return 2; }
    if (!ptq1_init_tables()) DIE("PTQ1_0 tables");
    gguf_open(argv[1]);
    const char *defaults[] = {"blk.0.ffn_gate.weight", "blk.0.ffn_up.weight", "blk.0.ffn_down.weight", "blk.0.attn_qkv.weight",
                              "blk.0.ssm_out.weight", "blk.3.attn_k.weight"};
    const char **names = argc > 3 ? (const char **)argv + 3 : defaults;
    int nn = argc > 3 ? argc - 3 : (int)(sizeof defaults / sizeof *defaults);
    int reps = getenv("REPS") ? atoi(getenv("REPS")) : 40, rounds = getenv("ROUNDS") ? atoi(getenv("ROUNDS")) : 3;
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
    if (!has_kernel("k_ptq1rt4k2_set")) DIE("this cubin has no k_ptq1rt* kernels (build from branch claude/project-thread-lokk39)");
    const int MC = 8;
    u64 X = nvp_vram(1 << 17), XQC = nvp_vram((u64)MC * 20480 + 4096), XFC = nvp_vram((u64)MC * 20480 / 32 * 8 + 4096);
    int all_ok = 1; srand(99);
    for (int ti = 0; ti < nn; ti++) {
        gt_t *t = gtn(names[ti]);
        if (!t || t->type != PTQ1_TYPE) { printf("%-24s missing or not PTQ1_0, skipped\n", names[ti]); continue; }
        u64 K = t->ne[0], rows = t->ne[1], nb = K / 128;
        if (nb % 32 || rows % 32) { printf("%-24s K/128 or rows not a multiple of 32, skipped\n", t->name); continue; }
        const u8 *src = G + G_data + t->off;
        u64 nblk = rows * nb;
        u32 *la = malloc(nblk * 28), *lt = malloc(nblk * 28);
        for (u64 i = 0; i < nblk; i++) ptq1_repack_block(src + i * 28, (u8 *)la + i * 28);
        for (u64 T = 0; T < rows / 32; T++) for (u64 b = 0; b < nb; b++) for (int j = 0; j < 7; j++) for (int l = 0; l < 32; l++)
            lt[((T * nb + b) * 7 + j) * 32 + l] = la[((T * 32 + l) * nb + b) * 7 + j];
        u64 WA = upload(la, nblk * 28), WT = upload(lt, nblk * 28), Y = nvp_vram(((u64)MC * rows * 4 + 0xfff) & ~0xfffull);
        free(la); free(lt);
        float *x = malloc(K * 4);
        for (int c = 0; c < MC; c++) {
            for (u64 i = 0; i < K; i++) { float a = 0; for (int j = 0; j < 4; j++) a += (float)rand() / RAND_MAX - 0.5f; x[i] = a * (1 + 3 * ((i + 7 * c) % 97 == 0)); }
            copy_to_gpu(X, x, K * 4);
            params_t p = {0}; P_u64(&p, X); P_u64(&p, XQC + (u64)c * K); P_u64(&p, XFC + (u64)c * K / 32 * 8); P_u32(&p, (u32)K);
            launch("k_quant_q2act", (u32)((K + 255) / 256), 0, &p); run_now(5.0);
        }
        // reference: k_ptq1d_r8 per column
        u32 cw = (u32)(nb * 41 + ((nb + 31) / 32) * 16 + 1);
        float *yr = malloc((u64)MC * rows * 4 + 16), *yk = malloc((u64)MC * rows * 4 + 16);
        for (int c = 0; c < MC; c++) {
            params_t p = {0}; P_u64(&p, WA); P_u64(&p, XQC + (u64)c * K); P_u64(&p, XFC + (u64)c * K / 32 * 8); P_u64(&p, Y); P_u32(&p, (u32)rows); P_u32(&p, (u32)K);
            launch("k_ptq1d_r8", (u32)((rows + 63) / 64), 4 * cw, &p); run_now(5.0);
            gpu_read(yr + (u64)c * rows, Y, (rows * 4 + 15) & ~15ull);
        }
        // kernel list per width
        wk_t kv[64]; int nk = 0;
        #define ADD(NM, W_, EX, TL, GM, GX, SH) do { if (has_kernel(NM)) { wk_t *k_ = &kv[nk++]; snprintf(k_->name, sizeof k_->name, "%s", NM); \
            k_->W = W_; k_->exact = EX; k_->tiled = TL; k_->gemm = GM; k_->gx = GX; k_->shb = SH; } } while (0)
        ADD("k_ptq1d_r8", 1, 1, 0, 0, (u32)((rows + 63) / 64), 4 * cw);
        ADD("k_ptq1d_r4", 1, 1, 0, 0, (u32)((rows + 31) / 32), 4 * cw);
        ADD("k_ptq1rt1k4_set", 1, 1, 1, 0, (u32)((rows + 63) / 64), 0);
        ADD("k_ptq1rs1k4_set", 1, 1, 1, 0, (u32)((rows + 63) / 64), 0);
        ADD("k_ptq1rs1k8_set", 1, 1, 1, 0, (u32)((rows + 31) / 32), 0);
        ADD("k_ptq1rsn1k8_set", 1, 1, 0, 0, (u32)((rows + 31) / 32), 0);
        if (8 * cw <= 49152) ADD("k_ptq1c2_set", 2, 1, 0, 0, (u32)((rows + 31) / 32), 8 * cw);
        if (8 * 44 * nb <= 49152) ADD("k_ptq1vc2_set", 2, 1, 0, 0, (u32)((rows + 31) / 32), (u32)(8 * 44 * nb));
        ADD("k_ptq1rt2k4_set", 2, 1, 1, 0, (u32)((rows + 63) / 64), 0);
        ADD("k_ptq1rs2k4_set", 2, 1, 1, 0, (u32)((rows + 63) / 64), 0);
        ADD("k_ptq1rs2k8_set", 2, 1, 1, 0, (u32)((rows + 31) / 32), 0);
        ADD("k_ptq1rsn2k8_set", 2, 1, 0, 0, (u32)((rows + 31) / 32), 0);
        for (int w = 3; w <= 4; w++) {
            char nm[40];
            if (4ull * w * 44 * nb <= 49152) { snprintf(nm, sizeof nm, "k_ptq1vc%d_set", w); ADD(nm, w, 1, 0, 0, (u32)((rows + 31) / 32), (u32)(4 * w * 44 * nb)); }
            else { u32 mx = 49152 / (4 * w * 44), ph = (u32)((nb + mx - 1) / mx), nbp = (u32)((nb + ph - 1) / ph);
                   snprintf(nm, sizeof nm, "k_ptq1vp%d_set", w); ADD(nm, w, 1, 0, 0, (u32)((rows + 31) / 32), 4 * w * 44 * nbp); }
        }
        ADD("k_ptq1rs3k8_set", 3, 1, 1, 0, (u32)((rows + 31) / 32), 0);
        ADD("k_ptq1rsn3k8_set", 3, 1, 0, 0, (u32)((rows + 31) / 32), 0);
        ADD("k_ptq1rt4k4_set", 4, 1, 1, 0, (u32)((rows + 63) / 64), 0);
        ADD("k_ptq1rs4k4_set", 4, 1, 1, 0, (u32)((rows + 63) / 64), 0);
        ADD("k_ptq1rs4k8_set", 4, 1, 1, 0, (u32)((rows + 31) / 32), 0);
        ADD("k_ptq1rsn4k8_set", 4, 1, 0, 0, (u32)((rows + 31) / 32), 0);
        ADD("k_ptq1g8w4_set", 2, 0, 0, 1, (u32)((rows + 127) / 128), 0);
        ADD("k_ptq1g8w4_set", 4, 0, 0, 1, (u32)((rows + 127) / 128), 0);
        ADD("k_ptq1g8w4_set", 8, 0, 0, 1, (u32)((rows + 127) / 128), 0);
        ADD("k_ptq1h16r2w4_set", 8, 0, 0, 1, (u32)((rows + 255) / 256), 0);
        ADD("k_ptq1rt8k4_set", 8, 1, 1, 0, (u32)((rows + 63) / 64), 0);
        ADD("k_ptq1rs8k8_set", 8, 1, 1, 0, (u32)((rows + 31) / 32), 0);
        ADD("k_ptq1rsn8k8_set", 8, 1, 0, 0, (u32)((rows + 31) / 32), 0);
        ADD("k_ptq1g8w4_set", 3, 0, 0, 1, (u32)((rows + 127) / 128), 0);
        u64 nd[64]; double rd[64], tm[64][16];
        for (int v = 0; v < nk; v++) {
            params_t p = {0}; P_u64(&p, kv[v].tiled ? WT : WA); P_u64(&p, XQC); P_u64(&p, XFC); P_u64(&p, Y); P_u32(&p, (u32)rows); P_u32(&p, (u32)K);
            if (kv[v].gemm) P_u32(&p, (u32)kv[v].W);
            launch(kv[v].name, kv[v].gx, kv[v].shb, &p); run_now(5.0);
            gpu_read(yk, Y, ((u64)kv[v].W * rows * 4 + 15) & ~15ull);
            nd[v] = 0; rd[v] = 0;
            for (u64 i = 0; i < (u64)kv[v].W * rows; i++) {
                nd[v] += memcmp(&yk[i], &yr[i], 4) != 0;
                double e = fabs(yk[i] - yr[i]) / (1e-3 + fabs(yr[i])); if (e > rd[v]) rd[v] = e;
            }
            if (kv[v].exact && nd[v]) all_ok = 0;
            if (!kv[v].exact && rd[v] > 5e-4) all_ok = 0;
        }
        for (int r = 0; r < rounds; r++) for (int vi = 0; vi < nk; vi++) {
            int v = r & 1 ? nk - 1 - vi : vi;
            params_t p = {0}; P_u64(&p, kv[v].tiled ? WT : WA); P_u64(&p, XQC); P_u64(&p, XFC); P_u64(&p, Y); P_u32(&p, (u32)rows); P_u32(&p, (u32)K);
            if (kv[v].gemm) P_u32(&p, (u32)kv[v].W);
            QP.used = 0;
            for (int i = 0; i < reps; i++) launch(kv[v].name, kv[v].gx, kv[v].shb, &p);
            double ts = now_s(); run_now(60.0); tm[v][r] = (now_s() - ts) / reps;
        }
        double med[64];
        for (int v = 0; v < nk; v++) { qsort(tm[v], rounds, sizeof(double), cmpd); med[v] = tm[v][rounds / 2]; }
        double mb = nblk * 28.0 / 1e6;
        printf("\n%-24s %llu rows x K %llu (%.1f MB). Reference per column: k_ptq1d_r8 alone = %.1f us\n", t->name,
               (unsigned long long)rows, (unsigned long long)K, mb, med[0] * 1e6);
        for (int W = 1; W <= 8; W++) {
            double best_exact_engine = 0;
            for (int v = 0; v < nk; v++) if (kv[v].W == W && kv[v].exact && !kv[v].tiled && (!best_exact_engine || med[v] < best_exact_engine)) best_exact_engine = med[v];
            for (int v = 0; v < nk; v++) {
                if (kv[v].W != W) continue;
                const kern_t *k = mod_get(&M, kv[v].name); int cps = ctas_per_sm(k, kv[v].shb);
                char chk[48];
                if (kv[v].exact) snprintf(chk, sizeof chk, nd[v] ? "BAD %llu differ" : "exact", (unsigned long long)nd[v]);
                else snprintf(chk, sizeof chk, "gemm order (max rel %.0e)", rd[v]);
                printf("  W=%d %-18s regs %3u occ %3d%%  %-26s %8.1f us  %7.1f us/col  %6.1f GB/s  vs %d x solo %.3f",
                       W, kv[v].name, k->regs, cps * 800 / 64, chk, med[v] * 1e6, med[v] * 1e6 / W, mb / 1e3 / med[v], W, med[v] / (W * med[0]));
                if (best_exact_engine) printf("  vs best exact engine %.3f", med[v] / best_exact_engine);
                printf("\n");
            }
        }
        free(x); free(yr); free(yk);
    }
    printf("\n%s\n", all_ok ? "ALL OK (exact kernels bit-identical per column to k_ptq1d_r8 alone; GEMMs within 5e-4)" : "SOME CHECKS FAILED");
    return all_ok ? 0 : 1;
}
