// sysmem_probe.c - upstream-study Stage 1 (2026-12-13), tickets X1 and M1 (unit part).
//
// X1 (zero-copy weights probe): every PTQ1_0 mat-vec of one or more transformer layers of a PTQ1_0 GGUF is uploaded
// twice, once to VRAM and once to pinned system memory mapped into the GPU (nvp_sys: NV01_MEMORY_SYSTEM, CPU
// pointer == GPU VA), and run through the served 1-column decode kernel (k_ptq1d_r8, BONSAI_PTQ1_DYN default)
// from both. Per tensor: bit identity (sysmem output == VRAM output), cold time (first launch after the upload),
// warm time (median of ROUNDS x REPS launches), effective GB/s; and a staged alternative (k_copy sysmem -> VRAM).
// Per layer: bytes moved off the GPU, the added decode time per token, and a projection for 1, 2 and 3 layers,
// reported as two separate quantities: VRAM recovered (MiB and fp16 K/V positions it would hold) and decode
// throughput lost (from BASE_TOKS, the measured tok/s of the served config). Nothing in the engine changes.
//
// M1 (unit part): per-column bit identity of every multi-column PTQ1_0 mat-vec the server can pick
// (k_ptq1c2 / vc2 / tc2, k_ptq1ra3 / ra4, k_ptq1c3 / c4, and the old fallback GEMM k_ptq1g8w4 at T = 2, 3, 4)
// against k_ptq1d_r8 run on each column alone, on real tensors (so both K % 4096 == 0 shapes of the 9B and the
// 27B's K 5120 / 17408). Exact kernels must show 0 differing values; the result for g8w4 is what the identity
// guard in bonsai_serve.c (gemvc) protects against.
//
// Usage: sysmem_probe MODEL.gguf bonsai_kernels.cubin
//   LAYERS=0,3 (default; one DeltaNet layer and one attention layer on Qwen3.5 / Bonsai), REPS=20, ROUNDS=5,
//   BASE_TOKS=<served decode tok/s> (projection; default 17.8 = 27B PTQ1_0), NO_SYS=1 / NO_IDENT=1 skip a part.
#include "../pascal/nvp.h"
#include <math.h>
#include "../pascal/gguf_min.h"
#include "ptq1_repack.h"

static module_t M; static qpool_t QP; static pb_t PB; static u32 *PBMEM; static volatile u32 *SEM; static u64 SEM_VA; static u32 SEQ;
static u8 *STG; static u64 STG_VA; static const u64 STG_SIZE = 4u << 20;
static void run_now(double timeout) {
    pb_sem_release(&PB, SEM_VA, ++SEQ);
    nvp_submit(&PB, 0, PB.n);
    nvp_wait(SEM, SEQ, timeout, "run");
    PB.n = 0; QP.used = 0;
}
static int has_kernel(const char *name) { for (int i = 0; i < M.n; i++) if (!strcmp(M.k[i].name, name)) return 1; return 0; }
static void L(const char *k, u32 gx, u32 shb, params_t *p) {
    if (QP.used + 768 > QP.cap) DIE("qpool full");
    nvp_launch(&PB, &QP, &M, mod_get(&M, k), gx, 1, 256, shb, p->b, p->n);
}
static void kcopy(u64 src, u64 dst, u64 n) { params_t p = {0}; P_u64(&p, src); P_u64(&p, dst); P_u64(&p, (n + 15) / 16); L("k_copy", 128, 0, &p); }
static void copy_to_gpu(u64 dst, const void *src, u64 n) {
    for (u64 o = 0; o < n; o += STG_SIZE) {
        u64 c = n - o < STG_SIZE ? n - o : STG_SIZE;
        memcpy(STG, (const u8 *)src + o, c); wmb();
        kcopy(STG_VA, dst + o, c); run_now(5.0);
    }
}
static void gpu_read(void *dst, u64 src, u64 n) {
    for (u64 o = 0; o < n; o += STG_SIZE) {
        u64 c = n - o < STG_SIZE ? n - o : STG_SIZE;
        kcopy(src + o, STG_VA, c); run_now(5.0);
        memcpy((u8 *)dst + o, STG, c);
    }
}
static int cmpd(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return x < y ? -1 : x > y; }
static u32 cw_of(u64 K) { u32 nbk = (u32)(K / 128); return nbk * 41 + ((nbk + 31) / 32) * 16 + 1; }   // PTQ1C2_CW

// served 1-column kernel on column c (activations XQC + c K, XFC + c K/32 float2), output y
static u64 XQC, XFC;
static void d_r8(u64 W, u64 rows, u64 K, int c, u64 y) {
    params_t p = {0}; P_u64(&p, W); P_u64(&p, XQC + (u64)c * K); P_u64(&p, XFC + (u64)c * (K / 32) * 8); P_u64(&p, y);
    P_u32(&p, (u32)rows); P_u32(&p, (u32)K);
    L("k_ptq1d_r8", (u32)((rows + 63) / 64), 4 * cw_of(K), &p);
}
// median warm time of REPS launches (ROUNDS rounds), seconds per launch
static int REPS = 20, ROUNDS = 5;
static double warm(u64 W, u64 rows, u64 K, u64 y) {
    double t[64]; int R = ROUNDS > 64 ? 64 : ROUNDS;
    for (int r = 0; r < R; r++) {
        for (int i = 0; i < REPS; i++) d_r8(W, rows, K, 0, y);
        double ts = now_s(); run_now(30.0); t[r] = (now_s() - ts) / REPS;
    }
    qsort(t, R, sizeof *t, cmpd); return t[R / 2];
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s model.gguf bonsai_kernels.cubin\n", argv[0]); return 2; }
    if (!ptq1_init_tables()) DIE("PTQ1_0 encode tables incomplete");
    gguf_open(argv[1]);
    if (getenv("REPS")) REPS = atoi(getenv("REPS"));
    if (getenv("ROUNDS")) ROUNDS = atoi(getenv("ROUNDS"));
    double base = getenv("BASE_TOKS") ? atof(getenv("BASE_TOKS")) : 17.8;
    const char *layers_s = getenv("LAYERS") ? getenv("LAYERS") : "0,3";
    int no_sys = getenv("NO_SYS") != NULL, no_ident = getenv("NO_IDENT") != NULL;

    nvp_init(0);
    mod_load(&M, argv[2], nvp_vram_mapped);
    u64 lmem = nvp_vram(NVP_LMEM_BYTES);
    PBMEM = nvp_vram_mapped(2u << 20); pb_init(&PB, PBMEM, (u64)(uintptr_t)PBMEM, (2u << 20) / 4);
    QP.mem = nvp_vram_mapped(4u << 20); QP.va = (u64)(uintptr_t)QP.mem; QP.cap = 4u << 20; QP.used = 0;
    SEM = nvp_sys(4096); SEM_VA = (u64)(uintptr_t)SEM; *SEM = 0;
    STG = nvp_vram_mapped(STG_SIZE); STG_VA = (u64)(uintptr_t)STG;
    nvp_compute_init(&PB, lmem, NVP_LMEM_BYTES, M.code_va);
    run_now(5.0);
    if (!has_kernel("k_ptq1d_r8")) DIE("cubin has no k_ptq1d_r8");

    // whole-model facts for the projection: bytes per layer, attention layers, fp16 K/V bytes per position
    int nlayer = 0; u64 kv_pos = 0; int natt = 0;
    for (int i = 0; i < GN; i++) {
        int l; char rest[96];
        if (sscanf(GT[i].name, "blk.%d.%95s", &l, rest) == 2) {
            if (l + 1 > nlayer) nlayer = l + 1;
            if (!strcmp(rest, "attn_k.weight")) { kv_pos += 2ull * GT[i].ne[1] * 2; natt++; }   // K and V, fp16
        }
    }
    printf("model %s: %d layers, %d attention layers, fp16 K/V %.1f KiB per position\n", argv[1], nlayer, natt, kv_pos / 1024.0);

    // 4 activation columns (k_quant_q2act layout), K up to 20480
    const u64 KMAX = 20480;
    u64 X = nvp_vram(KMAX * 4); XQC = nvp_vram(4 * KMAX); XFC = nvp_vram(4 * (KMAX / 32) * 8);
    u64 Y0 = nvp_vram(4ull << 20), Y1 = nvp_vram(4ull << 20), YC = nvp_vram(16ull << 20);
    float *x = malloc(KMAX * 4);
    srand(4242);
    int all_ok = 1;

    // ---- per layer ----
    char lbuf[256]; snprintf(lbuf, sizeof lbuf, "%s", layers_s);
    double per_layer_added[16], per_layer_bytes[16]; int nl = 0; int layer_ids[16];
    for (char *tok = strtok(lbuf, ","); tok && nl < 16; tok = strtok(NULL, ",")) {
        int lay = atoi(tok); char pre[32]; snprintf(pre, sizeof pre, "blk.%d.", lay);
        u64 lbytes = 0, lbytes_ptq1 = 0, other = 0;
        double vram_s = 0, sys_s = 0, sys_cold_s = 0, vram_cold_s = 0, stage_s = 0;
        printf("\n== layer %d ==\n", lay);
        for (int ti = 0; ti < GN; ti++) {
            gt_t *t = &GT[ti];
            if (strncmp(t->name, pre, strlen(pre))) continue;
            lbytes += t->bytes;
            if (t->type != PTQ1_TYPE) { other += t->bytes; continue; }
            u64 K = t->ne[0], rows = t->ne[1], nb = K / 128;
            if (K % 128 || K > 17408 || rows > (1u << 20)) { printf("%-28s %llux%llu: unsupported shape, counted as other\n", t->name, (unsigned long long)K, (unsigned long long)rows); other += t->bytes; continue; }
            lbytes_ptq1 += t->bytes;
            const u8 *src = G + G_data + t->off;
            u64 rb = nb * PTQ1_BLOCK_BYTES, bytes = rows * rb, padded = ((bytes + 15) & ~15ull) + 16;
            u8 *rp = malloc(padded); memset(rp, 0, padded);
            for (u64 i = 0; i < rows * nb; i++) ptq1_repack_block(src + i * PTQ1_BLOCK_BYTES, rp + i * PTQ1_BLOCK_BYTES);
            u64 WV = nvp_vram((padded + 0xfff) & ~0xfffull);
            copy_to_gpu(WV, rp, padded);
            // 4 activation columns
            for (int c = 0; c < 4; c++) {
                for (u64 i = 0; i < K; i++) { float a = 0; for (int j = 0; j < 4; j++) a += (float)rand() / RAND_MAX - 0.5f; x[i] = a * (1 + 3 * ((i + 5 * c) % 97 == 0)); }
                copy_to_gpu(X, x, K * 4);
                params_t p = {0}; P_u64(&p, X); P_u64(&p, XQC + (u64)c * K); P_u64(&p, XFC + (u64)c * (K / 32) * 8); P_u32(&p, (u32)K);
                L("k_quant_q2act", (u32)((K + 255) / 256), 0, &p); run_now(5.0);
            }
            double gb = bytes / 1e9;
            printf("%-28s %6llu x %-6llu %7.2f MB\n", t->name, (unsigned long long)rows, (unsigned long long)K, bytes / 1e6);
            float *ref = malloc(4 * rows * 4 + 16), *got = malloc(4 * rows * 4 + 16);
            for (int c = 0; c < 4; c++) { d_r8(WV, rows, K, c, Y0); run_now(5.0); gpu_read(ref + (u64)c * rows, Y0, (rows * 4 + 15) & ~15ull); }

            // ---- M1 unit: per-column identity of the multi-column kernels vs k_ptq1d_r8 per column ----
            if (!no_ident) {
                u32 cw = cw_of(K), nbk = (u32)nb;
                struct { const char *k; int T; int kind; } kv[] = {   // kind 0: c-template (smem 4 T cw), 1: vc2 (8*44*nbk), 2: ra (ncol arg, K%4096), 3: GEMM g8w4
                    {"k_ptq1c2_set", 2, 0}, {"k_ptq1vc2_set", 2, 1}, {"k_ptq1tc2_set", 2, 0}, {"k_ptq1c3_set", 3, 0}, {"k_ptq1c4_set", 4, 0},
                    {"k_ptq1ra3_set", 3, 2}, {"k_ptq1ra4_set", 4, 2}, {"k_ptq1g8w4_set", 2, 3}, {"k_ptq1g8w4_set", 3, 3}, {"k_ptq1g8w4_set", 4, 3}};
                for (unsigned v = 0; v < sizeof kv / sizeof *kv; v++) {
                    const char *k = kv[v].k; int T = kv[v].T, kind = kv[v].kind;
                    if (!has_kernel(k)) { printf("    ident %-16s T=%d not in this cubin\n", k, T); continue; }
                    u32 shb = 0, gx = (u32)((rows + 31) / 32);
                    if (kind == 0) { shb = 4 * T * cw; if (shb > 49152) { printf("    ident %-16s T=%d n/a (needs %u B shared > 48 KiB; the server never picks it here)\n", k, T, shb); continue; } }
                    if (kind == 1) shb = 8 * 44 * nbk;
                    if (kind == 2 && K % 4096) { printf("    ident %-16s T=%d n/a (K %% 4096 != 0; the server falls back -> identity guard)\n", k, T); continue; }
                    if (kind == 3) gx = (u32)((rows + 127) / 128);
                    params_t p = {0}; P_u64(&p, WV); P_u64(&p, XQC); P_u64(&p, XFC); P_u64(&p, YC); P_u32(&p, (u32)rows); P_u32(&p, (u32)K);
                    if (kind >= 2) P_u32(&p, (u32)T);
                    L(k, gx, shb, &p); run_now(5.0);
                    gpu_read(got, YC, ((u64)T * rows * 4 + 15) & ~15ull);
                    u64 nd = 0; double md = 0; int firstc = -1; u64 firstr = 0;
                    for (int c = 0; c < T; c++) for (u64 r = 0; r < rows; r++) {
                        float a = got[(u64)c * rows + r], b = ref[(u64)c * rows + r];
                        if (memcmp(&a, &b, 4)) { if (!nd) { firstc = c; firstr = r; } nd++; double d = fabs((double)a - b) / (1e-6 + fabs(b)); if (d > md) md = d; }
                    }
                    // must be exact: every kernel the server picks for this shape (c3 / c4 only where K % 4096 == 0 since
                    // run 1 of 2026-12-13 found k_ptq1c4 not exact at K 5120; g8w4 is never picked any more)
                    int exact_expected = kind != 3 && !(kind == 0 && T >= 3 && K % 4096);
                    if (nd && exact_expected) all_ok = 0;
                    if (nd) printf("    ident %-16s T=%d %s: %llu of %llu values differ from k_ptq1d_r8 per column (first col %d row %llu; max rel %.1e)\n", k, T,
                                   exact_expected ? "BAD" : "not exact (expected; the server does not pick it for this shape)", (unsigned long long)nd, (unsigned long long)(T * rows), firstc, (unsigned long long)firstr, md);
                    else printf("    ident %-16s T=%d exact (0 of %llu values differ)\n", k, T, (unsigned long long)(T * rows));
                }
            }

            // ---- X1: the same matrix from mapped system memory ----
            if (!no_sys) {
                u8 *ws = nvp_sys((padded + 0xfff) & ~0xfffull); u64 WS = (u64)(uintptr_t)ws;
                memcpy(ws, rp, padded); wmb();
                // cold = first launch from each placement right after its upload (the identity reference already ran on
                // WV, so VRAM cold uses a fresh second copy WV2)
                u64 WV2 = nvp_vram((padded + 0xfff) & ~0xfffull); copy_to_gpu(WV2, rp, padded);
                double ts = now_s(); d_r8(WV2, rows, K, 0, Y1); run_now(5.0); double vc = now_s() - ts;
                ts = now_s(); d_r8(WS, rows, K, 0, Y1); run_now(5.0); double sc = now_s() - ts;
                gpu_read(got, Y1, (rows * 4 + 15) & ~15ull);
                u64 nd = 0; for (u64 r = 0; r < rows; r++) nd += memcmp(&got[r], &ref[r], 4) != 0;
                if (nd) all_ok = 0;
                double vw = warm(WV, rows, K, Y1), sw = warm(WS, rows, K, Y1);
                // staged alternative: k_copy sysmem -> VRAM of the whole matrix (what a streaming ring would pay per token)
                double st[64]; int R = ROUNDS > 64 ? 64 : ROUNDS;
                for (int r = 0; r < R; r++) { ts = now_s(); kcopy(WS, WV2, padded); run_now(30.0); st[r] = now_s() - ts; }
                qsort(st, R, sizeof *st, cmpd); double sg = st[R / 2];
                printf("    x1 sysmem %s (%llu of %llu rows differ from VRAM)  VRAM warm %8.1f us %6.1f GB/s cold %8.1f us | sysmem warm %8.1f us %6.2f GB/s cold %8.1f us (%.1fx warm VRAM) | staged copy %8.1f us %6.2f GB/s\n",
                       nd ? "BAD" : "ok ", (unsigned long long)nd, (unsigned long long)rows, vw * 1e6, gb / vw, vc * 1e6, sw * 1e6, gb / sw, sc * 1e6, sw / vw, sg * 1e6, gb / sg);
                vram_s += vw; sys_s += sw; vram_cold_s += vc; sys_cold_s += sc; stage_s += sg;
            }
            free(ref); free(got); free(rp);
        }
        printf("layer %d: %.1f MiB total, %.1f MiB PTQ1_0 mat-vecs, %.1f MiB other (norms, f32/Q8 tensors: not measured)\n", lay, lbytes / 1048576.0, lbytes_ptq1 / 1048576.0, other / 1048576.0);
        if (!no_sys && lbytes_ptq1) {
            double added = sys_s - vram_s;
            printf("LAYER %d PTQ1_0 mat-vecs per token: VRAM %.2f ms, sysmem %.2f ms (cold %.2f ms; VRAM cold %.2f ms), staged copy %.2f ms -> zero-copy adds %.2f ms per token per layer\n",
                   lay, vram_s * 1e3, sys_s * 1e3, sys_cold_s * 1e3, vram_cold_s * 1e3, stage_s * 1e3, added * 1e3);
            per_layer_added[nl] = added; per_layer_bytes[nl] = (double)lbytes_ptq1; layer_ids[nl] = lay; nl++;
        }
    }
    // ---- projection: 1, 2, 3 layers moved (two quantities, reported separately) ----
    if (nl) {
        printf("\nPROJECTION (BASE_TOKS %.1f tok/s; one decode token reads each moved layer's mat-vecs once; MTP verify passes read them once per pass)\n", base);
        for (int i = 0; i < nl; i++) for (int n = 1; n <= 3; n++) {
            double mib = n * per_layer_bytes[i] / 1048576.0, pos = kv_pos ? n * per_layer_bytes[i] / (double)kv_pos : 0;
            double tps = 1.0 / (1.0 / base + n * per_layer_added[i]);
            printf("  %d x layer-%d-like: VRAM recovered %7.1f MiB (= %6.0f fp16 K/V positions) | decode %5.2f -> %5.2f tok/s (-%.1f%%, +%.2f ms/token)\n",
                   n, layer_ids[i], mib, pos, base, tps, 100 * (1 - tps / base), n * per_layer_added[i] * 1e3);
        }
    }
    printf("\n%s\n", all_ok ? "SYSMEM_PROBE: ALL OK (exact kernels exact; sysmem output == VRAM output)" : "SYSMEM_PROBE: SOME CHECKS FAILED");
    return all_ok ? 0 : 1;
}
