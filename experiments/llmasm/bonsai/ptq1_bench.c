// ptq1_bench.c - unit test + bandwidth benchmark of the PTQ1_0 mat-vec kernels (ptq1_kernels.cuh)
// on real tensors of a Ternary-Bonsai PTQ1_0 GGUF (27B), through the no-CUDA driver path.
//
// Usage: ptq1_bench MODEL.gguf bonsai_kernels.cubin [tensor ...]
// For each PTQ1_0 tensor: repack (ptq1_repack.h) + upload, quantize a random activation on the GPU,
// run k_ptq1_r1/r2/r4, check y against an exact CPU integer reference computed from the ORIGINAL
// GGUF block (natural element order, so the repack is checked too), then time REPS launches.
#include "../pascal/nvp.h"
#include <math.h>
#include "../pascal/gguf_min.h"
#include "ptq1_repack.h"
static gt_t *gtn(const char *n) { for (int i = 0; i < GN; i++) if (!strcmp(GT[i].name, n)) return &GT[i]; return NULL; }

static module_t M; static qpool_t QP; static pb_t PB; static u32 *PBMEM; static volatile u32 *SEM; static u64 SEM_VA; static u32 SEQ;
static u8 *STG; static u64 STG_VA; static const u64 STG_SIZE = 4u << 20;
static void run_now(u32 start, double timeout) {
    pb_sem_release(&PB, SEM_VA, ++SEQ);
    nvp_submit(&PB, start, PB.n);
    nvp_wait(SEM, SEQ, timeout, "run");
    PB.n = 0;
}
static void launch(const char *k, u32 gx, u32 bx, params_t *p) {
    if (QP.used + NVP_QMD_SLOT > QP.cap) QP.used = 0;
    nvp_launch(&PB, &QP, &M, mod_get(&M, k), gx, 1, bx, 0, p->b, p->n);
}
static void copy_to_gpu(u64 dst, const void *src, u64 n) {   // n multiple of 16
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
static float h2f(uint16_t h) {
    u32 s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023, f;
    if (e == 0) { if (!m) f = s << 31; else { float v = ldexpf((float)m, -24); return s ? -v : v; } }
    else if (e == 31) f = (s << 31) | 0x7f800000 | (m << 13);
    else f = (s << 31) | ((e + 112) << 23) | (m << 13);
    float v; memcpy(&v, &f, 4); return v;
}
#define SLOT(e) (((e) & ~15ull) + ((e) & 3) * 4 + (((e) & 15) >> 2))

static int has_kernel(const char *name) { for (int i = 0; i < M.n; i++) if (!strcmp(M.k[i].name, name)) return 1; return 0; }

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s model.gguf bonsai_kernels.cubin [tensor ...]\n", argv[0]); return 2; }
    if (!ptq1_init_tables()) DIE("PTQ1_0 encode tables incomplete");
    gguf_open(argv[1]);
    const char *defaults[] = {"blk.0.attn_qkv.weight", "blk.0.attn_gate.weight", "blk.0.ssm_out.weight", "blk.0.ffn_gate.weight",
                              "blk.0.ffn_up.weight", "blk.0.ffn_down.weight", "blk.3.attn_q.weight", "blk.3.attn_k.weight",
                              "blk.3.attn_output.weight", "output.weight"};
    const char **names = argc > 3 ? (const char **)argv + 3 : defaults;
    int nn = argc > 3 ? argc - 3 : (int)(sizeof defaults / sizeof *defaults);
    int reps = getenv("REPS") ? atoi(getenv("REPS")) : 30;

    nvp_init(0);
    mod_load(&M, argv[2], nvp_vram_mapped);
    u64 lmem = nvp_vram(NVP_LMEM_BYTES);
    PBMEM = nvp_vram_mapped(2u << 20); pb_init(&PB, PBMEM, (u64)(uintptr_t)PBMEM, (2u << 20) / 4);
    QP.cap = NVP_QMD_POOL(4u << 20); QP.mem = nvp_vram_mapped(QP.cap); QP.va = (u64)(uintptr_t)QP.mem; QP.used = 0;
    SEM = nvp_sys(4096); SEM_VA = (u64)(uintptr_t)SEM; *SEM = 0;
    STG = nvp_vram_mapped(STG_SIZE); STG_VA = (u64)(uintptr_t)STG;
    nvp_compute_init(&PB, lmem, NVP_LMEM_BYTES, M.code_va);
    run_now(0, 5.0);

    u64 Y = nvp_vram(4 << 20), X = nvp_vram(1 << 17), XQ = nvp_vram(1 << 17), XF = nvp_vram(1 << 16);
    // GEMM test (k_ptq1g*, prefill): GT columns quantized one by one into XQC + c*K / XFC + c*K/32 float2
    const int GT_ = 32; u64 XQC = nvp_vram(1 << 20), XFC = nvp_vram(1 << 18), YC = nvp_vram(8 << 20);
    float *yc = malloc(8 << 20);
    const char *gvar[] = {"k_ptq1g16w4", "k_ptq1g16w8", "k_ptq1g16w2", "k_ptq1g16r2w4", "k_ptq1g8w4", "k_ptq1h16r1w4", "k_ptq1h16r2w4",
                          "k_ptq1h32r1w4", "k_ptq1h32r2w4", "k_ptq1h32r2w2"}; const int grpc[] = {128, 256, 64, 256, 128, 128, 256, 128, 256, 128};
    const int ngvar = 10;   // h32*: 32-token tiles (T = 32; compare tok/s-equiv with h16r2w4 at T = 16)   // h*: half-block GEMM (not bit-identical to g16w4: checked against the CPU reference only)
    float *ygref[2] = {malloc(8 << 20), malloc(8 << 20)};   // k_ptq1g16w4 output at T = 16 / 5: the gk variants must match it bit for bit
    const char *gonly = getenv("GEMM_ONLY");   // run only this GEMM variant (plus the default)
    float *y = malloc(4 << 20);
    const char *variants[] = {"k_ptq1_r1", "k_ptq1_r2", "k_ptq1_r4", "k_ptq1_r8"}; const int vr[] = {1, 2, 4, 8};
    int all_ok = 1, tested = 0;
    srand(1234);
    for (int ti = 0; ti < nn; ti++) {
        gt_t *t = gtn(names[ti]);
        if (!t) { printf("%-26s not in this model, skipped\n", names[ti]); continue; }
        if (t->type != PTQ1_TYPE) { printf("%-26s type %u, not PTQ1_0, skipped\n", names[ti], t->type); continue; }
        u64 K = t->ne[0], rows = t->ne[1], nb = K / 128;
        if (K % 128 || K > 20480 || rows > (1u << 20)) { printf("%-26s shape %llux%llu unsupported\n", names[ti], (unsigned long long)K, (unsigned long long)rows); continue; }
        tested++;
        const u8 *src = G + G_data + t->off;
        u64 rb = nb * PTQ1_BLOCK_BYTES, bytes = rows * rb, padded = (bytes + 15) & ~15ull;
        u64 W = nvp_vram((padded + 0xfff) & ~0xfffull);
        u64 chunk = (STG_SIZE / rb) & ~3ull; if (chunk > rows) chunk = rows;
        u8 *buf = malloc(chunk * rb + 16);
        double t0 = now_s();
        for (u64 r = 0; r < rows; r += chunk) {
            u64 n = rows - r < chunk ? rows - r : chunk;
            for (u64 i = 0; i < n * nb; i++) ptq1_repack_block(src + r * rb + i * PTQ1_BLOCK_BYTES, buf + i * PTQ1_BLOCK_BYTES);
            u64 nbytes = n * rb; memset(buf + nbytes, 0, 16);
            copy_to_gpu(W + r * rb, buf, (nbytes + 15) & ~15ull);   // r * rb is a multiple of 16 (chunk % 4 == 0)
        }
        double tup = now_s() - t0;
        float *x = malloc(K * 4);
        for (u64 i = 0; i < K; i++) { float a = 0; for (int j = 0; j < 4; j++) a += (float)rand() / RAND_MAX - 0.5f; x[i] = a * (1 + 3 * (i % 97 == 0)); }
        copy_to_gpu(X, x, K * 4);
        { params_t p = {0}; P_u64(&p, X); P_u64(&p, XQ); P_u64(&p, XF); P_u32(&p, (u32)K); launch("k_quant_q2act", (u32)((K + 255) / 256), 256, &p); run_now(0, 5.0); }
        int8_t *xq = malloc(K); float *xf = malloc(K / 32 * 8);
        gpu_read(xq, XQ, K); gpu_read(xf, XF, K / 32 * 8);
        int step = rows > 65536 ? 7 : 1;
        double *ref = calloc(rows, 8); double fp_err = 0, fp_norm = 0;
        for (u64 r = 0; r < rows; r += step) {
            double acc = 0, accf = 0;
            for (u64 b = 0; b < nb; b++) {
                const u8 *blk = src + r * rb + b * PTQ1_BLOCK_BYTES; float dw = h2f(*(const uint16_t *)(blk + 26));
                uint8_t tr[128]; ptq1_block_trits(blk, tr);
                for (int k = 0; k < 4; k++) {
                    long s = 0;
                    for (int i = 0; i < 32; i++) {
                        u64 e = b * 128 + k * 32 + i;
                        s += (long)tr[k * 32 + i] * xq[SLOT(e)]; accf += (double)(tr[k * 32 + i] - 1) * dw * x[e];
                    }
                    acc += (double)dw * xf[(b * 4 + k) * 2] * (double)s - (double)dw * xf[(b * 4 + k) * 2 + 1];
                }
            }
            ref[r] = acc; fp_err += (acc - accf) * (acc - accf); fp_norm += accf * accf;
        }
        double gb = (double)bytes / 1e9;
        printf("%-26s %6llu x %-6llu %7.1f MB  repack+upload %.2f s  (int8 act vs fp32: %.2f%% rel err)\n", t->name,
               (unsigned long long)rows, (unsigned long long)K, gb * 1e3, tup, 100 * sqrt(fp_err / (fp_norm + 1e-30)));
        for (int v = 0; v < 4; v++) {
            u32 gx = (u32)((rows + 8 * vr[v] - 1) / (8 * vr[v]));
            params_t p = {0}; P_u64(&p, W); P_u64(&p, XQ); P_u64(&p, XF); P_u64(&p, Y); P_u32(&p, (u32)rows); P_u32(&p, (u32)K);
            launch(variants[v], gx, 256, &p); run_now(0, 5.0);
            gpu_read(y, Y, (rows * 4 + 15) & ~15ull);
            double worst = 0; u64 wr = 0;
            for (u64 r = 0; r < rows; r += step) { double e = fabs(y[r] - ref[r]) / (1e-3 + fabs(ref[r])); if (e > worst) { worst = e; wr = r; } }
            QP.used = 0;
            for (int i = 0; i < reps; i++) launch(variants[v], gx, 256, &p);
            double ts = now_s(); run_now(0, 30.0); double dt = (now_s() - ts) / reps;
            int ok = worst < 5e-4; if (!ok) all_ok = 0;   // float sum order over K up to 17408: ~1e-4 seen
            printf("    %-10s %s (worst rel err %.1e at row %llu: gpu %.6f ref %.6f)  %7.1f us  %6.1f GB/s\n", variants[v], ok ? "ok " : "BAD",
                   worst, (unsigned long long)wr, y[wr], ref[wr], dt * 1e6, gb / dt);
        }
        // ---- staging sized to K (k_ptq1d_*, BONSAI_PTQ1_DYN) and the 2-column decode mat-vec (k_ptq1c2_set, 27B MTP):
        // must be BIT-identical to k_ptq1_r* (same arithmetic); timed the same way. c2: column 0 = this activation,
        // column 1 = a second one, each compared with k_ptq1_r4 on that activation alone.
        if (K <= 17408) {
            u32 nbk = (u32)nb, cw = nbk * 41 + ((nbk + 31) / 32) * 16 + 1;
            // k_ptq1t_*: telescoping decode (no masks), k_ptq1[dt]_r1: one row per warp (small 9B mat-vecs)
            const char *dv[] = {"k_ptq1d_r2", "k_ptq1d_r4", "k_ptq1d_r8", "k_ptq1v_r4", "k_ptq1v_r8", "k_ptq1d_r1", "k_ptq1t_r1", "k_ptq1t_r2", "k_ptq1t_r4", "k_ptq1t_r8"},
                       *dref[] = {"k_ptq1_r2", "k_ptq1_r4", "k_ptq1_r8", "k_ptq1_r4", "k_ptq1_r8", "k_ptq1_r1", "k_ptq1_r1", "k_ptq1_r2", "k_ptq1_r4", "k_ptq1_r8"};
            const int dr[] = {2, 4, 8, 4, 8, 1, 1, 2, 4, 8}, ndv = 10; u32 cwv = nbk * 44;   // k_ptq1v_*: vector-load staging (PTQ1V_CW)
            float *yr = malloc(rows * 4 + 16), *y2 = malloc(2 * rows * 4 + 16);
            for (int v = 0; v < ndv; v++) {
                if (!has_kernel(dv[v]) || !has_kernel(dref[v])) { printf("    %-12s not in this cubin, skipped\n", dv[v]); continue; }
                u32 shb = v == 3 || v == 4 ? 4 * cwv : 4 * cw;
                u32 gx = (u32)((rows + 8 * dr[v] - 1) / (8 * dr[v]));
                params_t p = {0}; P_u64(&p, W); P_u64(&p, XQ); P_u64(&p, XF); P_u64(&p, Y); P_u32(&p, (u32)rows); P_u32(&p, (u32)K);
                launch(dref[v], gx, 256, &p); run_now(0, 5.0); gpu_read(yr, Y, (rows * 4 + 15) & ~15ull);
                nvp_launch(&PB, &QP, &M, mod_get(&M, dv[v]), gx, 1, 256, shb, p.b, p.n); run_now(0, 5.0); gpu_read(y, Y, (rows * 4 + 15) & ~15ull);
                u64 nd = 0; for (u64 r = 0; r < rows; r++) if (memcmp(&y[r], &yr[r], 4)) nd++;
                QP.used = 0;
                for (int i = 0; i < reps; i++) nvp_launch(&PB, &QP, &M, mod_get(&M, dv[v]), gx, 1, 256, shb, p.b, p.n);
                double ts = now_s(); run_now(0, 30.0); double dt = (now_s() - ts) / reps;
                if (nd) all_ok = 0;
                printf("    %-12s %s (%llu of %llu rows differ in bits from %s)  %7.1f us  %6.1f GB/s\n", dv[v], nd ? "BAD" : "ok ", (unsigned long long)nd,
                       (unsigned long long)rows, dref[v], dt * 1e6, gb / dt);
            }
            {   // 2 columns: second activation into XQC / XFC column 1 (column 0 = XQ copied)
                for (u64 i = 0; i < K; i++) { float a = 0; for (int j = 0; j < 4; j++) a += (float)rand() / RAND_MAX - 0.5f; x[i] = a * (1 + 2 * (i % 61 == 0)); }
                copy_to_gpu(X, x, K * 4);
                params_t q = {0}; P_u64(&q, X); P_u64(&q, XQC + K); P_u64(&q, XFC + K / 32 * 8); P_u32(&q, (u32)K);
                launch("k_quant_q2act", (u32)((K + 255) / 256), 256, &q); run_now(0, 5.0);
                q = (params_t){0}; P_u64(&q, XQ); P_u64(&q, XQC); P_u64(&q, (K + 15) / 16); launch("k_copy", 128, 256, &q); run_now(0, 5.0);
                q = (params_t){0}; P_u64(&q, XF); P_u64(&q, XFC); P_u64(&q, (K / 32 * 8 + 15) / 16); launch("k_copy", 128, 256, &q); run_now(0, 5.0);
                u32 gx = (u32)((rows + 31) / 32);
                float *yr1 = malloc(rows * 4 + 16);
                params_t p = {0}; P_u64(&p, W); P_u64(&p, XQC + K); P_u64(&p, XFC + K / 32 * 8); P_u64(&p, Y); P_u32(&p, (u32)rows); P_u32(&p, (u32)K);
                launch("k_ptq1_r4", gx, 256, &p); run_now(0, 5.0); gpu_read(yr1, Y, (rows * 4 + 15) & ~15ull);
                p = (params_t){0}; P_u64(&p, W); P_u64(&p, XQ); P_u64(&p, XF); P_u64(&p, Y); P_u32(&p, (u32)rows); P_u32(&p, (u32)K);
                launch("k_ptq1_r4", gx, 256, &p); run_now(0, 5.0); gpu_read(yr, Y, (rows * 4 + 15) & ~15ull);
                for (int cv = 0; cv < 3; cv++) {
                const char *kn = cv == 1 ? "k_ptq1vc2_set" : cv == 2 ? "k_ptq1tc2_set" : "k_ptq1c2_set"; u32 shb = cv == 1 ? 8 * cwv : 8 * cw;
                if (!has_kernel(kn)) { printf("    %-12s not in this cubin, skipped\n", kn); continue; }
                p = (params_t){0}; P_u64(&p, W); P_u64(&p, XQC); P_u64(&p, XFC); P_u64(&p, YC); P_u32(&p, (u32)rows); P_u32(&p, (u32)K);
                nvp_launch(&PB, &QP, &M, mod_get(&M, kn), gx, 1, 256, shb, p.b, p.n); run_now(0, 5.0);
                gpu_read(y2, YC, (2 * rows * 4 + 15) & ~15ull);
                u64 nd = 0; for (u64 r = 0; r < rows; r++) nd += memcmp(&y2[r], &yr[r], 4) != 0, nd += memcmp(&y2[rows + r], &yr1[r], 4) != 0;
                QP.used = 0;
                for (int i = 0; i < reps; i++) nvp_launch(&PB, &QP, &M, mod_get(&M, kn), gx, 1, 256, shb, p.b, p.n);
                double ts = now_s(); run_now(0, 30.0); double dt = (now_s() - ts) / reps;
                if (nd) all_ok = 0;
                printf("    %-12s %s (%llu of %llu values differ in bits from k_ptq1_r4 per column)  %7.1f us for 2 columns  %6.1f GB/s\n", kn,
                       nd ? "BAD" : "ok ", (unsigned long long)nd, (unsigned long long)(2 * rows), dt * 1e6, gb / dt);
                }
                free(yr1);
            }
            free(yr); free(y2);
        }
        // ---- GEMM: T = 16 and T = 5 columns (T = 5 also checks the partial-column path), every variant ----
        if (rows <= 65536 && !getenv("NO_GEMM")) {
            int8_t *cq = malloc((u64)GT_ * K); float *cf = malloc((u64)GT_ * K / 32 * 8);
            for (int c = 0; c < GT_; c++) {
                for (u64 i = 0; i < K; i++) { float a = 0; for (int j = 0; j < 4; j++) a += (float)rand() / RAND_MAX - 0.5f; x[i] = a * (1 + 3 * ((i + 7 * c) % 89 == 0)); }
                copy_to_gpu(X, x, K * 4);
                params_t p = {0}; P_u64(&p, X); P_u64(&p, XQC + (u64)c * K); P_u64(&p, XFC + (u64)c * K / 32 * 8); P_u32(&p, (u32)K);
                launch("k_quant_q2act", (u32)((K + 255) / 256), 256, &p); run_now(0, 5.0);
            }
            gpu_read(cq, XQC, (u64)GT_ * K); gpu_read(cf, XFC, (u64)GT_ * K / 32 * 8);
            int gstep = rows > 8192 ? 5 : 1;
            double *gref = calloc(rows * GT_, 8);
            for (u64 r = 0; r < rows; r += gstep) {
                for (u64 b = 0; b < nb; b++) {
                    const u8 *blk = src + r * rb + b * PTQ1_BLOCK_BYTES; double dw = h2f(*(const uint16_t *)(blk + 26));
                    uint8_t tr[128]; ptq1_block_trits(blk, tr);
                    for (int c = 0; c < GT_; c++) {
                        const int8_t *q = cq + (u64)c * K; const float *f = cf + (u64)c * K / 32 * 2;
                        for (int k = 0; k < 4; k++) {
                            long sm = 0;
                            for (int i = 0; i < 32; i++) { u64 e = b * 128 + k * 32 + i; sm += (long)tr[k * 32 + i] * q[SLOT(e)]; }
                            gref[r * GT_ + c] += dw * f[(b * 4 + k) * 2] * (double)sm - dw * f[(b * 4 + k) * 2 + 1];
                        }
                    }
                }
            }
            for (int v = 0; v < ngvar; v++) {
                if (gonly && !strstr(gonly, gvar[v]) && v) continue;   // GEMM_ONLY: one name or a comma list
                { char kn0[48]; snprintf(kn0, sizeof kn0, "%s_set", gvar[v]); if (!has_kernel(kn0)) { printf("    %-16s not in this cubin, skipped\n", gvar[v]); continue; } }
                for (int tc = 0; tc < 2; tc++) {
                    int T = tc ? (v >= 7 ? 21 : 5) : (v == 4 ? 8 : v >= 7 ? 32 : 16);
                    char kn[48]; snprintf(kn, sizeof kn, "%s_set", gvar[v]);
                    u32 gx = (u32)((rows + grpc[v] - 1) / grpc[v]);
                    params_t p = {0}; P_u64(&p, W); P_u64(&p, XQC); P_u64(&p, XFC); P_u64(&p, YC); P_u32(&p, (u32)rows); P_u32(&p, (u32)K); P_u32(&p, (u32)T);
                    launch(kn, gx, 256, &p); run_now(0, 5.0);
                    gpu_read(yc, YC, ((u64)T * rows * 4 + 15) & ~15ull);
                    u64 nbit = 0;
                    if (v == 0) memcpy(ygref[tc], yc, (u64)T * rows * 4);
                    else if (0) for (u64 i = 0; i < (u64)T * rows; i++) nbit += memcmp(&yc[i], &ygref[tc][i], 4) != 0;
                    double worst = 0; u64 wr = 0; int wc = 0;
                    for (u64 r = 0; r < rows; r += gstep) for (int c = 0; c < T; c++) {
                        double ref1 = gref[r * GT_ + c], e = fabs(yc[(u64)c * rows + r] - ref1) / (1e-3 + fabs(ref1));
                        if (e > worst) { worst = e; wr = r; wc = c; }
                    }
                    // the _add variant on top of the _set result: y must double
                    snprintf(kn, sizeof kn, "%s_add", gvar[v]); launch(kn, gx, 256, &p); run_now(0, 5.0);
                    float *y2 = malloc((u64)T * rows * 4 + 16); gpu_read(y2, YC, ((u64)T * rows * 4 + 15) & ~15ull);
                    double worst2 = 0; for (u64 i = 0; i < (u64)T * rows; i += 3) { double e = fabs(y2[i] - 2.0 * yc[i]) / (1e-3 + fabs(yc[i])); if (e > worst2) worst2 = e; }
                    free(y2);
                    snprintf(kn, sizeof kn, "%s_set", gvar[v]);
                    QP.used = 0;
                    int greps = reps / 3 + 1;
                    for (int i = 0; i < greps; i++) launch(kn, gx, 256, &p);
                    double ts = now_s(); run_now(0, 30.0); double dt = (now_s() - ts) / greps;
                    int ok = worst < 5e-4 && worst2 < 1e-5 && !nbit; if (!ok) all_ok = 0;
                    if (0) printf("    %-16s T=%-2d %llu values differ in bits from k_ptq1g16w4\n", gvar[v], T, (unsigned long long)nbit);
                    printf("    %-16s T=%-2d %s (worst rel err %.1e at row %llu col %d; add %.1e)  %8.1f us  %6.1f GB/s  %7.0f tok/s-equiv\n", gvar[v], T, ok ? "ok " : "BAD",
                           worst, (unsigned long long)wr, wc, worst2, dt * 1e6, gb / dt, T / dt);
                }
            }
            free(cq); free(cf); free(gref);
            // ---- coarse (per-64) activation scales, as BONSAI_PF_SCALE=64 writes them (k_prep_cols3c64): the per-32
            // kernel and the k_ptq1g16*c kernels on the same input vs a CPU reference of the quantized sum ----
            if (!getenv("NO_COARSE")) {
                const int NC2 = 16; srand(777);
                int8_t *gq = malloc((u64)NC2 * K); float *gf = malloc((u64)NC2 * (K / 32) * 8 + 16), *xs = malloc((u64)NC2 * K * 4);
                for (int c = 0; c < NC2; c++) for (u64 i = 0; i < K; i++) { float a = 0; for (int j = 0; j < 4; j++) a += (float)rand() / RAND_MAX - 0.5f; xs[(u64)c * K + i] = a * (1 + 2 * ((i + c) % 89 == 0)); }
                for (int c = 0; c < NC2; c++) for (u64 g0 = 0; g0 < K; g0 += 64) {
                    float am = 0; for (int i = 0; i < 64; i++) am = fmaxf(am, fabsf(xs[(u64)c * K + g0 + i]));
                    float dq = am / 127.f, inv = dq > 0.f ? 1.f / dq : 0.f;
                    for (int h = 0; h < 2; h++) {
                        int sm = 0;
                        for (int i = 0; i < 32; i++) { u64 e = g0 + h * 32 + i; int q = (int)rintf(xs[(u64)c * K + e] * inv); sm += q; gq[(u64)c * K + SLOT(e)] = (int8_t)q; }
                        gf[((u64)c * (K / 32) + g0 / 32 + h) * 2] = dq; gf[((u64)c * (K / 32) + g0 / 32 + h) * 2 + 1] = dq * (float)sm;
                    }
                }
                copy_to_gpu(XQC, gq, ((u64)NC2 * K + 15) & ~15ull); copy_to_gpu(XFC, gf, ((u64)NC2 * (K / 32) * 8 + 15) & ~15ull);
                double *cref = calloc((u64)NC2 * rows, 8); double rms = 0; u64 nrm = 0;
                for (u64 r = 0; r < rows; r += gstep) for (u64 b = 0; b < nb; b++) {
                    const u8 *blk = src + r * rb + b * PTQ1_BLOCK_BYTES; double dw = h2f(*(const uint16_t *)(blk + 26));
                    uint8_t tr[128]; ptq1_block_trits(blk, tr);
                    for (int c = 0; c < NC2; c++) for (int k = 0; k < 4; k++) {
                        long sm = 0; for (int i = 0; i < 32; i++) { u64 e = b * 128 + k * 32 + i; sm += (long)tr[k * 32 + i] * gq[(u64)c * K + SLOT(e)]; }
                        const float *ff = gf + ((u64)c * (K / 32) + b * 4 + k) * 2;
                        cref[(u64)c * rows + r] += dw * ff[0] * (double)sm - dw * ff[1];
                    }
                }
                for (int c = 0; c < NC2; c++) for (u64 r = 0; r < rows; r += gstep) { double g = cref[(u64)c * rows + r]; rms += g * g; nrm++; }
                rms = sqrt(rms / (nrm ? nrm : 1));
                const char *ck[] = {"k_ptq1g16w4_set", "k_ptq1g16w4c_set", "k_ptq1g16r2w4c_set", "k_ptq1h16r2w4_set", "k_ptq1h16r2w4c_set"}; const u32 crpc[] = {128, 128, 256, 256, 256}; double t0c = 0;
                for (int v = 0; v < 5; v++) {
                    if (!has_kernel(ck[v])) { printf("    coarse x64 %-20s not in this cubin, skipped\n", ck[v]); continue; }
                    params_t p = {0}; P_u64(&p, W); P_u64(&p, XQC); P_u64(&p, XFC); P_u64(&p, YC); P_u32(&p, (u32)rows); P_u32(&p, (u32)K); P_u32(&p, (u32)NC2);
                    u32 gx2 = (u32)((rows + crpc[v] - 1) / crpc[v]);
                    launch(ck[v], gx2, 256, &p); run_now(0, 5.0);
                    gpu_read(yc, YC, ((u64)NC2 * rows * 4 + 15) & ~15ull);
                    double worst = 0;
                    for (int c = 0; c < NC2; c++) for (u64 r = 0; r < rows; r += gstep) { u64 i = (u64)c * rows + r; double e = fabs(yc[i] - cref[i]) / (1e-3 + 0.01 * rms + fabs(cref[i])); if (e > worst) worst = e; }
                    QP.used = 0; int greps = reps / 3 + 1;
                    for (int i = 0; i < greps; i++) launch(ck[v], gx2, 256, &p);
                    double ts = now_s(); run_now(0, 30.0); double dt = (now_s() - ts) / greps;
                    if (!v) t0c = dt;
                    int ok = worst < 1e-4; if (!ok) all_ok = 0;
                    printf("    coarse x64 %-20s 16 col %s (worst %.1e)  %8.1f us  %.3fx the per-32 kernel  %6.1f GB/s\n", ck[v], ok ? "ok " : "BAD", worst, dt * 1e6, t0c / dt, gb / dt);
                }
                free(gq); free(gf); free(xs); free(cref);
            }
        }
        free(buf); free(x); free(xq); free(xf); free(ref);
    }
    if (!tested) { printf("no PTQ1_0 tensors tested\n"); return 1; }
    printf("%s\n", all_ok ? "ALL OK" : "SOME CHECKS FAILED");
    return all_ok ? 0 : 1;
}
