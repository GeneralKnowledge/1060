// q2_bench.c - unit test + bandwidth benchmark of the Pascal Q2_0 mat-vec kernels (bonsai_kernels.cu)
// on real tensors of a Ternary-Bonsai GGUF, through the no-CUDA driver path (../pascal/nvp.h).
//
// Usage: q2_bench MODEL.gguf bonsai_kernels.cubin [tensor ...]
// For each Q2_0 tensor: repack + upload, quantize a random activation on the GPU (checked against
// the CPU), run each kernel variant, check y against an exact CPU integer reference, then time
// REPS back-to-back launches and report weight GB/s (the 1060's peak is ~192 GB/s).
#include "../pascal/nvp.h"
#include <math.h>

#include "../pascal/gguf_min.h"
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
    if (QP.used + 768 > QP.cap) QP.used = 0;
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

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s model.gguf bonsai_kernels.cubin [tensor ...]\n", argv[0]); return 2; }
    gguf_open(argv[1]);
    const char *defaults[] = {"blk.0.attn_qkv.weight", "blk.0.attn_gate.weight", "blk.0.ssm_out.weight",
                              "blk.0.ffn_gate.weight", "blk.0.ffn_down.weight", "blk.3.attn_q.weight", "output.weight", "token_embd.weight"};
    const char **names = argc > 3 ? (const char **)argv + 3 : defaults;
    int nn = argc > 3 ? argc - 3 : (int)(sizeof defaults / sizeof *defaults);
    int reps = getenv("REPS") ? atoi(getenv("REPS")) : 50;

    nvp_init(0);
    mod_load(&M, argv[2], nvp_vram_mapped);
    u64 lmem = nvp_vram(NVP_LMEM_BYTES);
    PBMEM = nvp_vram_mapped(2u << 20); pb_init(&PB, PBMEM, (u64)(uintptr_t)PBMEM, (2u << 20) / 4);
    QP.mem = nvp_vram_mapped(4u << 20); QP.va = (u64)(uintptr_t)QP.mem; QP.cap = 4u << 20; QP.used = 0;
    SEM = nvp_sys(4096); SEM_VA = (u64)(uintptr_t)SEM; *SEM = 0;
    STG = nvp_vram_mapped(STG_SIZE); STG_VA = (u64)(uintptr_t)STG;
    nvp_compute_init(&PB, lmem, NVP_LMEM_BYTES, M.code_va);
    run_now(0, 5.0);

    u64 Y = nvp_vram(8 << 20), X = nvp_vram(1 << 16), XQ = nvp_vram(1 << 19), XF = nvp_vram(1 << 17);
    float *y = malloc(8 << 20);
    const char *variants[] = {"k_q2_r1", "k_q2_r2", "k_q2_r4"}; const int vr[] = {1, 2, 4};
    int all_ok = 1; u64 maxK = 0;
    srand(1234);
    for (int ti = 0; ti < nn; ti++) {
        gt_t *t = gtn(names[ti]);
        if (!t) { printf("%-24s not in this model, skipped\n", names[ti]); continue; }
        if (t->type != 42) { printf("%-24s type %u, not Q2_0, skipped\n", names[ti], t->type); continue; }
        u64 K = t->ne[0], rows = t->ne[1], nb = K / 64;
        if (K % 64 || K > 16384 || rows > (1u << 18)) { printf("%-24s shape %llux%llu unsupported\n", names[ti], (unsigned long long)K, (unsigned long long)rows); continue; }
        if (K > maxK) maxK = K;
        // ---- repack + upload: qs [rows][K/4], d [rows][K/64] ----
        const u8 *src = G + G_data + t->off;
        u64 qs_bytes = rows * (K / 4), d_bytes = (rows * nb * 2 + 15) & ~15ull;
        u64 QS = nvp_vram((qs_bytes + 0x1fffff) & ~0x1fffffull), DD = nvp_vram((d_bytes + 0xfff) & ~0xfffull);
        u64 chunk = STG_SIZE / (K / 4); if (chunk > rows) chunk = rows;
        u8 *qs = malloc(chunk * (K / 4)); uint16_t *dall = malloc(d_bytes);
        double t0 = now_s();
        for (u64 r = 0; r < rows; r += chunk) {
            u64 n = rows - r < chunk ? rows - r : chunk;
            for (u64 i = 0; i < n; i++) for (u64 b = 0; b < nb; b++) {
                const u8 *blk = src + ((r + i) * nb + b) * 18;
                memcpy(&dall[(r + i) * nb + b], blk, 2);
                memcpy(qs + i * (K / 4) + b * 16, blk + 2, 16);
            }
            copy_to_gpu(QS + r * (K / 4), qs, n * (K / 4));
        }
        copy_to_gpu(DD, dall, d_bytes);
        double tup = now_s() - t0;
        // ---- activation: random normal-ish x, quantized on the GPU, checked against the CPU ----
        float *x = malloc(K * 4);
        for (u64 i = 0; i < K; i++) { float a = 0; for (int j = 0; j < 4; j++) a += (float)rand() / RAND_MAX - 0.5f; x[i] = a * (1 + 3 * (i % 97 == 0)); }
        copy_to_gpu(X, x, K * 4);
        { params_t p = {0}; P_u64(&p, X); P_u64(&p, XQ); P_u64(&p, XF); P_u32(&p, (u32)K); launch("k_quant_q2act", (u32)(K / 256 + (K % 256 != 0)), 256, &p); run_now(0, 5.0); }
        int8_t *xq = malloc(K); float *xf = malloc(K / 32 * 8);
        gpu_read(xq, XQ, K); gpu_read(xf, XF, K / 32 * 8);
        int qbad = 0;
        for (u64 b = 0; b < K / 32; b++) {
            float amax = 0; for (int i = 0; i < 32; i++) amax = fmaxf(amax, fabsf(x[b * 32 + i]));
            float dq = amax / 127.f, inv = dq > 0 ? 1.f / dq : 0.f; int s = 0;
            for (int i = 0; i < 32; i++) {
                u64 e = b * 32 + i; int q = (int)rintf(x[e] * inv); s += q;
                u64 slot = (e & ~15ull) + (e & 3) * 4 + ((e & 15) >> 2);
                if (abs(q - xq[slot]) > 1) qbad++;
            }
            if (fabsf(xf[b * 2] - dq) > 1e-6f * (1 + dq) || fabsf(xf[b * 2 + 1] - dq * s) > 1e-3f * (1 + fabsf(dq * s))) qbad++;
        }
        // ---- exact CPU reference from the GPU's own activation (every row, or every 7th for big tensors) ----
        int step = rows > 65536 ? 7 : 1;
        // refa: sum of |block terms|, the scale of fp32 accumulation error (an output near zero after cancellation
        // has an error of ~1e-7 of the terms, which a floor of 1e-3 on |ref| flagged at 1.1e-4: run 2026-12-07 06:00Z)
        double *ref = calloc(rows, 8), *refa = calloc(rows, 8); double fp_err = 0, fp_norm = 0;
        for (u64 r = 0; r < rows; r += step) {
            double acc = 0, accf = 0, acca = 0;
            for (u64 b = 0; b < nb; b++) {
                const u8 *blk = src + (r * nb + b) * 18; float dw = h2f(*(const uint16_t *)blk);
                for (int h = 0; h < 2; h++) {
                    long s = 0, sq = 0;
                    for (int i = 0; i < 32; i++) {
                        u64 e = b * 64 + h * 32 + i, j = h * 32 + i;
                        int c = (blk[2 + j / 4] >> (2 * (j % 4))) & 3;
                        int q = xq[(e & ~15ull) + (e & 3) * 4 + ((e & 15) >> 2)];
                        s += (long)c * q; sq += q; accf += (double)(c - 1) * dw * x[e];
                    }
                    double tm = (double)dw * xf[(b * 2 + h) * 2] * (double)s - (double)dw * xf[(b * 2 + h) * 2 + 1];
                    acc += tm; acca += fabs(tm);
                    (void)sq;
                }
            }
            ref[r] = acc; refa[r] = acca; fp_err += (acc - accf) * (acc - accf); fp_norm += accf * accf;
        }
        double gb = (double)(qs_bytes + rows * nb * 2) / 1e9;
        printf("%-24s %6llu x %-6llu %7.1f MB  upload %.2f s  act-quant %s  (int8 act vs fp32: %.2f%% rel err)\n", t->name,
               (unsigned long long)rows, (unsigned long long)K, gb * 1e3, tup, qbad ? "BAD" : "ok", 100 * sqrt(fp_err / (fp_norm + 1e-30)));
        if (qbad) all_ok = 0;
        for (int v = 0; v < 3; v++) {
            u32 gx = (u32)((rows + 4 * vr[v] - 1) / (4 * vr[v]));
            params_t p = {0}; P_u64(&p, QS); P_u64(&p, DD); P_u64(&p, XQ); P_u64(&p, XF); P_u64(&p, Y); P_u32(&p, (u32)rows); P_u32(&p, (u32)K);
            launch(variants[v], gx, 128, &p); run_now(0, 5.0);
            gpu_read(y, Y, rows * 4);
            double worst = 0; u64 wr = 0;
            for (u64 r = 0; r < rows; r += step) { double e = fabs(y[r] - ref[r]) / (1e-30 + refa[r]); if (e > worst) { worst = e; wr = r; } }   // vs sum |terms|
            QP.used = 0;
            for (int i = 0; i < reps; i++) launch(variants[v], gx, 128, &p);
            double ts = now_s(); run_now(0, 30.0); double dt = (now_s() - ts) / reps;
            int ok = worst < 1e-4; if (!ok) all_ok = 0;
            printf("    %-8s %s (worst rel err %.1e at row %llu: gpu %.6f ref %.6f)  %7.1f us  %6.1f GB/s\n", variants[v], ok ? "ok " : "BAD",
                   worst, (unsigned long long)wr, y[wr], ref[wr], dt * 1e6, gb / dt);
        }
        // ---- multi-column (speculative verify) variants: NC activations, one weight read ----
        if (!getenv("NO_COLS")) {
            // (k_q2c3_r2 spills registers, 6 LDL/STL, and faulted the GPU: not run; nvp.h refuses spilling kernels)
            // k_q2c3_set_hb / _hb2 (tune_kernels.cuh): half a block per lane per step, 96 / 56 registers
            // instead of 166 (not bit-identical to k_q2c3_*: different partial-sum grouping)
            const char *cv[] = {"k_q2c1_r4", "k_q2c2_r4", "k_q2c3_r4", "k_q2c4_r2", "k_q2c3_set", "k_q2c3_set_hb", "k_q2c3_set_hb2"};
            const int cn[] = {1, 2, 3, 4, 3, 3, 3}, crr[] = {4, 4, 4, 2, 4, 4, 2};
            int8_t *cq = malloc(4 * K); float *cf = malloc(4 * (K / 32) * 8); float *cx = malloc(K * 4);
            for (int c = 0; c < 4; c++) {   // column c: a different random activation, quantized on the GPU
                for (u64 i = 0; i < K; i++) { float a = 0; for (int j = 0; j < 4; j++) a += (float)rand() / RAND_MAX - 0.5f; cx[i] = a; }
                copy_to_gpu(X, cx, K * 4);
                params_t p = {0}; P_u64(&p, X); P_u64(&p, XQ + c * K); P_u64(&p, XF + c * (K / 32) * 8); P_u32(&p, (u32)K);
                launch("k_quant_q2act", (u32)(K / 256 + (K % 256 != 0)), 256, &p); run_now(0, 5.0);
            }
            gpu_read(cq, XQ, 4 * K); gpu_read(cf, XF, 4 * (K / 32) * 8);
            int cstep = rows > 65536 ? 97 : 13;
            double t1 = 0;
            for (int v = 0; v < (int)(sizeof cn / sizeof *cn); v++) {
                int NC = cn[v];
                u32 gx = (u32)((rows + 4 * crr[v] - 1) / (4 * crr[v]));
                params_t p = {0}; P_u64(&p, QS); P_u64(&p, DD); P_u64(&p, XQ); P_u64(&p, XF); P_u64(&p, Y); P_u32(&p, (u32)rows); P_u32(&p, (u32)K);
                launch(cv[v], gx, 128, &p); run_now(0, 5.0);
                gpu_read(y, Y, (u64)NC * rows * 4);
                double worst = 0;
                for (int c = 0; c < NC; c++) for (u64 r = 0; r < rows; r += cstep) {
                    double acc = 0, acca = 0;
                    for (u64 b = 0; b < nb; b++) {
                        const u8 *blk = src + (r * nb + b) * 18; float dw = h2f(*(const uint16_t *)blk);
                        for (int h = 0; h < 2; h++) {
                            long sacc = 0;
                            for (int i = 0; i < 32; i++) {
                                u64 e = b * 64 + h * 32 + i, j = h * 32 + i;
                                int cc = (blk[2 + j / 4] >> (2 * (j % 4))) & 3;
                                sacc += (long)cc * cq[c * K + (e & ~15ull) + (e & 3) * 4 + ((e & 15) >> 2)];
                            }
                            const float *ff = cf + (c * (K / 32) + b * 2 + h) * 2;
                            double tm = (double)dw * ff[0] * (double)sacc - (double)dw * ff[1];
                            acc += tm; acca += fabs(tm);
                        }
                    }
                    double e = fabs(y[(u64)c * rows + r] - acc) / (1e-30 + acca); if (e > worst) worst = e;   // vs sum |terms|
                }
                QP.used = 0;
                for (int i = 0; i < reps; i++) launch(cv[v], gx, 128, &p);
                double ts = now_s(); run_now(0, 30.0); double dt = (now_s() - ts) / reps;
                if (v == 0) t1 = dt;
                int ok = worst < 1e-4; if (!ok) all_ok = 0;
                printf("    %-14s %d col %s (worst %.1e)  %7.1f us  = %.2fx one column, %.2f us per column-token  %6.1f GB/s\n", cv[v], NC, ok ? "ok " : "BAD", worst, dt * 1e6, dt / t1, dt * 1e6 / NC, gb / dt);
            }
            free(cq); free(cf); free(cx);
        }
        // ---- prefill GEMM (prefill_kernels.cuh): up to 16 columns per weight read ----
        if (!getenv("NO_GEMM") && rows <= 65536 && K % 128 == 0 && K <= 16384) {
            const int NCG = 32;
            int8_t *gq = malloc((u64)NCG * K); float *gf = malloc((u64)NCG * (K / 32) * 8); float *gx = malloc(K * 4);
            for (int c = 0; c < NCG; c++) {
                for (u64 i = 0; i < K; i++) { float a = 0; for (int j = 0; j < 4; j++) a += (float)rand() / RAND_MAX - 0.5f; gx[i] = a * (1 + 2 * ((i + c) % 89 == 0)); }
                copy_to_gpu(X, gx, K * 4);
                params_t p = {0}; P_u64(&p, X); P_u64(&p, XQ + (u64)c * K); P_u64(&p, XF + (u64)c * (K / 32) * 8); P_u32(&p, (u32)K);
                launch("k_quant_q2act", (u32)(K / 256 + (K % 256 != 0)), 256, &p); run_now(0, 5.0);
            }
            gpu_read(gq, XQ, (u64)NCG * K); gpu_read(gf, XF, (u64)NCG * (K / 32) * 8);
            int gstep = rows > 16384 ? 61 : 7;
            double *gref = calloc((u64)NCG * rows, 8);
            for (int c = 0; c < NCG; c++) for (u64 r = 0; r < rows; r += gstep) {
                double acc = 0;
                for (u64 b = 0; b < nb; b++) {
                    const u8 *blk = src + (r * nb + b) * 18; float dw = h2f(*(const uint16_t *)blk);
                    for (int h = 0; h < 2; h++) {
                        long sacc = 0;
                        for (int i = 0; i < 32; i++) {
                            u64 e = b * 64 + h * 32 + i, j = h * 32 + i;
                            int cc = (blk[2 + j / 4] >> (2 * (j % 4))) & 3;
                            sacc += (long)cc * gq[(u64)c * K + (e & ~15ull) + (e & 3) * 4 + ((e & 15) >> 2)];
                        }
                        const float *ff = gf + ((u64)c * (K / 32) + b * 2 + h) * 2;
                        acc += (double)dw * ff[0] * (double)sacc - (double)dw * ff[1];
                    }
                }
                gref[(u64)c * rows + r] = acc;
            }
            struct { const char *k; int nc; int add; int rpc; } gv[] = {{"k_q2g16_set", 16, 0, 64}, {"k_q2g16_set", 5, 0, 64}, {"k_q2g8_set", 8, 0, 64},
                                                                {"k_q2g16_add", 16, 1, 64}, {"k_q2g8r4_set", 8, 0, 128}, {"k_q2g8r4_add", 8, 1, 128},
                                                                {"k_q2g16w2_set", 16, 0, 128}, {"k_q2g16w2_add", 16, 1, 128},
                                                                {"k_q2g16w4_set", 16, 0, 256}, {"k_q2g16w4_add", 16, 1, 256}, {"k_q2g16w4_set", 5, 0, 256},
                                                                // tile / warp sweep (prefill_kernels.cuh GEMM_Q2V): same arithmetic, other shapes
                                                                {"k_q2g16w8r1_set", 16, 0, 256},
                                                                {"k_q2g32w4_set", 32, 0, 256}, {"k_q2g32w8r1_set", 32, 0, 256}, {"k_q2g32w4_set", 20, 0, 256}};
            const int NGV = (int)(sizeof gv / sizeof *gv);
            double t16 = 0;
            for (int v = 0; v < NGV; v++) {
                u32 gx2 = (u32)((rows + gv[v].rpc - 1) / gv[v].rpc);
                float *init = malloc((u64)NCG * rows * 4);
                for (u64 i = 0; i < (u64)NCG * rows; i++) init[i] = gv[v].add ? 0.25f * (float)((i % 13) - 6) : 1e9f;
                copy_to_gpu(Y, init, ((u64)NCG * rows * 4 + 15) & ~15ull);
                params_t p = {0}; P_u64(&p, QS); P_u64(&p, DD); P_u64(&p, XQ); P_u64(&p, XF); P_u64(&p, Y); P_u32(&p, (u32)rows); P_u32(&p, (u32)K); P_u32(&p, (u32)gv[v].nc);
                launch(gv[v].k, gx2, 256, &p); run_now(0, 5.0);
                gpu_read(y, Y, ((u64)NCG * rows * 4 + 15) & ~15ull);
                double worst = 0, rms = 0; int untouched_bad = 0; u64 nrm = 0;
                // error floor 1% of the outputs' RMS: float summation order differs from the reference, and
                // over K = 12288 that alone gives ~2e-4 relative error on outputs near zero
                for (int c = 0; c < gv[v].nc; c++) for (u64 r = 0; r < rows; r += gstep) { double g = gref[(u64)c * rows + r]; rms += g * g; nrm++; }
                rms = sqrt(rms / (nrm ? nrm : 1));
                for (int c = 0; c < NCG; c++) for (u64 r = 0; r < rows; r += gstep) {
                    u64 i = (u64)c * rows + r;
                    if (c >= gv[v].nc) { if (y[i] != init[i]) untouched_bad++; continue; }
                    double want = gref[i] + (gv[v].add ? init[i] : 0);
                    double e = fabs(y[i] - want) / (1e-3 + 0.01 * rms + fabs(gref[i]) + fabs(want)); if (e > worst) worst = e;   // add: the sum may cancel
                }
                double dt = 0;
                for (int pass = 0; pass < (v == 0 ? 2 : 1); pass++) {   // v 0: one untimed pass first (GPU clocks ramp up from idle)
                    QP.used = 0;
                    for (int i = 0; i < reps; i++) launch(gv[v].k, gx2, 256, &p);
                    double ts = now_s(); run_now(0, 30.0); dt = (now_s() - ts) / reps;
                }
                if (v == 0) t16 = dt;
                int ok = worst < 1e-4 && !untouched_bad; if (!ok) all_ok = 0;
                // dp4a rate: nc * rows * K / 4 dp4a per call; GTX 1060 Max-Q peak ~ 10 SM x 128 lanes x ~1.4 GHz = ~1.8 T dp4a/s
                printf("    %-18s %2d col %s (worst %.1e%s)  %7.1f us  %5.2f us per column-token  %6.1f GB/s weights  %6.1f G dp4a/s\n", gv[v].k, gv[v].nc, ok ? "ok " : "BAD", worst,
                       untouched_bad ? ", wrote past nc" : "", dt * 1e6, dt * 1e6 / gv[v].nc, gb / dt, (double)gv[v].nc * rows * K / 4 / dt * 1e-9);
                free(init);
            }
            (void)t16;
            // ---- coarse activation scales (lossy toggle BONSAI_PF_SCALE): the same 16 columns quantized with one scale
            // per 64 (CPU, the k_prep_cols3c64 rule), the per-32 GEMM and k_q2g16w4c on them vs the exact CPU sum, and the
            // time of each; plus the RMS change of the outputs against the per-32 quantization of the same data ----
            if (!getenv("NO_COARSE")) {
                const int NC2 = 16;
                double *cref = calloc((u64)NC2 * rows, 8), *fref = calloc((u64)NC2 * rows, 8);
                srand(777);
                float *xs = malloc((u64)NC2 * K * 4);
                for (int c = 0; c < NC2; c++) for (u64 i = 0; i < K; i++) { float a = 0; for (int j = 0; j < 4; j++) a += (float)rand() / RAND_MAX - 0.5f; xs[(u64)c * K + i] = a * (1 + 2 * ((i + c) % 89 == 0)); }
                for (int c = 0; c < NC2; c++) for (u64 g0 = 0; g0 < K; g0 += 64) {
                    float am = 0; for (int i = 0; i < 64; i++) am = fmaxf(am, fabsf(xs[(u64)c * K + g0 + i]));
                    float dq = am / 127.f, inv = dq > 0.f ? 1.f / dq : 0.f;
                    for (int h = 0; h < 2; h++) {
                        int sm = 0;
                        for (int i = 0; i < 32; i++) {
                            u64 e = g0 + h * 32 + i; int q = (int)rintf(xs[(u64)c * K + e] * inv); sm += q;
                            gq[(u64)c * K + (e & ~15ull) + (e & 3) * 4 + ((e & 15) >> 2)] = (int8_t)q;
                        }
                        gf[((u64)c * (K / 32) + g0 / 32 + h) * 2] = dq; gf[((u64)c * (K / 32) + g0 / 32 + h) * 2 + 1] = dq * (float)sm;
                    }
                }
                copy_to_gpu(XQ, gq, (u64)NC2 * K); copy_to_gpu(XF, gf, ((u64)NC2 * (K / 32) * 8 + 15) & ~15ull);
                for (int c = 0; c < NC2; c++) for (u64 r = 0; r < rows; r += gstep) {
                    double acc = 0, fx = 0;   // acc: the quantized sum (what the GPU computes); fx: the float activations
                    for (u64 b = 0; b < nb; b++) {
                        const u8 *blk = src + (r * nb + b) * 18; float dw = h2f(*(const uint16_t *)blk);
                        for (int h = 0; h < 2; h++) {
                            long sacc = 0;
                            for (int i = 0; i < 32; i++) {
                                u64 e = b * 64 + h * 32 + i, j = h * 32 + i;
                                int cc = (blk[2 + j / 4] >> (2 * (j % 4))) & 3;
                                sacc += (long)cc * gq[(u64)c * K + (e & ~15ull) + (e & 3) * 4 + ((e & 15) >> 2)];
                                fx += (double)dw * (cc - 1) * xs[(u64)c * K + e];
                            }
                            const float *ff = gf + ((u64)c * (K / 32) + b * 2 + h) * 2;
                            acc += (double)dw * ff[0] * (double)sacc - (double)dw * ff[1];
                        }
                    }
                    cref[(u64)c * rows + r] = acc; fref[(u64)c * rows + r] = fx;
                }
                double qerr = 0, fn = 0;
                for (int c = 0; c < NC2; c++) for (u64 r = 0; r < rows; r += gstep) { u64 i = (u64)c * rows + r; qerr += (cref[i] - fref[i]) * (cref[i] - fref[i]); fn += fref[i] * fref[i]; }
                const char *ck[2] = {"k_q2g16w4_set", "k_q2g16w4c_set"}; double ct[2] = {0, 0};
                for (int v = 0; v < 2; v++) {
                    params_t p = {0}; P_u64(&p, QS); P_u64(&p, DD); P_u64(&p, XQ); P_u64(&p, XF); P_u64(&p, Y); P_u32(&p, (u32)rows); P_u32(&p, (u32)K); P_u32(&p, (u32)NC2);
                    u32 gx2 = (u32)((rows + 255) / 256);
                    launch(ck[v], gx2, 256, &p); run_now(0, 5.0);
                    gpu_read(y, Y, ((u64)NC2 * rows * 4 + 15) & ~15ull);
                    double worst = 0, rms = 0; u64 nrm = 0;
                    for (int c = 0; c < NC2; c++) for (u64 r = 0; r < rows; r += gstep) { double g = cref[(u64)c * rows + r]; rms += g * g; nrm++; }
                    rms = sqrt(rms / (nrm ? nrm : 1));
                    for (int c = 0; c < NC2; c++) for (u64 r = 0; r < rows; r += gstep) {
                        u64 i = (u64)c * rows + r; double e = fabs(y[i] - cref[i]) / (1e-3 + 0.01 * rms + fabs(cref[i])); if (e > worst) worst = e;
                    }
                    double dt = 0;
                    for (int pass = 0; pass < 2; pass++) {
                        QP.used = 0;
                        for (int i = 0; i < reps; i++) launch(ck[v], gx2, 256, &p);
                        double ts = now_s(); run_now(0, 30.0); dt = (now_s() - ts) / reps;
                    }
                    ct[v] = dt;
                    int ok = worst < 1e-4; if (!ok) all_ok = 0;
                    printf("    coarse x64 %-16s 16 col %s (worst %.1e)  %7.1f us%s\n", ck[v], ok ? "ok " : "BAD", worst, dt * 1e6,
                           v ? "" : "");
                }
                printf("    COARSE GEMM %s: k_q2g16w4c %.3fx the per-32 kernel on per-64 input; per-64 quantization error of the outputs %.2e RMS (relative to the fp32-activation outputs)\n",
                       names[ti], ct[0] / ct[1], sqrt(qerr / (fn > 0 ? fn : 1)));
                // the same data with the per-32 rule, for the error yardstick
                double qerr32 = 0;
                for (int c = 0; c < NC2; c++) for (u64 r = 0; r < rows; r += gstep) {
                    double acc = 0, fx = 0;
                    for (u64 b = 0; b < nb; b++) {
                        const u8 *blk = src + (r * nb + b) * 18; float dw = h2f(*(const uint16_t *)blk);
                        for (int h = 0; h < 2; h++) {
                            float am = 0; for (int i = 0; i < 32; i++) am = fmaxf(am, fabsf(xs[(u64)c * K + b * 64 + h * 32 + i]));
                            float dq = am / 127.f, inv = dq > 0.f ? 1.f / dq : 0.f;
                            for (int i = 0; i < 32; i++) {
                                u64 e = b * 64 + h * 32 + i, j = h * 32 + i;
                                int cc = (blk[2 + j / 4] >> (2 * (j % 4))) & 3;
                                acc += (double)dw * (cc - 1) * dq * rintf(xs[(u64)c * K + e] * inv);
                                fx += (double)dw * (cc - 1) * xs[(u64)c * K + e];
                            }
                        }
                    }
                    qerr32 += (acc - fx) * (acc - fx);
                }
                printf("    COARSE ERROR %s: output RMS error vs fp32 activations: per-32 %.2e, per-64 %.2e (%.2fx)\n", names[ti], sqrt(qerr32 / (fn > 0 ? fn : 1)),
                       sqrt(qerr / (fn > 0 ? fn : 1)), sqrt(qerr / (qerr32 > 0 ? qerr32 : 1e-300)));
                free(cref); free(fref); free(xs);
            }
            free(gq); free(gf); free(gx); free(gref);
        }
        // ---- WIDTH=1: decode width sweep for several agents per weight read (multi_agent.h): the mat-vecs
        // k_q2c1..4 (the engine's), the wider k_q2c5..8 candidates (multi_kernels.cuh) and the prefill GEMMs
        // k_q2g8 / k_q2g16w4 at 5..16 columns: time per pass and per column-token, checked against the CPU ----
        if (getenv("WIDTH") && K % 128 == 0) {
            int NW = rows > 65536 ? 8 : 16;   // the head: Y holds 8 columns of 248K rows
            int8_t *wq = malloc((u64)NW * K); float *wf = malloc((u64)NW * (K / 32) * 8); float *wx = malloc(K * 4);
            for (int c = 0; c < NW; c++) {
                for (u64 i = 0; i < K; i++) { float a = 0; for (int j = 0; j < 4; j++) a += (float)rand() / RAND_MAX - 0.5f; wx[i] = a; }
                copy_to_gpu(X, wx, K * 4);
                params_t p = {0}; P_u64(&p, X); P_u64(&p, XQ + (u64)c * K); P_u64(&p, XF + (u64)c * (K / 32) * 8); P_u32(&p, (u32)K);
                launch("k_quant_q2act", (u32)(K / 256 + (K % 256 != 0)), 256, &p); run_now(0, 5.0);
            }
            gpu_read(wq, XQ, (u64)NW * K); gpu_read(wf, XF, (u64)NW * (K / 32) * 8);
            int wstep = rows > 65536 ? 997 : 61;
            struct { const char *k; int nc, rpc, g; } wv[] = {
                {"k_q2c1_set", 1, 16, 0}, {"k_q2c2_set", 2, 16, 0}, {"k_q2c3_set", 3, 16, 0}, {"k_q2c4_set", 4, 16, 0},
                {"k_q2c5_set_r1", 5, 4, 0}, {"k_q2c6_set_r1", 6, 4, 0}, {"k_q2c6_set_r4", 6, 16, 0},
                {"k_q2c8_set_r1", 8, 4, 0}, {"k_q2c8_set_r2", 8, 8, 0}, {"k_q2c8_set_r4", 8, 16, 0},
                {"k_q2g8_set", 4, 64, 1}, {"k_q2g8_set", 5, 64, 1}, {"k_q2g8_set", 6, 64, 1}, {"k_q2g8_set", 8, 64, 1},
                {"k_q2g16w4_set", 8, 256, 1}, {"k_q2g16w4_set", 12, 256, 1}, {"k_q2g16w4_set", 16, 256, 1}};
            double t4 = 0;
            printf("    width sweep (decode, several agents per weight read):\n");
            for (int v = 0; v < (int)(sizeof wv / sizeof *wv); v++) {
                if (wv[v].nc > NW) continue;
                u32 gx = (u32)((rows + wv[v].rpc - 1) / wv[v].rpc);
                params_t p = {0}; P_u64(&p, QS); P_u64(&p, DD); P_u64(&p, XQ); P_u64(&p, XF); P_u64(&p, Y); P_u32(&p, (u32)rows); P_u32(&p, (u32)K);
                if (wv[v].g) P_u32(&p, (u32)wv[v].nc);
                u32 bx = wv[v].g ? 256 : 128;
                launch(wv[v].k, gx, bx, &p); run_now(0, 5.0);
                gpu_read(y, Y, ((u64)wv[v].nc * rows * 4 + 15) & ~15ull);
                double worst = 0, gw = 0, amax = 0;   // gw: GEMM error relative to max(|ref|, 1e-3 x the largest |ref|)
                for (int c = 0; c < wv[v].nc; c++) for (u64 r = (u64)c; r < rows; r += wstep) {
                    double acc = 0;
                    for (u64 b = 0; b < nb; b++) {
                        const u8 *blk = src + (r * nb + b) * 18; float dw = h2f(*(const uint16_t *)blk);
                        for (int h = 0; h < 2; h++) {
                            long sacc = 0;
                            for (int i = 0; i < 32; i++) {
                                u64 e = b * 64 + h * 32 + i, j = h * 32 + i;
                                int cc = (blk[2 + j / 4] >> (2 * (j % 4))) & 3;
                                sacc += (long)cc * wq[(u64)c * K + (e & ~15ull) + (e & 3) * 4 + ((e & 15) >> 2)];
                            }
                            const float *ff = wf + ((u64)c * (K / 32) + b * 2 + h) * 2;
                            acc += (double)dw * ff[0] * (double)sacc - (double)dw * ff[1];
                        }
                    }
                    double d = fabs(y[(u64)c * rows + r] - acc), e = d / (1e-3 + fabs(acc)); if (e > worst) worst = e;
                    if (fabs(acc) > amax) amax = fabs(acc);
                    { double g = d / fmax(1e-3 * fmax(amax, 1e-6), fabs(acc)); if (g > gw) gw = g; }
                }
                if (wv[v].g) worst = gw;
                double dt = 0;
                for (int pass = 0; pass < (v == 0 ? 2 : 1); pass++) {
                    QP.used = 0;
                    for (int i = 0; i < reps; i++) launch(wv[v].k, gx, bx, &p);
                    double ts = now_s(); run_now(0, 30.0); dt = (now_s() - ts) / reps;
                }
                if (v == 3) t4 = dt;
                int ok = worst < (wv[v].g ? 2e-3 : 1e-4); if (!ok) all_ok = 0;   // the GEMMs sum in another order (see above)
                printf("      %-16s %2d col %s (worst %.1e)  %7.1f us/pass  %5.2f us per column-token%s  %6.1f GB/s\n", wv[v].k, wv[v].nc, ok ? "ok " : "BAD", worst,
                       dt * 1e6, dt * 1e6 / wv[v].nc, "", gb / dt);
                if (t4 > 0 && v > 3) printf("        vs k_q2c4_set: %.2fx the pass time for %.2fx the columns\n", dt / t4, wv[v].nc / 4.0);
            }
            free(wq); free(wf); free(wx);
        }
        // ---- VSWEEP=1 (Track A 2026-12-12, needs the TEST cubin q2width_test.cubin): verify-width sweep, 2-8 columns.
        // Narrow column tiles of the k_q2g16w4 arithmetic (k_q2g{8,6,4}w4*, s = no zero-fill staging, mb = occupancy
        // target) against k_q2g16w4_set at the same nc (the verifier B0 timed, minus per-64 scales), and the decode
        // mat-vecs k_q2c*. GEMM variants must be bit-identical to k_q2g16w4_set. Lines: "VSWEEP tensor nc kernel us GB/s exact".
        if (getenv("VSWEEP") && K % 128 == 0 && rows <= 65536) {
            const int NW = 8;
            int8_t *wq = malloc((u64)NW * K); float *wx = malloc(K * 4);
            for (int c = 0; c < NW; c++) {
                for (u64 i = 0; i < K; i++) { float a = 0; for (int j = 0; j < 4; j++) a += (float)rand() / RAND_MAX - 0.5f; wx[i] = a; }
                copy_to_gpu(X, wx, K * 4);
                params_t p = {0}; P_u64(&p, X); P_u64(&p, XQ + (u64)c * K); P_u64(&p, XF + (u64)c * (K / 32) * 8); P_u32(&p, (u32)K);
                launch("k_quant_q2act", (u32)(K / 256 + (K % 256 != 0)), 256, &p); run_now(0, 5.0);
            }
            struct { const char *k; int maxnc, rpc, g, fixnc; } vv[] = {
                {"k_q2g16w4_set", 16, 256, 1, 0}, {"k_q2g16w4s_set", 16, 256, 1, 0},
                {"k_q2g8w4_set", 8, 256, 1, 0}, {"k_q2g8w4s_set", 8, 256, 1, 0}, {"k_q2g8w4s_set_mb2", 8, 256, 1, 0},
                {"k_q2g6w4s_set", 6, 256, 1, 0}, {"k_q2g6w4s_set_mb3", 6, 256, 1, 0},
                {"k_q2g4w4_set", 4, 256, 1, 0}, {"k_q2g4w4s_set", 4, 256, 1, 0}, {"k_q2g4w4s_set_mb2", 4, 256, 1, 0}, {"k_q2g4w4s_set_mb3", 4, 256, 1, 0},
                {"k_q2g8_set", 8, 64, 2, 0},  /* g=2: served g8, different sum order, not expected exact */
                {"k_q2c2_set", 2, 16, 0, 2}, {"k_q2c3_set", 3, 16, 0, 3}, {"k_q2c4_set", 4, 16, 0, 4},
                {"k_q2c5_set_r1", 5, 4, 0, 5}, {"k_q2c6_set_r1", 6, 4, 0, 6}, {"k_q2c8_set_r1", 8, 4, 0, 8},
                // per-64 (C64) group, what the engine's verify pass runs (BONSAI_PF_SCALE 64 default): g 3 = its reference
                // k_q2g16w4c_set, g 4 = narrow C64 tiles that must equal it (timing on per-32 input is still representative)
                {"k_q2g16w4c_set", 16, 256, 3, 0}, {"k_q2g8w4sc_set", 8, 256, 4, 0}, {"k_q2g6w4sc_set", 6, 256, 4, 0}, {"k_q2g4w4sc_set", 4, 256, 4, 0}};
            int ncs[] = {2, 3, 4, 5, 6, 8};
            float *ref = malloc((u64)NW * rows * 4), *yv = malloc((u64)NW * rows * 4), *refc = malloc((u64)NW * rows * 4);
            double gbw = (double)rows * (K / 4) + (double)rows * nb * 2;
            for (int ni = 0; ni < 6; ni++) {
                int nc = ncs[ni];
                for (int v = 0; v < (int)(sizeof vv / sizeof *vv); v++) {
                    if (nc > vv[v].maxnc || (vv[v].fixnc && vv[v].fixnc != nc)) continue;
                    u32 gx = (u32)((rows + vv[v].rpc - 1) / vv[v].rpc), bx = vv[v].g ? 256 : 128;
                    params_t p = {0}; P_u64(&p, QS); P_u64(&p, DD); P_u64(&p, XQ); P_u64(&p, XF); P_u64(&p, Y); P_u32(&p, (u32)rows); P_u32(&p, (u32)K);
                    if (vv[v].g) P_u32(&p, (u32)nc);
                    launch(vv[v].k, gx, bx, &p); run_now(0, 5.0);
                    int isref = v == 0 || vv[v].g == 3;
                    float *rr = vv[v].g >= 3 ? refc : ref;
                    gpu_read(isref ? rr : yv, Y, ((u64)nc * rows * 4 + 15) & ~15ull);
                    int exact = isref ? 1 : !memcmp(rr, yv, (u64)nc * rows * 4);
                    double maxrel = 0;
                    if (!isref && !exact) for (u64 i = 0; i < (u64)nc * rows; i++) { double dd = fabs(yv[i] - rr[i]) / (1e-3 + fabs(rr[i])); if (dd > maxrel) maxrel = dd; }
                    double best = 1e9;
                    for (int round = 0; round < 3; round++) {
                        QP.used = 0;
                        for (int i = 0; i < reps; i++) launch(vv[v].k, gx, bx, &p);
                        double ts = now_s(); run_now(0, 30.0); double dt = (now_s() - ts) / reps; if (dt < best) best = dt;
                    }
                    printf("VSWEEP %s %d %s %.1f %.1f %s %.1e\n", names[ti], nc, vv[v].k, best * 1e6, gbw / best / 1e9,
                           isref ? (v ? "refc" : "ref") : exact ? "exact" : (vv[v].g == 1 || vv[v].g == 4 ? "DIFF" : vv[v].g == 2 ? "order" : "matvec"), maxrel);
                    if ((vv[v].g == 1 || vv[v].g == 4) && !isref && !exact) all_ok = 0;
                    fflush(stdout);
                }
            }
            free(wq); free(wx); free(ref); free(yv); free(refc);
        }
        free(qs); free(dall); free(x); free(xq); free(xf); free(ref); free(refa);
    }
    printf("%s\n", all_ok ? "ALL OK" : "SOME CHECKS FAILED");
    return all_ok ? 0 : 1;
}
