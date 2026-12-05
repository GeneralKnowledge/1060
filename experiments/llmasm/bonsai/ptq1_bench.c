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
#define SLOT(e) (((e) & ~15ull) + ((e) & 3) * 4 + (((e) & 15) >> 2))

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
    QP.mem = nvp_vram_mapped(4u << 20); QP.va = (u64)(uintptr_t)QP.mem; QP.cap = 4u << 20; QP.used = 0;
    SEM = nvp_sys(4096); SEM_VA = (u64)(uintptr_t)SEM; *SEM = 0;
    STG = nvp_vram_mapped(STG_SIZE); STG_VA = (u64)(uintptr_t)STG;
    nvp_compute_init(&PB, lmem, NVP_LMEM_BYTES, M.code_va);
    run_now(0, 5.0);

    u64 Y = nvp_vram(4 << 20), X = nvp_vram(1 << 17), XQ = nvp_vram(1 << 17), XF = nvp_vram(1 << 16);
    float *y = malloc(4 << 20);
    const char *variants[] = {"k_ptq1_r1", "k_ptq1_r2", "k_ptq1_r4"}; const int vr[] = {1, 2, 4};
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
        for (int v = 0; v < 3; v++) {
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
        free(buf); free(x); free(xq); free(xf); free(ref);
    }
    if (!tested) { printf("no PTQ1_0 tensors tested\n"); return 1; }
    printf("%s\n", all_ok ? "ALL OK" : "SOME CHECKS FAILED");
    return all_ok ? 0 : 1;
}
