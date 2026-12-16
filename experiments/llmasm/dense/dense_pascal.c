// dense_pascal.c - dense GQA transformer greedy decode on a GTX 10xx with no libcuda: Qwen3 and Llama-family
// GGUFs with Q8_0, Q4_K and Q6_K weights (first target: MiniCPM5-2B Q4_K_M, arch "llama").
//
// Grown from ../pascal/qwen3_pascal.c (same driver layer nvp.h, same one-pushbuffer-per-token design and the
// same Q8_0 kernels). New here: per-tensor weight types (Q4_K used as stored, Q6_K repacked into planes),
// Q4_K embedding, QK-norm and RoPE style chosen by architecture, all weights in one VRAM arena.
//
// Usage: dense_pascal MODEL.gguf dense_kernels.cubin "tok,tok,..." [n_gen=128] [max_ctx=1024]
//        DENSE_UNIT=1 dense_pascal MODEL.gguf dense_kernels.cubin 1   # k-quant mat-vecs vs a CPU reference
// Prints argmax per position, generated ids, prefill and decode tok/s.
#include "../pascal/nvp.h"
#include <math.h>
#include "../pascal/gguf_min.h"

static struct { u32 n_layer, dim, ffn, n_head, n_kv, head_dim, vocab, qk_norm, rope_pairs; float eps, theta; char arch[16]; } C;
static void model_open(const char *path) {
    gguf_open(path);
    const char *archs[] = {"qwen3", "llama"};
    for (u32 i = 0; i < 2; i++) if (kv_str_eq("general.architecture", archs[i])) snprintf(C.arch, sizeof C.arch, "%s", archs[i]);
    if (!C.arch[0]) DIE("unsupported architecture (this engine runs qwen3 and llama GGUFs)");
    char k[128];
#define KN(name, def) (snprintf(k, sizeof k, "%s." name, C.arch), kv_num(k, def))
    C.n_layer = KN("block_count", 0); C.dim = KN("embedding_length", 0); C.ffn = KN("feed_forward_length", 0);
    C.n_head = KN("attention.head_count", 0); C.n_kv = KN("attention.head_count_kv", 0);
    C.head_dim = KN("attention.key_length", 0); C.theta = KN("rope.freq_base", 10000);
    C.eps = KN("attention.layer_norm_rms_epsilon", 1e-6);
    u32 nrot = KN("rope.dimension_count", 0);
#undef KN
    if (!C.n_layer || !C.dim || !C.ffn || !C.n_head || !C.n_kv || C.n_head % C.n_kv) DIE("GGUF: missing or bad hyperparameters");
    if (!C.head_dim) C.head_dim = C.dim / C.n_head;
    if (nrot && nrot != C.head_dim) DIE("partial RoPE (%u of %u dims) not supported", nrot, C.head_dim);
    C.qk_norm = gt("blk.%d.attn_q_norm.weight", 0) != NULL;
    C.rope_pairs = !strcmp(C.arch, "llama");   // the llama converter permutes Q/K for llama.cpp's adjacent-pair RoPE
}

// ---------------- upload through a BAR1-mapped staging buffer + copy kernel ----------------
static module_t M; static qpool_t QP; static pb_t PB; static u32 *PBMEM; static volatile u32 *SEM; static u64 SEM_VA; static u32 SEQ;
static u8 *STG; static u64 STG_VA; static const u64 STG_SIZE = 4u << 20;

static void run_now(u32 start) {   // submit PB[start..] + a semaphore, wait
    pb_sem_release(&PB, SEM_VA, ++SEQ);
    nvp_submit(&PB, start, PB.n);
    nvp_wait(SEM, SEQ, 5.0, "upload");
    PB.n = 0;
}
static double T_CPY, T_GPU;
static void copy_to_gpu(u64 dst, const void *src, u64 n) {   // n multiple of 16
    kern_t *kc = mod_get(&M, "k_copy");
    for (u64 o = 0; o < n; o += STG_SIZE) {
        u64 c = n - o < STG_SIZE ? n - o : STG_SIZE;
        double t0 = now_s();
        memcpy(STG, (const u8 *)src + o, c); wmb();
        double t1 = now_s(); T_CPY += t1 - t0;
        params_t p = {0}; P_u64(&p, STG_VA); P_u64(&p, dst + o); P_u64(&p, (c + 15) / 16);
        if (QP.used + 768 > QP.cap / 2) QP.used = 0;
        nvp_launch(&PB, &QP, &M, kc, 128, 1, 256, 0, p.b, p.n);
        run_now(0);
        T_GPU += now_s() - t1;
    }
}
static void gpu_read(void *dst, u64 src, u64 n) {   // n <= STG_SIZE
    u64 n16 = (n + 15) & ~15ull;
    params_t cp = {0}; P_u64(&cp, src); P_u64(&cp, STG_VA); P_u64(&cp, n16 / 16);
    PB.n = 0; nvp_launch(&PB, &QP, &M, mod_get(&M, "k_copy"), 1, 1, 256, 0, cp.b, cp.n); run_now(0);
    memcpy(dst, STG, n);
}

// ---------------- weights: one VRAM arena, per-tensor type ----------------
static u64 AR_VA, AR_SIZE, AR_USED;
static u64 aalloc(u64 n) {
    u64 v = AR_VA + AR_USED; AR_USED += (n + 256 + 255) & ~255ull;   // +256: chunked uploads may overrun by < 16 bytes
    if (AR_USED > AR_SIZE) DIE("weight arena full (%llu of %llu MiB)", (unsigned long long)(AR_USED >> 20), (unsigned long long)(AR_SIZE >> 20));
    return v;
}
enum { T_Q8_0 = 8, T_Q4_K = 12, T_Q6_K = 14 };
typedef struct { u32 type, rows, K; u64 a, b, c, d; } wmat_t;   // Q8_0: a qs, b d | Q4_K: a blocks | Q6_K: a ql, b qh, c sc, d d
static u64 row_bytes(u32 type, u32 K) { return type == T_Q8_0 ? (u64)K / 32 * 34 : type == T_Q4_K ? (u64)K / 256 * 144 : (u64)K / 256 * 210; }
static wmat_t alloc_w(u32 type, u32 rows, u32 K) {
    wmat_t m = { .type = type, .rows = rows, .K = K };
    if (type == T_Q8_0) { if (K % 32) DIE("Q8_0 K %u", K); m.a = aalloc((u64)rows * K); m.b = aalloc((u64)rows * (K / 32) * 2); }
    else if (type == T_Q4_K) { if (K % 256) DIE("Q4_K K %u", K); m.a = aalloc((u64)rows * row_bytes(type, K)); }
    else if (type == T_Q6_K) { if (K % 256) DIE("Q6_K K %u", K);
        m.a = aalloc((u64)rows * K / 2); m.b = aalloc((u64)rows * K / 4); m.c = aalloc((u64)rows * K / 16); m.d = aalloc((u64)rows * K / 128); }
    else DIE("weight type %u not supported (Q8_0, Q4_K, Q6_K)", type);
    return m;
}
// tensor t (rows x K, its type = m's) -> rows [row0, row0 + t rows) of m
static void upload_w(gt_t *t, wmat_t *m, u64 row0) {
    if (!t) DIE("missing tensor");
    if (t->type != m->type) DIE("%s: type %u, expected %u", t->name, t->type, m->type);
    u64 K = t->ne[0], rows = t->ne[1], rb = row_bytes(t->type, K);
    if (K != m->K || row0 + rows > m->rows) DIE("%s: shape %llux%llu does not fit", t->name, (unsigned long long)K, (unsigned long long)rows);
    const u8 *src = G + G_data + t->off;
    u64 chunk = STG_SIZE / (K > rb ? K : rb); if (chunk > rows) chunk = rows; if (!chunk) DIE("%s: row too large", t->name);
    if (t->type == T_Q4_K) {   // used as stored
        for (u64 r = 0; r < rows; r += chunk) { u64 n = rows - r < chunk ? rows - r : chunk; copy_to_gpu(m->a + (row0 + r) * rb, src + r * rb, n * rb); }
        return;
    }
    u64 nb32 = K / 32, nb256 = K / 256;
    u8 *p1 = malloc(chunk * K + 16), *p2 = malloc(chunk * K / 2 + 16), *p3 = malloc(chunk * K / 4 + 16), *p4 = malloc(chunk * K / 16 + 16);
    for (u64 r = 0; r < rows; r += chunk) {
        u64 n = rows - r < chunk ? rows - r : chunk;
        if (t->type == T_Q8_0) {
            for (u64 i = 0; i < n; i++) for (u64 b = 0; b < nb32; b++) {
                const u8 *blk = src + ((r + i) * nb32 + b) * 34;
                memcpy(p2 + (i * nb32 + b) * 2, blk, 2); memcpy(p1 + i * K + b * 32, blk + 2, 32);
            }
            copy_to_gpu(m->a + (row0 + r) * K, p1, n * K);
            copy_to_gpu(m->b + (row0 + r) * nb32 * 2, p2, (n * nb32 * 2 + 15) & ~15ull);
        } else {   // Q6_K block: ql[128] qh[64] sc[16] d(fp16) -> planes
            for (u64 i = 0; i < n; i++) for (u64 b = 0; b < nb256; b++) {
                const u8 *blk = src + (r + i) * rb + b * 210;
                memcpy(p1 + i * K / 2 + b * 128, blk, 128); memcpy(p2 + i * K / 4 + b * 64, blk + 128, 64);
                memcpy(p3 + i * K / 16 + b * 16, blk + 192, 16); memcpy(p4 + i * K / 128 + b * 2, blk + 208, 2);
            }
            copy_to_gpu(m->a + (row0 + r) * K / 2, p1, n * K / 2);
            copy_to_gpu(m->b + (row0 + r) * K / 4, p2, n * K / 4);
            copy_to_gpu(m->c + (row0 + r) * K / 16, p3, n * K / 16);
            copy_to_gpu(m->d + (row0 + r) * K / 128, p4, (n * K / 128 + 15) & ~15ull);
        }
    }
    free(p1); free(p2); free(p3); free(p4);
}
static wmat_t load_w(const char *fmt, int l) { gt_t *t = gt(fmt, l); if (!t) { char n[96]; snprintf(n, sizeof n, fmt, l); DIE("missing %s", n); }
    wmat_t m = alloc_w(t->type, t->ne[1], t->ne[0]); upload_w(t, &m, 0); return m; }
static u64 upload_f32(gt_t *t) {
    if (!t) DIE("missing tensor");
    if (t->type != 0) DIE("%s: expected F32", t->name);
    u64 n = t->ne[0] * 4, dst = aalloc(n);
    u8 *tmp = calloc(1, (n + 15) & ~15ull); memcpy(tmp, G + G_data + t->off, n);
    copy_to_gpu(dst, tmp, (n + 15) & ~15ull); free(tmp);
    return dst;
}

// ---------------- CPU reference dequant (DENSE_UNIT) ----------------
static float h2f_(uint16_t h) { u32 s = (h >> 15) << 31, e = (h >> 10) & 31, f = h & 1023, u;
    if (e == 0) { if (!f) u = s; else { e = 127 - 15 + 1; while (!(f & 1024)) { f <<= 1; e--; } f &= 1023; u = s | e << 23 | f << 13; } }
    else if (e == 31) u = s | 0x7f800000 | f << 13; else u = s | (e + 112) << 23 | f << 13;
    float r; memcpy(&r, &u, 4); return r; }
static void deq_row(const gt_t *t, u64 row, float *w) {
    u64 K = t->ne[0], rb = row_bytes(t->type, K); const u8 *s = G + G_data + t->off + row * rb;
    if (t->type == T_Q8_0) for (u64 b = 0; b < K / 32; b++) { uint16_t h; memcpy(&h, s + b * 34, 2);
        for (int j = 0; j < 32; j++) w[b * 32 + j] = h2f_(h) * (int8_t)s[b * 34 + 2 + j]; }
    else if (t->type == T_Q4_K) for (u64 b = 0; b < K / 256; b++) {
        const u8 *x = s + b * 144, *sc = x + 4, *q = x + 16; uint16_t hd, hm; memcpy(&hd, x, 2); memcpy(&hm, x + 2, 2);
        float d = h2f_(hd), dmin = h2f_(hm);
        for (int j = 0; j < 8; j++) {
            int scv, mv; if (j < 4) { scv = sc[j] & 63; mv = sc[j + 4] & 63; } else { scv = (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4); mv = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4); }
            for (int k = 0; k < 32; k++) w[b * 256 + j * 32 + k] = d * scv * ((q[(j / 2) * 32 + k] >> (4 * (j & 1))) & 15) - dmin * mv;
        } }
    else for (u64 b = 0; b < K / 256; b++) {
        const u8 *ql = s + b * 210, *qh = ql + 128; const int8_t *sc = (const int8_t *)(ql + 192); uint16_t hd; memcpy(&hd, ql + 208, 2);
        float d = h2f_(hd); float *y = w + b * 256;
        for (int n = 0; n < 2; n++, y += 128, ql += 64, qh += 32, sc += 8) for (int l = 0; l < 32; l++) { int is = l / 16;
            y[l] = d * sc[is] * ((int)((ql[l] & 15) | ((qh[l] & 3) << 4)) - 32);
            y[l + 32] = d * sc[is + 2] * ((int)((ql[l + 32] & 15) | (((qh[l] >> 2) & 3) << 4)) - 32);
            y[l + 64] = d * sc[is + 4] * ((int)((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32);
            y[l + 96] = d * sc[is + 6] * ((int)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32); } }
}

struct State { u32 token, pos, n_prompt, n_stop; unsigned long long best; u32 prompt[4096]; u32 out[4096]; };
static u64 XQ, XD;
static int launches; static u32 lb[4096];
#define L_(k, gx, bx, sh) do { lb[launches] = PB.n; nvp_launch(&PB, &QP, &M, k, gx, 1, bx, sh, p.b, p.n); launches++; } while (0)
static void gemv(const wmat_t *m, u64 y, int add) {   // y (+)= m . dequant(XQ, XD)
    params_t p = {0}; u32 g = (m->rows + 3) / 4;
    if (m->type == T_Q8_0) { P_u64(&p, m->a); P_u64(&p, m->b); P_u64(&p, XQ); P_u64(&p, XD); P_u64(&p, y); P_u32(&p, m->rows); P_u32(&p, m->K);
        L_(mod_get(&M, add ? "k_gemv_add" : "k_gemv"), g, 128, 0); }
    else if (m->type == T_Q4_K) { P_u64(&p, m->a); P_u64(&p, XQ); P_u64(&p, XD); P_u64(&p, y); P_u32(&p, m->rows); P_u32(&p, m->K); P_u32(&p, add);
        L_(mod_get(&M, "k_gemv_q4k"), g, 128, 0); }
    else { P_u64(&p, m->a); P_u64(&p, m->b); P_u64(&p, m->c); P_u64(&p, m->d); P_u64(&p, XQ); P_u64(&p, XD); P_u64(&p, y); P_u32(&p, m->rows); P_u32(&p, m->K); P_u32(&p, add);
        L_(mod_get(&M, "k_gemv_q6k"), g, 128, 0); }
}
static void lmhead(const wmat_t *m, u64 st) {
    params_t p = {0}; u32 g = (m->rows + 3) / 4;
    if (m->type == T_Q8_0) { P_u64(&p, m->a); P_u64(&p, m->b); P_u64(&p, XQ); P_u64(&p, XD); P_u64(&p, st); P_u32(&p, m->rows); P_u32(&p, m->K);
        L_(mod_get(&M, "k_lmhead_argmax"), g, 128, 0); }
    else if (m->type == T_Q4_K) { P_u64(&p, m->a); P_u64(&p, XQ); P_u64(&p, XD); P_u64(&p, st); P_u32(&p, m->rows); P_u32(&p, m->K);
        L_(mod_get(&M, "k_lmhead_argmax_q4k"), g, 128, 0); }
    else { P_u64(&p, m->a); P_u64(&p, m->b); P_u64(&p, m->c); P_u64(&p, m->d); P_u64(&p, XQ); P_u64(&p, XD); P_u64(&p, st); P_u32(&p, m->rows); P_u32(&p, m->K);
        L_(mod_get(&M, "k_lmhead_argmax_q6k"), g, 128, 0); }
}

// DENSE_UNIT=1: each weight type's mat-vec on real tensors vs a float64 CPU dot of dequantized weights with the
// same int8 activations. Pass = every row within 1e-4 of sum |w||x| (fp32 accumulation order differs only).
static int unit_tensor(const char *name, const wmat_t *m, const gt_t *t) {
    u32 K = m->K, rows = m->rows < 4096 ? m->rows : 4096;   // first 4096 rows (output: of 130K)
    int8_t *xq = malloc(K); float *xd = malloc(K / 32 * 4), *x = malloc(K * 4), *w = malloc(K * 4), *y = malloc(rows * 4);
    u32 seed = 12345;
    for (u32 i = 0; i < K; i++) { seed = seed * 1664525u + 1013904223u; x[i] = ((seed >> 8) / 16777216.f - 0.5f) * ((i % 53 == 0) ? 8.f : 1.f); }
    for (u32 b = 0; b < K / 32; b++) { float a = 0; for (int j = 0; j < 32; j++) a = fmaxf(a, fabsf(x[b * 32 + j]));
        float d = a / 127.f, inv = d > 0 ? 1.f / d : 0.f; xd[b] = d; for (int j = 0; j < 32; j++) xq[b * 32 + j] = (int8_t)lrintf(x[b * 32 + j] * inv); }
    copy_to_gpu(XQ, xq, (K + 15) & ~15u); copy_to_gpu(XD, xd, (K / 32 * 4 + 15) & ~15u);
    u64 Y = aalloc((u64)m->rows * 4);
    wmat_t mm = *m; mm.rows = rows;
    PB.n = 0; launches = 0; gemv(&mm, Y, 0); run_now(0);
    gpu_read(y, Y, rows * 4);
    double worst = 0; int bad = 0;
    for (u32 r = 0; r < rows; r++) {
        deq_row(t, r, w); double ref = 0, mag = 0;
        for (u32 k = 0; k < K; k++) { double xv = (double)xq[k] * xd[k / 32]; ref += w[k] * xv; mag += fabs(w[k] * xv); }
        double e = fabs(y[r] - ref) / (mag + 1e-30); if (e > worst) worst = e; if (e > 1e-4) bad++;
    }
    printf("[unit] %-26s type %-4s %5u x %5u: worst rel err %.2e, %d rows over 1e-4 -> %s\n", name,
           m->type == T_Q8_0 ? "Q8_0" : m->type == T_Q4_K ? "Q4_K" : "Q6_K", rows, K, worst, bad, bad ? "FAIL" : "ok");
    free(xq); free(xd); free(x); free(w); free(y); return bad;
}

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: %s model.gguf kernels.cubin tok,tok,... [n_gen] [max_ctx]\n", argv[0]); return 2; }
    int n_gen = argc > 4 ? atoi(argv[4]) : 128, max_ctx = argc > 5 ? atoi(argv[5]) : 1024;
    model_open(argv[1]);
    printf("[dense] %s: %u layers, dim %u, ffn %u, heads %u/%u x %u, theta %.0f, eps %g, qk-norm %u, rope %s\n", C.arch, C.n_layer, C.dim, C.ffn,
           C.n_head, C.n_kv, C.head_dim, C.theta, C.eps, C.qk_norm, C.rope_pairs ? "adjacent pairs" : "neox");
    if (C.head_dim != 128) DIE("head_dim %u: kernels assume 128", C.head_dim);
    gt_t *emb = gt("token_embd.weight", 0); if (!emb) DIE("missing token_embd.weight"); C.vocab = emb->ne[1];
    if (getenv("DENSE_DRY")) {   // no GPU: parse, count weight types and arena size, then stop
        u64 tot = 0; int cnt[256] = {0};
        for (int i = 0; i < GN; i++) { tot += GT[i].bytes + 1024; if (GT[i].type < 256) cnt[GT[i].type]++;
            if (GT[i].type != 0 && GT[i].type != T_Q8_0 && GT[i].type != T_Q4_K && GT[i].type != T_Q6_K) DIE("%s: type %u unsupported", GT[i].name, GT[i].type); }
        printf("[dense] dry: vocab %u, %d tensors (F32 %d, Q8_0 %d, Q4_K %d, Q6_K %d), weight arena %.0f MiB, output %s\n", C.vocab, GN,
               cnt[0], cnt[T_Q8_0], cnt[T_Q4_K], cnt[T_Q6_K], tot / 1048576.0, gt("output.weight", 0) ? "untied" : "tied");
        return 0;
    }

    nvp_init(0);
    mod_load(&M, argv[2], nvp_vram_mapped);
    u64 lmem = nvp_vram(NVP_LMEM_BYTES);
    PBMEM = nvp_vram_mapped(2u << 20); pb_init(&PB, PBMEM, (u64)(uintptr_t)PBMEM, (2u << 20) / 4);
    QP.mem = nvp_vram_mapped(4u << 20); QP.va = (u64)(uintptr_t)QP.mem; QP.cap = 4u << 20; QP.used = 0;
    SEM = nvp_sys(4096); SEM_VA = (u64)(uintptr_t)SEM; *SEM = 0;
    { const char *sm = getenv("NVP_STAGING"); int bar1 = !(sm && !strcmp(sm, "sys"));
      STG = bar1 ? nvp_vram_mapped(STG_SIZE) : nvp_sys(STG_SIZE); STG_VA = (u64)(uintptr_t)STG; }
    nvp_compute_init(&PB, lmem, NVP_LMEM_BYTES, M.code_va);
    run_now(0);

    // ---- weights (one arena sized from the file: every format here keeps its stored size) ----
    double t0 = now_s();
    u32 D = C.dim, F = C.ffn, H = C.n_head, KV = C.n_kv, HD = C.head_dim, L = C.n_layer;
    { u64 tot = 0; for (int i = 0; i < GN; i++) tot += GT[i].bytes + 1024; AR_SIZE = (tot + (16u << 20) + 0x1fffff) & ~0x1fffffull; AR_VA = nvp_vram(AR_SIZE); }
    wmat_t E = load_w("token_embd.weight", 0);
    if (E.type != T_Q8_0 && E.type != T_Q4_K) DIE("token_embd type %u: Q8_0 or Q4_K only", E.type);
    wmat_t OUT = E;
    if (gt("output.weight", 0)) OUT = load_w("output.weight", 0);
    u64 out_norm = upload_f32(gt("output_norm.weight", 0));
    wmat_t *Wq = calloc(L, sizeof(wmat_t)), *Wk = calloc(L, sizeof(wmat_t)), *Wv = calloc(L, sizeof(wmat_t)), *Wo = calloc(L, sizeof(wmat_t)),
           *Wgu = calloc(L, sizeof(wmat_t)), *Wg = calloc(L, sizeof(wmat_t)), *Wu = calloc(L, sizeof(wmat_t)), *Wd = calloc(L, sizeof(wmat_t));
    u64 *an = calloc(L, 8), *fn = calloc(L, 8), *qn = calloc(L, 8), *kn = calloc(L, 8);
    int fused_gu = 0;
    for (u32 l = 0; l < L; l++) {
        Wq[l] = load_w("blk.%d.attn_q.weight", l); Wk[l] = load_w("blk.%d.attn_k.weight", l); Wv[l] = load_w("blk.%d.attn_v.weight", l);
        Wo[l] = load_w("blk.%d.attn_output.weight", l);
        gt_t *g = gt("blk.%d.ffn_gate.weight", l), *u = gt("blk.%d.ffn_up.weight", l);
        if (g && u && g->type == u->type) { Wgu[l] = alloc_w(g->type, 2 * F, D); upload_w(g, &Wgu[l], 0); upload_w(u, &Wgu[l], F); fused_gu++; }
        else { Wg[l] = load_w("blk.%d.ffn_gate.weight", l); Wu[l] = load_w("blk.%d.ffn_up.weight", l); }
        Wd[l] = load_w("blk.%d.ffn_down.weight", l);
        an[l] = upload_f32(gt("blk.%d.attn_norm.weight", l)); fn[l] = upload_f32(gt("blk.%d.ffn_norm.weight", l));
        if (C.qk_norm) { qn[l] = upload_f32(gt("blk.%d.attn_q_norm.weight", l)); kn[l] = upload_f32(gt("blk.%d.attn_k_norm.weight", l)); }
        else { qn[l] = kn[l] = out_norm; }   // unused
    }
    { double tt = now_s() - t0; printf("[dense] weights uploaded in %.1f s (%llu MiB arena, %llu MiB used; staging %.1f s, copy waits %.1f s); gate+up fused in %d of %u layers\n",
        tt, (unsigned long long)(AR_SIZE >> 20), (unsigned long long)(AR_USED >> 20), T_CPY, T_GPU, fused_gu, L); }

    // ---- activations, KV cache, state ----
    u32 QKV = (H + 2 * KV) * HD;
    u64 x = nvp_vram(1 << 20), qkv = nvp_vram(1 << 20), q = nvp_vram(1 << 20), att = nvp_vram(1 << 20), gu = nvp_vram(1 << 20);
    XQ = nvp_vram(1 << 20); XD = nvp_vram(1 << 20);
    if ((u64)QKV * 4 > (1 << 20) || (u64)2 * F * 4 > (1 << 20)) DIE("activation buffers too small");
    if (getenv("DENSE_UNIT")) {
        int bad = 0;
        bad += unit_tensor("blk.0.attn_q", &Wq[0], gt("blk.0.attn_q.weight", 0));
        bad += unit_tensor("blk.0.attn_v", &Wv[0], gt("blk.0.attn_v.weight", 0));
        bad += unit_tensor("blk.1.attn_v", &Wv[1], gt("blk.1.attn_v.weight", 1));
        bad += unit_tensor("blk.0.ffn_down", &Wd[0], gt("blk.0.ffn_down.weight", 0));
        bad += unit_tensor("blk.2.ffn_down", &Wd[2], gt("blk.2.ffn_down.weight", 2));
        if (fused_gu) { wmat_t up = Wgu[0]; up.rows = F; bad += unit_tensor("blk.0.ffn_gate (fused)", &up, gt("blk.0.ffn_gate.weight", 0)); }
        bad += unit_tensor("output", &OUT, gt(OUT.a == E.a ? "token_embd.weight" : "output.weight", 0));
        printf("[unit] RESULT: %s\n", bad ? "FAIL" : "PASS");
        return bad ? 1 : 0;
    }
    if (max_ctx > 4096) DIE("max_ctx %d > 4096 (attention scores live in 16 KiB of shared memory per head)", max_ctx);
    u64 kvl = (u64)max_ctx * KV * HD * 4;
    u64 kc = nvp_vram(((kvl * L) + 0x1fffff) & ~0x1fffffull), vc = nvp_vram(((kvl * L) + 0x1fffff) & ~0x1fffffull);
    struct State *st = calloc(1, sizeof(struct State) + 16);
    u64 st_va = nvp_vram((sizeof(struct State) + 0xfff) & ~0xfffull);
    u32 *host_out = nvp_sys(4u << 14); u64 host_out_va = (u64)(uintptr_t)host_out;
    printf("[dense] KV cache %.0f MiB (fp32, %d positions)\n", 2.0 * kvl * L / 1048576.0, max_ctx);

    // ---- prompt ----
    u32 np = 0;
    for (char *s = argv[3]; *s && np < 4096; ) { st->prompt[np++] = strtoul(s, &s, 10); if (*s == ',') s++; }
    if (np == 0 || np + n_gen > (u32)max_ctx) DIE("bad prompt/ctx sizes (%u + %d > %d)", np, n_gen, max_ctx);
    st->token = st->prompt[0]; st->pos = 0; st->n_prompt = np; st->best = 0;
    copy_to_gpu(st_va, st, (sizeof(struct State) + 15) & ~15ull);

    // ---- the static per-token pushbuffer ----
    kern_t *k_rms = mod_get(&M, "k_rmsnorm_q"), *k_rope = mod_get(&M, "k_qk_rope"), *k_attn = mod_get(&M, "k_attn"),
           *k_quant = mod_get(&M, "k_quant"), *k_swiglu = mod_get(&M, "k_swiglu_q"), *k_fin = mod_get(&M, "k_finalize");
    u32 tok_start = 4096; PB.n = tok_start; launches = 0;
    params_t p;
    p = (params_t){0}; P_u64(&p, st_va);
    if (E.type == T_Q8_0) { P_u64(&p, E.a); P_u64(&p, E.b); P_u64(&p, x); P_u32(&p, D); L_(mod_get(&M, "k_embed"), 1, 256, 0); }
    else { P_u64(&p, E.a); P_u64(&p, x); P_u32(&p, D); L_(mod_get(&M, "k_embed_q4k"), 1, 256, 0); }
    for (u32 l = 0; l < L; l++) {
        u64 kcl = kc + l * kvl, vcl = vc + l * kvl;
        p = (params_t){0}; P_u64(&p, x); P_u64(&p, an[l]); P_u64(&p, XQ); P_u64(&p, XD); P_u32(&p, D); P_f32(&p, C.eps); L_(k_rms, 1, 1024, 0);
        gemv(&Wq[l], qkv, 0); gemv(&Wk[l], qkv + (u64)H * HD * 4, 0); gemv(&Wv[l], qkv + (u64)(H + KV) * HD * 4, 0);
        p = (params_t){0}; P_u64(&p, st_va); P_u64(&p, qkv); P_u64(&p, qn[l]); P_u64(&p, kn[l]); P_u64(&p, q); P_u64(&p, kcl); P_u64(&p, vcl);
        P_u32(&p, H); P_u32(&p, KV); P_f32(&p, C.eps); P_f32(&p, C.theta); P_u32(&p, C.qk_norm); P_u32(&p, C.rope_pairs); L_(k_rope, H + KV, 128, 0);
        p = (params_t){0}; P_u64(&p, st_va); P_u64(&p, q); P_u64(&p, kcl); P_u64(&p, vcl); P_u64(&p, att); P_u32(&p, H); P_u32(&p, KV); P_u32(&p, max_ctx);
        L_(k_attn, H, 128, max_ctx * 4);
        p = (params_t){0}; P_u64(&p, att); P_u64(&p, XQ); P_u64(&p, XD); P_u32(&p, H * HD); L_(k_quant, (H * HD + 255) / 256, 256, 0);
        gemv(&Wo[l], x, 1);
        p = (params_t){0}; P_u64(&p, x); P_u64(&p, fn[l]); P_u64(&p, XQ); P_u64(&p, XD); P_u32(&p, D); P_f32(&p, C.eps); L_(k_rms, 1, 1024, 0);
        if (Wgu[l].rows) gemv(&Wgu[l], gu, 0);
        else { gemv(&Wg[l], gu, 0); gemv(&Wu[l], gu + (u64)F * 4, 0); }
        p = (params_t){0}; P_u64(&p, gu); P_u64(&p, XQ); P_u64(&p, XD); P_u32(&p, F); L_(k_swiglu, F / 256, 256, 0);
        gemv(&Wd[l], x, 1);
    }
    p = (params_t){0}; P_u64(&p, x); P_u64(&p, out_norm); P_u64(&p, XQ); P_u64(&p, XD); P_u32(&p, D); P_f32(&p, C.eps); L_(k_rms, 1, 1024, 0);
    lmhead(&OUT, st_va);
    p = (params_t){0}; P_u64(&p, st_va); P_u64(&p, host_out_va); L_(k_fin, 1, 32, 0);
    u32 tok_end = PB.n;
    u32 sem_start = PB.n;
    for (u32 i = 1; i <= np + n_gen; i++) pb_sem_release(&PB, SEM_VA, SEQ + i);
    u32 sem_len = (PB.n - sem_start) / (np + n_gen);
    wmb();
    printf("[dense] token pushbuffer: %d launches, %u dwords; QMD pool %u KiB\n", launches, tok_end - tok_start, QP.used >> 10);
    if (F % 256) DIE("ffn %u not a multiple of 256", F);

    // ---- prefill (token by token through the same pushbuffer), then decode ----
    u32 base = SEQ;
    double tp0 = now_s();
    for (u32 i = 0; i < np; i++) { nvp_submit(&PB, tok_start, tok_end); nvp_submit(&PB, sem_start + i * sem_len, sem_start + (i + 1) * sem_len); }
    nvp_wait(SEM, base + np, 120.0, "prefill");
    double tp1 = now_s();
    for (u32 i = np; i < np + n_gen; i++) { nvp_submit(&PB, tok_start, tok_end); nvp_submit(&PB, sem_start + i * sem_len, sem_start + (i + 1) * sem_len); }
    nvp_wait(SEM, base + np + n_gen, 300.0, "decode");
    double tp2 = now_s();
    printf("[dense] prompt %u tokens: %.2f ms (%.1f tok/s, token by token)\n", np, (tp1 - tp0) * 1e3, np / (tp1 - tp0));
    printf("[dense] decode %d tokens: %.2f ms (%.2f tok/s, %.1f us/token)\n", n_gen, (tp2 - tp1) * 1e3, n_gen / (tp2 - tp1), (tp2 - tp1) * 1e6 / n_gen);
    printf("[dense] argmax per position:");
    for (u32 i = 0; i < np - 1 + n_gen; i++) printf("%s%u", i ? "," : " ", host_out[i]);
    printf("\n[dense] generated:");
    for (u32 i = np - 1; i < np - 1 + n_gen; i++) printf("%s%u", i == np - 1 ? " " : ",", host_out[i]);
    printf("\n");
    return 0;
}
