// qwen3_pascal.c - Qwen3 dense (Q8_0 GGUF) greedy decode on a GTX 10xx with no libcuda.
//
// Step 2 of porting llm.asm's GPU path to Pascal: the driver layer is nvp.h (raw RM ioctls,
// QMD v02_01), kernels are qwen3_kernels.cu compiled for sm_61. Like llm.asm's "static pool",
// one token is one prebuilt pushbuffer (~280 launches) whose dynamic inputs (token, pos) live in
// GPU-visible memory, so generating N tokens is N GPFIFO entries with no CPU work in between.
//
// Usage: qwen3_pascal MODEL.gguf KERNELS.cubin "tok,tok,..." [n_gen=128] [max_ctx=1024]
// Prints generated token ids, prefill and decode tok/s.
#include "nvp.h"
#include <sys/mman.h>
#include <math.h>

// ---------------- GGUF ----------------
typedef struct { char name[96]; u32 type; u64 ne[4]; u32 nd; u64 off; } gt_t;
static u8 *G; static u64 G_size, G_data; static gt_t GT[1024]; static int GN;
static struct { u32 n_layer, dim, ffn, n_head, n_kv, head_dim, vocab; float eps, theta; } C;

static u64 rd_u64(u64 *p) { u64 v; memcpy(&v, G + *p, 8); *p += 8; return v; }
static u32 rd_u32(u64 *p) { u32 v; memcpy(&v, G + *p, 4); *p += 4; return v; }
static void skip_val(u64 *p, u32 t) {
    static const int sz[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    if (t == 8) { u64 n = rd_u64(p); *p += n; }
    else if (t == 9) { u32 et = rd_u32(p); u64 n = rd_u64(p); for (u64 i = 0; i < n; i++) skip_val(p, et); }
    else *p += sz[t];
}
static void gguf_open(const char *path) {
    int fd = open(path, O_RDONLY); if (fd < 0) DIE("open %s", path);
    struct stat st; fstat(fd, &st); G_size = st.st_size;
    G = mmap(NULL, G_size, PROT_READ, MAP_PRIVATE, fd, 0); if (G == MAP_FAILED) DIE("mmap gguf");
    u64 p = 4; u32 ver = rd_u32(&p); u64 nt = rd_u64(&p), nkv = rd_u64(&p); (void)ver;
    u32 align = 32;
    for (u64 i = 0; i < nkv; i++) {
        u64 kl = rd_u64(&p); char key[128] = {0}; memcpy(key, G + p, kl < 127 ? kl : 127); p += kl;
        u32 t = rd_u32(&p); u64 vp = p;
        #define KEY(s) (!strcmp(key, s))
        if (t == 4 || t == 5) { u32 v; memcpy(&v, G + vp, 4);
            if (KEY("qwen3.block_count")) C.n_layer = v; else if (KEY("qwen3.embedding_length")) C.dim = v;
            else if (KEY("qwen3.feed_forward_length")) C.ffn = v; else if (KEY("qwen3.attention.head_count")) C.n_head = v;
            else if (KEY("qwen3.attention.head_count_kv")) C.n_kv = v; else if (KEY("qwen3.attention.key_length")) C.head_dim = v;
            else if (KEY("general.alignment")) align = v; }
        if (t == 6) { float v; memcpy(&v, G + vp, 4);
            if (KEY("qwen3.rope.freq_base")) C.theta = v; else if (KEY("qwen3.attention.layer_norm_rms_epsilon")) C.eps = v; }
        if (KEY("general.architecture")) { u64 q = vp; u64 n = rd_u64(&q); if (n != 5 || memcmp(G + q, "qwen3", 5)) DIE("not a qwen3 GGUF"); }
        skip_val(&p, t);
    }
    for (u64 i = 0; i < nt; i++) {
        gt_t *t = &GT[GN++];
        u64 nl = rd_u64(&p); memcpy(t->name, G + p, nl < 95 ? nl : 95); p += nl;
        t->nd = rd_u32(&p); for (u32 d = 0; d < t->nd; d++) t->ne[d] = rd_u64(&p);
        t->type = rd_u32(&p); t->off = rd_u64(&p);
    }
    G_data = (p + align - 1) / align * align;
    if (!C.head_dim) C.head_dim = C.dim / C.n_head;
    if (!C.theta) C.theta = 1e6f;
    if (!C.eps) C.eps = 1e-6f;
}
static gt_t *gt(const char *fmt, int l) {
    char n[96]; snprintf(n, sizeof n, fmt, l);
    for (int i = 0; i < GN; i++) if (!strcmp(GT[i].name, n)) return &GT[i];
    return NULL;
}

// ---------------- upload through a BAR1-mapped staging buffer + copy kernel ----------------
static module_t M; static qpool_t QP; static pb_t PB; static u32 *PBMEM; static volatile u32 *SEM; static u64 SEM_VA; static u32 SEQ;
static u8 *STG; static u64 STG_VA; static const u64 STG_SIZE = 4u << 20;

static void run_now(u32 start) {   // submit PB[start..] + a semaphore, wait
    pb_sem_release(&PB, SEM_VA, ++SEQ);
    nvp_submit(&PB, start, PB.n);
    nvp_wait(SEM, SEQ, 5.0, "upload");
    PB.n = 0;            // scratch pushbuffer region is reused
}
static double T_CPY, T_GPU;   // upload time split: host writes into staging vs waiting for the copy kernel
static void copy_to_gpu(u64 dst, const void *src, u64 n) {   // n multiple of 16
    kern_t *kc = mod_get(&M, "k_copy");
    for (u64 o = 0; o < n; o += STG_SIZE) {
        u64 c = n - o < STG_SIZE ? n - o : STG_SIZE;
        double t0 = now_s();
        memcpy(STG, (const u8 *)src + o, c); wmb();
        double t1 = now_s(); T_CPY += t1 - t0;
        params_t p = {0}; P_u64(&p, STG_VA); P_u64(&p, dst + o); P_u64(&p, (c + 15) / 16);
        // each copy gets its own QMD + cbuf0 (reusing one slot served stale params from the constant cache)
        if (QP.used + 768 > QP.cap / 2) QP.used = 0;
        nvp_launch(&PB, &QP, &M, kc, 128, 1, 256, 0, p.b, p.n);
        run_now(0);
        T_GPU += now_s() - t1;
    }
}
// Q8_0 tensor rows -> qs (int8 [rows][K]) at qs_dst + row0*K and d (fp16 [rows][K/32]) at d_dst
static void upload_q8(gt_t *t, u64 qs_dst, u64 d_dst, u64 row0) {
    if (t->type != 8) DIE("%s: type %u, only Q8_0 is supported", t->name, t->type);
    u64 K = t->ne[0], rows = t->ne[1], nb = K / 32;
    const u8 *src = G + G_data + t->off;
    u64 chunk = STG_SIZE / K; if (chunk > rows) chunk = rows;
    u8 *qs = malloc(chunk * K), *d = malloc(chunk * nb * 2 + 16);
    for (u64 r = 0; r < rows; r += chunk) {
        u64 n = rows - r < chunk ? rows - r : chunk;
        for (u64 i = 0; i < n; i++) for (u64 b = 0; b < nb; b++) {
            const u8 *blk = src + ((r + i) * nb + b) * 34;
            memcpy(d + (i * nb + b) * 2, blk, 2);
            memcpy(qs + i * K + b * 32, blk + 2, 32);
        }
        copy_to_gpu(qs_dst + (row0 + r) * K, qs, n * K);
        u64 dn = (n * nb * 2 + 15) & ~15ull;    // may overrun into the next rows' scales; they are rewritten next chunk
        copy_to_gpu(d_dst + (row0 + r) * nb * 2, d, dn);
    }
    free(qs); free(d);
}
static u64 upload_f32(gt_t *t) {
    if (t->type != 0) DIE("%s: expected F32", t->name);
    u64 n = t->ne[0] * 4, dst = nvp_vram((n + 4095) & ~4095ull);
    u8 *tmp = calloc(1, (n + 15) & ~15ull); memcpy(tmp, G + G_data + t->off, n);
    copy_to_gpu(dst, tmp, (n + 15) & ~15ull); free(tmp);
    return dst;
}
typedef struct { u64 qs, d; u32 rows, K; } mat_t;
static mat_t alloc_mat(u32 rows, u32 K) {
    mat_t m = { .rows = rows, .K = K };
    m.qs = nvp_vram(((u64)rows * K + 0x1fffff) & ~0x1fffffull);
    m.d = nvp_vram(((u64)rows * (K / 32) * 2 + 0x10000 + 0xfff) & ~0xfffull);
    return m;
}

struct State { u32 token, pos, n_prompt, n_stop; unsigned long long best; u32 prompt[4096]; u32 out[4096]; };


// ---- QWEN3_UNIT=1: run k_quant / k_swiglu_q / k_rmsnorm_q on a known vector and compare on the CPU ----
static u64 UBUF_IN, UBUF_Q, UBUF_D;
static void gpu_read(void *dst, u64 src, u64 n) {
    u64 n16 = (n + 15) & ~15ull;
    params_t cp = {0}; P_u64(&cp, src); P_u64(&cp, STG_VA); P_u64(&cp, n16 / 16);
    PB.n = 0; nvp_launch(&PB, &QP, &M, mod_get(&M, "k_copy"), 1, 1, 256, 0, cp.b, cp.n); run_now(0);
    memcpy(dst, STG, n);
}
static int unit_check(const char *what, const float *v, int n) {
    int8_t *q = malloc(n); float *d = malloc(n / 32 * 4);
    gpu_read(q, UBUF_Q, n); gpu_read(d, UBUF_D, n / 32 * 4);
    int bad = 0, shown = 0, badblocks = 0;
    for (int b = 0; b < n / 32; b++) {
        float amax = 0; for (int j = 0; j < 32; j++) { float a = fabsf(v[b * 32 + j]); if (a > amax) amax = a; }
        float dq = amax / 127.f, inv = dq > 0 ? 1.f / dq : 0.f;
        int bb = fabsf(d[b] - dq) > 1e-6f * (dq + 1e-30f) * 10;
        for (int j = 0; j < 32; j++) { int rq = (int)lrintf(v[b * 32 + j] * inv); if (abs(rq - q[b * 32 + j]) > 1) { bad++; bb = 1; } }
        if (bb) { badblocks++;
            if (shown++ < 1 && getenv("UNIT_VERBOSE")) {
                printf("  %s block %d: gpu d %.6g ref d %.6g\n   i     v          gpu_q ref_q\n", what, b, d[b], dq);
                for (int j = 0; j < 32; j++) printf("   %-5d %-10.5g %5d %5d%s\n", b * 32 + j, v[b * 32 + j], q[b * 32 + j],
                                                    (int)lrintf(v[b * 32 + j] * inv), abs((int)lrintf(v[b * 32 + j] * inv) - q[b * 32 + j]) > 1 ? "  <--" : "");
            } }
    }
    printf("[unit] %-28s %4d bad elements, %3d bad blocks of %d\n", what, bad, badblocks, n / 32);
    free(q); free(d); return bad;
}

// probes from test_kernels.cubin (next to the main cubin)
static void probe_tests(const char *main_cubin) {
    char path[1024]; snprintf(path, sizeof path, "%s", main_cubin);
    char *sl = strrchr(path, '/'); snprintf(sl ? sl + 1 : path, sizeof path - (sl ? (sl + 1 - path) : 0), "test_kernels.cubin");
    static module_t MT; mod_load(&MT, path, nvp_vram_mapped);
    if (MT.code_va < M.code_va || MT.code_va - M.code_va > 0xffff0000ull) DIE("test module outside the program region");
    for (int i = 0; i < MT.n; i++) MT.k[i].code_off += (u32)(MT.code_va - M.code_va);
    int n = 2048; float *v = malloc(n * 4);
    for (int i = 0; i < n; i++) v[i] = sinf(i * 0.37f) * (1.f + (i % 97) / 10.f) * ((i % 7 == 0) ? 3.f : 1.f);
    copy_to_gpu(UBUF_IN, v, n * 4);
    u64 OUT = nvp_vram(1 << 20); u32 *o = malloc(1 << 20);
    int cfg[][2] = {{1, 256}, {8, 256}, {64, 32}};
    for (int c = 0; c < 3; c++) {
        int gx = cfg[c][0], bx = cfg[c][1], m = gx * bx;
        // ids
        { params_t p = {0}; P_u64(&p, OUT); PB.n = 0; nvp_launch(&PB, &QP, &M, mod_get(&MT, "t_ids"), gx, 1, bx, 0, p.b, p.n); run_now(0);
          gpu_read(o, OUT, m * 16); int bad = 0, shown = 0;
          for (int i = 0; i < m; i++) { int ok = o[4*i] == (u32)(i / bx) && o[4*i+1] == (u32)(i % bx) && o[4*i+2] == (u32)(i % bx % 32);
            if (!ok) { bad++; if (shown++ < 4) printf("   t_ids [%d] cta %u tid %u lane %u warp %u\n", i, o[4*i], o[4*i+1], o[4*i+2], o[4*i+3]); } }
          printf("[probe] %2d CTAs x %3d  t_ids        %4d bad of %d\n", gx, bx, bad, m); }
        // warp max as float
        { params_t p = {0}; P_u64(&p, UBUF_IN); P_u64(&p, OUT); PB.n = 0; nvp_launch(&PB, &QP, &M, mod_get(&MT, "t_wmax"), gx, 1, bx, 0, p.b, p.n); run_now(0);
          float *f = (float *)o; gpu_read(f, OUT, m * 4); int bad = 0, shown = 0;
          for (int i = 0; i < m; i++) { float a = 0; for (int j = 0; j < 32; j++) a = fmaxf(a, fabsf(v[(i & ~31) + j]));
            if (f[i] != a) { bad++; if (shown++ < 4) printf("   t_wmax [%d] got %g want %g\n", i, f[i], a); } }
          printf("[probe] %2d CTAs x %3d  t_wmax       %4d bad of %d\n", gx, bx, bad, m); }
        // quant without shuffles
        { static int8_t z[4096]; memset(z, 0x55, sizeof z); copy_to_gpu(UBUF_Q, z, 4096); copy_to_gpu(UBUF_D, z, 4096);
          params_t p = {0}; P_u64(&p, UBUF_IN); P_u64(&p, UBUF_Q); P_u64(&p, UBUF_D); P_u32(&p, m);
          PB.n = 0; nvp_launch(&PB, &QP, &M, mod_get(&MT, "t_quant_mem"), gx, 1, bx, 0, p.b, p.n); run_now(0);
          char name[64]; snprintf(name, sizeof name, "probe t_quant_mem %d x %d", gx, bx); unit_check(name, v, m); }
        // k_quant with the shuffle result stored as float
        { static int8_t z[4096]; memset(z, 0x55, sizeof z); copy_to_gpu(UBUF_Q, z, 4096); copy_to_gpu(UBUF_D, z, 4096);
          params_t p = {0}; P_u64(&p, UBUF_IN); P_u64(&p, UBUF_Q); P_u64(&p, UBUF_D); P_u64(&p, OUT); P_u32(&p, m);
          PB.n = 0; nvp_launch(&PB, &QP, &M, mod_get(&MT, "t_quant_dbg"), gx, 1, bx, 0, p.b, p.n); run_now(0);
          float *f = (float *)o; gpu_read(f, OUT, m * 4); int bad = 0;
          for (int i = 0; i < m; i++) { float a = 0; for (int j = 0; j < 32; j++) a = fmaxf(a, fabsf(v[(i & ~31) + j])); if (f[i] != a) bad++; }
          char name[64]; snprintf(name, sizeof name, "probe t_quant_dbg %d x %d", gx, bx);
          printf("[probe] %2d CTAs x %3d  t_quant_dbg amax %4d bad lanes\n", gx, bx, bad);
          unit_check(name, v, m); }
    }
}

static void unit_tests(const char *main_cubin) {
    int n = 3072; float *v = malloc(2 * n * 4), *ref = malloc(n * 4);
    for (int i = 0; i < 2 * n; i++) v[i] = sinf(i * 0.37f) * (1.f + (i % 97) / 10.f) * ((i % 7 == 0) ? 3.f : 1.f);
    UBUF_IN = nvp_vram(1 << 20); UBUF_Q = nvp_vram(1 << 20); UBUF_D = nvp_vram(1 << 20);
    copy_to_gpu(UBUF_IN, v, 2 * n * 4);
    kern_t *kq = mod_get(&M, "k_quant"), *ks = mod_get(&M, "k_swiglu_q"), *kr = mod_get(&M, "k_rmsnorm_q");
    printf("[unit] regs: k_quant %u, k_swiglu_q %u, k_rmsnorm_q %u; crs %u/%u/%u\n", kq->regs, ks->regs, kr->regs, kq->crs, ks->crs, kr->crs);
    // k_quant on n=2048 under QMD variants and block sizes (the kernel indexes with blockDim)
    struct { const char *name; int resume, regs, seq, bx; } var[] = {
        {"baseline bx256", 0, 16, 0, 256}, {"bx128", 0, 16, 0, 128}, {"bx64", 0, 16, 0, 64}, {"bx32", 0, 16, 0, 32},
        {"resume", 1, 16, 0, 256}, {"regs32", 0, 32, 0, 256}, {"regs64", 0, 64, 0, 256}, {"sequential", 0, 16, 1, 256},
        {"resume+regs32+seq", 1, 32, 1, 256} };
    for (u32 t = 0; t < sizeof var / sizeof var[0]; t++) {
        int m = 2048; char name[96];
        g_qmd_resume = var[t].resume; g_qmd_regs_min = var[t].regs; g_qmd_seq = var[t].seq;
        // poison the outputs first so stale values cannot pass
        { static int8_t z[4096]; memset(z, 0x55, sizeof z); copy_to_gpu(UBUF_Q, z, 4096); copy_to_gpu(UBUF_D, z, 4096); }
        params_t p = {0}; P_u64(&p, UBUF_IN); P_u64(&p, UBUF_Q); P_u64(&p, UBUF_D); P_u32(&p, m);
        PB.n = 0; nvp_launch(&PB, &QP, &M, kq, m / var[t].bx, 1, var[t].bx, 0, p.b, p.n); run_now(0);
        snprintf(name, sizeof name, "k_quant n=2048 %s (%d CTAs)", var[t].name, m / var[t].bx);
        unit_check(name, v, m);
    }
    g_qmd_resume = 0; g_qmd_regs_min = 16; g_qmd_seq = 0;
    probe_tests(main_cubin);
    for (int i = 0; i < n; i++) { float g = v[i], u = v[n + i]; ref[i] = g / (1.f + expf(-g)) * u; }
    { params_t p = {0}; P_u64(&p, UBUF_IN); P_u64(&p, UBUF_Q); P_u64(&p, UBUF_D); P_u32(&p, n);
      PB.n = 0; nvp_launch(&PB, &QP, &M, ks, n / 256, 1, 256, 0, p.b, p.n); run_now(0);
      unit_check("k_swiglu_q n=3072 (12 CTAs)", ref, n); }
    { u64 w = nvp_vram(1 << 20); float *ones = malloc(1024 * 4); for (int i = 0; i < 1024; i++) ones[i] = 1.f;
      copy_to_gpu(w, ones, 4096);
      params_t p = {0}; P_u64(&p, UBUF_IN); P_u64(&p, w); P_u64(&p, UBUF_Q); P_u64(&p, UBUF_D); P_u32(&p, 1024); P_f32(&p, 1e-6f);
      PB.n = 0; nvp_launch(&PB, &QP, &M, kr, 1, 1, 1024, 0, p.b, p.n); run_now(0);
      double ss = 0; for (int i = 0; i < 1024; i++) ss += (double)v[i] * v[i];
      float sc = 1.f / sqrtf((float)(ss / 1024) + 1e-6f);
      for (int i = 0; i < 1024; i++) ref[i] = v[i] * sc;
      unit_check("k_rmsnorm_q n=1024 (1 CTA)", ref, 1024); }
}

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: %s model.gguf kernels.cubin tok,tok,... [n_gen] [max_ctx]\n", argv[0]); return 2; }
    int n_gen = argc > 4 ? atoi(argv[4]) : 128, max_ctx = argc > 5 ? atoi(argv[5]) : 1024;
    gguf_open(argv[1]);
    printf("[qwen3] %u layers, dim %u, ffn %u, heads %u/%u x %u, theta %.0f, eps %g\n", C.n_layer, C.dim, C.ffn, C.n_head, C.n_kv, C.head_dim, C.theta, C.eps);
    if (C.head_dim != 128) DIE("head_dim %u: kernels assume 128", C.head_dim);
    gt_t *emb = gt("token_embd.weight", 0); C.vocab = emb->ne[1];

    nvp_init(0);
    mod_load(&M, argv[2], nvp_vram_mapped);
    u64 lmem = nvp_vram(NVP_LMEM_BYTES);
    PBMEM = nvp_vram_mapped(2u << 20); pb_init(&PB, PBMEM, (u64)(uintptr_t)PBMEM, (2u << 20) / 4);
    QP.mem = nvp_vram_mapped(4u << 20); QP.va = (u64)(uintptr_t)QP.mem; QP.cap = 4u << 20; QP.used = 0;
    SEM = nvp_sys(4096); SEM_VA = (u64)(uintptr_t)SEM; *SEM = 0;
    // staging: write-combined VRAM through BAR1 by default; NVP_STAGING=sys uses system memory
    // (the GPU reads it over PCIe; its CPU mapping measured only ~27 MB/s for writes)
    { const char *sm = getenv("NVP_STAGING"); int bar1 = !(sm && !strcmp(sm, "sys"));
      STG = bar1 ? nvp_vram_mapped(STG_SIZE) : nvp_sys(STG_SIZE); STG_VA = (u64)(uintptr_t)STG;
      printf("[qwen3] staging: %s\n", bar1 ? "BAR1 VRAM (write-combined)" : "system memory"); }
    nvp_compute_init(&PB, lmem, NVP_LMEM_BYTES, M.code_va);
    run_now(0);
    if (getenv("QWEN3_UNIT")) { unit_tests(argv[2]); return 0; }

    // ---- weights ----
    double t0 = now_s();
    u32 D = C.dim, F = C.ffn, H = C.n_head, KV = C.n_kv, HD = C.head_dim, L = C.n_layer, V = C.vocab;
    u32 QKV = (H + 2 * KV) * HD;
    mat_t E = alloc_mat(V, D); upload_q8(emb, E.qs, E.d, 0);
    mat_t OUT = E;
    gt_t *outw = gt("output.weight", 0);
    if (outw) { OUT = alloc_mat(V, D); upload_q8(outw, OUT.qs, OUT.d, 0); }
    u64 out_norm = upload_f32(gt("output_norm.weight", 0));
    mat_t *Wqkv = calloc(L, sizeof(mat_t)), *Wo = calloc(L, sizeof(mat_t)), *Wgu = calloc(L, sizeof(mat_t)), *Wd = calloc(L, sizeof(mat_t));
    u64 *an = calloc(L, 8), *fn = calloc(L, 8), *qn = calloc(L, 8), *kn = calloc(L, 8);
    for (u32 l = 0; l < L; l++) {
        Wqkv[l] = alloc_mat(QKV, D);
        upload_q8(gt("blk.%d.attn_q.weight", l), Wqkv[l].qs, Wqkv[l].d, 0);
        upload_q8(gt("blk.%d.attn_k.weight", l), Wqkv[l].qs, Wqkv[l].d, H * HD);
        upload_q8(gt("blk.%d.attn_v.weight", l), Wqkv[l].qs, Wqkv[l].d, (H + KV) * HD);
        Wo[l] = alloc_mat(D, H * HD); upload_q8(gt("blk.%d.attn_output.weight", l), Wo[l].qs, Wo[l].d, 0);
        Wgu[l] = alloc_mat(2 * F, D);
        upload_q8(gt("blk.%d.ffn_gate.weight", l), Wgu[l].qs, Wgu[l].d, 0);
        upload_q8(gt("blk.%d.ffn_up.weight", l), Wgu[l].qs, Wgu[l].d, F);
        Wd[l] = alloc_mat(D, F); upload_q8(gt("blk.%d.ffn_down.weight", l), Wd[l].qs, Wd[l].d, 0);
        an[l] = upload_f32(gt("blk.%d.attn_norm.weight", l)); fn[l] = upload_f32(gt("blk.%d.ffn_norm.weight", l));
        qn[l] = upload_f32(gt("blk.%d.attn_q_norm.weight", l)); kn[l] = upload_f32(gt("blk.%d.attn_k_norm.weight", l));
    }
    { double tt = now_s() - t0; printf("[qwen3] weights uploaded in %.1f s (staging writes %.1f s, copy kernel waits %.1f s, rest %.1f s)\n", tt, T_CPY, T_GPU, tt - T_CPY - T_GPU); }

    // ---- activations, KV cache, state ----
    u32 MX = F > D ? F : D; if (H * HD > MX) MX = H * HD;
    u64 x = nvp_vram(1 << 20), xq = nvp_vram(1 << 20), xd = nvp_vram(1 << 20), qkv = nvp_vram(1 << 20), q = nvp_vram(1 << 20),
        att = nvp_vram(1 << 20), gu = nvp_vram(1 << 20);
    (void)MX;
    u64 kvl = (u64)max_ctx * KV * HD * 4;
    u64 kc = nvp_vram(((kvl * L) + 0x1fffff) & ~0x1fffffull), vc = nvp_vram(((kvl * L) + 0x1fffff) & ~0x1fffffull);
    // State lives in VRAM (argmax atomics must not cross PCIe); tokens are mirrored to sysmem
    struct State *st = calloc(1, sizeof(struct State) + 16);
    u64 st_va = nvp_vram((sizeof(struct State) + 0xfff) & ~0xfffull);
    u32 *host_out = nvp_sys(4u << 14); u64 host_out_va = (u64)(uintptr_t)host_out;

    // ---- prompt ----
    u32 np = 0;
    for (char *s = argv[3]; *s; ) { st->prompt[np++] = strtoul(s, &s, 10); if (*s == ',') s++; }
    if (np == 0 || np + n_gen > (u32)max_ctx || np + n_gen > 4096) DIE("bad prompt/ctx sizes");
    st->token = st->prompt[0]; st->pos = 0; st->n_prompt = np; st->best = 0;
    copy_to_gpu(st_va, st, (sizeof(struct State) + 15) & ~15ull);

    // ---- build the static per-token pushbuffer ----
    kern_t *k_embed = mod_get(&M, "k_embed"), *k_rms = mod_get(&M, "k_rmsnorm_q"), *k_gemv = mod_get(&M, "k_gemv"),
           *k_gemv_add = mod_get(&M, "k_gemv_add"), *k_rope = mod_get(&M, "k_qk_rope"), *k_attn = mod_get(&M, "k_attn"),
           *k_quant = mod_get(&M, "k_quant"), *k_swiglu = mod_get(&M, "k_swiglu_q"), *k_lm = mod_get(&M, "k_lmhead_argmax"),
           *k_fin = mod_get(&M, "k_finalize");
    PB.n = 0;
    u32 tok_start = 4096;      // token pushbuffer lives after the scratch area
    PB.n = tok_start;
    params_t p; int launches = 0;
    static u32 lb[2048];   // pushbuffer offset where launch i starts
#define L_(k, gx, bx, sh) do { lb[launches] = PB.n; nvp_launch(&PB, &QP, &M, k, gx, 1, bx, sh, p.b, p.n); launches++; } while (0)
    p = (params_t){0}; P_u64(&p, st_va); P_u64(&p, E.qs); P_u64(&p, E.d); P_u64(&p, x); P_u32(&p, D); L_(k_embed, 1, 256, 0);
    for (u32 l = 0; l < L; l++) {
        u64 kcl = kc + l * kvl, vcl = vc + l * kvl;
        p = (params_t){0}; P_u64(&p, x); P_u64(&p, an[l]); P_u64(&p, xq); P_u64(&p, xd); P_u32(&p, D); P_f32(&p, C.eps); L_(k_rms, 1, 1024, 0);
        p = (params_t){0}; P_u64(&p, Wqkv[l].qs); P_u64(&p, Wqkv[l].d); P_u64(&p, xq); P_u64(&p, xd); P_u64(&p, qkv); P_u32(&p, QKV); P_u32(&p, D);
        L_(k_gemv, (QKV + 3) / 4, 128, 0);
        p = (params_t){0}; P_u64(&p, st_va); P_u64(&p, qkv); P_u64(&p, qn[l]); P_u64(&p, kn[l]); P_u64(&p, q); P_u64(&p, kcl); P_u64(&p, vcl);
        P_u32(&p, H); P_u32(&p, KV); P_f32(&p, C.eps); P_f32(&p, C.theta); L_(k_rope, H + KV, 128, 0);
        p = (params_t){0}; P_u64(&p, st_va); P_u64(&p, q); P_u64(&p, kcl); P_u64(&p, vcl); P_u64(&p, att); P_u32(&p, H); P_u32(&p, KV); P_u32(&p, max_ctx);
        L_(k_attn, H, 128, max_ctx * 4);
        p = (params_t){0}; P_u64(&p, att); P_u64(&p, xq); P_u64(&p, xd); P_u32(&p, H * HD); L_(k_quant, (H * HD + 255) / 256, 256, 0);
        p = (params_t){0}; P_u64(&p, Wo[l].qs); P_u64(&p, Wo[l].d); P_u64(&p, xq); P_u64(&p, xd); P_u64(&p, x); P_u32(&p, D); P_u32(&p, H * HD);
        L_(k_gemv_add, (D + 3) / 4, 128, 0);
        p = (params_t){0}; P_u64(&p, x); P_u64(&p, fn[l]); P_u64(&p, xq); P_u64(&p, xd); P_u32(&p, D); P_f32(&p, C.eps); L_(k_rms, 1, 1024, 0);
        p = (params_t){0}; P_u64(&p, Wgu[l].qs); P_u64(&p, Wgu[l].d); P_u64(&p, xq); P_u64(&p, xd); P_u64(&p, gu); P_u32(&p, 2 * F); P_u32(&p, D);
        L_(k_gemv, (2 * F + 3) / 4, 128, 0);
        p = (params_t){0}; P_u64(&p, gu); P_u64(&p, xq); P_u64(&p, xd); P_u32(&p, F); L_(k_swiglu, F / 256, 256, 0);
        p = (params_t){0}; P_u64(&p, Wd[l].qs); P_u64(&p, Wd[l].d); P_u64(&p, xq); P_u64(&p, xd); P_u64(&p, x); P_u32(&p, D); P_u32(&p, F);
        L_(k_gemv_add, (D + 3) / 4, 128, 0);
    }
    p = (params_t){0}; P_u64(&p, x); P_u64(&p, out_norm); P_u64(&p, xq); P_u64(&p, xd); P_u32(&p, D); P_f32(&p, C.eps); L_(k_rms, 1, 1024, 0);
    p = (params_t){0}; P_u64(&p, OUT.qs); P_u64(&p, OUT.d); P_u64(&p, xq); P_u64(&p, xd); P_u64(&p, st_va); P_u32(&p, V); P_u32(&p, D);
    L_(k_lm, (V + 3) / 4, 128, 0);
    p = (params_t){0}; P_u64(&p, st_va); P_u64(&p, host_out_va); L_(k_fin, 1, 32, 0);
    u32 tok_end = PB.n;
    lb[launches] = tok_end;
    // one semaphore pushbuffer per token
    u32 sem_start = PB.n;
    for (u32 i = 1; i <= np + n_gen; i++) pb_sem_release(&PB, SEM_VA, SEQ + i);
    u32 sem_len = (PB.n - sem_start) / (np + n_gen);
    wmb();
    printf("[qwen3] token pushbuffer: %d launches, %u dwords; QMD pool %u KiB\n", launches, tok_end - tok_start, QP.used >> 10);

    // ---- QWEN3_DUMP=file: run the first token one launch at a time and dump every buffer after
    // each launch of layers 0-1 and the final norm + lm head, for check_ref.py to compare ----
    const char *dump = getenv("QWEN3_DUMP");
    if (dump) {
        FILE *df = fopen(dump, "wb"); if (!df) DIE("open %s", dump);
        u32 hdr[8] = {0x51334450, D, F, H, KV, HD, L, V}; fwrite(hdr, 4, 8, df);
        u32 sem_tail = PB.n;  // keep the semaphore pushbuffers; scratch copies use PB[0..4096)
        for (int i = 0; i < launches; i++) {
            nvp_submit(&PB, lb[i], lb[i + 1]);
            PB.n = 0; run_now(0);
            int li = (i - 1) / 10;   // layer of this launch
            int want = i < 21 || i >= launches - 3;
            if (!want) continue;
            if (li < 0) li = 0;
            if (li >= (int)L) li = L - 1;
            struct { const char *n; u64 va; u64 len; } bufs[] = {
                {"x", x, D * 4}, {"xq", xq, F}, {"xd", xd, F / 32 * 4}, {"qkv", qkv, QKV * 4}, {"q", q, H * HD * 4},
                {"att", att, H * HD * 4}, {"gu", gu, 2 * F * 4}, {"kc", kc + li * kvl, KV * HD * 4}, {"vc", vc + li * kvl, KV * HD * 4},
                {"st", st_va, 32} };
            for (u32 b = 0; b < sizeof bufs / sizeof bufs[0]; b++) {
                u64 n16 = (bufs[b].len + 15) & ~15ull;
                params_t cp = {0}; P_u64(&cp, bufs[b].va); P_u64(&cp, STG_VA); P_u64(&cp, n16 / 16);
                PB.n = 0; nvp_launch(&PB, &QP, &M, mod_get(&M, "k_copy"), 1, 1, 256, 0, cp.b, cp.n); run_now(0);
                char name[16] = {0}; snprintf(name, sizeof name, "%s", bufs[b].n);
                u32 rec[2] = {(u32)i, (u32)bufs[b].len};
                fwrite(name, 1, 16, df); fwrite(rec, 4, 2, df); fwrite(STG, 1, bufs[b].len, df);
            }
        }
        fclose(df); (void)sem_tail;
        printf("[qwen3] dumped %d launches of token 0 to %s\n", launches, dump);
        return 0;
    }

    // ---- prefill (token by token through the same pushbuffer), then decode ----
    u32 base = SEQ;
    double tp0 = now_s();
    for (u32 i = 0; i < np; i++) { nvp_submit(&PB, tok_start, tok_end); nvp_submit(&PB, sem_start + i * sem_len, sem_start + (i + 1) * sem_len); }
    nvp_wait(SEM, base + np, 60.0, "prefill");
    double tp1 = now_s();
    for (u32 i = np; i < np + n_gen; i++) { nvp_submit(&PB, tok_start, tok_end); nvp_submit(&PB, sem_start + i * sem_len, sem_start + (i + 1) * sem_len); }
    nvp_wait(SEM, base + np + n_gen, 120.0, "decode");
    double tp2 = now_s();

    printf("[qwen3] prompt %u tokens: %.2f ms (%.1f tok/s, token by token)\n", np, (tp1 - tp0) * 1e3, np / (tp1 - tp0));
    printf("[qwen3] decode %d tokens: %.2f ms (%.2f tok/s, %.1f us/token)\n", n_gen, (tp2 - tp1) * 1e3, n_gen / (tp2 - tp1), (tp2 - tp1) * 1e6 / n_gen);
    printf("[qwen3] argmax per position:");
    for (u32 i = 0; i < np - 1 + n_gen; i++) printf("%s%u", i ? "," : " ", host_out[i]);
    printf("\n");
    printf("[qwen3] generated:");
    for (u32 i = np - 1; i < np - 1 + n_gen; i++) printf("%s%u", i == np - 1 ? " " : ",", host_out[i]);
    printf("\n");
    return 0;
}
