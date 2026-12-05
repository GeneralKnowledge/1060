// bonsai_pascal.c - Qwen3.5 dense (Ternary-Bonsai Q2_0, prism.hadamard) greedy decode on a GTX 10xx
// with no libcuda. Step 3 of porting llm.asm's GPU path to Pascal. Driver layer: ../pascal/nvp.h;
// kernels: bonsai_kernels.cu (sm_61). Like the Qwen3 engine, one token is one static pushbuffer
// whose dynamic inputs (token, pos) live in VRAM, so N tokens are N GPFIFO entries.
//
// Usage: bonsai_pascal MODEL.gguf bonsai_kernels.cubin "tok,tok,..." [n_gen=128] [max_ctx=1024]
// BONSAI_DUMP=file: run the prompt's last token launch by launch (earlier tokens normally) and dump x after the embedding and each layer
// (check_layers.py compares them with ref_qwen35.py).
#include "../pascal/nvp.h"
#include <sys/mman.h>
#include <math.h>
#include "prof.h"   // BONSAI_PROFILE: per-kernel GPU timeline (hetero stage 1)

// ---------------- GGUF ----------------
typedef struct { char name[96]; u32 type; u64 ne[4]; u32 nd; u64 off; } gt_t;
static u8 *G; static u64 G_size, G_data; static gt_t GT[2048]; static int GN;
static u64 rd_u64(u64 *p) { u64 v; memcpy(&v, G + *p, 8); *p += 8; return v; }
static u32 rd_u32(u64 *p) { u32 v; memcpy(&v, G + *p, 4); *p += 4; return v; }
static const int TSZ[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
static void skip_val(u64 *p, u32 t) {
    if (t == 8) { u64 n = rd_u64(p); *p += n; }
    else if (t == 9) { u32 et = rd_u32(p); u64 n = rd_u64(p); if (et != 8 && et != 9) *p += n * TSZ[et]; else for (u64 i = 0; i < n; i++) skip_val(p, et); }
    else *p += TSZ[t];
}
typedef struct { char key[128]; u32 type; u64 at; } kv_t;   // at = offset of the value
static kv_t KV_[512]; static int KVN;
static kv_t *kv(const char *k) { for (int i = 0; i < KVN; i++) if (!strcmp(KV_[i].key, k)) return &KV_[i]; return NULL; }
static double kv_num(const char *k, double def) {
    kv_t *e = kv(k); if (!e) return def;
    u64 p = e->at; u8 b[8]; memcpy(b, G + p, 8);
    switch (e->type) {
        case 0: return *(u8 *)b; case 1: return *(int8_t *)b; case 2: return *(uint16_t *)b; case 3: return *(int16_t *)b;
        case 4: return *(u32 *)b; case 5: return *(int32_t *)b; case 6: return *(float *)b; case 7: return b[0];
        case 10: return (double)*(u64 *)b; case 11: return (double)*(int64_t *)b; case 12: return *(double *)b;
    }
    DIE("%s: not a number", k);
}
static int kv_str_eq(const char *k, const char *s) {
    kv_t *e = kv(k); if (!e || e->type != 8) return 0;
    u64 p = e->at; u64 n = rd_u64(&p); return n == strlen(s) && !memcmp(G + p, s, n);
}
// numeric array -> doubles (caller frees); returns count
static u64 kv_arr(const char *k, double **out) {
    kv_t *e = kv(k); *out = NULL; if (!e) return 0;
    if (e->type != 9) DIE("%s: not an array", k);
    u64 p = e->at; u32 et = rd_u32(&p); u64 n = rd_u64(&p);
    if (et == 8 || et == 9) DIE("%s: not numeric", k);
    double *v = malloc(n * sizeof(double) + 8);
    for (u64 i = 0; i < n; i++, p += TSZ[et]) {
        u8 b[8] = {0}; memcpy(b, G + p, TSZ[et]);
        switch (et) { case 0: v[i] = *(u8 *)b; break; case 1: v[i] = *(int8_t *)b; break; case 2: v[i] = *(uint16_t *)b; break;
            case 3: v[i] = *(int16_t *)b; break; case 4: v[i] = *(u32 *)b; break; case 5: v[i] = *(int32_t *)b; break;
            case 6: v[i] = *(float *)b; break; case 7: v[i] = b[0]; break; case 10: v[i] = (double)*(u64 *)b; break;
            case 11: v[i] = (double)*(int64_t *)b; break; case 12: v[i] = *(double *)b; break; }
    }
    *out = v; return n;
}
static int kv_str_in(const char *k, const char *s) {   // is s in string array k?
    kv_t *e = kv(k); if (!e) return 0;
    u64 p = e->at; u32 et = rd_u32(&p); u64 n = rd_u64(&p); if (et != 8) return 0;
    for (u64 i = 0; i < n; i++) { u64 l = rd_u64(&p); if (l == strlen(s) && !memcmp(G + p, s, l)) return 1; p += l; }
    return 0;
}
static void gguf_open(const char *path) {
    int fd = open(path, O_RDONLY); if (fd < 0) DIE("open %s", path);
    struct stat st; fstat(fd, &st); G_size = st.st_size;
    G = mmap(NULL, G_size, PROT_READ, MAP_PRIVATE, fd, 0); if (G == MAP_FAILED) DIE("mmap gguf");
    u64 p = 4; rd_u32(&p); u64 nt = rd_u64(&p), nkv = rd_u64(&p);
    for (u64 i = 0; i < nkv; i++) {
        u64 kl = rd_u64(&p); kv_t *e = &KV_[KVN < 511 ? KVN++ : 511];
        memset(e->key, 0, sizeof e->key); memcpy(e->key, G + p, kl < 127 ? kl : 127); p += kl;
        e->type = rd_u32(&p); e->at = p;
        skip_val(&p, e->type);
    }
    for (u64 i = 0; i < nt; i++) {
        gt_t *t = &GT[GN++];
        u64 nl = rd_u64(&p); memcpy(t->name, G + p, nl < 95 ? nl : 95); p += nl;
        t->nd = rd_u32(&p); for (u32 d = 0; d < t->nd; d++) t->ne[d] = rd_u64(&p);
        t->type = rd_u32(&p); t->off = rd_u64(&p);
    }
    u32 align = (u32)kv_num("general.alignment", 32);
    G_data = (p + align - 1) / align * align;
}
static gt_t *gt(const char *fmt, int l) {
    char n[96]; snprintf(n, sizeof n, fmt, l);
    for (int i = 0; i < GN; i++) if (!strcmp(GT[i].name, n)) return &GT[i];
    return NULL;
}
static gt_t *need(const char *fmt, int l) { gt_t *t = gt(fmt, l); if (!t) { char n[96]; snprintf(n, sizeof n, fmt, l); DIE("missing tensor %s", n); } return t; }

// ---------------- upload ----------------
static module_t M; static qpool_t QP; static pb_t PB; static u32 *PBMEM; static volatile u32 *SEM; static u64 SEM_VA; static u32 SEQ;
static u8 *STG; static u64 STG_VA; static const u64 STG_SIZE = 4u << 20;
static void run_now(u32 start) {
    pb_sem_release(&PB, SEM_VA, ++SEQ);
    nvp_submit(&PB, start, PB.n);
    nvp_wait(SEM, SEQ, 10.0, "run");
    PB.n = 0;
}
static void scratch_launch(const char *k, u32 gx, u32 bx, params_t *p) {
    if (QP.used + 768 > QP.cap) DIE("QMD pool full");
    u32 save = QP.used;
    nvp_launch(&PB, &QP, &M, mod_get(&M, k), gx, 1, bx, 0, p->b, p->n);
    run_now(0);
    QP.used = save;   // scratch launches reuse one slot past the token's QMDs
}
static void copy_to_gpu(u64 dst, const void *src, u64 n) {   // n multiple of 16
    for (u64 o = 0; o < n; o += STG_SIZE) {
        u64 c = n - o < STG_SIZE ? n - o : STG_SIZE;
        memcpy(STG, (const u8 *)src + o, c); wmb();
        params_t p = {0}; P_u64(&p, STG_VA); P_u64(&p, dst + o); P_u64(&p, (c + 15) / 16);
        scratch_launch("k_copy", 128, 256, &p);
    }
}
static void gpu_read(void *dst, u64 src, u64 n) {
    for (u64 o = 0; o < n; o += STG_SIZE) {
        u64 c = n - o < STG_SIZE ? n - o : STG_SIZE;
        params_t p = {0}; P_u64(&p, src + o); P_u64(&p, STG_VA); P_u64(&p, (c + 15) / 16);
        scratch_launch("k_copy", 128, 256, &p);
        memcpy((u8 *)dst + o, STG, c);
    }
}
static float h2f(uint16_t h) {
    u32 s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023, f;
    if (e == 0) { float v = ldexpf((float)m, -24); return s ? -v : v; }
    if (e == 31) f = (s << 31) | 0x7f800000 | (m << 13); else f = (s << 31) | ((e + 112) << 23) | (m << 13);
    float v; memcpy(&v, &f, 4); return v;
}
// Q2_0 matrix with rows from several tensors stacked: qs [rows][K/4], d [rows][K/64] fp16
typedef struct { u64 qs, d; u32 rows, K; } mat_t;
static u64 BYTES;
static mat_t alloc_mat(u32 rows, u32 K) {
    mat_t m = { .rows = rows, .K = K };
    m.qs = nvp_vram(((u64)rows * K / 4 + 0x1fffff) & ~0x1fffffull);
    m.d = nvp_vram(((u64)rows * (K / 64) * 2 + 0x10000 + 0xfff) & ~0xfffull);
    BYTES += (u64)rows * K / 4 + (u64)rows * (K / 64) * 2;
    return m;
}
static void upload_q2(gt_t *t, mat_t *m, u32 row0) {
    if (t->type != 42) DIE("%s: type %u, only Q2_0 matmuls are supported", t->name, t->type);
    u64 K = t->ne[0], rows = t->ne[1], nb = K / 64;
    if (K != m->K || row0 + rows > m->rows) DIE("%s: shape mismatch", t->name);
    if (K % 512) DIE("%s: K %llu not a multiple of 512", t->name, (unsigned long long)K);
    const u8 *src = G + G_data + t->off;
    u64 chunk = STG_SIZE / (K / 4); if (chunk > rows) chunk = rows;
    u8 *qs = malloc(chunk * (K / 4)); uint16_t *d = malloc(rows * nb * 2 + 32);
    for (u64 r = 0; r < rows; r += chunk) {
        u64 n = rows - r < chunk ? rows - r : chunk;
        for (u64 i = 0; i < n; i++) for (u64 b = 0; b < nb; b++) {
            const u8 *blk = src + ((r + i) * nb + b) * 18;
            memcpy(&d[(r + i) * nb + b], blk, 2);
            memcpy(qs + i * (K / 4) + b * 16, blk + 2, 16);
        }
        copy_to_gpu(m->qs + (row0 + r) * (K / 4), qs, n * (K / 4));
    }
    // scales: K % 512 == 0, so every row's scales are a multiple of 16 bytes and need no read-modify-write
    copy_to_gpu(m->d + (u64)row0 * nb * 2, d, rows * nb * 2);
    free(qs); free(d);
}
static float *host_f32(gt_t *t, u64 *n_out) {
    u64 n = 1; for (u32 i = 0; i < t->nd; i++) n *= t->ne[i];
    float *v = malloc(n * 4 + 16); const u8 *src = G + G_data + t->off;
    if (t->type == 0) memcpy(v, src, n * 4);
    else if (t->type == 1) for (u64 i = 0; i < n; i++) v[i] = h2f(((const uint16_t *)src)[i]);
    else DIE("%s: type %u, expected F32/F16", t->name, t->type);
    if (n_out) *n_out = n;
    return v;
}
static u64 upload_floats(const float *v, u64 n) {
    u64 n16 = (n * 4 + 15) & ~15ull, dst = nvp_vram((n16 + 4095) & ~4095ull);
    u8 *tmp = calloc(1, n16); memcpy(tmp, v, n * 4); copy_to_gpu(dst, tmp, n16); free(tmp);
    BYTES += n * 4;
    return dst;
}
static u64 upload_f32(gt_t *t) { u64 n; float *v = host_f32(t, &n); u64 r = upload_floats(v, n); free(v); return r; }
static u64 zeros(u64 n) { u64 va = nvp_vram((n + 4095) & ~4095ull); void *z = calloc(1, (n + 15) & ~15ull); copy_to_gpu(va, z, (n + 15) & ~15ull); free(z); return va; }

struct State { u32 token, pos, n_prompt, n_stop; unsigned long long best; u32 prompt[4096]; u32 out[4096]; };

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: %s model.gguf bonsai_kernels.cubin tok,tok,... [n_gen] [max_ctx]\n", argv[0]); return 2; }
    int n_gen = argc > 4 ? atoi(argv[4]) : 128, max_ctx = argc > 5 ? atoi(argv[5]) : 1024;
    gguf_open(argv[1]);
    if (!kv_str_eq("general.architecture", "qwen35")) DIE("not a qwen35 GGUF");
#define H_(k, d) kv_num("qwen35." k, d)
    u32 L = H_("block_count", 0), D = H_("embedding_length", 0), F = H_("feed_forward_length", 0), H = H_("attention.head_count", 0),
        KV = H_("attention.head_count_kv", 0), HD = H_("attention.key_length", 256), NROT = H_("rope.dimension_count", 64),
        DCONV = H_("ssm.conv_kernel", 4), DIN = H_("ssm.inner_size", 0), DST = H_("ssm.state_size", 0),
        NVH = H_("ssm.time_step_rank", 0), NKH = H_("ssm.group_count", 0), FAI = H_("full_attention_interval", 4);
    float eps = H_("attention.layer_norm_rms_epsilon", 1e-6), theta = H_("rope.freq_base", 1e7);
    gt_t *emb = need("token_embd.weight", 0); u32 V = emb->ne[1];
    u32 KD = DST * NKH, CC = 2 * KD + DIN;
    printf("[bonsai] %u layers, D %u, F %u, attn %u/%u x %u (rot %u), ssm conv %u inner %u state %u heads v%u/k%u, vocab %u\n",
           L, D, F, H, KV, HD, NROT, DCONV, DIN, DST, NVH, NKH, V);
    if (HD != 256 || DST != 128 || DIN / NVH != 128 || DCONV != 4 || D > 4096 || D % 32 || F % 32) DIE("shape not supported by these kernels");
    // ---- prism.hadamard ----
    u32 HB = kv_num("prism.hadamard.block_size", 0), hver = kv_num("prism.hadamard.version", 0);
    int tied = kv_num("prism.hadamard.tied_output", 0) != 0, grouped = kv_num("prism.hadamard.gdn_v_grouped", 0) != 0;
    int explicit_signs = kv_str_eq("prism.hadamard.sign_mode", "explicit");
    double *sw = NULL, *sv = NULL; u64 nsw = kv_arr("prism.hadamard.sign_widths", &sw); kv_arr("prism.hadamard.sign_values", &sv);
    printf("[bonsai] prism.hadamard: version %u, block %u, signs %s (%llu widths), tied_output %d, gdn_v_grouped %d\n",
           hver, HB, explicit_signs ? "explicit" : "identity", (unsigned long long)nsw, tied, grouped);
    if (HB && (HB > 4096 || (HB & (HB - 1)))) DIE("hadamard block %u unsupported", HB);
    int folded_needed = HB != 0;
    #define FOLDED(name) (HB && kv_str_in("prism.hadamard.weight_names", name))
    u64 SIGN[3] = {0, 0, 0}; u32 SIGNW[3] = {0, 0, 0};   // per input width
    for (u64 i = 0; i < nsw && i < 3; i++) SIGNW[i] = (u32)sw[i];   // uploaded after nvp_init
    #define SIGNS_FOR(w) ({ u64 _s = 0; for (int _i = 0; _i < 3; _i++) if (SIGNW[_i] == (w)) _s = SIGN[_i]; _s; })
    // which input width uses the transform: every Q2_0 matmul must agree with the metadata
    if (folded_needed) {
        const char *chk[] = {"blk.0.ffn_gate.weight", "blk.0.ffn_down.weight", "blk.0.attn_qkv.weight", "blk.0.ssm_out.weight"};
        for (int i = 0; i < 4; i++) if (!FOLDED(chk[i])) DIE("%s is not Hadamard-folded: mixed models unsupported", chk[i]);
        if (FOLDED("blk.0.ssm_beta.weight") || FOLDED("blk.0.ssm_alpha.weight")) DIE("folded ssm_beta/alpha unsupported");
    }
    int emb_inverse = HB && kv_str_in("prism.hadamard.inverse_weight_names", "token_embd.weight");
    gt_t *outw = gt("output.weight", 0);
    int out_folded = outw ? FOLDED("output.weight") : (tied || FOLDED("token_embd.weight"));
    if (HB && !out_folded) DIE("unfolded output head with a folded model: unsupported");

    nvp_init(0);
    mod_load(&M, argv[2], nvp_vram_mapped);
    u64 lmem = nvp_vram(NVP_LMEM_BYTES);
    PBMEM = nvp_vram_mapped(4u << 20); pb_init(&PB, PBMEM, (u64)(uintptr_t)PBMEM, (4u << 20) / 4);
    QP.mem = nvp_vram_mapped(4u << 20); QP.va = (u64)(uintptr_t)QP.mem; QP.cap = 4u << 20; QP.used = 0;
    SEM = nvp_sys(4096); SEM_VA = (u64)(uintptr_t)SEM; *SEM = 0;
    STG = nvp_vram_mapped(STG_SIZE); STG_VA = (u64)(uintptr_t)STG;
    nvp_compute_init(&PB, lmem, NVP_LMEM_BYTES, M.code_va);
    run_now(0);

    { u64 off = 0; for (u64 i = 0; i < nsw && i < 3; i++) { u32 w = SIGNW[i]; float *f = malloc(w * 4); for (u32 j = 0; j < w; j++) f[j] = (float)sv[off + j];
        SIGN[i] = upload_floats(f, w); off += w; free(f); } }
    // ---- weights ----
    double t0 = now_s();
    mat_t E = alloc_mat(V, D); upload_q2(emb, &E, 0);
    mat_t OUT = E;
    if (outw) { OUT = alloc_mat(V, D); upload_q2(outw, &OUT, 0); }
    u64 out_norm = upload_f32(need("output_norm.weight", 0));
    typedef struct { int rec; mat_t in, out, gu, down; u64 an, pn, qn, kn, conv_w, dt, a, nw, wb, wa; } layer_t;
    layer_t *Ly = calloc(L, sizeof(layer_t));
    for (u32 l = 0; l < L; l++) {
        layer_t *y = &Ly[l];
        y->rec = (l + 1) % FAI != 0;
        y->an = upload_f32(need("blk.%d.attn_norm.weight", l)); y->pn = upload_f32(need("blk.%d.post_attention_norm.weight", l));
        if (y->rec) {
            y->in = alloc_mat(CC + DIN, D);   // [qkv | z]
            upload_q2(need("blk.%d.attn_qkv.weight", l), &y->in, 0); upload_q2(need("blk.%d.attn_gate.weight", l), &y->in, CC);
            y->out = alloc_mat(D, DIN); upload_q2(need("blk.%d.ssm_out.weight", l), &y->out, 0);
            y->conv_w = upload_f32(need("blk.%d.ssm_conv1d.weight", l)); y->dt = upload_f32(need("blk.%d.ssm_dt.bias", l));
            y->a = upload_f32(need("blk.%d.ssm_a", l)); y->nw = upload_f32(need("blk.%d.ssm_norm.weight", l));
            y->wb = upload_f32(need("blk.%d.ssm_beta.weight", l)); y->wa = upload_f32(need("blk.%d.ssm_alpha.weight", l));
        } else {
            y->in = alloc_mat(H * 2 * HD + 2 * KV * HD, D);   // [q|gate per head][k][v]
            upload_q2(need("blk.%d.attn_q.weight", l), &y->in, 0); upload_q2(need("blk.%d.attn_k.weight", l), &y->in, H * 2 * HD);
            upload_q2(need("blk.%d.attn_v.weight", l), &y->in, H * 2 * HD + KV * HD);
            y->out = alloc_mat(D, H * HD); upload_q2(need("blk.%d.attn_output.weight", l), &y->out, 0);
            y->qn = upload_f32(need("blk.%d.attn_q_norm.weight", l)); y->kn = upload_f32(need("blk.%d.attn_k_norm.weight", l));
        }
        y->gu = alloc_mat(2 * F, D); upload_q2(need("blk.%d.ffn_gate.weight", l), &y->gu, 0); upload_q2(need("blk.%d.ffn_up.weight", l), &y->gu, F);
        y->down = alloc_mat(D, F); upload_q2(need("blk.%d.ffn_down.weight", l), &y->down, 0);
        if (l % 8 == 7) { printf("[bonsai] uploaded %u/%u layers\r", l + 1, L); fflush(stdout); }
    }
    printf("[bonsai] weights uploaded in %.1f s (%.2f GB on the GPU)\n", now_s() - t0, BYTES / 1e9);

    // ---- activations, state ----
    u32 BIG = 2 * F; if (CC + DIN > BIG) BIG = CC + DIN; if (H * 2 * HD + 2 * KV * HD > BIG) BIG = H * 2 * HD + 2 * KV * HD;
    u64 x = zeros(D * 4), hn = zeros(D * 4), xq = zeros(BIG), xf = zeros(BIG / 32 * 8 + 16), big = zeros(BIG * 4),
        cv = zeros(CC * 4), att = zeros((DIN > H * HD ? DIN : H * HD) * 4), q = zeros(H * HD * 4);
    u32 NREC = 0; for (u32 l = 0; l < L; l++) NREC += Ly[l].rec;
    u64 convst = zeros((u64)NREC * 3 * CC * 4), Sst = zeros((u64)NREC * NVH * 128 * 128 * 4);
    u64 kvl = (u64)max_ctx * KV * HD * 4;
    u64 kc = zeros(kvl * (L - NREC)), vc = zeros(kvl * (L - NREC));
    struct State *st = calloc(1, sizeof(struct State) + 16);
    u64 st_va = nvp_vram((sizeof(struct State) + 0xfff) & ~0xfffull);
    u32 *host_out = nvp_sys(4u << 14); u64 host_out_va = (u64)(uintptr_t)host_out;
    u32 np = 0;
    for (char *s = argv[3]; *s; ) { st->prompt[np++] = strtoul(s, &s, 10); if (*s == ',') s++; }
    if (np == 0 || np + n_gen > (u32)max_ctx || np + n_gen > 4096) DIE("bad prompt/ctx sizes");
    st->token = st->prompt[0]; st->n_prompt = np;
    copy_to_gpu(st_va, st, (sizeof(struct State) + 15) & ~15ull);

    // ---- the static per-token pushbuffer ----
    u32 tok_start = 4096; PB.n = tok_start;
    params_t p; int launches = 0; static u32 lb[2048]; static int layer_end[256];
#define L_(k, gx, bx, sh) do { lb[launches] = PB.n; PROF_NOTE(launches, k); nvp_launch(&PB, &QP, &M, mod_get(&M, k), gx, 1, bx, sh, p.b, p.n); launches++; } while (0)
    // prep(src, norm w or 0, n, swiglu): chunk = largest multiple of HB (or 32) dividing n, <= 4096
    #define PREP(src, w, n, swiglu) do { u32 _n = (n), _u = HB ? HB : 32, _c = 0; \
        for (u32 c = _u; c <= 4096 && c <= _n; c += _u) { if (_n % c == 0) _c = c; } \
        if (!_c) DIE("no prep chunk for %u", _n); \
        if (HB && explicit_signs && !SIGNS_FOR(_n)) DIE("no Hadamard sign vector for width %u", _n); \
        if ((w) && _c != _n) DIE("rmsnorm prep needs n <= 4096"); \
        p = (params_t){0}; P_u64(&p, src); P_u64(&p, w); P_u64(&p, SIGNS_FOR(_n)); P_u64(&p, xq); P_u64(&p, xf); P_u64(&p, (w) ? hn : 0); \
        P_u32(&p, _n); P_u32(&p, _c); P_u32(&p, HB); P_f32(&p, eps); P_u32(&p, swiglu); L_("k_prep", _n / _c, 1024, 0); } while (0)
    #define GEMV(k, m, y) do { p = (params_t){0}; P_u64(&p, (m).qs); P_u64(&p, (m).d); P_u64(&p, xq); P_u64(&p, xf); P_u64(&p, y); \
        P_u32(&p, (m).rows); P_u32(&p, (m).K); L_(k, ((m).rows + 15) / 16, 128, 0); \
        prof_bytes[launches - 1] = (u64)(m).rows * (m).K / 4 + (u64)(m).rows * ((m).K / 64) * 2; } while (0)
    if (HB && explicit_signs && (!SIGNS_FOR(D) || !SIGNS_FOR(F))) DIE("missing sign vector for width %u or %u", D, F);
    p = (params_t){0}; P_u64(&p, st_va); P_u64(&p, E.qs); P_u64(&p, E.d); P_u64(&p, emb_inverse ? SIGNS_FOR(D) : 0); P_u64(&p, x);
    P_u32(&p, D); P_u32(&p, emb_inverse ? HB : 0); L_("k_embed_q2", 1, 1024, 0);
    int dump_emb = launches;
    u32 ri = 0, ai = 0;
    for (u32 l = 0; l < L; l++) {
        layer_t *y = &Ly[l]; prof_cur_layer = (int)l;
        PREP(x, y->an, D, 0);
        if (y->rec) {
            GEMV("k_q2_r4", y->in, big);   // big = [qkv (CC) | z (DIN)]
            p = (params_t){0}; P_u64(&p, big); P_u64(&p, convst + (u64)ri * 3 * CC * 4); P_u64(&p, y->conv_w); P_u64(&p, cv); P_u32(&p, CC);
            L_("k_conv", (CC + 255) / 256, 256, 0);
            p = (params_t){0}; P_u64(&p, cv); P_u64(&p, hn); P_u64(&p, y->wb); P_u64(&p, y->wa); P_u64(&p, y->dt); P_u64(&p, y->a);
            P_u64(&p, Sst + (u64)ri * NVH * 128 * 128 * 4); P_u64(&p, big + (u64)CC * 4); P_u64(&p, y->nw); P_u64(&p, att);
            P_u32(&p, D); P_u32(&p, NKH); P_u32(&p, grouped); P_f32(&p, eps); L_("k_delta", NVH, 512, 0);
            PREP(att, 0, DIN, 0);
            ri++;
        } else {
            u64 kcl = kc + ai * kvl, vcl = vc + ai * kvl;
            GEMV("k_q2_r4", y->in, big);
            p = (params_t){0}; P_u64(&p, st_va); P_u64(&p, big); P_u64(&p, y->qn); P_u64(&p, y->kn); P_u64(&p, q); P_u64(&p, kcl); P_u64(&p, vcl);
            P_u32(&p, H); P_u32(&p, KV); P_u32(&p, NROT); P_f32(&p, eps); P_f32(&p, theta); L_("k_qk_rope256", H + KV, 256, 0);
            p = (params_t){0}; P_u64(&p, st_va); P_u64(&p, q); P_u64(&p, big); P_u64(&p, kcl); P_u64(&p, vcl); P_u64(&p, att); P_u32(&p, H); P_u32(&p, KV);
            L_("k_attn256", H, 256, max_ctx * 4);
            PREP(att, 0, H * HD, 0);
            ai++;
        }
        GEMV("k_q2_add", y->out, x);
        PREP(x, y->pn, D, 0);
        GEMV("k_q2_r4", y->gu, big);
        PREP(big, 0, F, 1);
        GEMV("k_q2_add", y->down, x);
        layer_end[l] = launches;
    }
    prof_cur_layer = -1;
    PREP(x, out_norm, D, 0);
    GEMV("k_q2_argmax", OUT, st_va);
    p = (params_t){0}; P_u64(&p, st_va); P_u64(&p, host_out_va); L_("k_finalize", 1, 32, 0);
    u32 tok_end = PB.n; lb[launches] = tok_end;
    u32 sem_start = PB.n;
    for (u32 i = 1; i <= np + n_gen; i++) pb_sem_release(&PB, SEM_VA, SEQ + i);
    u32 sem_len = (PB.n - sem_start) / (np + n_gen);
    wmb();
    prof_patch_variant(&PB, lb, launches, &QP);   // BONSAI_PB_VARIANT (prof.h), off by default
    printf("[bonsai] token pushbuffer: %d launches, %u dwords; QMD pool %u KiB\n", launches, tok_end - tok_start, QP.used >> 10);

    const char *prof = getenv("BONSAI_PROFILE");
    if (prof) {   // warm up on the prompt + up to 16 decode tokens, then profile (see prof.h)
        u32 b0 = SEQ, warm = n_gen > 24 ? 16 : (u32)n_gen / 3;
        for (u32 i = 0; i < np + warm; i++) { nvp_submit(&PB, tok_start, tok_end); nvp_submit(&PB, sem_start + i * sem_len, sem_start + (i + 1) * sem_len); }
        nvp_wait(SEM, b0 + np + warm, 120.0, "profile warm-up");
        u32 done = b0 + np + warm;
        u32 n_avail = np + n_gen - (np + warm) - 2;   // 2 slots for the two floor runs
        return prof_run(prof, &PB, lb, launches, sem_start, sem_len, &done, np + warm, n_avail, (double)BYTES, SEM);
    }
    const char *dump = getenv("BONSAI_DUMP");
    if (dump) {
        FILE *df = fopen(dump, "wb"); if (!df) DIE("open %s", dump);
        u32 hdr[4] = {0x42534e44, D, L, 0}; fwrite(hdr, 4, 4, df);
        float *xb = malloc(D * 4); int li = 0;
        // multi-token check: run the first np-1 tokens normally (recurrent state, conv state and KV
        // cache build up), then dump the last prompt token launch by launch
        if (np > 1) {
            u32 b0 = SEQ;
            for (u32 i = 0; i + 1 < np; i++) { nvp_submit(&PB, tok_start, tok_end); nvp_submit(&PB, sem_start + i * sem_len, sem_start + (i + 1) * sem_len); }
            nvp_wait(SEM, b0 + np - 1, 60.0, "prefix");
            SEQ = b0 + np - 1;
        }
        for (int i = 0; i < launches; i++) {
            nvp_submit(&PB, lb[i], lb[i + 1]);
            PB.n = 0; run_now(0);
            if (i + 1 == dump_emb || (li < (int)L && i + 1 == layer_end[li])) {
                gpu_read(xb, x, D * 4); fwrite(xb, 4, D, df);
                if (i + 1 != dump_emb) li++;
            }
        }
        fclose(df);
        printf("[bonsai] position %u argmax %u; dumped x after embedding + %d layers to %s\n", np - 1, host_out[np - 1], li, dump);
        return 0;
    }

    // BONSAI_REPEAT=n: run prompt + decode n times in this process (state reset in between), so the
    // first run warms clocks and caches and the later ones are steady-state measurements
    int repeat = getenv("BONSAI_REPEAT") ? atoi(getenv("BONSAI_REPEAT")) : 1; if (repeat < 1) repeat = 1;
    u32 base = SEQ;
    u32 *first = malloc(4 * (np + n_gen)); int same = 1;
    for (int rep = 0; rep < repeat; rep++) {
        if (rep) {   // reset recurrent state, conv state and State (KV entries are overwritten by position)
            SEQ = base + np + n_gen;
            u64 sz[2] = {(u64)NREC * 3 * CC * 4, (u64)NREC * NVH * 128 * 128 * 4}; u64 va[2] = {convst, Sst};
            for (int b = 0; b < 2; b++) { u64 chunk = 1 << 20; void *z = calloc(1, chunk);
                for (u64 o = 0; o < sz[b]; o += chunk) { copy_to_gpu(va[b] + o, z, sz[b] - o < chunk ? ((sz[b] - o + 15) & ~15ull) : chunk); }
                free(z); }
            st->token = st->prompt[0]; st->pos = 0; st->best = 0;
            copy_to_gpu(st_va, st, (sizeof(struct State) + 15) & ~15ull);
            *SEM = 0; wmb();
        }
        double tp0 = now_s();
        for (u32 i = 0; i < np; i++) { nvp_submit(&PB, tok_start, tok_end); nvp_submit(&PB, sem_start + i * sem_len, sem_start + (i + 1) * sem_len); }
        nvp_wait(SEM, base + np, 120.0, "prefill");
        double tp1 = now_s();
        for (u32 i = np; i < np + n_gen; i++) { nvp_submit(&PB, tok_start, tok_end); nvp_submit(&PB, sem_start + i * sem_len, sem_start + (i + 1) * sem_len); }
        nvp_wait(SEM, base + np + n_gen, 600.0, "decode");
        double tp2 = now_s();
        printf("[bonsai] run %d: prompt %u tokens: %.2f ms (%.1f tok/s, token by token)\n", rep + 1, np, (tp1 - tp0) * 1e3, np / (tp1 - tp0));
        printf("[bonsai] run %d: decode %d tokens: %.2f ms (%.2f tok/s, %.1f us/token)\n", rep + 1, n_gen, (tp2 - tp1) * 1e3, n_gen / (tp2 - tp1), (tp2 - tp1) * 1e6 / n_gen);
        if (rep == 0) memcpy(first, host_out, 4 * (np + n_gen)); else same &= !memcmp(first, host_out, 4 * (np - 1 + n_gen));
    }
    if (repeat > 1) printf("[bonsai] %d runs, token ids %s\n", repeat, same ? "identical in every run" : "DIFFER between runs");
    printf("[bonsai] argmax per position:");
    for (u32 i = 0; i < np - 1 + n_gen; i++) printf("%s%u", i ? "," : " ", host_out[i]);
    printf("\n[bonsai] generated:");
    for (u32 i = np - 1; i < np - 1 + n_gen; i++) printf("%s%u", i == np - 1 ? " " : ",", host_out[i]);
    printf("\n");
    return 0;
}
