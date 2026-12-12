// ternc: CPU-only Qwen3 engine for ternary (Bonsai) GGUF weights, AVX2 (CPU track, experiment 1).
//
//   ternc run   MODEL.gguf --ids 1,2,3 [--n 64] [--fmt q2t|t1] [--threads N] [--stop a,b] [--gaps]
//   ternc bench MODEL.gguf [--pp 128] [--tg 64] [--reps 3] [--fmt ...] [--threads N]
//
// Reads PQ2_0 (Prism group-128 2-bit) weights and repacks them at load into 8-row tiles (kernels.h):
// Q2T keeps the bytes (2.125 bpw), T1 is lossless base-3 (1.75 bpw, refuses if any code is +2).
// Every format gives bit-identical logits (same integer block sums, same float order), so --fmt only
// changes speed and RAM.  Activations: int8 per 128 (kernels.h).  KV cache: fp16.  Greedy decoding.
#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "gguf.h"
#include "kernels.h"

#define GGML_TYPE_F32 0
#define GGML_TYPE_PQ2_0 142
#define CHUNK 32  // prefill tokens per pass

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

typedef struct { int fmt, rows, cols, nb, nt; uint8_t *w; } Mat;
typedef struct {
    Mat qkv, o, gate, up, down;
    float *attn_norm, *ffn_norm, *q_norm, *k_norm;
} Layer;
typedef struct {
    int D, F, L, H, HKV, HD, V, ctx;
    float eps, freq_base, freq_scale, attn_factor, ext_factor, corr[2];
    Layer *ly; Mat emb; float *out_norm;
    uint16_t *kc, *vc;  // [L][ctx][HKV*HD] fp16
    size_t weight_bytes;
} Model;

static size_t tb_bytes(int fmt) { return fmt == FMT_Q2T ? Q2T_TB : T1_TB; }

// ---- pre-tiled weight cache (MODEL.gguf.ternc-q2t|t1): later loads mmap it, so peak RSS = weights only ----
#define CACHE_HDR 4096
static struct { const uint8_t *map; size_t size, off; int idx, n, nfmt; uint8_t fmts[2048]; Mat *mats[2048]; } C;
static size_t al64(size_t x) { return (x + 63) / 64 * 64; }
typedef struct { char magic[8]; uint64_t src_size; int64_t src_mtime; int32_t fmt, nmats; } CacheHdr;

static void cache_open(const char *cpath, const char *src, int fmt) {
    struct stat ss; if (stat(src, &ss)) return;
    int fd = open(cpath, O_RDONLY); if (fd < 0) return;
    struct stat cs; fstat(fd, &cs);
    CacheHdr h;
    if (cs.st_size < CACHE_HDR || pread(fd, &h, sizeof h, 0) != sizeof h || memcmp(h.magic, "TERNC01", 8) ||
        h.src_size != (uint64_t)ss.st_size || h.src_mtime != (int64_t)ss.st_mtime || h.fmt != fmt || h.nmats > 2048) {
        close(fd); return;
    }
    if (pread(fd, C.fmts, h.nmats, sizeof h) != h.nmats) { close(fd); return; }
    void *m = mmap(NULL, cs.st_size, PROT_READ, MAP_PRIVATE | MAP_POPULATE, fd, 0);
    close(fd);
    if (m == MAP_FAILED) return;
    C.map = m; C.size = cs.st_size; C.off = CACHE_HDR; C.nfmt = h.nmats;
}

static void cache_write(const char *cpath, const char *src, int fmt) {
    struct stat ss; if (stat(src, &ss)) return;
    char tmp[4200]; snprintf(tmp, sizeof tmp, "%s.part", cpath);
    FILE *f = fopen(tmp, "wb");
    if (!f) { fprintf(stderr, "note: cannot write weight cache %s\n", cpath); return; }
    uint8_t *hdr = calloc(1, CACHE_HDR);
    CacheHdr h = {"TERNC01", (uint64_t)ss.st_size, (int64_t)ss.st_mtime, fmt, C.n};
    memcpy(hdr, &h, sizeof h);
    for (int i = 0; i < C.n; i++) hdr[sizeof h + i] = (uint8_t)C.mats[i]->fmt;
    int ok = fwrite(hdr, 1, CACHE_HDR, f) == CACHE_HDR;
    static const uint8_t zero[64];
    for (int i = 0; i < C.n && ok; i++) {
        Mat *m = C.mats[i]; size_t b = (size_t)m->nt * m->nb * tb_bytes(m->fmt);
        ok = fwrite(m->w, 1, b, f) == b && fwrite(zero, 1, al64(b) - b, f) == al64(b) - b;
    }
    free(hdr);
    if (fclose(f) || !ok) { unlink(tmp); fprintf(stderr, "note: weight cache write failed\n"); return; }
    rename(tmp, cpath);
}

// Pack `rows` PQ2_0 rows (concatenated from up to 3 tensors) into a tile Mat.
static void pack_mat(Mat *m, const GTensor **src, int nsrc, int fmt, size_t *wb) {
    int cols = (int)src[0]->ne[0], rows = 0;
    for (int i = 0; i < nsrc; i++) {
        if (src[i]->type != GGML_TYPE_PQ2_0 || (int)src[i]->ne[0] != cols) {
            fprintf(stderr, "tensor %s: need PQ2_0 (type 142), got type %u\n", src[i]->name, src[i]->type); exit(1);
        }
        rows += (int)src[i]->ne[1];
    }
    if (C.map) {  // mmap the pre-tiled copy
        if (C.idx >= C.nfmt) { fprintf(stderr, "weight cache: too few matrices\n"); exit(1); }
        m->fmt = C.fmts[C.idx++]; m->rows = rows; m->cols = cols; m->nb = cols / 128; m->nt = (rows + 7) / 8;
        size_t bytes = (size_t)m->nt * m->nb * tb_bytes(m->fmt);
        if (C.off + bytes > C.size) { fprintf(stderr, "weight cache truncated\n"); exit(1); }
        m->w = (uint8_t *)C.map + C.off; C.off += al64(bytes); *wb += bytes;
        return;
    }
    const uint8_t *pq;
    uint8_t *tmp = NULL;
    size_t rb = (size_t)cols / 128 * 34;
    if (nsrc == 1) pq = src[0]->data;
    else {
        tmp = malloc(rb * rows); size_t off = 0;
        for (int i = 0; i < nsrc; i++) { memcpy(tmp + off, src[i]->data, rb * src[i]->ne[1]); off += rb * src[i]->ne[1]; }
        pq = tmp;
    }
    m->rows = rows; m->cols = cols; m->nb = cols / 128; m->nt = (rows + 7) / 8; m->fmt = fmt;
    size_t bytes = (size_t)m->nt * m->nb * tb_bytes(fmt);
    m->w = aligned_alloc(64, (bytes + 63) / 64 * 64);
    int bad = 0;
#pragma omp parallel for schedule(dynamic, 64) reduction(+ : bad)
    for (int t = 0; t < m->nt; t++) {
        uint8_t *d = m->w + (size_t)t * m->nb * tb_bytes(fmt);
        if (fmt == FMT_Q2T) pack_q2t_tile(pq, rb, rows, t, m->nb, d);
        else bad += pack_t1_tile(pq, rb, rows, t, m->nb, d) != 0;
    }
    if (bad) {  // a +2 code: T1 cannot hold it, keep this tensor in Q2T (still exact)
        fprintf(stderr, "note: %s has +2 codes, kept as Q2T\n", src[0]->name);
        free(m->w); pack_mat(m, src, nsrc, FMT_Q2T, wb); free(tmp); return;
    }
    *wb += bytes;
    if (C.n < 2048) C.mats[C.n++] = m;
    free(tmp);
}

static void deq_row(const Mat *m, int row, float *out) {
    static const uint8_t pow3[5] = {1, 3, 9, 27, 81};
    int t = row / 8, r = row % 8;
    for (int b = 0; b < m->nb; b++) {
        const uint8_t *tb = m->w + ((size_t)t * m->nb + b) * tb_bytes(m->fmt);
        uint16_t h;
        if (m->fmt == FMT_Q2T) {
            memcpy(&h, tb + 256 + 2 * r, 2); float d = f16_to_f32(h);
            for (int e = 0; e < 128; e++) out[b * 128 + e] = (float)(pq2_code(tb + 32 * r, e) - 1) * d;
        } else {
            memcpy(&h, tb + 208 + 2 * r, 2); float d = f16_to_f32(h);
            for (int k = 0; k < 4; k++) for (int mm = 0; mm < 32; mm++) {
                int g = 4 * r + k, c;
                if (g < 30) c = (((uint8_t)(tb[32 * (g / 5) + mm] * pow3[g % 5])) * 3) >> 8;
                else { int e = 32 * k + mm - 64; c = (tb[192 + e / 4] >> (2 * (e % 4))) & 3; }
                out[b * 128 + 32 * k + mm] = (float)(c - 1) * d;
            }
        }
    }
}

static float *f32_tensor(const GGUF *g, const char *name) {
    const GTensor *t = gguf_tensor(g, name);
    if (!t || t->type != GGML_TYPE_F32) { fprintf(stderr, "missing f32 tensor %s\n", name); exit(1); }
    size_t n = t->ne[0] * t->ne[1];
    float *p = malloc(n * 4); memcpy(p, t->data, n * 4); return p;
}

static float corr_dim(int n_dims, int n_ctx_orig, float n_rot, float base) {
    return n_dims * logf(n_ctx_orig / (n_rot * 2 * (float)M_PI)) / (2 * logf(base));
}

static int g_use_cache = 1;
static void load(Model *M, const char *path, int fmt, int ctx) {
    char cpath[4096];
    snprintf(cpath, sizeof cpath, "%s.ternc-%s", path, fmt == FMT_T1 ? "t1" : "q2t");
    if (g_use_cache) cache_open(cpath, path, fmt);
    GGUF g;
    if (gguf_open(&g, path)) exit(1);
    char arch[32] = "";
    gguf_str(&g, "general.architecture", arch, sizeof arch);
    if (strcmp(arch, "qwen3")) { fprintf(stderr, "arch %s not supported (qwen3 only)\n", arch); exit(1); }
    M->D = (int)gguf_num(&g, "qwen3.embedding_length", 0);
    M->F = (int)gguf_num(&g, "qwen3.feed_forward_length", 0);
    M->L = (int)gguf_num(&g, "qwen3.block_count", 0);
    M->H = (int)gguf_num(&g, "qwen3.attention.head_count", 0);
    M->HKV = (int)gguf_num(&g, "qwen3.attention.head_count_kv", 0);
    M->HD = (int)gguf_num(&g, "qwen3.attention.key_length", 128);
    M->eps = (float)gguf_num(&g, "qwen3.attention.layer_norm_rms_epsilon", 1e-6);
    M->freq_base = (float)gguf_num(&g, "qwen3.rope.freq_base", 10000);
    char st[16] = "";
    gguf_str(&g, "qwen3.rope.scaling.type", st, sizeof st);
    float factor = (float)gguf_num(&g, "qwen3.rope.scaling.factor", 1);
    int n_ctx_orig = (int)gguf_num(&g, "qwen3.rope.scaling.original_context_length", gguf_num(&g, "qwen3.context_length", 4096));
    M->freq_scale = 1.0f;
    M->ext_factor = 0.f; M->attn_factor = 1.f;
    if (!strcmp(st, "yarn") && factor > 1) {   // as llama.cpp (llama-context.cpp): ext 1, attn_factor cancels the rope mscale
        M->freq_scale = 1.0f / factor;
        M->ext_factor = 1.0f;
        float f = 1.0f / M->freq_scale;
        M->attn_factor = (0.1f * logf(f) + 1.0f);
        M->attn_factor *= 1.0f / (1.0f + 0.1f * logf(f));
    }
    float start = floorf(corr_dim(M->HD, n_ctx_orig, 32.f, M->freq_base));
    float end = ceilf(corr_dim(M->HD, n_ctx_orig, 1.f, M->freq_base));
    M->corr[0] = start > 0 ? start : 0; M->corr[1] = end < M->HD - 1 ? end : M->HD - 1;
    M->ctx = ctx;
    if (M->D % 128 || M->F % 128 || M->HD != 128) { fprintf(stderr, "unsupported dims\n"); exit(1); }

    const GTensor *emb = gguf_tensor(&g, "token_embd.weight");
    M->V = (int)emb->ne[1];
    M->weight_bytes = 0;
    pack_mat(&M->emb, &emb, 1, fmt, &M->weight_bytes);
    if (gguf_tensor(&g, "output.weight")) { fprintf(stderr, "untied output head not supported yet\n"); exit(1); }
    M->out_norm = f32_tensor(&g, "output_norm.weight");
    M->ly = calloc(M->L, sizeof(Layer));
    char nm[3][96];
    for (int l = 0; l < M->L; l++) {
        Layer *y = &M->ly[l];
#define T(i, s) (snprintf(nm[i], 96, "blk.%d." s, l), gguf_tensor(&g, nm[i]))
        const GTensor *qkv[3] = {T(0, "attn_q.weight"), T(1, "attn_k.weight"), T(2, "attn_v.weight")};
        pack_mat(&y->qkv, qkv, 3, fmt, &M->weight_bytes);
        const GTensor *o = T(0, "attn_output.weight"); pack_mat(&y->o, &o, 1, fmt, &M->weight_bytes);
        const GTensor *ga = T(0, "ffn_gate.weight"); pack_mat(&y->gate, &ga, 1, fmt, &M->weight_bytes);
        const GTensor *up = T(0, "ffn_up.weight"); pack_mat(&y->up, &up, 1, fmt, &M->weight_bytes);
        const GTensor *dn = T(0, "ffn_down.weight"); pack_mat(&y->down, &dn, 1, fmt, &M->weight_bytes);
#undef T
        snprintf(nm[0], 96, "blk.%d.attn_norm.weight", l); y->attn_norm = f32_tensor(&g, nm[0]);
        snprintf(nm[0], 96, "blk.%d.ffn_norm.weight", l); y->ffn_norm = f32_tensor(&g, nm[0]);
        snprintf(nm[0], 96, "blk.%d.attn_q_norm.weight", l); y->q_norm = f32_tensor(&g, nm[0]);
        snprintf(nm[0], 96, "blk.%d.attn_k_norm.weight", l); y->k_norm = f32_tensor(&g, nm[0]);
    }
    if (g_use_cache && !C.map) cache_write(cpath, path, fmt);
    munmap((void *)g.map, g.size);
    free(g.kv); free(g.t);
    size_t kvn = (size_t)M->L * ctx * M->HKV * M->HD;
    // anonymous mappings: pages are only committed once a position is written (RSS grows with used context)
    M->kc = mmap(NULL, kvn * 2, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    M->vc = mmap(NULL, kvn * 2, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (M->kc == MAP_FAILED || M->vc == MAP_FAILED) { perror("kv mmap"); exit(1); }
}

// ---------------- forward ----------------
typedef struct {
    float *x, *tmp, *qkv, *att, *h, *logits, *scores;  // scores: [threads][ctx]
    QBlock *qa, *ha;
    int nthreads;
} Work;

static void split(int n, int *a, int *b) {
    int id = omp_get_thread_num(), nt = omp_get_num_threads();
    *a = (int)((long)n * id / nt); *b = (int)((long)n * (id + 1) / nt);
}

// columns: act[c] = qa + c*stride_blocks; out[c] = dst + c*rows; tiles in [t0,t1), weights reused across columns
static void matmul(const Mat *m, const QBlock *qa, int nbs, int nc, float *dst, int dstride, int t0, int t1) {
    const QBlock *act[CHUNK]; float *out[CHUNK];
    for (int c = 0; c < nc; c++) { act[c] = qa + (size_t)c * nbs; out[c] = dst + (size_t)c * dstride; }
    const int TCH = 4;
    for (int t = t0; t < t1; t += TCH) {
        int te = t + TCH < t1 ? t + TCH : t1;
        if (m->fmt == FMT_Q2T) mv_q2t_any(m->w, m->nb, act, nc, out, t, te);
        else mv_t1_any(m->w, m->nb, act, nc, out, t, te);
    }
}

// rmsnorm as ggml (double sum, float scale), times weight, then quantize: blocks split over threads
static void norm_quant(const float *x, const float *w, int D, float eps, int n, QBlock *qa) {
    int nbk = D / 128, a, b;
    split(n * nbk, &a, &b);
    float buf[128];
    for (int u = a; u < b; u++) {
        int i = u / nbk, blk = u % nbk;
        const float *xi = x + (size_t)i * D;
        double s = 0;
        for (int j = 0; j < D; j++) s += (double)(xi[j] * xi[j]);
        float sc = 1.0f / sqrtf((float)(s / D) + eps);
        for (int j = 0; j < 128; j++) buf[j] = (xi[blk * 128 + j] * sc) * w[blk * 128 + j];
        quantize_act(buf, 128, &qa[(size_t)i * nbk + blk]);
    }
}

static void head_norm(float *v, const float *w, float eps) {
    double s = 0;
    for (int j = 0; j < 128; j++) s += (double)(v[j] * v[j]);
    float sc = 1.0f / sqrtf((float)(s / 128) + eps);
    for (int j = 0; j < 128; j++) v[j] = (v[j] * sc) * w[j];
}

static void rope(const Model *M, float *v, int pos) {
    float cs[128];
    float theta = (float)pos;
    const float theta_scale = powf(M->freq_base, -2.0f / M->HD);
    for (int i0 = 0; i0 < M->HD; i0 += 2) {
        float te = theta, ti = M->freq_scale * te, th = ti, ms = M->attn_factor;
        if (M->ext_factor != 0.f) {
            float y = (i0 / 2 - M->corr[0]) / fmaxf(0.001f, M->corr[1] - M->corr[0]);
            float ramp = (1 - fminf(1, fmaxf(0, y))) * M->ext_factor;
            th = ti * (1 - ramp) + te * ramp;
            ms *= 1.0f + 0.1f * logf(1.0f / M->freq_scale);
        }
        cs[i0] = cosf(th) * ms; cs[i0 + 1] = sinf(th) * ms;
        theta *= theta_scale;
    }
    int h = M->HD / 2;
    for (int i = 0; i < h; i++) {
        float c = cs[2 * i], s = cs[2 * i + 1], x0 = v[i], x1 = v[i + h];
        v[i] = x0 * c - x1 * s; v[i + h] = x0 * s + x1 * c;
    }
}

static float dot_f32_f16(const float *q, const uint16_t *k, int n) {
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < n; i += 8)
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(q + i), _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k + i))), acc);
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    s = _mm_hadd_ps(s, s); s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

// n tokens at positions pos0..pos0+n-1; if want_logits, logits of the last token
static void forward(Model *M, Work *W, const int *tok, int n, int pos0, int want_logits) {
    const int D = M->D, F = M->F, KVD = M->HKV * M->HD, QKVR = M->ly[0].qkv.rows, nbD = D / 128, nbF = F / 128;
    for (int i = 0; i < n; i++) deq_row(&M->emb, tok[i], W->x + (size_t)i * D);
#pragma omp parallel num_threads(W->nthreads)
    {
        const int tid = omp_get_thread_num();
        int a, b;
        for (int l = 0; l < M->L; l++) {
            Layer *y = &M->ly[l];
            uint16_t *kc = M->kc + (size_t)l * M->ctx * KVD, *vc = M->vc + (size_t)l * M->ctx * KVD;
            norm_quant(W->x, y->attn_norm, D, M->eps, n, W->qa);
#pragma omp barrier
            // QKV in head units (16 tiles = 128 rows = one head); then per-head norm, rope, cache store
            split(QKVR / 128, &a, &b);
            matmul(&y->qkv, W->qa, nbD, n, W->qkv, QKVR, a * 16, b * 16);
            for (int u = a; u < b; u++) for (int i = 0; i < n; i++) {
                float *v = W->qkv + (size_t)i * QKVR + u * 128;
                int pos = pos0 + i;
                if (u < M->H) { head_norm(v, y->q_norm, M->eps); rope(M, v, pos); }
                else if (u < M->H + M->HKV) {
                    head_norm(v, y->k_norm, M->eps); rope(M, v, pos);
                    uint16_t *dst = kc + (size_t)pos * KVD + (u - M->H) * 128;
                    for (int j = 0; j < 128; j += 8) _mm_storeu_si128((__m128i *)(dst + j), _mm256_cvtps_ph(_mm256_loadu_ps(v + j), 0));
                } else {
                    uint16_t *dst = vc + (size_t)pos * KVD + (u - M->H - M->HKV) * 128;
                    for (int j = 0; j < 128; j += 8) _mm_storeu_si128((__m128i *)(dst + j), _mm256_cvtps_ph(_mm256_loadu_ps(v + j), 0));
                }
            }
#pragma omp barrier
            // attention: units (token, head); output block (128) quantized right away
            split(n * M->H, &a, &b);
            float *sc = W->scores + (size_t)tid * M->ctx;
            const float kq = 1.0f / sqrtf((float)M->HD);
            for (int u = a; u < b; u++) {
                int i = u / M->H, h = u % M->H, pos = pos0 + i, kh = h / (M->H / M->HKV);
                const float *q = W->qkv + (size_t)i * QKVR + h * 128;
                float mx = -INFINITY;
                for (int t = 0; t <= pos; t++) {
                    sc[t] = dot_f32_f16(q, kc + (size_t)t * KVD + kh * 128, 128) * kq;
                    if (sc[t] > mx) mx = sc[t];
                }
                float sum = 0;
                for (int t = 0; t <= pos; t++) { sc[t] = expf(sc[t] - mx); sum += sc[t]; }
                __m256 o[16];
                for (int j = 0; j < 16; j++) o[j] = _mm256_setzero_ps();
                for (int t = 0; t <= pos; t++) {
                    const uint16_t *vv = vc + (size_t)t * KVD + kh * 128;
                    __m256 p = _mm256_set1_ps(sc[t]);
                    for (int j = 0; j < 16; j++)
                        o[j] = _mm256_fmadd_ps(p, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(vv + 8 * j))), o[j]);
                }
                float *dst = W->att + (size_t)i * D + h * 128;
                __m256 is = _mm256_set1_ps(1.0f / sum);
                for (int j = 0; j < 16; j++) _mm256_storeu_ps(dst + 8 * j, _mm256_mul_ps(o[j], is));
                quantize_act(dst, 128, &W->qa[(size_t)i * nbD + h]);
            }
#pragma omp barrier
            // o_proj + residual (units of 128 rows)
            split(D / 128, &a, &b);
            matmul(&y->o, W->qa, nbD, n, W->tmp, D, a * 16, b * 16);
            for (int i = 0; i < n; i++) for (int r = a * 128; r < b * 128; r++) W->x[(size_t)i * D + r] += W->tmp[(size_t)i * D + r];
#pragma omp barrier
            norm_quant(W->x, y->ffn_norm, D, M->eps, n, W->qa);
#pragma omp barrier
            // gate/up + SiLU*mul + quantize, each thread owns whole 128-blocks of the hidden vector
            split(F / 128, &a, &b);
            matmul(&y->gate, W->qa, nbD, n, W->h, F, a * 16, b * 16);
            matmul(&y->up, W->qa, nbD, n, W->tmp, F, a * 16, b * 16);
            for (int i = 0; i < n; i++) {
                float *g = W->h + (size_t)i * F, *u2 = W->tmp + (size_t)i * F;
                for (int r = a * 128; r < b * 128; r++) g[r] = g[r] / (1.0f + expf(-g[r])) * u2[r];
                for (int blk = a; blk < b; blk++) quantize_act(g + blk * 128, 128, &W->ha[(size_t)i * nbF + blk]);
            }
#pragma omp barrier
            split(D / 128, &a, &b);
            matmul(&y->down, W->ha, nbF, n, W->tmp, D, a * 16, b * 16);
            for (int i = 0; i < n; i++) for (int r = a * 128; r < b * 128; r++) W->x[(size_t)i * D + r] += W->tmp[(size_t)i * D + r];
#pragma omp barrier
        }
        if (want_logits) {
            if (tid == 0) {
                const float *xl = W->x + (size_t)(n - 1) * D;
                double s = 0;
                for (int j = 0; j < D; j++) s += (double)(xl[j] * xl[j]);
                float scl = 1.0f / sqrtf((float)(s / D) + M->eps);
                float *buf = W->att;
                for (int j = 0; j < D; j++) buf[j] = (xl[j] * scl) * M->out_norm[j];
                quantize_act(buf, D, W->qa);
            }
#pragma omp barrier
            split(M->emb.nt, &a, &b);
            matmul(&M->emb, W->qa, nbD, 1, W->logits, 0, a, b);
        }
    }
}

static void work_alloc(Model *M, Work *W, int nthreads) {
    W->nthreads = nthreads;
    size_t n = CHUNK;
    W->x = malloc(n * M->D * 4); W->tmp = malloc(n * M->F * 4); W->qkv = malloc(n * M->ly[0].qkv.rows * 4);
    W->att = malloc(n * M->D * 4); W->h = malloc(n * M->F * 4);
    W->logits = malloc((size_t)M->emb.nt * 8 * 4);
    W->scores = malloc((size_t)nthreads * M->ctx * 4);
    W->qa = aligned_alloc(32, n * (M->D / 128) * sizeof(QBlock));
    W->ha = aligned_alloc(32, n * (M->F / 128) * sizeof(QBlock));
}

static int argmax2(const float *l, int V, float *gap) {
    int b = 0; float m1 = -INFINITY, m2 = -INFINITY;
    for (int i = 0; i < V; i++) {
        if (l[i] > m1) { m2 = m1; m1 = l[i]; b = i; } else if (l[i] > m2) m2 = l[i];
    }
    *gap = m1 - m2; return b;
}

static void prefill(Model *M, Work *W, const int *ids, int n, int pos0) {
    for (int s = 0; s < n; s += CHUNK) {
        int c = n - s < CHUNK ? n - s : CHUNK;
        forward(M, W, ids + s, c, pos0 + s, s + c == n);
    }
}

static long rss_peak_kb(void) {
    FILE *f = fopen("/proc/self/status", "r"); char line[256]; long v = -1;
    if (!f) return -1;
    while (fgets(line, sizeof line, f)) if (!strncmp(line, "VmHWM:", 6)) v = atol(line + 6);
    fclose(f); return v;
}

static int parse_ids(const char *s, int *out, int max) {
    int n = 0;
    while (*s && n < max) { out[n++] = (int)strtol(s, (char **)&s, 10); while (*s == ',' || *s == ' ' || *s == '\n') s++; }
    return n;
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: ternc run|bench MODEL.gguf [options]\n"); return 2; }
    const char *mode = argv[1], *path = argv[2];
    int fmt = FMT_Q2T, threads = omp_get_num_procs(), ngen = 64, pp = 128, tg = 64, reps = 3, ctx = 4096, gaps = 0;
    static int ids[65536], stops[16]; int nids = 0, nstop = 0;
    for (int i = 3; i < argc; i++) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : "";
        if (!strcmp(a, "--fmt")) { fmt = !strcmp(v, "t1") ? FMT_T1 : FMT_Q2T; i++; }
        else if (!strcmp(a, "--threads")) { threads = atoi(v); i++; }
        else if (!strcmp(a, "--n")) { ngen = atoi(v); i++; }
        else if (!strcmp(a, "--pp")) { pp = atoi(v); i++; }
        else if (!strcmp(a, "--tg")) { tg = atoi(v); i++; }
        else if (!strcmp(a, "--reps")) { reps = atoi(v); i++; }
        else if (!strcmp(a, "--ctx")) { ctx = atoi(v); i++; }
        else if (!strcmp(a, "--ids")) { nids = parse_ids(v, ids, 65536); i++; }
        else if (!strcmp(a, "--ids-file")) {
            FILE *f = fopen(v, "r"); if (!f) { perror(v); return 1; }
            static char buf[1 << 20]; size_t k = fread(buf, 1, sizeof buf - 1, f); buf[k] = 0; fclose(f);
            nids = parse_ids(buf, ids, 65536); i++;
        }
        else if (!strcmp(a, "--stop")) { nstop = parse_ids(v, stops, 16); i++; }
        else if (!strcmp(a, "--gaps")) gaps = 1;
        else if (!strcmp(a, "--no-cache")) g_use_cache = 0;
        else if (!strcmp(a, "--batch-file")) i++;
        else { fprintf(stderr, "unknown option %s\n", a); return 2; }
    }
    omp_set_dynamic(0);
    Model M; Work W;
    double t0 = now();
    load(&M, path, fmt, ctx);
    double tload = now() - t0;
    work_alloc(&M, &W, threads);
    fprintf(stderr, "loaded %s: fmt %s, %.1f MiB weights, L %d D %d F %d V %d, load %.2f s, threads %d\n", path,
            fmt == FMT_T1 ? "t1" : "q2t", M.weight_bytes / 1048576.0, M.L, M.D, M.F, M.V, tload, threads);
    if (!strcmp(mode, "run")) {
        if (!nids) { fprintf(stderr, "--ids required\n"); return 2; }
        if (nids + ngen > ctx) { fprintf(stderr, "prompt + n > ctx\n"); return 2; }
        double a = now();
        prefill(&M, &W, ids, nids, 0);
        double tp = now() - a;
        float gap; int next = argmax2(W.logits, M.V, &gap);
        int pos = nids, ngot = 0;
        double b = now();
        printf("ids:");
        for (int k = 0; k < ngen; k++) {
            printf(" %d", next);
            if (gaps) printf(":%.4f", gap);
            ngot++;
            int stop = 0;
            for (int s = 0; s < nstop; s++) stop |= next == stops[s];
            if (stop || k == ngen - 1) break;
            forward(&M, &W, &next, 1, pos++, 1);
            next = argmax2(W.logits, M.V, &gap);
        }
        double td = now() - b;
        printf("\n");
        printf("stats: load_s %.3f prompt_tokens %d prompt_s %.3f prompt_tps %.2f gen_tokens %d gen_tps %.2f rss_peak_mib %.1f\n",
               tload, nids, tp, nids / tp, ngot, ngot > 1 ? (ngot - 1) / td : 0, rss_peak_kb() / 1024.0);
    } else if (!strcmp(mode, "batch")) {
        // --ids-file holds one prompt per line (comma-separated ids); one "ids:" line + one "stats:" line per prompt
        const char *bf = NULL;
        for (int i = 3; i < argc; i++) if (!strcmp(argv[i], "--batch-file")) bf = argv[i + 1];
        FILE *f = bf ? fopen(bf, "r") : NULL;
        if (!f) { fprintf(stderr, "--batch-file required\n"); return 2; }
        static char line[1 << 20];
        while (fgets(line, sizeof line, f)) {
            int n = parse_ids(line, ids, 65536);
            if (!n) continue;
            if (n + ngen > ctx) { printf("ids:\nstats: error prompt_too_long\n"); continue; }
            double a = now(); prefill(&M, &W, ids, n, 0); double tp = now() - a;
            float gap; int next = argmax2(W.logits, M.V, &gap), pos = n, ngot = 0;
            double b = now();
            printf("ids:");
            for (int k = 0; k < ngen; k++) {
                printf(" %d:%.4f", next, gap); ngot++;
                int stop = 0;
                for (int s = 0; s < nstop; s++) stop |= next == stops[s];
                if (stop || k == ngen - 1) break;
                forward(&M, &W, &next, 1, pos++, 1);
                next = argmax2(W.logits, M.V, &gap);
            }
            double td = now() - b;
            printf("\nstats: prompt_tokens %d prompt_tps %.2f gen_tokens %d gen_tps %.2f\n", n, n / tp, ngot,
                   ngot > 1 ? (ngot - 1) / td : 0);
            fflush(stdout);
        }
        fclose(f);
    } else if (!strcmp(mode, "bench")) {
        int *pids = malloc(sizeof(int) * pp);
        for (int i = 0; i < pp; i++) pids[i] = 1000 + (i * 7919) % 50000;
        double bp = 1e9, bt = 1e9;
        for (int r = 0; r < reps; r++) {
            double a = now(); prefill(&M, &W, pids, pp, 0); double t = now() - a; if (t < bp) bp = t;
            float gap; int next = argmax2(W.logits, M.V, &gap);
            a = now();
            for (int k = 0; k < tg; k++) { forward(&M, &W, &next, 1, pp + k, 1); next = argmax2(W.logits, M.V, &gap); }
            t = now() - a; if (t < bt) bt = t;
        }
        printf("bench: fmt %s threads %d pp%d %.2f tok/s  tg%d %.2f tok/s  load_s %.2f  weights_mib %.1f  rss_peak_mib %.1f\n",
               fmt == FMT_T1 ? "t1" : "q2t", threads, pp, pp / bp, tg, tg / bt, tload, M.weight_bytes / 1048576.0,
               rss_peak_kb() / 1024.0);
    }
    return 0;
}
