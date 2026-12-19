// qwen3_bf16.c - Qwen3 dense greedy decode with UNQUANTISED weights (BF16, the official checkpoint bit for bit),
// fp32 activations and fp32 K/V, on a GTX 10xx with no libcuda. UIO full-weight benchmark, stage 1 (plain):
// experiments/uio/qwen3_17b/PLAN.md. Derived from experiments/llmasm/pascal/qwen3_pascal.c (Q8_0); same driver
// layer (nvp.h), same static per-token pushbuffer, same k_qk_rope / k_attn / k_finalize.
//
// Usage: qwen3_bf16 MODEL-BF16.gguf bf16_kernels.cubin "tok,tok,..." [n_gen=128] [max_ctx=2048]
// Env:  QWEN3_FUSE=1   one launch for q|k|v and one for gate|up (same weights, same per-row reduction: bit-identical
//                      to separate launches by construction; FP16-R step 3's launch part)
//       QWEN3_PACK=R   FP16-R step 2, kernel-native tiles: every 2-D weight is re-laid out on upload so that the R rows
//                      of a tile have their 8-value chunks adjacent (R = 1, 2, 4; 1 = the file's row-major layout run
//                      by the new tile kernels). Same values, same canonical reduction order: bit-identical logits.
//                      The tied embedding is packed too (k_embed_pk reads it). Prints an FNV-1a hash of the packed
//                      bytes (reproducibility). 0 (default) = the stage 1 kernels.
//       QWEN3_UNROLL=U chunks whose loads a lane issues before its FMAs in the tile kernels (1 or 4; default 1)
//       QWEN3_PF=CH    batched prefill: prompt tokens 0 .. n-2 in passes of up to CH tokens (GEMM over CH columns, causal
//                      attention per token), then the last prompt token through the per-token path. Every value equals
//                      the token-by-token path bit for bit (same per-(row, token) reduction order), so ids and logits
//                      must not change. 0 (default) = token by token. Needs the row-major layout (QWEN3_PACK 0 or 1).
//       QWEN3_PFK=k   prefill GEMM schedule: 0 k_gemm_bf16 (default), 1 w4, 2 w4pf, 3 w8, 4 w8pf (warps per block,
//                      double-buffered prefetch). Same per-(row, token) reduction order in all: bit-identical.
//                      5 = k_gemm_simt, a conventional SIMT SGEMM (sequential k per output): NOT bit-identical to
//                      token by token; a separate operating point, judged against the fp32 reference.
//       QWEN3_ROPE=m   1: the 64 unique cos/sin of a block computed once and shared (k_qk_rope_r1*); 2: computed once per
//                      position per token/pass into a table read by every head of every layer (k_rope_tab +
//                      k_qk_rope_r2*). Same expressions: bit-identical. Eliminates trig maths. 0 (default) = as before.
//       QWEN3_GUFUSE=1 gate/up GEMV/GEMM writes silu(gate) * up directly (k_gemv_gu_bf16 with QWEN3_FUSE=1,
//                      k_gemm_gu_bf16 with QWEN3_PFK 0): no [gate | up] intermediate, no swiglu launch. Bit-identical.
//       QWEN3_HASH=1   run token by token and print an FNV-1a hash of every token's full logits (bit-identity checks
//                      between FP16-R layouts; slower)
// Prints generated ids, token-by-token prompt and decode tok/s, weight bytes read per token.
#include "../../llmasm/pascal/nvp.h"
#include <math.h>

#include "../../llmasm/pascal/gguf_min.h"
static struct { u32 n_layer, dim, ffn, n_head, n_kv, head_dim, vocab; float eps, theta; } C;
static void qwen3_open(const char *path) {
    gguf_open(path);
    if (!kv_str_eq("general.architecture", "qwen3")) DIE("not a qwen3 GGUF");
    C.n_layer = kv_num("qwen3.block_count", 0); C.dim = kv_num("qwen3.embedding_length", 0); C.ffn = kv_num("qwen3.feed_forward_length", 0);
    C.n_head = kv_num("qwen3.attention.head_count", 0); C.n_kv = kv_num("qwen3.attention.head_count_kv", 0);
    C.head_dim = kv_num("qwen3.attention.key_length", 0); C.theta = kv_num("qwen3.rope.freq_base", 1e6);
    C.eps = kv_num("qwen3.attention.layer_norm_rms_epsilon", 1e-6);
    if (!C.n_layer || !C.dim || !C.ffn || !C.n_head || !C.n_kv || C.n_head % C.n_kv) DIE("qwen3 GGUF: missing or bad hyperparameters");
    if (!C.head_dim) C.head_dim = C.dim / C.n_head;
}

static module_t M; static qpool_t QP; static pb_t PB; static u32 *PBMEM; static volatile u32 *SEM; static u64 SEM_VA; static u32 SEQ;
static u32 QP_FLOOR;   // QMDs below this belong to the token pushbuffer: scratch launches never reuse them
static u8 *STG; static u64 STG_VA; static const u64 STG_SIZE = 4u << 20;
static void run_now(u32 start) {
    pb_sem_release(&PB, SEM_VA, ++SEQ);
    nvp_submit(&PB, start, PB.n);
    nvp_wait(SEM, SEQ, 5.0, "upload");
    PB.n = 0;
}
static void copy_to_gpu(u64 dst, const void *src, u64 n) {   // n multiple of 16
    kern_t *kc = mod_get(&M, "k_copy");
    for (u64 o = 0; o < n; o += STG_SIZE) {
        u64 c = n - o < STG_SIZE ? n - o : STG_SIZE;
        memcpy(STG, (const u8 *)src + o, c); wmb();
        params_t p = {0}; P_u64(&p, STG_VA); P_u64(&p, dst + o); P_u64(&p, (c + 15) / 16);
        if (QP.used + 768 > QP.cap) QP.used = QP_FLOOR;
        nvp_launch(&PB, &QP, &M, kc, 128, 1, 256, 0, p.b, p.n);
        run_now(0);
    }
}
static void gpu_read(void *dst, u64 src, u64 n) {
    for (u64 o = 0; o < n; o += STG_SIZE) {
        u64 c = n - o < STG_SIZE ? n - o : STG_SIZE, c16 = (c + 15) & ~15ull;
        params_t cp = {0}; P_u64(&cp, src + o); P_u64(&cp, STG_VA); P_u64(&cp, c16 / 16);
        if (QP.used + 768 > QP.cap) QP.used = QP_FLOOR;
        nvp_launch(&PB, &QP, &M, mod_get(&M, "k_copy"), 64, 1, 256, 0, cp.b, cp.n); run_now(0);
        memcpy((u8 *)dst + o, STG, c);
    }
}
static u64 WBYTES;   // weight bytes one token reads (decode)
// BF16 tensor (rows x K, row-major as in the GGUF) -> dst + row0 * K * 2, bytes unchanged
static int PACK;            // FP16-R tile height R (0/1 = row-major)
static u64 PACK_FNV = 0xcbf29ce484222325ull;
static void upload_bf16(gt_t *t, u64 dst, u64 row0) {
    if (!t) DIE("missing tensor");
    if (t->type != 30) DIE("%s: type %u, expected BF16 (30)", t->name, t->type);
    u64 K = t->ne[0], rows = t->ne[1], n = K * rows * 2;
    const u8 *src = G + G_data + t->off;
    if (PACK <= 1) { copy_to_gpu(dst + row0 * K * 2, src, (n + 15) & ~15ull); return; }
    u64 R = PACK, NC = K / 8;
    if (rows % R || row0 % R || K % 8) DIE("%s: rows %llu / row0 %llu not a multiple of R %llu", t->name, (unsigned long long)rows, (unsigned long long)row0, (unsigned long long)R);
    u8 *pk = malloc(n);
    for (u64 r = 0; r < rows; r++)   // (row r, chunk c) -> ((t * NC + c) * R + r % R) * 16 bytes
        for (u64 c = 0; c < NC; c++) memcpy(pk + (((r / R) * NC + c) * R + r % R) * 16, src + (r * K + c * 8) * 2, 16);
    for (u64 i = 0; i < n; i++) PACK_FNV = (PACK_FNV ^ pk[i]) * 0x100000001b3ull;
    copy_to_gpu(dst + row0 * K * 2, pk, n);
    free(pk);
}
static u64 upload_f32(gt_t *t) {
    if (!t) DIE("missing tensor");
    if (t->type != 0) DIE("%s: expected F32", t->name);
    u64 n = t->ne[0] * 4, dst = nvp_vram((n + 4095) & ~4095ull);
    u8 *tmp = calloc(1, (n + 15) & ~15ull); memcpy(tmp, G + G_data + t->off, n);
    copy_to_gpu(dst, tmp, (n + 15) & ~15ull); free(tmp);
    return dst;
}
static u64 alloc_w(u64 rows, u64 K) { return nvp_vram((rows * K * 2 + 0x1fffff) & ~0x1fffffull); }

struct State { u32 token, pos, n_prompt, n_stop; unsigned long long best; u32 prompt[4096]; u32 out[4096]; };

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: %s model-bf16.gguf bf16_kernels.cubin tok,tok,... [n_gen] [max_ctx]\n", argv[0]); return 2; }
    int n_gen = argc > 4 ? atoi(argv[4]) : 128, max_ctx = argc > 5 ? atoi(argv[5]) : 2048;
    int fuse = getenv("QWEN3_FUSE") && atoi(getenv("QWEN3_FUSE")), hash = getenv("QWEN3_HASH") && atoi(getenv("QWEN3_HASH"));
    int tiles = getenv("QWEN3_PACK") && atoi(getenv("QWEN3_PACK")) > 0, unroll = getenv("QWEN3_UNROLL") ? atoi(getenv("QWEN3_UNROLL")) : 1;
    PACK = tiles ? atoi(getenv("QWEN3_PACK")) : 0;
    if (tiles && PACK != 1 && PACK != 2 && PACK != 4) DIE("QWEN3_PACK %d: 1, 2 or 4", PACK);
    if (unroll != 1 && unroll != 4) DIE("QWEN3_UNROLL %d: 1 or 4", unroll);
    int CH = getenv("QWEN3_PF") ? atoi(getenv("QWEN3_PF")) : 0;
    int ropem = getenv("QWEN3_ROPE") ? atoi(getenv("QWEN3_ROPE")) : 0, gufuse = getenv("QWEN3_GUFUSE") && atoi(getenv("QWEN3_GUFUSE"));
    if (ropem < 0 || ropem > 2) DIE("QWEN3_ROPE %d: 0, 1 or 2", ropem);
    if (CH < 0 || CH > 512) DIE("QWEN3_PF %d: 0 .. 512", CH);
    if (CH && PACK > 1) DIE("QWEN3_PF needs the row-major layout (QWEN3_PACK 0 or 1)");
    qwen3_open(argv[1]);
    printf("[qwen3bf16] %u layers, dim %u, ffn %u, heads %u/%u x %u, theta %.0f, eps %g; fuse %d\n", C.n_layer, C.dim, C.ffn, C.n_head, C.n_kv, C.head_dim, C.theta, C.eps, fuse);
    if (ropem || gufuse) printf("[qwen3bf16] reuse: rope %d, gate/up+swiglu epilogue %d\n", ropem, gufuse);
    if (!tiles) printf("[qwen3bf16] layout: stage 1 kernels (row-major)\n");
    else printf("[qwen3bf16] layout: FP16-R tiles R=%d, unroll %d\n", PACK, unroll);
    if (C.head_dim != 128) DIE("head_dim %u: kernels assume 128", C.head_dim);
    if (C.dim % 256 || C.ffn % 256 || (C.n_head * C.head_dim) % 256) DIE("K must be a multiple of 256 (canonical reduction)");
    if (max_ctx * 4 > 48 * 1024) DIE("max_ctx %d: k_attn keeps the scores in shared memory (<= 12288)", max_ctx);
    gt_t *emb = gt("token_embd.weight", 0); if (!emb) DIE("missing token_embd.weight"); C.vocab = emb->ne[1];

    nvp_init(0);
    mod_load(&M, argv[2], nvp_vram_mapped);
    u64 lmem = nvp_vram(NVP_LMEM_BYTES);
    PBMEM = nvp_vram_mapped(2u << 20); pb_init(&PB, PBMEM, (u64)(uintptr_t)PBMEM, (2u << 20) / 4);
    QP.mem = nvp_vram_mapped(4u << 20); QP.va = (u64)(uintptr_t)QP.mem; QP.cap = 4u << 20; QP.used = 0;
    SEM = nvp_sys(4096); SEM_VA = (u64)(uintptr_t)SEM; *SEM = 0;
    STG = nvp_vram_mapped(STG_SIZE); STG_VA = (u64)(uintptr_t)STG;
    nvp_compute_init(&PB, lmem, NVP_LMEM_BYTES, M.code_va);
    run_now(0);

    // ---- weights (BF16 bytes as in the file; q|k|v and gate|up rows adjacent, one allocation each) ----
    // upload timing split: page the weight bytes in first (file read, or page cache when warm), then the GPU copy
    double tr0 = now_s(); { volatile u8 sink = 0; for (u64 o = G_data; o < G_size; o += 4096) sink ^= G[o]; (void)sink; }
    double t_read = now_s() - tr0;
    double t0 = now_s();
    u32 D = C.dim, F = C.ffn, H = C.n_head, KV = C.n_kv, HD = C.head_dim, L = C.n_layer, V = C.vocab;
    u32 QKV = (H + 2 * KV) * HD;
    gt_t *outw = gt("output.weight", 0);
    int pk_save = PACK; if (outw) PACK = 0;   // an own output.weight: the embedding stays row-major for k_embed_bf16
    u64 E = alloc_w(V, D); upload_bf16(emb, E, 0); PACK = pk_save;
    u64 OUT = E;
    if (outw) { OUT = alloc_w(V, D); upload_bf16(outw, OUT, 0); }
    printf("[qwen3bf16] output head: %s\n", outw ? "own output.weight" : "tied to token_embd (one copy)");
    u64 out_norm = upload_f32(gt("output_norm.weight", 0));
    u64 *Wqkv = calloc(L, 8), *Wo = calloc(L, 8), *Wgu = calloc(L, 8), *Wd = calloc(L, 8), *an = calloc(L, 8), *fn = calloc(L, 8), *qn = calloc(L, 8), *kn = calloc(L, 8);
    for (u32 l = 0; l < L; l++) {
        Wqkv[l] = alloc_w(QKV, D);
        upload_bf16(gt("blk.%d.attn_q.weight", l), Wqkv[l], 0);
        upload_bf16(gt("blk.%d.attn_k.weight", l), Wqkv[l], H * HD);
        upload_bf16(gt("blk.%d.attn_v.weight", l), Wqkv[l], (H + KV) * HD);
        Wo[l] = alloc_w(D, H * HD); upload_bf16(gt("blk.%d.attn_output.weight", l), Wo[l], 0);
        Wgu[l] = alloc_w(2 * F, D);
        upload_bf16(gt("blk.%d.ffn_gate.weight", l), Wgu[l], 0);
        upload_bf16(gt("blk.%d.ffn_up.weight", l), Wgu[l], F);
        Wd[l] = alloc_w(D, F); upload_bf16(gt("blk.%d.ffn_down.weight", l), Wd[l], 0);
        an[l] = upload_f32(gt("blk.%d.attn_norm.weight", l)); fn[l] = upload_f32(gt("blk.%d.ffn_norm.weight", l));
        qn[l] = upload_f32(gt("blk.%d.attn_q_norm.weight", l)); kn[l] = upload_f32(gt("blk.%d.attn_k_norm.weight", l));
    }
    WBYTES = (u64)L * 2 * ((u64)QKV * D + (u64)D * H * HD + 2ull * F * D + (u64)D * F) + (u64)V * D * 2;
    printf("[qwen3bf16] weights uploaded in %.1f s; %.3f GB read per decoded token\n", t_read + now_s() - t0, WBYTES / 1e9);
    printf("[qwen3bf16] upload split: file read / page-in %.1f s (%.2f GB, %.0f MB/s), host->GPU copy %.1f s (%.0f MB/s)\n", t_read,
           (G_size - G_data) / 1e9, (G_size - G_data) / 1e6 / (t_read > 1e-3 ? t_read : 1e-3), now_s() - t0, (G_size - G_data) / 1e6 / (now_s() - t0));
    if (PACK > 1) printf("[qwen3bf16] packed layout hash (FNV-1a over packed bytes, upload order): %016llx\n", (unsigned long long)PACK_FNV);

    // ---- QWEN3_NSEQ / several prompts separated by ';': multi-sequence lockstep decode (register item A) ----
    // N independent sequences advance one position per step; every weight matrix is read once per step for all N
    // (k_gemv_ms<N,R>), everything else runs per sequence (blockIdx.y). Each sequence's ids and logits must equal its
    // solo run bit for bit (QWEN3_HASH=1 prints one hash per sequence over the same positions as a solo hash run).
    {
        int nseq_env = getenv("QWEN3_NSEQ") ? atoi(getenv("QWEN3_NSEQ")) : 0, nsep = 0;
        for (char *c = argv[3]; *c; c++) nsep += *c == ';';
        int N = nsep ? nsep + 1 : nseq_env;
        if (N) {
            int R = getenv("QWEN3_MSR") ? atoi(getenv("QWEN3_MSR")) : 1;
            if (N != 1 && N != 2 && N != 4 && N != 8) DIE("multi-sequence: N %d must be 1, 2, 4 or 8", N);
            if (R != 1 && R != 2 && R != 4) DIE("QWEN3_MSR %d: 1, 2 or 4", R);
            if (N == 8 && R == 4) DIE("N 8 with QWEN3_MSR 4 is not built (register pressure)");
            if (PACK > 1 || CH || gufuse || ropem) DIE("multi-sequence decode: row-major layout, token-by-token prompt, no reuse toggles");
            if (nseq_env && nsep && nseq_env != N) DIE("QWEN3_NSEQ %d but %d prompts", nseq_env, N);
            u32 sts = (sizeof(struct State) + 255) & ~255u, HS = 4096;
            struct State *ss = calloc(N, sts);
            u32 npv[8], P0 = 0, S = 0;
            char *dup = strdup(argv[3]), *save = NULL, *tokp = strtok_r(dup, ";", &save);
            for (int s = 0; s < N; s++) {
                if (!tokp) DIE("multi-sequence: missing prompt %d", s);
                struct State *st_ = (struct State *)((u8 *)ss + (u64)s * sts);
                u32 np_ = 0; for (char *c = tokp; *c; ) { st_->prompt[np_++] = strtoul(c, &c, 10); if (*c == ',') c++; }
                if (!np_) DIE("empty prompt %d", s);
                st_->token = st_->prompt[0]; st_->pos = 0; st_->n_prompt = np_; st_->best = 0; npv[s] = np_;
                if (np_ - 1 > P0) P0 = np_ - 1;
                if (np_ + n_gen > S) S = np_ + n_gen;   // as the solo run: np + n_gen steps
                if (nsep) tokp = strtok_r(NULL, ";", &save);
            }
            if (S + 1 > (u32)max_ctx || S + 1 > 4096) DIE("multi-sequence: %u steps need max_ctx > %u", S, S);
            u64 st0 = nvp_vram(((u64)N * sts + 0xfff) & ~0xfffull);
            copy_to_gpu(st0, ss, ((u64)N * sts + 15) & ~15ull);
            u32 *hout = nvp_sys(((u64)N * HS * 4 + 0xfff) & ~0xfffull); u64 hout_va = (u64)(uintptr_t)hout;
#define MSBUF(n) nvp_vram(((u64)N * (n) * 4 + 0xffff) & ~0xffffull)
            u64 mx = MSBUF(D), mh = MSBUF(D), mqkv = MSBUF(QKV), mq = MSBUF(H * HD), matt = MSBUF(H * HD), mgu = MSBUF(2 * F), mact = MSBUF(F), mlog = MSBUF(V);
            u64 kvl = (u64)max_ctx * KV * HD * 4, cs = kvl * L;   // bytes per sequence of K (and of V)
            u64 kc = nvp_vram((N * cs + 0x1fffff) & ~0x1fffffull), vc = nvp_vram((N * cs + 0x1fffff) & ~0x1fffffull);
            printf("[qwen3bf16] multi-sequence setup: N %d, R %d, %u steps (prompts", N, R, S);
            for (int s = 0; s < N; s++) printf(" %u", npv[s]);
            printf(", gen %d); K/V fp32 %.2f GB\n", n_gen, 2.0 * N * cs / 1e9);
            char gk[40], gka[40], lk[40];
            snprintf(gk, sizeof gk, "k_gemv_ms%dr%d", N, R); snprintf(gka, sizeof gka, "k_gemv_add_ms%dr%d", N, R); snprintf(lk, sizeof lk, "k_lmhead_ms%dr%d", N, R);
            kern_t *kg = mod_get(&M, gk), *kga = mod_get(&M, gka), *kl = mod_get(&M, lk);
            u32 tok_start = 4096; PB.n = tok_start; params_t p; int nl = 0;
#define LM(k, gx, gy, bx, sh) do { nvp_launch(&PB, &QP, &M, mod_get(&M, k), gx, gy, bx, sh, p.b, p.n); nl++; } while (0)
#define GMS(k, W, X, Y, rows, K) do { p = (params_t){0}; P_u64(&p, W); P_u64(&p, X); P_u64(&p, Y); P_u32(&p, rows); P_u32(&p, K); \
                nvp_launch(&PB, &QP, &M, k, (rows) / (4 * R), 1, 128, 0, p.b, p.n); nl++; } while (0)
#define RMS(X, W, Y) do { p = (params_t){0}; P_u64(&p, X); P_u64(&p, W); P_u64(&p, Y); P_u32(&p, D); P_f32(&p, C.eps); LM("k_rmsnorm_s", 1, N, 1024, 0); } while (0)
            p = (params_t){0}; P_u64(&p, st0); P_u64(&p, E); P_u64(&p, mx); P_u32(&p, D); P_u32(&p, sts); LM("k_embed_bf16_s", 1, N, 256, 0);
            for (u32 l = 0; l < L; l++) {
                u64 kcl = kc + l * kvl, vcl = vc + l * kvl;
                RMS(mx, an[l], mh);
                GMS(kg, Wqkv[l], mh, mqkv, QKV, D);
                p = (params_t){0}; P_u64(&p, st0); P_u64(&p, mqkv); P_u64(&p, qn[l]); P_u64(&p, kn[l]); P_u64(&p, mq); P_u64(&p, kcl); P_u64(&p, vcl);
                P_u32(&p, H); P_u32(&p, KV); P_f32(&p, C.eps); P_f32(&p, C.theta); P_u32(&p, sts); P_u64(&p, cs / 4); LM("k_qk_rope_s", H + KV, N, 128, 0);
                p = (params_t){0}; P_u64(&p, st0); P_u64(&p, mq); P_u64(&p, kcl); P_u64(&p, vcl); P_u64(&p, matt); P_u32(&p, H); P_u32(&p, KV); P_u32(&p, max_ctx);
                P_u32(&p, sts); P_u64(&p, cs / 4); LM("k_attn_s", H, N, 128, max_ctx * 4);
                GMS(kga, Wo[l], matt, mx, D, H * HD);
                RMS(mx, fn[l], mh);
                GMS(kg, Wgu[l], mh, mgu, 2 * F, D);
                p = (params_t){0}; P_u64(&p, mgu); P_u64(&p, mact); P_u32(&p, F); LM("k_swiglu_s", (F + 255) / 256, N, 256, 0);
                GMS(kga, Wd[l], mact, mx, D, F);
            }
            RMS(mx, out_norm, mh);
            p = (params_t){0}; P_u64(&p, OUT); P_u64(&p, mh); P_u64(&p, st0); P_u64(&p, hash ? mlog : 0); P_u32(&p, V); P_u32(&p, D); P_u32(&p, sts); P_u32(&p, V);
            nvp_launch(&PB, &QP, &M, kl, V / (4 * R), 1, 128, 0, p.b, p.n); nl++;
            p = (params_t){0}; P_u64(&p, st0); P_u64(&p, hout_va); P_u32(&p, sts); P_u32(&p, HS); LM("k_finalize_s", 1, N, 32, 0);
            u32 tok_end = PB.n, sem_start = PB.n;
            for (u32 i = 1; i <= S; i++) pb_sem_release(&PB, SEM_VA, SEQ + i);
            u32 sem_len = (PB.n - sem_start) / S;
            wmb(); QP_FLOOR = QP.used;
            printf("[qwen3bf16] multi-sequence step: %d launches (%s, %s), weights read once per step for %d sequences\n", nl, gk, lk, N);
            u32 base = SEQ;
            if (hash) {
                u64 hv[8]; float *lg = malloc((u64)N * V * 4);
                for (int s = 0; s < N; s++) hv[s] = 0xcbf29ce484222325ull;
                for (u32 i = 0; i < S; i++) {
                    nvp_submit(&PB, tok_start, tok_end);
                    PB.n = 0; run_now(0);   // as the solo hash path: a fresh semaphore after the step, then wait
                    gpu_read(lg, mlog, (u64)N * V * 4);
                    for (int s = 0; s < N; s++) if (i >= npv[s] - 1 && i < npv[s] + n_gen) {   // the solo hash: positions np-1 .. np-1+n_gen
                        const u8 *b = (const u8 *)(lg + (u64)s * V); for (u64 j = 0; j < (u64)V * 4; j++) { hv[s] ^= b[j]; hv[s] *= 0x100000001b3ull; } }
                }
                for (int s = 0; s < N; s++) printf("[qwen3bf16] seq %d logits hash (positions %u..%u): %016llx\n", s, npv[s] - 1, npv[s] - 1 + n_gen, (unsigned long long)hv[s]);
            } else {
                double t0_ = now_s();
                for (u32 i = 0; i < S; i++) { nvp_submit(&PB, tok_start, tok_end); nvp_submit(&PB, sem_start + i * sem_len, sem_start + (i + 1) * sem_len); }
                nvp_wait(SEM, base + P0, 900.0, "ms prompt"); double t1_ = now_s();
                nvp_wait(SEM, base + S, 900.0, "ms decode"); double t2_ = now_s();
                u32 dsteps = S - P0;
                printf("[qwen3bf16] multi-sequence prompt phase: %u steps %.2f ms\n", P0, (t1_ - t0_) * 1e3);
                printf("[qwen3bf16] multi-sequence decode: %u steps x %d sequences in %.2f ms: %.2f ms/step, %.2f tok/s per sequence, %.2f tok/s aggregate, %.1f GB/s of weights\n",
                       dsteps, N, (t2_ - t1_) * 1e3, (t2_ - t1_) * 1e3 / dsteps, dsteps / (t2_ - t1_), N * dsteps / (t2_ - t1_), WBYTES * dsteps / (t2_ - t1_) / 1e9);
            }
            for (int s = 0; s < N; s++) {
                printf("[qwen3bf16] seq %d generated:", s);
                for (u32 i = npv[s] - 1; i < npv[s] - 1 + n_gen; i++) printf("%s%u", i == npv[s] - 1 ? " " : ",", hout[(u64)s * HS + i]);
                printf("\n");
            }
            return 0;
        }
    }
    // ---- activations, K/V (fp32), state ----
    u64 x = nvp_vram(1 << 20), h = nvp_vram(1 << 20), qkv = nvp_vram(1 << 20), q = nvp_vram(1 << 20), att = nvp_vram(1 << 20),
        gu = nvp_vram(1 << 20), act = nvp_vram(1 << 20), logits = nvp_vram(((u64)V * 4 + 0xfff) & ~0xfffull);
    u64 bx = 0, bh = 0, bqkv = 0, bq = 0, batt = 0, bgu = 0, bact = 0;   // prefill activations, [CH][n]
    if (CH) {
#define PFBUF(n) nvp_vram(((u64)CH * (n) * 4 + 0xffff) & ~0xffffull)
        bx = PFBUF(D); bh = PFBUF(D); bqkv = PFBUF(QKV); bq = PFBUF(H * HD); batt = PFBUF(H * HD); bgu = PFBUF(2 * F); bact = PFBUF(F);
    }
    u64 ropetab = nvp_vram(512ull * 128 * 4);   // QWEN3_ROPE=2: [token of the pass][cos 64 | sin 64]
    u64 kvl = (u64)max_ctx * KV * HD * 4;
    u64 kc = nvp_vram(((kvl * L) + 0x1fffff) & ~0x1fffffull), vc = nvp_vram(((kvl * L) + 0x1fffff) & ~0x1fffffull);
    printf("[qwen3bf16] K/V fp32: %.2f GB for %d positions\n", 2.0 * kvl * L / 1e9, max_ctx);
    struct State *st = calloc(1, sizeof(struct State) + 16);
    u64 st_va = nvp_vram((sizeof(struct State) + 0xfff) & ~0xfffull);
    u32 *host_out = nvp_sys(4u << 14); u64 host_out_va = (u64)(uintptr_t)host_out;

    u32 np = 0;
    for (char *s = argv[3]; *s; ) { st->prompt[np++] = strtoul(s, &s, 10); if (*s == ',') s++; }
    if (np == 0 || np + n_gen > (u32)max_ctx || np + n_gen > 4096) DIE("bad prompt/ctx sizes");
    st->token = st->prompt[0]; st->pos = 0; st->n_prompt = np; st->best = 0;
    copy_to_gpu(st_va, st, (sizeof(struct State) + 15) & ~15ull);

    // ---- the static per-token pushbuffer ----
    kern_t *k_embed = mod_get(&M, "k_embed_bf16"), *k_rms = mod_get(&M, "k_rmsnorm"), *k_gemv = mod_get(&M, "k_gemv_bf16"),
           *k_gemv_add = mod_get(&M, "k_gemv_bf16_add"), *k_rope = mod_get(&M, "k_qk_rope"), *k_attn = mod_get(&M, "k_attn"),
           *k_swiglu = mod_get(&M, "k_swiglu"), *k_lm = mod_get(&M, "k_lmhead_argmax_bf16"), *k_fin = mod_get(&M, "k_finalize");
    int rpb = 4;   // rows per block of 128
    if (tiles) {
        char nm[64]; int R = PACK;
        snprintf(nm, sizeof nm, "k_gemv_r%du%d", R, unroll); k_gemv = mod_get(&M, nm);
        snprintf(nm, sizeof nm, "k_gemv_add_r%du%d", R, unroll); k_gemv_add = mod_get(&M, nm);
        snprintf(nm, sizeof nm, "k_lmhead_r%du%d", R, unroll); k_lm = mod_get(&M, nm);
        rpb = 4 * R;
    }
    int embed_pk = PACK > 1 && OUT == E;
    u32 tok_start = 4096; PB.n = tok_start;
    params_t p; int launches = 0;
#define L_(k, gx, bx, sh) do { nvp_launch(&PB, &QP, &M, k, gx, 1, bx, sh, p.b, p.n); launches++; } while (0)
#define GEMV(k, W, X, Y, rows, K) do { p = (params_t){0}; P_u64(&p, W); P_u64(&p, X); P_u64(&p, Y); P_u32(&p, rows); P_u32(&p, K); L_(k, ((rows) + rpb - 1) / rpb, 128, 0); } while (0)
    p = (params_t){0}; P_u64(&p, st_va); P_u64(&p, E); P_u64(&p, x); P_u32(&p, D);
    if (embed_pk) { P_u32(&p, PACK); L_(mod_get(&M, "k_embed_pk"), 1, 256, 0); } else L_(k_embed, 1, 256, 0);
    if (ropem == 2) { p = (params_t){0}; P_u64(&p, st_va); P_u64(&p, ropetab); P_f32(&p, C.theta); L_(mod_get(&M, "k_rope_tab"), 1, 64, 0); }
    for (u32 l = 0; l < L; l++) {
        u64 kcl = kc + l * kvl, vcl = vc + l * kvl;
        p = (params_t){0}; P_u64(&p, x); P_u64(&p, an[l]); P_u64(&p, h); P_u32(&p, D); P_f32(&p, C.eps); L_(k_rms, 1, 1024, 0);
        if (fuse) GEMV(k_gemv, Wqkv[l], h, qkv, QKV, D);
        else {   // plain: q, k, v as three matrices (same rows, same per-row order -> same values)
            GEMV(k_gemv, Wqkv[l], h, qkv, H * HD, D);
            GEMV(k_gemv, Wqkv[l] + (u64)H * HD * D * 2, h, qkv + (u64)H * HD * 4, KV * HD, D);
            GEMV(k_gemv, Wqkv[l] + (u64)(H + KV) * HD * D * 2, h, qkv + (u64)(H + KV) * HD * 4, KV * HD, D);
        }
        p = (params_t){0}; P_u64(&p, st_va); P_u64(&p, qkv); P_u64(&p, qn[l]); P_u64(&p, kn[l]); P_u64(&p, q); P_u64(&p, kcl); P_u64(&p, vcl);
        P_u32(&p, H); P_u32(&p, KV); P_f32(&p, C.eps); P_f32(&p, C.theta);
        if (ropem == 2) P_u64(&p, ropetab);
        L_(ropem == 1 ? mod_get(&M, "k_qk_rope_r1") : ropem == 2 ? mod_get(&M, "k_qk_rope_r2") : k_rope, H + KV, 128, 0);
        p = (params_t){0}; P_u64(&p, st_va); P_u64(&p, q); P_u64(&p, kcl); P_u64(&p, vcl); P_u64(&p, att); P_u32(&p, H); P_u32(&p, KV); P_u32(&p, max_ctx);
        L_(k_attn, H, 128, max_ctx * 4);
        GEMV(k_gemv_add, Wo[l], att, x, D, H * HD);
        p = (params_t){0}; P_u64(&p, x); P_u64(&p, fn[l]); P_u64(&p, h); P_u32(&p, D); P_f32(&p, C.eps); L_(k_rms, 1, 1024, 0);
        if (gufuse && fuse && !tiles) {   // gate/up + SwiGLU epilogue: act directly
            p = (params_t){0}; P_u64(&p, Wgu[l]); P_u64(&p, h); P_u64(&p, act); P_u32(&p, F); P_u32(&p, D); L_(mod_get(&M, "k_gemv_gu_bf16"), (F + 3) / 4, 128, 0);
        } else {
            if (fuse) GEMV(k_gemv, Wgu[l], h, gu, 2 * F, D);
            else { GEMV(k_gemv, Wgu[l], h, gu, F, D); GEMV(k_gemv, Wgu[l] + (u64)F * D * 2, h, gu + (u64)F * 4, F, D); }
            p = (params_t){0}; P_u64(&p, gu); P_u64(&p, act); P_u32(&p, F); L_(k_swiglu, (F + 255) / 256, 256, 0);
        }
        GEMV(k_gemv_add, Wd[l], act, x, D, F);
    }
    p = (params_t){0}; P_u64(&p, x); P_u64(&p, out_norm); P_u64(&p, h); P_u32(&p, D); P_f32(&p, C.eps); L_(k_rms, 1, 1024, 0);
    p = (params_t){0}; P_u64(&p, OUT); P_u64(&p, h); P_u64(&p, st_va); P_u64(&p, hash ? logits : 0); P_u32(&p, V); P_u32(&p, D);
    L_(k_lm, (V + rpb - 1) / rpb, 128, 0);
    p = (params_t){0}; P_u64(&p, st_va); P_u64(&p, host_out_va); L_(k_fin, 1, 32, 0);
    u32 tok_end = PB.n;
    // ---- batched prefill passes: a full pass of CH tokens and the remainder (positions come from st->pos) ----
    u32 npf = np - 1, pf_seg[2][2] = {{0, 0}, {0, 0}}, n_full = CH ? npf / CH : 0, rem = CH ? npf % CH : 0;
    kern_t *k_embb = mod_get(&M, "k_embed_b"), *k_rmsb = mod_get(&M, "k_rmsnorm_b"), *k_gemm = mod_get(&M, "k_gemm_bf16"),
           *k_gemma = mod_get(&M, "k_gemm_bf16_add"), *k_ropeb = mod_get(&M, "k_qk_rope_b"), *k_attnb = mod_get(&M, "k_attn_b"),
           *k_swib = mod_get(&M, "k_swiglu_b"), *k_adv = mod_get(&M, "k_advance");
    int pfk = getenv("QWEN3_PFK") ? atoi(getenv("QWEN3_PFK")) : 0, gw = 4;   // gw: warps per GEMM block
    int g_rows = 16, g_tok = 16, g_thr = 128;                                  // rows / tokens per block, threads
    if (pfk < 0 || pfk > 5) DIE("QWEN3_PFK %d: 0 .. 5", pfk);
    // QWEN3_ATTQ=Q (1/2/4/8): query-tiled GQA prefill attention k_attn_qt{Q} (one CTA = KV head x 2 query heads x Q
    // tokens; bit-identical per (head, query) to k_attn_b). Scores in shared memory when 2Q x max_ctx floats fit
    // (QWEN3_ATTQS=g forces the global scratch [CH][H][max_ctx]).
    int attq = getenv("QWEN3_ATTQ") ? atoi(getenv("QWEN3_ATTQ")) : 0, attg = 0; u64 ascr = 0; kern_t *k_aq = 0;
    if (attq) {
        if (attq != 1 && attq != 2 && attq != 4 && attq != 8) DIE("QWEN3_ATTQ %d: 1, 2, 4 or 8", attq);
        if (H != 2 * KV) DIE("QWEN3_ATTQ needs 2 query heads per KV head");
        attg = (getenv("QWEN3_ATTQS") && getenv("QWEN3_ATTQS")[0] == 'g') || 2u * attq * max_ctx * 4 + 16416 > 48 * 1024;
        char nm[32]; snprintf(nm, sizeof nm, "k_attn_qt%d_%c", attq, attg ? 'g' : 's'); k_aq = mod_get(&M, nm);
        if (attg && CH) ascr = nvp_vram(((u64)CH * H * max_ctx * 4 + 0xffff) & ~0xffffull);
        if (CH) printf("[qwen3bf16] prefill attention %s: %d query tokens x 2 heads per CTA, scores in %s (%.1f MB scratch)\n", nm, attq,
                       attg ? "global scratch" : "shared memory", attg ? (double)CH * H * max_ctx * 4 / 1e6 : 0.0);
    }
#define ATTN_PF(T_) do { p = (params_t){0}; P_u64(&p, st_va); P_u64(&p, bq); P_u64(&p, kcl); P_u64(&p, vcl); P_u64(&p, batt); P_u32(&p, H); P_u32(&p, KV); \
        P_u32(&p, max_ctx); if (attq) { P_u32(&p, T_); P_u64(&p, ascr); LY(k_aq, KV, ((T_) + attq - 1) / attq, 128, attg ? 0 : 2 * attq * max_ctx * 4); } \
        else LY(k_attnb, H, T_, 128, max_ctx * 4); } while (0)
    if (pfk == 5) {   // NOT bit-identical to token by token: a separate operating point
        k_gemm = mod_get(&M, "k_gemm_simt"); k_gemma = mod_get(&M, "k_gemm_add_simt"); g_rows = 128; g_tok = 64; g_thr = 256;
        if (CH) printf("[qwen3bf16] prefill GEMM k_gemm_simt: sequential-k order, NOT bit-identical to token by token (separate operating point)\n");
    } else if (pfk) {
        static const char *nm[] = {"", "w4", "w4pf", "w8", "w8pf"}; char b1[48], b2[48];
        snprintf(b1, sizeof b1, "k_gemm_%s", nm[pfk]); snprintf(b2, sizeof b2, "k_gemm_add_%s", nm[pfk]);
        k_gemm = mod_get(&M, b1); k_gemma = mod_get(&M, b2); gw = pfk >= 3 ? 8 : 4;
        g_rows = 4 * gw; g_thr = 32 * gw;
    }
#define LY(k, gx, gy, bxx, sh) nvp_launch(&PB, &QP, &M, k, gx, gy, bxx, sh, p.b, p.n)
#define GEMM(k, W, X, Y, rows, K, T) do { p = (params_t){0}; P_u64(&p, W); P_u64(&p, X); P_u64(&p, Y); P_u32(&p, rows); P_u32(&p, K); P_u32(&p, T); \
        LY(k, ((rows) + g_rows - 1) / g_rows, ((T) + g_tok - 1) / g_tok, g_thr, 0); } while (0)
    for (int sg = 0; sg < 2 && CH; sg++) {
        u32 T = sg == 0 ? (n_full ? (u32)CH : 0) : rem;
        if (!T) continue;
        pf_seg[sg][0] = PB.n;
        p = (params_t){0}; P_u64(&p, st_va); P_u64(&p, E); P_u64(&p, bx); P_u32(&p, D); LY(k_embb, T, 1, 256, 0);
        if (ropem == 2) { p = (params_t){0}; P_u64(&p, st_va); P_u64(&p, ropetab); P_f32(&p, C.theta); LY(mod_get(&M, "k_rope_tab"), T, 1, 64, 0); }
        for (u32 l = 0; l < L; l++) {
            u64 kcl = kc + l * kvl, vcl = vc + l * kvl;
            p = (params_t){0}; P_u64(&p, bx); P_u64(&p, an[l]); P_u64(&p, bh); P_u32(&p, D); P_f32(&p, C.eps); LY(k_rmsb, T, 1, 1024, 0);
            GEMM(k_gemm, Wqkv[l], bh, bqkv, QKV, D, T);
            p = (params_t){0}; P_u64(&p, st_va); P_u64(&p, bqkv); P_u64(&p, qn[l]); P_u64(&p, kn[l]); P_u64(&p, bq); P_u64(&p, kcl); P_u64(&p, vcl);
            P_u32(&p, H); P_u32(&p, KV); P_f32(&p, C.eps); P_f32(&p, C.theta);
            if (ropem == 2) P_u64(&p, ropetab);
            LY(ropem == 1 ? mod_get(&M, "k_qk_rope_r1_b") : ropem == 2 ? mod_get(&M, "k_qk_rope_r2_b") : k_ropeb, H + KV, T, 128, 0);
            ATTN_PF(T);
            GEMM(k_gemma, Wo[l], batt, bx, D, H * HD, T);
            p = (params_t){0}; P_u64(&p, bx); P_u64(&p, fn[l]); P_u64(&p, bh); P_u32(&p, D); P_f32(&p, C.eps); LY(k_rmsb, T, 1, 1024, 0);
            if (gufuse && pfk == 0) {
                p = (params_t){0}; P_u64(&p, Wgu[l]); P_u64(&p, bh); P_u64(&p, bact); P_u32(&p, F); P_u32(&p, D); P_u32(&p, T);
                LY(mod_get(&M, "k_gemm_gu8_bf16"), (F + 7) / 8, (T + 7) / 8, 128, 0);
            } else {
                GEMM(k_gemm, Wgu[l], bh, bgu, 2 * F, D, T);
                p = (params_t){0}; P_u64(&p, bgu); P_u64(&p, bact); P_u32(&p, F); LY(k_swib, (F + 255) / 256, T, 256, 0);
            }
            GEMM(k_gemma, Wd[l], bact, bx, D, F, T);
        }
        p = (params_t){0}; P_u64(&p, st_va); P_u32(&p, T); LY(k_adv, 1, 1, 32, 0);
        pf_seg[sg][1] = PB.n;
    }
    if (CH) printf("[qwen3bf16] batched prefill: %u of %u prompt tokens in %u pass(es) of %d + %u, last token per-token; GEMM %s\n", npf, np, n_full, CH, rem, k_gemm->name);
    QP_FLOOR = QP.used;
    u32 sem_start = PB.n;
    for (u32 i = 1; i <= np + n_gen; i++) pb_sem_release(&PB, SEM_VA, SEQ + i);
    u32 sem_len = (PB.n - sem_start) / (np + n_gen);
    wmb();
    printf("[qwen3bf16] token pushbuffer: %d launches, %u dwords; QMD pool %u KiB\n", launches, tok_end - tok_start, QP.used >> 10);

    u32 base = SEQ;
    double tp0 = now_s(), tp1, tp2;
    if (hash) {   // token by token; FNV-1a over every generated position's logits
        u64 hv = 0xcbf29ce484222325ull; float *lg = malloc((u64)V * 4);
        u32 i0 = 0;
        if (CH) {
            for (u32 c = 0; c < n_full; c++) nvp_submit(&PB, pf_seg[0][0], pf_seg[0][1]);
            if (rem) nvp_submit(&PB, pf_seg[1][0], pf_seg[1][1]);
            PB.n = 0; pb_sem_release(&PB, SEM_VA, ++SEQ); nvp_submit(&PB, 0, PB.n);   // run_now's 5 s wait is too short for
            nvp_wait(SEM, SEQ, 900.0, "prefill"); PB.n = 0; i0 = npf;                    // a long prompt (2000 tokens ~6 s)
        }
        for (u32 i = i0; i < np + n_gen; i++) {
            nvp_submit(&PB, tok_start, tok_end);
            PB.n = 0; run_now(0);   // a semaphore after the token (GPFIFO order), then wait
            gpu_read(lg, logits, (u64)V * 4);
            if (i >= np - 1) { const u8 *b = (const u8 *)lg; for (u64 j = 0; j < (u64)V * 4; j++) { hv ^= b[j]; hv *= 0x100000001b3ull; } }
        }
        tp1 = tp2 = now_s();
        printf("[qwen3bf16] logits hash (positions %u..%u): %016llx\n", np - 1, np - 2 + n_gen, (unsigned long long)hv);
    } else {
        u32 i0 = 0;
        if (CH) {   // passes, then one semaphore at SEQ + npf (GPFIFO order: all passes done)
            for (u32 c = 0; c < n_full; c++) nvp_submit(&PB, pf_seg[0][0], pf_seg[0][1]);
            if (rem) nvp_submit(&PB, pf_seg[1][0], pf_seg[1][1]);
            if (npf) nvp_submit(&PB, sem_start + (npf - 1) * sem_len, sem_start + npf * sem_len);
            i0 = npf;
        }
        for (u32 i = i0; i < np; i++) { nvp_submit(&PB, tok_start, tok_end); nvp_submit(&PB, sem_start + i * sem_len, sem_start + (i + 1) * sem_len); }
        nvp_wait(SEM, base + np, 900.0, "prefill");
        tp1 = now_s();
        for (u32 i = np; i < np + n_gen; i++) { nvp_submit(&PB, tok_start, tok_end); nvp_submit(&PB, sem_start + i * sem_len, sem_start + (i + 1) * sem_len); }
        nvp_wait(SEM, base + np + n_gen, 120.0, "decode");
        tp2 = now_s();
        printf("[qwen3bf16] prompt %u tokens: %.2f ms (%.1f tok/s, %s)\n", np, (tp1 - tp0) * 1e3, np / (tp1 - tp0), CH ? "batched prefill" : "token by token");
        printf("[qwen3bf16] decode %d tokens: %.2f ms (%.2f tok/s, %.1f us/token, %.1f GB/s of weights)\n", n_gen, (tp2 - tp1) * 1e3, n_gen / (tp2 - tp1),
               (tp2 - tp1) * 1e6 / n_gen, WBYTES * n_gen / (tp2 - tp1) / 1e9);
        // the run released SEQ+1 .. SEQ+np+n_gen from the prebuilt semaphore segment without advancing SEQ: catch up,
        // and start any later scratch pushbuffer (profiles) at 0. Without this a later pb_sem_release(++SEQ) reuses a
        // value the semaphore has already passed, so the wait returns at once (QWEN3_PROF timings were invalid).
        SEQ = base + np + n_gen; PB.n = 0;
    }
    printf("[qwen3bf16] generated:");
    for (u32 i = np - 1; i < np - 1 + n_gen; i++) printf("%s%u", i == np - 1 ? " " : ",", host_out[i]);
    printf("\n");
    // ---- QWEN3_PROF=1 (with QWEN3_PF): per-operation GPU time of one prefill pass, layer 0 shapes, after the run.
    // Each op is launched REP times back to back and timed between semaphores (host wall clock, ~0.05 ms wait
    // granularity). Attention is measured with the pass's queries at the middle of the prompt (average causal
    // length). Outputs are garbage afterwards (state rewritten): profile only.
    if (CH && getenv("QWEN3_PROF") && atoi(getenv("QWEN3_PROF")) && npf) {
        const int REP = 20; u32 T = n_full ? (u32)CH : rem;
        st->pos = np / 2 > T / 2 ? np / 2 - T / 2 : 0; st->best = 0;
        copy_to_gpu(st_va, st, (sizeof(struct State) + 15) & ~15ull);
        u64 kcl = kc, vcl = vc; u32 l = 0;
        const char *nm[] = {"rmsnorm", "gemm qkv", "rope+kv", "attention", "gemm o (+res)", "rmsnorm", "gemm gate|up", "swiglu", "gemm down (+res)"};
        double ms[9], tot = 0; u64 fl[9] = {0, 2ull * QKV * D * T, 0, 0, 2ull * D * H * HD * T, 0, 4ull * F * D * T, 0, 2ull * D * F * T};
        for (int op = 0; op < 9; op++) {
            PB.n = 0;
            for (int r = 0; r < REP; r++) switch (op) {
                case 0: case 5: p = (params_t){0}; P_u64(&p, bx); P_u64(&p, op ? fn[l] : an[l]); P_u64(&p, bh); P_u32(&p, D); P_f32(&p, C.eps); LY(k_rmsb, T, 1, 1024, 0); break;
                case 1: GEMM(k_gemm, Wqkv[l], bh, bqkv, QKV, D, T); break;
                case 2: p = (params_t){0}; P_u64(&p, st_va); P_u64(&p, bqkv); P_u64(&p, qn[l]); P_u64(&p, kn[l]); P_u64(&p, bq); P_u64(&p, kcl); P_u64(&p, vcl);
                        P_u32(&p, H); P_u32(&p, KV); P_f32(&p, C.eps); P_f32(&p, C.theta);
            if (ropem == 2) P_u64(&p, ropetab);
            LY(ropem == 1 ? mod_get(&M, "k_qk_rope_r1_b") : ropem == 2 ? mod_get(&M, "k_qk_rope_r2_b") : k_ropeb, H + KV, T, 128, 0); break;
                case 3: ATTN_PF(T); break;
                case 4: GEMM(k_gemma, Wo[l], batt, bx, D, H * HD, T); break;
                case 6: if (gufuse && pfk == 0) { p = (params_t){0}; P_u64(&p, Wgu[l]); P_u64(&p, bh); P_u64(&p, bact); P_u32(&p, F); P_u32(&p, D); P_u32(&p, T);
                            LY(mod_get(&M, "k_gemm_gu8_bf16"), (F + 7) / 8, (T + 7) / 8, 128, 0); } else GEMM(k_gemm, Wgu[l], bh, bgu, 2 * F, D, T); break;
                case 7: if (!(gufuse && pfk == 0)) { p = (params_t){0}; P_u64(&p, bgu); P_u64(&p, bact); P_u32(&p, F); LY(k_swib, (F + 255) / 256, T, 256, 0); } break;
                case 8: GEMM(k_gemma, Wd[l], bact, bx, D, F, T); break;
            }
            pb_sem_release(&PB, SEM_VA, ++SEQ); double t = now_s(); nvp_submit(&PB, 0, PB.n); nvp_wait(SEM, SEQ, 120.0, "prof");
            ms[op] = (now_s() - t) * 1e3 / REP; tot += ms[op]; PB.n = 0;
        }
        printf("[qwen3bf16] prefill profile: pass of %u tokens (GEMM %s, attention at positions %u..%u), per layer:\n", T, k_gemm->name, st->pos, st->pos + T - 1);
        for (int op = 0; op < 9; op++)
            printf("[qwen3bf16]   %-17s %8.3f ms %5.1f%%%s", nm[op], ms[op], 100 * ms[op] / tot, fl[op] ? "" : "\n"),
            fl[op] ? printf("  %6.0f GFLOP/s\n", fl[op] / (ms[op] * 1e6)) : 0;
        printf("[qwen3bf16]   layer total %.3f ms -> x%u layers = %.1f ms per pass (%.0f tok/s, excl. embed)\n", tot, L, tot * L, T / (tot * L) * 1e3);
        {   // attention reference accounting for this pass (logical, not DRAM): K + V bytes each CTA reads, score traffic
            double kvref = 0, scr = 0; u32 p0 = st->pos;
            if (!attq) { for (u32 y = 0; y < T; y++) kvref += (double)H * (p0 + y + 1) * HD * 4 * 2; }
            else for (u32 y0 = 0; y0 < T; y0 += attq) { u32 ym = y0 + attq < T ? y0 + attq : T; kvref += (double)KV * (p0 + ym) * HD * 4 * 2; }
            if (attq && attg) for (u32 y = 0; y < T; y++) scr += (double)H * (p0 + y + 1) * 4 * 5;
            printf("[qwen3bf16]   attention %s: logical K/V references %.2f GB per layer (%.0f GB/s logical), score scratch %.3f GB\n",
                   attq ? k_aq->name : "k_attn_b", kvref / 1e9, kvref / (ms[3] * 1e6), scr / 1e9);
        }
    }
    // ---- QWEN3_PROF=2: per-operation GPU time of the DECODE chain (layer 0 shapes + head), after the run, plus
    // hardware probes (audit bundle, measurement only: existing kernels, scratch = the K/V cache after the run).
    // Each op is launched REP times back to back between two semaphores; every launch carries WAIT_FOR_IDLE,
    // so the per-op time includes its launch gap exactly as in the token chain. Outputs are garbage afterwards.
    if (getenv("QWEN3_PROF") && atoi(getenv("QWEN3_PROF")) >= 2) {
        const int REP = 30;
#define PROF_BATCH(label, body) do { PB.n = 0; QP.used = QP_FLOOR; body; pb_sem_release(&PB, SEM_VA, ++SEQ); double t_ = now_s(); \
            nvp_submit(&PB, 0, PB.n); nvp_wait(SEM, SEQ, 120.0, label); pms = (now_s() - t_) * 1e3; PB.n = 0; } while (0)
        double pms = 0;
        const char *dnm[] = {"rmsnorm", "gemv qkv", "rope+kv", "attention", "gemv o (+res)", "rmsnorm", "gemv gate|up", "swiglu", "gemv down (+res)", "head norm+lm"};
        double wb[10] = {0, 2.0 * QKV * D, 0, 0, 2.0 * D * H * HD, 0, 4.0 * F * D, 0, 2.0 * D * F, 2.0 * V * D};
        char *posl = getenv("QWEN3_PROF_POS"); char posbuf[64]; snprintf(posbuf, sizeof posbuf, "%s", posl ? posl : "0,511,1999");
        double dms[10] = {0}; u64 kcl = kc, vcl = vc; u32 l = 0; int first = 1;
        printf("[qwen3bf16] decode profile (%s%s%s, REP %d), per op:\n", fuse ? "fused qkv" : "plain qkv", gufuse && fuse && !tiles ? ", gate/up+swiglu fused" : "",
               tiles ? ", packed tiles" : "", REP);
        for (char *sp = strtok(posbuf, ","); sp; sp = strtok(NULL, ",")) {
            u32 pos = strtoul(sp, NULL, 10); if (pos >= (u32)max_ctx) pos = max_ctx - 1;
            st->pos = pos; st->best = 0; copy_to_gpu(st_va, st, (sizeof(struct State) + 15) & ~15ull);
            for (int op = 0; op < 10; op++) {
                if (!first && op != 2 && op != 3) continue;   // only rope + attention depend on the position
                PROF_BATCH("dprof", for (int r = 0; r < REP; r++) switch (op) {
                    case 0: case 5: p = (params_t){0}; P_u64(&p, x); P_u64(&p, op ? fn[l] : an[l]); P_u64(&p, h); P_u32(&p, D); P_f32(&p, C.eps); L_(k_rms, 1, 1024, 0); break;
                    case 1: if (fuse) GEMV(k_gemv, Wqkv[l], h, qkv, QKV, D);
                            else { GEMV(k_gemv, Wqkv[l], h, qkv, H * HD, D); GEMV(k_gemv, Wqkv[l] + (u64)H * HD * D * 2, h, qkv + (u64)H * HD * 4, KV * HD, D);
                                   GEMV(k_gemv, Wqkv[l] + (u64)(H + KV) * HD * D * 2, h, qkv + (u64)(H + KV) * HD * 4, KV * HD, D); } break;
                    case 2: p = (params_t){0}; P_u64(&p, st_va); P_u64(&p, qkv); P_u64(&p, qn[l]); P_u64(&p, kn[l]); P_u64(&p, q); P_u64(&p, kcl); P_u64(&p, vcl);
                            P_u32(&p, H); P_u32(&p, KV); P_f32(&p, C.eps); P_f32(&p, C.theta); if (ropem == 2) P_u64(&p, ropetab);
                            L_(ropem == 1 ? mod_get(&M, "k_qk_rope_r1") : ropem == 2 ? mod_get(&M, "k_qk_rope_r2") : k_rope, H + KV, 128, 0); break;
                    case 3: p = (params_t){0}; P_u64(&p, st_va); P_u64(&p, q); P_u64(&p, kcl); P_u64(&p, vcl); P_u64(&p, att); P_u32(&p, H); P_u32(&p, KV); P_u32(&p, max_ctx);
                            L_(k_attn, H, 128, max_ctx * 4); break;
                    case 4: GEMV(k_gemv_add, Wo[l], att, x, D, H * HD); break;
                    case 6: if (gufuse && fuse && !tiles) { p = (params_t){0}; P_u64(&p, Wgu[l]); P_u64(&p, h); P_u64(&p, act); P_u32(&p, F); P_u32(&p, D);
                                L_(mod_get(&M, "k_gemv_gu_bf16"), (F + 3) / 4, 128, 0); }
                            else if (fuse) GEMV(k_gemv, Wgu[l], h, gu, 2 * F, D);
                            else { GEMV(k_gemv, Wgu[l], h, gu, F, D); GEMV(k_gemv, Wgu[l] + (u64)F * D * 2, h, gu + (u64)F * 4, F, D); } break;
                    case 7: if (!(gufuse && fuse && !tiles)) { p = (params_t){0}; P_u64(&p, gu); P_u64(&p, act); P_u32(&p, F); L_(k_swiglu, (F + 255) / 256, 256, 0); } break;
                    case 8: GEMV(k_gemv_add, Wd[l], act, x, D, F); break;
                    case 9: p = (params_t){0}; P_u64(&p, x); P_u64(&p, out_norm); P_u64(&p, h); P_u32(&p, D); P_f32(&p, C.eps); L_(k_rms, 1, 1024, 0);
                            p = (params_t){0}; P_u64(&p, OUT); P_u64(&p, h); P_u64(&p, st_va); P_u64(&p, 0); P_u32(&p, V); P_u32(&p, D); L_(k_lm, (V + rpb - 1) / rpb, 128, 0); break;
                });
                dms[op] = pms / REP;
                if (op == 3) printf("[qwen3bf16]   pos %5u  rope+kv %7.4f ms  attention %7.4f ms  logical K/V %6.1f MB  %6.1f GB/s logical\n", pos, dms[2], dms[3],
                                    2.0 * H * (pos + 1) * HD * 4 / 1e6, 2.0 * H * (pos + 1) * HD * 4 / (dms[3] * 1e6));
            }
            if (first) {
                double tl = 0; for (int op = 0; op < 9; op++) tl += dms[op];
                for (int op = 0; op < 10; op++)
                    printf("[qwen3bf16]   %-17s %8.4f ms %5.1f%% of layer%s", dnm[op], dms[op], op < 9 ? 100 * dms[op] / tl : 0.0, wb[op] ? "" : "\n"),
                    wb[op] ? printf("  %6.1f GB/s weights\n", wb[op] / (dms[op] * 1e6)) : 0;
                printf("[qwen3bf16]   layer total %.4f ms (pos %u) -> x%u + head = %.3f ms per token (%.2f tok/s predicted)\n", tl, pos, L, tl * L + dms[9], 1e3 / (tl * L + dms[9]));
            } else {
                double tl = 0; for (int op = 0; op < 9; op++) tl += dms[op];
                printf("[qwen3bf16]   pos %5u: layer %.4f ms -> %.3f ms per token (%.2f tok/s predicted)\n", pos, tl, tl * L + dms[9], 1e3 / (tl * L + dms[9]));
            }
            first = 0;
        }
        // probes. B1 DRAM copy bandwidth (read+write) on up to 256 MB of the K/V cache; B2 the same kernel on a 384 KB
        // footprint (fits the 1.5 MB L2); G1 launch gap of an empty kernel (k_copy n=0) under WAIT_FOR_IDLE.
        u64 kvbytes = kvl * L, cb = kvbytes / 2 < (256ull << 20) ? (kvbytes / 2) & ~0xffffull : 256ull << 20;
        PROF_BATCH("bw", for (int r = 0; r < 10; r++) { p = (params_t){0}; P_u64(&p, kc); P_u64(&p, kc + cb); P_u64(&p, cb / 16); L_(mod_get(&M, "k_copy"), 1280, 256, 0); });
        printf("[qwen3bf16] probe B1 DRAM copy %llu MB: %.3f ms, %.1f GB/s (read + write)\n", (unsigned long long)(cb >> 20), pms / 10, 2.0 * cb * 10 / (pms * 1e6));
        u64 sb = 384u << 10;
        PROF_BATCH("l2", for (int r = 0; r < 200; r++) { p = (params_t){0}; P_u64(&p, kc); P_u64(&p, kc + sb); P_u64(&p, sb / 16); L_(mod_get(&M, "k_copy"), 96, 256, 0); });
        double l2ms = pms / 200;
        PROF_BATCH("l2small", for (int r = 0; r < 200; r++) { p = (params_t){0}; P_u64(&p, kc); P_u64(&p, kc + sb); P_u64(&p, 0); L_(mod_get(&M, "k_copy"), 96, 256, 0); });
        double gms = pms / 200;
        printf("[qwen3bf16] probe B2 L2-resident copy 384 KB: %.4f ms incl. gap, %.4f ms excl. -> %.1f GB/s (read + write)\n", l2ms, l2ms - gms,
               l2ms - gms > 0 ? 2.0 * sb / ((l2ms - gms) * 1e6) : 0.0);
        PROF_BATCH("gap", for (int r = 0; r < 500; r++) { p = (params_t){0}; P_u64(&p, kc); P_u64(&p, kc); P_u64(&p, 0); L_(mod_get(&M, "k_copy"), 1, 32, 0); });
        printf("[qwen3bf16] probe G1 empty launch + WAIT_FOR_IDLE: %.2f us each (500 launches); 96-CTA empty: %.2f us\n", pms * 1e3 / 500, gms * 1e3);
#undef PROF_BATCH
    }
    return 0;
}
