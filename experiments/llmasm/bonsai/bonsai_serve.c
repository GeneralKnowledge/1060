// bonsai_serve.c - the no-CUDA Bonsai (Qwen3.5 Q2_0) engine as a persistent process for serve.py.
// One process holds the model, a long-context KV cache and the recurrent state; requests reuse the
// longest cached token prefix (the live cache or one of a few state checkpoints). Line protocol on
// stdin/stdout (serve.py speaks it; lines starting with '[' are logs):
//   SEQ n ck1,ck2|- t0,t1,...   known tokens of the request (+ positions to checkpoint) -> "OK reused how"
//   GEN G max_new stop,ids|-    greedy (MTP drafts verified on the GPU): "T id ..." per pass, then
//                               "DONE n_gen reason prompt_new prompt_ms decode_ms passes drafted accepted cached"
//                               serve.py may send STOP between passes (stop string seen)
//   GEN S max_new stop,ids|-    host-sampled: per pass "S T draft1 draft2", "K c id:logit ..." (top 64 per
//                               column, logit order), "E"; the host answers "P n t0 .." (its picks for
//                               columns 0..n-1: it continues past column c only while its pick equals the
//                               next column's draft, which keeps the sampling distribution exact),
//                               "W" (all candidates) or "X" (stop now)
//   GEN C max_new stop,ids|-    constrained greedy (serve.py, temperature 0 + a JSON schema): per pass the trunk's
//                               argmax per column only, "A Tc a0 .. a(Tc-1) d1 .. d(Tc-1)" (d = the drafts the
//                               columns verify); the host answers "P n t0 .." as in S, "X", or "W" when argmax 0 breaks
//                               the schema: then the pass continues exactly as an S pass (S/K/E with Tc columns).
//                               Same tokens as S for greedy (the host takes the first schema-valid candidate in logit
//                               order, which is the argmax whenever it is valid), without full logits, top-k, the
//                               candidate text or the fixed column count: adaptive drafts work as in G.
//   RESET, QUIT
// Usage: bonsai_serve MODEL.gguf bonsai_kernels.cubin [max_ctx=32768]; BONSAI_MTP=<PQ2_0-MTP gguf>,
// BONSAI_ND=1|2 drafts per pass (default 2; only with BONSAI_ND_ADAPT=0, else 1 or 2 per pass adaptively), BONSAI_NCK=state checkpoints (default 4, ~53 MB each for 9B),
// BONSAI_KV=16 K/V cache in fp16 (default; 32 = fp32; 8 / 4 / 3 = quantized, LOSSY, opt-in: kv8.h),
// BONSAI_AGENTS=N (1..4, opt-in): several conversations in lockstep over one weight read, own protocol (multi_agent.h),
// BONSAI_PREFILL=16 prompt passes of 16 tokens through the dp4a GEMM (default; 0 = 4-token passes: 2.3x slower
// prompts, token-identical to bonsai_pascal; batched output differs only at near-ties, user decision 2026-12-06).
// The model loader and upload helpers are copied from bonsai_pascal.c (kept unchanged there).
#include "../pascal/nvp.h"
#include <math.h>
#include <stddef.h>
#include <poll.h>
#include <unistd.h>
#define ATT_S_HOST 256   // = ATT_S in bonsai_kernels.cu

#include "../pascal/gguf_min.h"
#include "tweaks.h"   // BONSAI_SKIP_LAYERS, BONSAI_HEAD_VOCAB, BONSAI_DRAFT_VOCAB (greedy passes only)
static gt_t *need(const char *fmt, int l) { gt_t *t = gt(fmt, l); if (!t) { char n[96]; snprintf(n, sizeof n, fmt, l); DIE("missing tensor %s", n); } return t; }

#include "light_upload.h"   // host-RAM-light upload (madvise read-ahead / drop)
#include "ptq1_repack.h"    // PTQ1_0 (27B) host repack
// ---------------- upload ----------------
static module_t M; static qpool_t QP; static pb_t PB; static u32 *PBMEM; static volatile u32 *SEM; static u64 SEM_VA; static u32 SEQ;
static u8 *STG; static u64 STG_VA; static const u64 STG_SIZE = 4u << 20;
static void run_now(u32 start) {
    // scratch launches live in PB[0, 16384) (SCR_END): past it they would overwrite the built segments
    // (the Kaggle thread found the one-token engine replaying stale pushbuffer this way, b6f4f09)
    if (PB.n + 16 > 16384) DIE("scratch pushbuffer overflow: PB.n %u (a copy after the segments were built without PB.n = 0?)", PB.n);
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
typedef struct { u64 qs, d; u32 rows, K, type; } mat_t;   // type: WT (42 Q2_0 / 143 PTQ1_0); Q8_0 MTP matrices 0
static u64 BYTES;
#include "ptq1_upload.h"   // PTQ1_0 (27B): arenas + plan, upload, host embedding, VRAM reconciliation (shared with bonsai_pascal)
static mat_t alloc_mat(u32 rows, u32 K) {
    mat_t m = { .rows = rows, .K = K, .type = WT };
    if (WT == PTQ1_TYPE) { m.qs = ptq1_alloc(rows, K); m.d = 0; return m; }
    m.qs = nvp_vram(((u64)rows * K / 4 + 0x1fffff) & ~0x1fffffull);
    m.d = nvp_vram(((u64)rows * (K / 64) * 2 + 0x10000 + 0xfff) & ~0xfffull);
    BYTES += (u64)rows * K / 4 + (u64)rows * (K / 64) * 2;
    return m;
}
static void upload_q2(gt_t *t, mat_t *m, u32 row0) {
    if (m->type == PTQ1_TYPE) { upload_ptq1(t, m, row0); return; }
    if (t->type != 42) DIE("%s: type %u, only Q2_0 matmuls are supported", t->name, t->type);
    u64 K = t->ne[0], rows = t->ne[1], nb = K / 64;
    if (K != m->K || row0 + rows > m->rows) DIE("%s: shape mismatch", t->name);
    if (K % 512) DIE("%s: K %llu not a multiple of 512", t->name, (unsigned long long)K);
    const u8 *src = G + G_data + t->off;
    u64 chunk = STG_SIZE / (K / 4); if (chunk > rows) chunk = rows;
    u8 *qs = malloc(chunk * (K / 4)); uint16_t *d = malloc(rows * nb * 2 + 32);
    for (u64 r = 0; r < rows; r += chunk) {
        u64 n = rows - r < chunk ? rows - r : chunk;
        gg_advise(src + r * nb * 18, PREFETCH, MADV_WILLNEED);   // light_upload.h
        for (u64 i = 0; i < n; i++) for (u64 b = 0; b < nb; b++) {
            const u8 *blk = src + ((r + i) * nb + b) * 18;
            memcpy(&d[(r + i) * nb + b], blk, 2);
            memcpy(qs + i * (K / 4) + b * 16, blk + 2, 16);
        }
        copy_to_gpu(m->qs + (row0 + r) * (K / 4), qs, n * (K / 4));
        gg_advise(src + r * nb * 18, n * nb * 18, MADV_DONTNEED);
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
    else if (t->type == 30) for (u64 i = 0; i < n; i++) { u32 b = (u32)((const uint16_t *)src)[i] << 16; memcpy(&v[i], &b, 4); }   // BF16 (27B small tensors)
    else DIE("%s: type %u, expected F32/F16/BF16", t->name, t->type);
    if (n_out) *n_out = n;
    return v;
}
static u64 upload_floats(const float *v, u64 n) {
    u64 n16 = (n * 4 + 15) & ~15ull, dst = nvp_vram((n16 + 4095) & ~4095ull);
    u8 *tmp = calloc(1, n16); memcpy(tmp, v, n * 4); copy_to_gpu(dst, tmp, n16); free(tmp);
    BYTES += n * 4;
    return dst;
}
static u64 upload_f32(gt_t *t) { u64 n; float *v = host_f32(t, &n); u64 r = upload_floats(v, n); free(v); gg_advise(G + G_data + t->off, t->bytes, MADV_DONTNEED); return r; }
// Q8_0 matrix (MTP layer): qs [rows][K] int8, d [rows][K/32] fp16. With BONSAI_MTP_Q4=1 (default) the
// loader requantizes it to Q4_0: qs [rows][K/2] (tune_kernels.cuh section 7 layout), same d shape.
static int MTP_Q4;
static mat_t alloc_mat8(u32 rows, u32 K) {
    mat_t m = { .rows = rows, .K = K };
    u64 qb = MTP_Q4 ? (u64)rows * K / 2 : (u64)rows * K;
    m.qs = nvp_vram((qb + 0x1fffff) & ~0x1fffffull);
    m.d = nvp_vram(((u64)rows * (K / 32) * 2 + 0x10000 + 0xfff) & ~0xfffull);
    BYTES += qb + (u64)rows * (K / 32) * 2;
    return m;
}
#include "q4_requant.h"   // f2h, q8_block_to_q4
static void upload_q8(gt_t *t, mat_t *m, u32 row0) {
    if (t->type != 8) DIE("%s: type %u, the MTP layer must be Q8_0", t->name, t->type);
    u64 K = t->ne[0], rows = t->ne[1], nb = K / 32;
    if (K != m->K || row0 + rows > m->rows) DIE("%s: shape mismatch (%llu x %llu)", t->name, (unsigned long long)K, (unsigned long long)rows);
    if (K % 256) DIE("%s: K %llu not a multiple of 256", t->name, (unsigned long long)K);
    const u8 *src = G + G_data + t->off;
    u64 rb = MTP_Q4 ? K / 2 : K;   // bytes per row on the GPU
    u64 chunk = STG_SIZE / rb; if (chunk > rows) chunk = rows;
    u8 *qs = malloc(chunk * rb); uint16_t *d = malloc(rows * nb * 2 + 32);
    for (u64 r = 0; r < rows; r += chunk) {
        u64 n = rows - r < chunk ? rows - r : chunk;
        gg_advise(src + r * nb * 34, PREFETCH, MADV_WILLNEED);   // light_upload.h
        for (u64 i = 0; i < n; i++) for (u64 b = 0; b < nb; b++) {
            const u8 *blk = src + ((r + i) * nb + b) * 34;
            if (MTP_Q4) q8_block_to_q4(blk, qs + i * rb + b * 16, &d[(r + i) * nb + b]);
            else { memcpy(&d[(r + i) * nb + b], blk, 2); memcpy(qs + i * rb + b * 32, blk + 2, 32); }
        }
        copy_to_gpu(m->qs + (row0 + r) * rb, qs, n * rb);
        gg_advise(src + r * nb * 34, n * nb * 34, MADV_DONTNEED);
    }
    copy_to_gpu(m->d + (u64)row0 * nb * 2, d, rows * nb * 2);
    free(qs); free(d);
}
static void zero_gpu(u64 va, u64 n) {   // n multiple of 16
    memset(STG, 0, STG_SIZE); wmb();
    for (u64 o = 0; o < n; o += STG_SIZE) {
        u64 c = n - o < STG_SIZE ? n - o : STG_SIZE;
        params_t p = {0}; P_u64(&p, STG_VA); P_u64(&p, va + o); P_u64(&p, (c + 15) / 16);
        scratch_launch("k_copy", 128, 256, &p);
    }
}
static u64 zeros(u64 n) { u64 va = nvp_vram((n + 4095) & ~4095ull); void *z = calloc(1, (n + 15) & ~15ull); copy_to_gpu(va, z, (n + 15) & ~15ull); free(z); return va; }

struct State { u32 token, pos, n_prompt, n_stop; unsigned long long best;
               unsigned long long bestc[4]; u32 ring, vtok[4], nacc;
               unsigned long long bestm[4]; u32 amax[4], nxt[4];
               u64 prompt_va, out_va; u32 pend, pad_; };   // must match bonsai_kernels.cu (prompt/out: device arrays of max_ctx + 16)
#define NRING 5
// Recurrent state layout (BONSAI_SV_RING): 5 = the ring above (NRING DeltaNet/conv slots; MTP rolls back by
// moving st->ring), 1 = one DeltaNet slot updated in place + 2 conv slots by position parity (k_cdelta_ip from
// the agents thread; one-column passes only, so no MTP). Default 1 for PTQ1_0 (27B: a slot is 150 MiB of VRAM),
// 5 otherwise (the 9B keeps its validated path). NCS / NSS: conv / DeltaNet slots per layer.
static int IP; static u32 NCS = NRING, NSS = NRING, TMAXR = 4;   // TMAXR: most columns a prompt pass runs (1 in place)
// PM: the 27B (PTQ1_0, one DeltaNet slot) with MTP: 4 conv slots by pos & 3, the draft column's DeltaNet update
// deferred to the next pass (mtp27_kernels.cuh); decode passes of T = 2 columns (1 draft), prompt passes of 1.
// PEND mirrors State.pend (the update of the last accepted draft column is still pending) for write_state.
static int PM, PEND; static u64 pendb;
#define PM_PEND 260
static u64 zalloc(u64 n) { u64 n16 = (n + 15) & ~15ull; u64 va = nvp_vram((n16 + 4095) & ~4095ull); zero_gpu(va, n16); return va; }

// ================================================================================================
// serve mode
// ================================================================================================
// model
static u32 L, D, F, H, KV, HD, NROT, DIN, NVH, NKH, V, CC, QR, BIG, NREC, HB, ND, T, MAXCTX, NS;
static float eps, theta;
static int grouped, explicit_signs, emb_inverse, MTP;
static u64 SIGN[3]; static u32 SIGNW[3];
static u64 SIGNS_FOR(u32 w) { u64 s = 0; for (int i = 0; i < 3; i++) if (SIGNW[i] == w) s = SIGN[i]; return s; }
#include "hetero_opts.h"     // k_prep2 choice used by the prefill pass builder
#include "prefill_build.h"   // batched prefill passes (pipeline thread, hetero/stage1/PREFILL.md); defines layer_t
static layer_t *Ly; static mat_t E, OUT, OUTD; static u64 out_norm;
static struct { mat_t eh, qkv, wo, gu, down; u64 enorm, hnorm, an, pn, qn, kn, shn; } MT;
// buffers (TMAX columns)
#define TMAX 4
static u64 KC[64], VC[64];
static u64 xT, hnT, xqT, xfT, bigT, cvT, attT, qT, cslots, sslots, kvl, pml, pacc;
static u64 hT, eT, catT, xm, xq8, xs8, hmT, hc, mkc, mvc, logits, zin, st_va;
static int KV16;   // BONSAI_KV=16 (default): K/V cache in fp16; 32 = fp32
static pf_ctx_t PC; static u32 PF; static u64 hpf;   // BONSAI_PREFILL=T (default 16): prompt passes of T columns through the dp4a GEMM
static u32 *info; static u64 info_va; static float *cand; static u64 cand_va; static u32 *hostin; static u64 hostin_va;
#define TOPK 32
static u32 NB;   // 4096-row chunks of the vocabulary for k_topk_partial

// model-specific tuning (thread "Tune the engine for Bonsai's architecture", 2026-12-06); each has its old path:
//   BONSAI_SV_PREP=3 (default) decode prep as k_prep_cols3 (64 x 64 FWHT) where chunk = HB = 4096; 1 = k_prep_cols
//   BONSAI_FUSE_DELTA=1 (default) decode conv + DeltaNet in one kernel (k_cdelta_cols); 0 = k_conv_cols + k_delta_cols
//   BONSAI_SV_GEMV=hb trunk mat-vecs k_q2c*_{set,add}_hb (half a block per lane: 96 instead of 166 registers,
//     6-11% faster per matrix in q2_bench, NOT bit-identical); off by default
//   BONSAI_MTP_Q4 1|0 MTP layer requantized Q8_0 -> Q4_0 at load (tune_kernels.cuh section 7): output identical, drafts
//                   and acceptance may change (run 7: 344/554 vs 342/560); default 1, 0 = Q8_0
//   BONSAI_MTP_PICK 1|0 MTP draft head only for the column that will be accepted (1 column instead of T); default 1 (0 = all T columns)
//   BONSAI_SV_ATT=2 (default) decode attention k_attn_fl16[_h] (tiled); 1 = k_attn_split[_h]
//   BONSAI_PF_ATT=3 (default) prefill attention k_attn_fl64v[_h]: K/V read once per pass, V rows staged in shared memory
//   per 8-row chunk (bit-identical to 2; laptop bundle 2: TTFT 30K 1.046x, 16K 1.028x, 13/13 exact); 2 = k_attn_fl64[_h];
//   1 = k_attn_split[_h]. Agent mode (multi_agent.h) keeps 2 (fused passes need it).
static int SV_PREP = 3, FUSE_DELTA = 1, SV_ATT = 2, SV_HB = 0, MTP_PICK = 1;
// LOSSY opt-in toggles (thread "Find quality-preserving non-exact speedups", lossy_kernels.cuh), both off by default:
//   BONSAI_SV_SCALE=64   decode / MTP-verify mat-vecs on per-64 activation scales (k_prep_cols3c64 + k_q2c*_c64, Q2_0)
//   BONSAI_UPSKIP_T=t    quality-only up-row mask: up[j] = 0 where |silu(gate[j])| < t (decode and prompt passes); the
//                        USKIP command reports the masked share since the last USKIP. No weight reads are skipped yet.
static int SV_SCALE, sv_coarse; static float UPSKIP_T; static unsigned long long *uskip_cnt; static u64 uskip_va;
// launch recorder for profiling (BONSAI_SV_PROFILE=1, PROF command): pushbuffer offset and kernel name per launch
#define SV_REC_MAX 32768   // agent mode records every lockstep segment (BONSAI_AGENT_PROFILE)
static u32 sv_lb[SV_REC_MAX]; static const char *sv_nm[SV_REC_MAX]; static int sv_n = -1;   // -1 = off
static const char *sv_intern(const char *k) {   // names outlive the callers' stack buffers
    static char *tab[512]; static int n;
    for (int i = 0; i < n; i++) if (!strcmp(tab[i], k)) return tab[i];
    if (n == 512) return "?";
    return tab[n++] = strdup(k);
}
static void sv_rec(const char *k) { if (sv_n >= 0 && sv_n < SV_REC_MAX) { sv_lb[sv_n] = PB.n; sv_nm[sv_n++] = sv_intern(k); } }
static void LA(const char *k, u32 gx, u32 gy, u32 bx, u32 sh, params_t *p) { sv_rec(k); nvp_launch(&PB, &QP, &M, mod_get(&M, k), gx, gy, bx, sh, p->b, p->n); }
// image input (opt-in, thread "Add image input to Bonsai-9B", vision_kernels.cuh). BONSAI_IMG_ROWS=N > 0 reserves an
// image pool of N rows of D floats (the mmproj's output, written by the IMG command) and builds the segments with
// k_embed_img_cols after the trunk's embedding and the M-RoPE rope kernels; 0 (default) = the text engine, unchanged.
// In SEQ, token ids >= IMG_BASE are pool rows (IMG_BASE + row); the device prompt holds BONSAI_IMG_PAD there instead
// (what the MTP layer embeds), and vis (layout in vision_kernels.cuh) holds each slot's M-RoPE position and image row.
#define IMG_BASE 0x40000000u
#define VIS_HDR 4
static u32 IMG_ROWS, IMG_PAD, VIS_MAXS; static u64 vis_va, img_pool; static u32 *vis_h;
static u32 *img_first, *img_nx, *img_ny; static unsigned char *img_set;   // per pool row: its image's first row and grid
static u32 dtok(u32 t) { return t >= IMG_BASE ? IMG_PAD : t; }
static void prepc(u64 src, u32 stride, u64 w, u32 n, u32 swiglu, u32 Tc) {
    u32 u = HB ? HB : 32, c = 0;
    for (u32 x = u; x <= 4096 && x <= n; x += u) if (n % x == 0) c = x;
    if (!c) DIE("no prep chunk for %u", n);
    if (HB && explicit_signs && !SIGNS_FOR(n)) DIE("no Hadamard sign vector for width %u", n);
    params_t p = {0}; P_u64(&p, src); P_u32(&p, stride); P_u64(&p, w); P_u64(&p, SIGNS_FOR(n)); P_u64(&p, xqT); P_u64(&p, xfT);
    P_u64(&p, w ? hnT : 0); P_u32(&p, n); P_u32(&p, c); P_u32(&p, HB); P_f32(&p, eps); P_u32(&p, swiglu);
    sv_coarse = 0;
    if (swiglu && UPSKIP_T > 0.f) {   // LOSSY quality-only mask (lossy_kernels.cuh): before the prep reads [gate | up]
        params_t q = {0}; P_u64(&q, src); P_u32(&q, stride); P_u32(&q, n); P_f32(&q, UPSKIP_T); P_u64(&q, uskip_va);
        LA("k_upskip", (n + 255) / 256, Tc, 256, 0, &q);
    }
    if (w && c != n) { LA("k_prep_cols_n", n / c, Tc, 1024, 0, &p); return; }   // RMSNorm wider than one chunk (27B: D 5120)
    if (SV_PREP == 3 && HB == 4096 && c == 4096) {
        P_u32(&p, 1);
        if (SV_SCALE == 64) { sv_coarse = 1; LA("k_prep_cols3c64", n / c, Tc, 1024, 0, &p); return; }   // LOSSY per-64 scales
        LA("k_prep_cols3", n / c, Tc, 1024, 0, &p); return;
    }
    LA("k_prep_cols", n / c, Tc, 1024, 0, &p);
}
static int PTQ1_VEC, PTQ1_VEC2;   // BONSAI_PTQ1_VEC=1: k_ptq1v_* / k_ptq1vc2_* (128-bit shared loads of the staged activations; bit-identical)
static int PTQ1_DYN;   // BONSAI_PTQ1_DYN=1 (default): one-column mat-vecs k_ptq1d_* (staging sized to K; bit-identical)
static int PTQ1_RS;    // BONSAI_PTQ1_RS=1 (default): server 3-4 column passes (adaptive MTP's 2-draft pass) on k_ptq1ra3 / ra4 (exact per column)
static int PTQ1_C34;   // BONSAI_PTQ1_C34=1: 3-4 column passes on k_ptq1c3 / c4 (decode-style, per-column = k_ptq1c2 / d) where they fit;
                      // 2 = only the "set" ones (laptop 19:24Z: c3_set 215 vs g8w4 244 us, c3_add 165 vs 121, c3_arg head 2.9 ms)
static int PTQ1_DEC, PTQ1_SMALL;   // BONSAI_PTQ1_DEC=t (telescoping decode, k_ptq1t_*), BONSAI_PTQ1_SMALL=rows (r1 below); both bit-identical, opt-in
static u64 PTQ1_SCR;   // PTQ1_0 + MTP: logits of a 3-4 column head pass (4 x V floats), then k_amax_cols
static int PTQ1_R8;   // BONSAI_PTQ1_R=8: k_ptq1_r8 / k_ptq1_add_r8 (64 rows per CTA) for the one-column mat-vecs
// one PTQ1_0 mat-vec column (the decode kernels) with explicit activation / output pointers: Tc == 1 passes, and the
// identity guard below (multi-column passes with no per-column-identical multi-column kernel run this once per column)
static u32 GUARD_COLS, GUARD_MATS;   // identity guard (gemvc): multi-column mat-vecs emitted as 1-column kernels per column
static void ptq1_col1(int add, int arg, int argm, mat_t m, u64 xq, u64 xf, u64 y) {
        params_t p = {0}; P_u64(&p, m.qs); P_u64(&p, xq); P_u64(&p, xf); P_u64(&p, y); P_u32(&p, m.rows); P_u32(&p, m.K);
        u32 nbk = m.K / 128, cw = nbk * 41 + ((nbk + 31) / 32) * 16 + 1;   // PTQ1C2_CW: staging words per column (k_ptq1c2 / k_ptq1d)
        if (PTQ1_VEC && m.K <= 17408) {   // 128-bit shared loads of the staged activations (k_ptq1v_*), same arithmetic
            const char *k = argm ? "k_ptq1v_argm" : arg ? "k_ptq1v_argc" : add ? (PTQ1_R8 ? "k_ptq1v_add_r8" : "k_ptq1v_add") : (PTQ1_R8 ? "k_ptq1v_r8" : "k_ptq1v_r4");
            u32 rpc = !arg && !argm && PTQ1_R8 ? 64 : 32;
            LA(k, (m.rows + rpc - 1) / rpc, 1, 256, 4 * 44 * nbk, &p); return;
        }
        if (PTQ1_DYN && m.K <= 17408) {   // staging sized to K (more CTAs per SM), same arithmetic as k_ptq1_r4 / _r8
            // BONSAI_PTQ1_DEC=t: telescoping decode k_ptq1t_* (no masks, bit-identical); BONSAI_PTQ1_SMALL=n: mat-vecs
            // with fewer than n rows use one row per warp (_r1: 8x the CTAs of _r8), so small ones fill the 10 SMs
            const int t = PTQ1_DEC == 1, r1 = !arg && !argm && m.rows < PTQ1_SMALL;
            const char *k = argm ? (t ? "k_ptq1t_argm" : "k_ptq1d_argm") : arg ? (t ? "k_ptq1t_argc" : "k_ptq1d_argc")
                : r1 ? (add ? (t ? "k_ptq1t_add_r1" : "k_ptq1d_add_r1") : (t ? "k_ptq1t_r1" : "k_ptq1d_r1"))
                : add ? (PTQ1_R8 ? (t ? "k_ptq1t_add_r8" : "k_ptq1d_add_r8") : (t ? "k_ptq1t_add" : "k_ptq1d_add"))
                : (PTQ1_R8 ? (t ? "k_ptq1t_r8" : "k_ptq1d_r8") : (t ? "k_ptq1t_r4" : "k_ptq1d_r4"));
            u32 rpc = r1 ? 8 : !arg && !argm && PTQ1_R8 ? 64 : 32;
            LA(k, (m.rows + rpc - 1) / rpc, 1, 256, 4 * cw, &p); return;
        }
        {
            const char *k = argm ? "k_ptq1_argm" : arg ? "k_ptq1_argc" : add ? (PTQ1_R8 ? "k_ptq1_add_r8" : "k_ptq1_add") : (PTQ1_R8 ? "k_ptq1_r8" : "k_ptq1_r4");
            u32 rpc = !arg && !argm && PTQ1_R8 ? 64 : 32;
            LA(k, (m.rows + rpc - 1) / rpc, 1, 256, 0, &p); return;
        }
}
static void gemvc(const char *kind, mat_t m, u64 y, u32 Tc) {   // kind: set, add, arg, argm
    if (m.type == PTQ1_TYPE) {   // ptq1_kernels.cuh: 1 column = the mat-vec (8 warps x 4 rows), more = the T <= 8 GEMM
        int add = !strcmp(kind, "add"), arg = !strcmp(kind, "arg"), argm = !strcmp(kind, "argm");
        if (!add && !arg && !argm && strcmp(kind, "set")) DIE("PTQ1_0 head kind %s unsupported", kind);
        params_t p = {0}; P_u64(&p, m.qs); P_u64(&p, xqT); P_u64(&p, xfT); P_u64(&p, y); P_u32(&p, m.rows); P_u32(&p, m.K);
        u32 nbk = m.K / 128, cw = nbk * 41 + ((nbk + 31) / 32) * 16 + 1;   // PTQ1C2_CW: staging words per column (k_ptq1c2 / k_ptq1d)
        if (Tc == 1) { ptq1_col1(add, arg, argm, m, xqT, xfT, y); return; }
        if (Tc == 2 && m.K <= 17408) {   // decode pass with one draft: both columns from one decode of the trits (bit-identical per column)
            if (argm) DIE("PTQ1_0: 2-column MTP draft head (MTP_PICK runs it on one column)");
            if (PTQ1_VEC2) { LA(arg ? "k_ptq1vc2_arg" : add ? "k_ptq1vc2_add" : "k_ptq1vc2_set", (m.rows + 31) / 32, 1, 256, 8 * 44 * nbk, &p); return; }
            if (PTQ1_DEC == 1) { LA(arg ? "k_ptq1tc2_arg" : add ? "k_ptq1tc2_add" : "k_ptq1tc2_set", (m.rows + 31) / 32, 1, 256, 8 * cw, &p); return; }
            LA(arg ? "k_ptq1c2_arg" : add ? "k_ptq1c2_add" : "k_ptq1c2_set", (m.rows + 31) / 32, 1, 256, 8 * cw, &p); return;
        }
        if ((Tc == 3 || Tc == 4) && PTQ1_RS && !argm && m.K % 4096 == 0 && (!arg || PTQ1_SCR)) {   // exact column-reuse kernels (ternary lab, k_ptq1ra3 / ra4)
            u64 yo = arg ? PTQ1_SCR : y;
            p.n = 0; P_u64(&p, m.qs); P_u64(&p, xqT); P_u64(&p, xfT); P_u64(&p, yo); P_u32(&p, m.rows); P_u32(&p, m.K); P_u32(&p, Tc);
            LA(Tc == 3 ? (add ? "k_ptq1ra3_add" : "k_ptq1ra3_set") : (add ? "k_ptq1ra4_add" : "k_ptq1ra4_set"), (m.rows + 31) / 32, 1, 256, 0, &p);
            if (arg) { params_t q = {0}; P_u64(&q, PTQ1_SCR); P_u32(&q, m.rows); P_u64(&q, y); LA("k_amax_cols", 64, Tc, 256, 0, &q); }
            return;
        }
        // decode-style 3-4 columns (k_ptq1c3 / c4): per column exact vs k_ptq1d_r8 only measured where K % 4096 == 0 (9B;
        // stage-1 unit test 2026-12-13). On the 27B's K 5120 k_ptq1c4 differs (~30% of values, max rel 6.6e-3; likely cause: lanes
        // add 1-2 blocks per row when K / 128 is not a multiple of 32, so the float contraction of the partial sums
        // matters, while c2 / c3 happened to match). So: only K % 4096 == 0, opt-in with BONSAI_PTQ1_C34, and inside the identity guard below (set / add).
        int c34_ok = (Tc == 3 || Tc == 4) && m.K % 4096 == 0 && !argm && 4ull * Tc * cw <= 49152;
        if (c34_ok && (PTQ1_C34 ? !(PTQ1_C34 == 2 && (add || arg)) && !(arg && Tc == 4) : !arg)) {
            char k[24]; snprintf(k, sizeof k, "k_ptq1c%u_%s", Tc, arg ? "arg" : add ? "add" : "set");
            static char names[6][24]; static int nn; const char *kn = 0;   // interned (the profiler keeps the pointer)
            for (int i = 0; i < nn; i++) if (!strcmp(names[i], k)) kn = names[i];
            if (!kn) { strcpy(names[nn], k); kn = names[nn++]; }
            LA(kn, (m.rows + 31) / 32, 1, 256, 4 * Tc * cw, &p); return;
        }
        // IDENTITY GUARD (upstream llm.asm PR #241 class "different kernels in batch verify", 2026-12-13): no
        // multi-column kernel with the 1-column arithmetic fits this shape (K % 4096 != 0 for k_ptq1ra* / c3 / c4, e.g.
        // the 27B's K 5120 / 17408; BONSAI_PTQ1_RS=0 with c3 / c4 too big or an arg head). The GEMM k_ptq1g8w4 used here before is NOT per-column
        // identical, so an MTP verify pass (or a 3-4 column prompt pass) could pick other tokens than 1-column decoding.
        // Unconditionally: one 1-column kernel per column instead (column c: activations at c*K, outputs at c*rows, or
        // State.bestc[c] / bestm[c] via the State pointer + 8c), identical to plain decoding by construction.
        if (Tc > 4) DIE("PTQ1_0: %u-column %s pass unsupported", Tc, kind);
        for (u32 c = 0; c < Tc; c++)
            ptq1_col1(add, arg, argm, m, xqT + (u64)c * m.K, xfT + (u64)c * (m.K / 32) * 8, arg || argm ? y + 8ull * c : y + 4ull * c * m.rows);
        GUARD_COLS += Tc; GUARD_MATS++;
        return;
    }
    if (sv_coarse && Tc <= 4 && !(Tc == 4 && !strcmp(kind, "argm"))) {   // LOSSY per-64 activation scales (BONSAI_SV_SCALE=64)
        char k[40]; snprintf(k, sizeof k, "k_q2c%u_%s_c64", Tc, kind);
        static char names[32][24]; static int nn; const char *kn = 0;   // interned (the profiler keeps the pointer)
        for (int i = 0; i < nn; i++) if (!strcmp(names[i], k)) kn = names[i];
        if (!kn) { if (nn == 32) DIE("c64 names"); strcpy(names[nn], k); kn = names[nn++]; }
        params_t p = {0}; P_u64(&p, m.qs); P_u64(&p, m.d); P_u64(&p, xqT); P_u64(&p, xfT); P_u64(&p, y); P_u32(&p, m.rows); P_u32(&p, m.K);
        LA(kn, (m.rows + 15) / 16, 1, 128, 0, &p); return;
    }
    char k[40]; snprintf(k, sizeof k, "k_q2c%u_%s%s", Tc, kind, SV_HB && m.rows < 65536 && (!strcmp(kind, "set") || !strcmp(kind, "add")) ? "_hb" : "");
    params_t p = {0}; P_u64(&p, m.qs); P_u64(&p, m.d); P_u64(&p, xqT); P_u64(&p, xfT); P_u64(&p, y); P_u32(&p, m.rows); P_u32(&p, m.K);
    LA(k, (m.rows + 15) / 16, 1, 128, 0, &p);
}
// prep then mat-vec (a prep chained into the mat-vec without WAIT_FOR_IDLE, BONSAI_PREP_CHAIN, was tried and
// removed: 0.94x with an L2 weight prefetch, 1.005x without, i.e. no measurable gain; TUNE_RESULTS.md)
static void prep_gemv(u64 src, u32 stride, u64 w, u32 n, u32 swiglu, u32 Tc, const char *kind, mat_t m, u64 y) {
    prepc(src, stride, w, n, swiglu, Tc); gemvc(kind, m, y, Tc);
}
// argmax over the head, trimmed per tweaks.h (the *_h kernel variants) when h.rows < m.rows
static void gemvch(const char *kind, mat_t m, u64 y, u32 Tc, head_trim_t h) {
    if (h.rows == m.rows) { gemvc(kind, m, y, Tc); return; }
    char k[40]; snprintf(k, sizeof k, "k_q2c%u_%s_h", Tc, kind);
    params_t p = {0}; P_u64(&p, m.qs); P_u64(&p, m.d); P_u64(&p, xqT); P_u64(&p, xfT); P_u64(&p, y); P_u32(&p, h.rows); P_u32(&p, m.K);
    P_u32(&p, h.split); P_u32(&p, h.tail0);
    LA(k, (h.rows + 15) / 16, 1, 128, 0, &p);
}
static void q8prep(u64 src, u32 stride, u64 w, u32 n, u32 swiglu, u32 Tc) {
    if (n % 1024) DIE("Q8 prep width %u", n);
    params_t p = {0}; P_u64(&p, src); P_u32(&p, stride); P_u64(&p, w); P_u64(&p, xq8); P_u64(&p, xs8); P_u32(&p, n); P_f32(&p, eps); P_u32(&p, swiglu);
    LA("k_q8prep_cols", w ? 1 : n / 1024, Tc, 1024, 0, &p);
}
static void gemv8(const char *kind, mat_t m, u64 y, u32 Tc) {
    char k[32]; int R = MTP_Q4 ? 4 : 2;
    snprintf(k, sizeof k, "k_q%uc%u_%s", MTP_Q4 ? 4 : 8, Tc, kind);
    params_t p = {0}; P_u64(&p, m.qs); P_u64(&p, m.d); P_u64(&p, xq8); P_u64(&p, xs8); P_u64(&p, y); P_u32(&p, m.rows); P_u32(&p, m.K);
    LA(k, (m.rows + 4 * R - 1) / (4 * R), 1, 128, 0, &p);   // 4 warps x R rows per CTA
}
static void kcopy(u64 src, u64 dst, u64 bytes) { params_t p = {0}; P_u64(&p, src); P_u64(&p, dst); P_u64(&p, bytes / 16); LA("k_copy", 128, 1, 256, 0, &p); }
static void embed(u64 toks, u64 out, u32 Tc) {
    if (E.type == PTQ1_TYPE) {   // natural-order PTQ1_0 rows in host RAM (ptq1_embedding)
        params_t p = {0}; P_u64(&p, toks); P_u64(&p, E.qs); P_u64(&p, emb_inverse ? SIGNS_FOR(D) : 0); P_u64(&p, out); P_u32(&p, D); P_u32(&p, emb_inverse ? HB : 0);
        LA("k_embed_ptq1_cols", 1, Tc, 1024, 0, &p); return;
    }
    params_t p = {0}; P_u64(&p, toks); P_u64(&p, E.qs); P_u64(&p, E.d); P_u64(&p, emb_inverse ? SIGNS_FOR(D) : 0);
    P_u64(&p, out); P_u32(&p, D); P_u32(&p, emb_inverse ? HB : 0); LA("k_embed_cols", 1, Tc, 1024, 0, &p);
}
#include "kv8.h"   // BONSAI_KV=8|4|3: quantized K/V cache (LOSSY, opt-in)
// gated attention of Tc columns at st->pos + c over a KV cache, split over ATT_S-position chunks (li: attention layer, L - NREC = MTP)
static void attention(u32 li, u64 kcl, u64 vcl, u64 qkn_q, u64 qkn_k, u32 Tc) {
    if (KQB && KQ[li].on) {
        kq_rope(LA, li, bigT, QR, qkn_q, qkn_k, qT, kcl, vcl, Tc);
        kq_attn(LA, li, qT, kcl, vcl, pml, pacc, bigT, QR, attT, Tc, NS, 16, 0);
        return;
    }
    params_t p = {0}; P_u64(&p, st_va); P_u64(&p, bigT); P_u32(&p, QR); P_u64(&p, qkn_q); P_u64(&p, qkn_k); P_u64(&p, qT);
    P_u64(&p, kcl); P_u64(&p, vcl); P_u32(&p, H); P_u32(&p, KV); P_u32(&p, NROT); P_f32(&p, eps); P_f32(&p, theta);
    if (IMG_ROWS) { P_u64(&p, vis_va); LA(KV16 ? "k_qk_rope_cols_hv" : "k_qk_rope_cols_v", H + KV, Tc, 256, 0, &p); }
    else LA(KV16 ? "k_qk_rope_cols_h" : "k_qk_rope_cols", H + KV, Tc, 256, 0, &p);
    p = (params_t){0}; P_u64(&p, st_va); P_u64(&p, qT); P_u64(&p, kcl); P_u64(&p, vcl); P_u64(&p, pml); P_u64(&p, pacc);
    P_u32(&p, H); P_u32(&p, KV); P_u32(&p, Tc); P_u32(&p, NS); 
    if (SV_ATT == 2) LA(KV16 ? "k_attn_fl16_h" : "k_attn_fl16", KV, NS, 256, 0, &p);   // Tc * H / KV <= 16 (checked at start-up)
    else LA(KV16 ? "k_attn_split_h" : "k_attn_split", KV, NS, 256, 0, &p);
    p = (params_t){0}; P_u64(&p, st_va); P_u64(&p, pml); P_u64(&p, pacc); P_u64(&p, bigT); P_u32(&p, QR); P_u64(&p, attT);
    P_u32(&p, H); P_u32(&p, NS); LA("k_attn_combine", H, Tc, 256, 0, &p);
}
// the trunk over Tc columns (tokens State.vtok at st->pos + c); ends with output_norm(x) in hnT and its
// int8 prep in xqT/xfT (the head's input)
static void emit_trunk(u32 Tc) {
    embed(st_va + offsetof(struct State, vtok), xT, Tc);
    if (IMG_ROWS) { params_t p = {0}; P_u64(&p, st_va); P_u64(&p, vis_va); P_u32(&p, VIS_MAXS); P_u64(&p, img_pool); P_u64(&p, xT); P_u32(&p, D);
                    LA("k_embed_img_cols", 1, Tc, 256, 0, &p); }
    u32 ri = 0, ai = 0;
    for (u32 l = 0; l < L; l++) {
        layer_t *y = &Ly[l];
        if (TW_SKIP[l]) { if (y->rec) ri++; else ai++; continue; }   // BONSAI_SKIP_LAYERS
        prep_gemv(xT, D, y->an, D, 0, Tc, "set", y->in, bigT);
        u32 natt;
        if (y->rec && FUSE_DELTA) {
            u32 R = CC + DIN;
            if (IP && Tc != 1 && !(PM && Tc == 2)) DIE("in-place recurrent state: %u-column pass", Tc);
            params_t p = {0}; P_u64(&p, st_va); P_u64(&p, bigT); P_u32(&p, R); P_u64(&p, cslots + (u64)ri * NCS * 3 * CC * 4); P_u64(&p, y->conv_w);
            P_u32(&p, CC); P_u64(&p, hnT); P_u64(&p, y->wb); P_u64(&p, y->wa); P_u64(&p, y->dt); P_u64(&p, y->a);
            P_u64(&p, sslots + (u64)ri * NSS * NVH * 128 * 128 * 4);
            if (PM) P_u64(&p, pendb + (u64)ri * NVH * PM_PEND * 4);
            P_u64(&p, y->nw); P_u64(&p, attT); P_u32(&p, D); P_u32(&p, NKH);
            P_u32(&p, grouped); P_f32(&p, eps); P_u32(&p, Tc);
            if (PM) P_u32(&p, Tc == 2);   // the draft column's update is deferred (mtp27_kernels.cuh)
            LA(PM ? "k_cdelta_pm" : IP ? "k_cdelta_ip" : "k_cdelta_cols", NVH, 1, 512, 0, &p);
            natt = DIN;
            ri++;
        } else if (y->rec) {
            u32 R = CC + DIN;
            if (IP) DIE("in-place recurrent state needs the fused conv + DeltaNet kernel");
            params_t p = {0}; P_u64(&p, st_va); P_u64(&p, bigT); P_u32(&p, R); P_u64(&p, cslots + (u64)ri * NRING * 3 * CC * 4);
            P_u64(&p, y->conv_w); P_u64(&p, cvT); P_u32(&p, CC); P_u32(&p, Tc); LA("k_conv_cols", (CC + 255) / 256, 1, 256, 0, &p);
            p = (params_t){0}; P_u64(&p, st_va); P_u64(&p, cvT); P_u32(&p, CC); P_u64(&p, hnT); P_u64(&p, y->wb); P_u64(&p, y->wa);
            P_u64(&p, y->dt); P_u64(&p, y->a); P_u64(&p, sslots + (u64)ri * NRING * NVH * 128 * 128 * 4); P_u64(&p, bigT + (u64)CC * 4);
            P_u32(&p, R); P_u64(&p, y->nw); P_u64(&p, attT); P_u32(&p, D); P_u32(&p, NKH); P_u32(&p, grouped); P_f32(&p, eps); P_u32(&p, Tc);
            LA("k_delta_cols", NVH, 1, 512, 0, &p);
            natt = DIN;
            ri++;
        } else {
            attention(ai, KC[ai], VC[ai], y->qn, y->kn, Tc);
            natt = H * HD;
            ai++;
        }
        prep_gemv(attT, natt, 0, natt, 0, Tc, "add", y->out, xT);
        prep_gemv(xT, D, y->pn, D, 0, Tc, "set", y->gu, bigT);
        prep_gemv(bigT, 2 * F, 0, F, 1, Tc, "add", y->down, xT);
    }
    prepc(xT, D, out_norm, D, 0, Tc);
}
// MTP layer. sg 0: the Tc columns, pairs (h_c, token after column c), MTP KV at pos + c; kv_only stops
// after the KV write (prompt passes). sg 1 (chain): one column, (MTP hidden of the last accepted
// column, draft 1) at the new pos.
static int EM_CHAIN;   // the tail being emitted runs the chained draft step(s) (default ND == 2; ND 3 runs two)
static void emit_mtp(int sg, u32 Tc, int kv_only) {
    // sg 2 (BONSAI_ND=3, Track A test): second chain step, (MTP hidden of chain step 1 copied to hc, draft 2) one position
    // ahead (st->pos bumped by the tail around it), head -> vtok[3]
    u64 tokp = sg ? st_va + offsetof(struct State, vtok) + 4 * sg : st_va + offsetof(struct State, nxt), hp = sg ? hc : (kv_only ? hnT : hT);
    params_t p;
    if (sg == 1) { p = (params_t){0}; P_u64(&p, st_va); P_u64(&p, hmT); P_u64(&p, hc); P_u32(&p, D); LA("k_pick", 1, 1, 1024, 0, &p); }
    embed(tokp, eT, Tc);
    p = (params_t){0}; P_u64(&p, eT); P_u64(&p, hp); P_u64(&p, MT.enorm); P_u64(&p, MT.hnorm); P_u64(&p, catT); P_u32(&p, D); P_f32(&p, eps);
    LA("k_mtp_cat", Tc, 1, 1024, 0, &p);
    q8prep(catT, 2 * D, 0, 2 * D, 0, Tc);
    gemv8("set", MT.eh, xm, Tc);
    q8prep(xm, D, MT.an, D, 0, Tc);
    gemv8("set", MT.qkv, bigT, Tc);
    if (kv_only && KQB && KQ[L - NREC].on) { kq_rope(LA, L - NREC, bigT, QR, MT.qn, MT.kn, qT, mkc, mvc, Tc); return; }
    if (kv_only) {
        params_t q = {0}; P_u64(&q, st_va); P_u64(&q, bigT); P_u32(&q, QR); P_u64(&q, MT.qn); P_u64(&q, MT.kn); P_u64(&q, qT);
        P_u64(&q, mkc); P_u64(&q, mvc); P_u32(&q, H); P_u32(&q, KV); P_u32(&q, NROT); P_f32(&q, eps); P_f32(&q, theta);
        if (IMG_ROWS) { P_u64(&q, vis_va); LA(KV16 ? "k_qk_rope_cols_hv" : "k_qk_rope_cols_v", H + KV, Tc, 256, 0, &q); }
        else LA(KV16 ? "k_qk_rope_cols_h" : "k_qk_rope_cols", H + KV, Tc, 256, 0, &q);
        return;
    }
    attention(L - NREC, mkc, mvc, MT.qn, MT.kn, Tc);
    q8prep(attT, H * HD, 0, H * HD, 0, Tc);
    gemv8("add", MT.wo, xm, Tc);
    q8prep(xm, D, MT.pn, D, 0, Tc);
    gemv8("set", MT.gu, bigT, Tc);
    q8prep(bigT, 2 * F, 0, F, 1, Tc);
    gemv8("add", MT.down, xm, Tc);
    prepc(xm, D, MT.shn, D, 0, Tc);   // MTP hidden = shared_head_norm(x) -> hnT, then the trunk's (folded) head
    if (!sg && EM_CHAIN) kcopy(hnT, hmT, (u64)Tc * D * 4);
    if (!sg && MTP_PICK && Tc > 1) {   // draft head for the column that will be accepted only (tune_kernels.cuh k_pick_q)
        p = (params_t){0}; P_u64(&p, st_va); P_u64(&p, xqT); P_u64(&p, xfT); P_u32(&p, D); P_u32(&p, Tc); LA("k_pick_q", 1, 1, 256, 0, &p);
        gemvch("argm", OUTD, st_va, 1, TW_DRAFT);
        p = (params_t){0}; P_u64(&p, st_va); P_u64(&p, info_va); P_u32(&p, Tc); P_u32(&p, 2); LA("k_sv_accept", 1, 1, 32, 0, &p);
        return;
    }
    gemvch("argm", OUTD, st_va, Tc, TW_DRAFT);
    if (!sg) { p = (params_t){0}; P_u64(&p, st_va); P_u64(&p, info_va); P_u32(&p, Tc); P_u32(&p, 1); LA("k_sv_accept", 1, 1, 32, 0, &p); }
    else if (sg == 1) { p = (params_t){0}; P_u64(&p, st_va); P_u64(&p, info_va); LA("k_sv_draft2", 1, 1, 32, 0, &p); }
    else {
        p = (params_t){0}; P_u64(&p, st_va); P_u32(&p, (u32)-1); LA("k_sv_posadd", 1, 1, 32, 0, &p);
        p = (params_t){0}; P_u64(&p, st_va); P_u64(&p, info_va); P_u32(&p, 3); LA("k_sv_draftn", 1, 1, 32, 0, &p);
    }
}

static void emit_tail(u32 Tc, int chain);
static void lv_build(void);   // lv_bench.h (BONSAI_LV=1 only)
// ---- pushbuffer segments ----
#define SCR_END 16384           // PB[0, SCR_END): scratch launches (copies)
#define SEMR SCR_END            // PB[SEMR, SEMR+64): the semaphore release of the current pass
typedef struct { u32 a, b; } seg_t;
static u32 PF_NQ = 1;   // narrow prompt pass widths: multiples of this. PTQ1_0 (and any one-slot state): 4, so a model's plain
                        // (one-slot, NCS 2) and MTP (ring / 27B one-slot NCS 4) engines cut a prompt into the SAME passes
                        // (stage-2 run 20261214T0142Z: 9B PTQ1_0 plain vs MTP split on an odd prompt tail with "multiple of NCS")
static int PF_NARROW;   // BONSAI_PF_NARROW (default 1 since 2026-12-13, =0 reverts; P1): prompt passes shorter than PF on the PF kernels (S_PFN[w])
static seg_t S_PF[TMAX + 1], S_PFB, S_PFN[16], S_TRUNK, S_HEADG, S_HEADS, S_TAKE, S_TAIL;
// BONSAI_ND_ADAPT=1 (default with MTP, not 27B one-slot; greedy passes): each pass runs 1 or 2 drafts, picked by the host from the recent draft
// acceptance a (an EMA of "draft accepted, given the earlier drafts were", kept across requests) and the measured
// wall time of 2- and 3-column passes (EMAs; a 2-column time also rescales the 3-column estimate, so the ratio follows
// the context depth): 2 drafts when (1 + a + a^2) / t3 beats (1 + a) / t2 by 2% (hysteresis), 1 when it loses by 2%.
// Start: t2 23.5, t3 32.3 ms (laptop, short context; break-even a ~0.83). v1 (fixed thresholds 0.85 / 0.78, EMA reset
// per request): A/B 2026-12-07 short 1.013x, 8K 1.039x vs ND 1 (ND 2: 0.982x / 1.073x).
// The tail of a pass drafts for the next one, so the choice for pass p+1 is made before pass p is submitted.
// Output identical by construction (the trunk verifies every draft); only the drafts tried per pass change.
static int ND_ADAPT; static double NDA_EMA = 0.80, NDA_A = 0.125, NDA_T2 = 23.5, NDA_T3 = 32.3;
static seg_t S_TRUNK2, S_HEADG2, S_TAILV[2][2];
// BONSAI_ND_DEPTH0=1 (opt-in, B1 from the upstream study 2026-12-13, BeeLlama's profit controller): a third arm, depth 0 =
// 1-column greedy passes (trunk + head + the MTP tail without the chained draft, so the MTP layer's K/V stays complete and
// drafting can resume at once). Rates: depth 0 1 / t1, depth 1 (1 + a) / t2, depth 2 (1 + a + a^2) / t3. Hysteresis:
// enter only after NDA_MIN acceptance samples and when depth 0 beats the best drafting arm by NDA_MARGIN; while at depth
// 0 no drafts are verified, so every NDA_PROBE-th pass is a 2-column probe that refreshes a and t2 (its tokens count,
// its cost is part of the measured throughput); leave when the best drafting arm is at least as fast. Output identical
// by construction (every pass shape verifies its drafts; depth 0 has none). GEN G only.
static int NDA_D0, NDA_MIN = 32, NDA_PROBE = 8; static double NDA_T1 = 19.0, NDA_MARGIN = 0.05;
static int nda_in0, nda_since_probe; static u32 nda_nobs, nda_p0, nda_probes, nda_enter;
static seg_t S_TRUNK1, S_HEADG1, S_TAIL1;
// BONSAI_K2=1 (opt-in, K2 from the upstream study 2026-12-13, ik_llama-style prompt lookup): before a greedy adaptive pass
// the host looks for the longest earlier occurrence (>= BONSAI_K2_MIN tokens, default 4) of the newest tokens in the
// request's known tokens (prompt + generated) and, when it finds one, replaces the MTP drafts of the next pass with
// the two tokens that followed it (a 3-column pass). The drafts go into State.vtok[1..2] by one 16-byte copy of
// {d1, d2, vtok[3], nacc} (those four words are 16-byte aligned). Exact by construction: the trunk verifies every draft.
static u32 *seq;   // (defined below with the request state)
static int K2, K2_MIN = 4; static u32 *k2buf; static u64 k2buf_va; static seg_t S_K2;
static u32 k2_passes, k2_acc;
static int k2_find(u32 n, u32 *d) {   // known tokens seq[0..n]: drafts d[0..1] after the longest earlier match of the tail
    if (n < 3) return 0;
    u32 best = 0, bj = 0;
    for (u32 j = n - 1; j >= 2 && n - j < 4096; j--) {   // scan back over a bounded window (cheap next to a ~20 ms pass)
        if (seq[j] != seq[n] || seq[j - 1] != seq[n - 1] || seq[j - 2] != seq[n - 2]) continue;
        u32 m = 3; while (m < j + 1 && m < 64 && seq[j - m] == seq[n - m]) m++;
        if (j + 2 <= n && m > best) { best = m; bj = j; if (m >= 64) break; }
    }
    if (best < (u32)K2_MIN) return 0;
    d[0] = seq[bj + 1]; d[1] = seq[bj + 2]; return (int)best;
}
static seg_t S_HEADC, S_HEADC2, S_TAKE2;   // GEN C: argmax head + copy of st->amax to info[64..68); k_sv_take over 2 columns   // ND_ADAPT: T = 2 trunk / head; tail [T - 2][chain step for the next pass]
static seg_t seg_begin(void) { return (seg_t){PB.n, 0}; }
// profile: launch-record ranges of the profiled segments, and the timestamp releases after the segments
#define PR_MAX 16   // profiled segments (decode 3 + prefill 1 + BONSAI_LV verify shapes, lv_bench.h)
static int pr_seg[PR_MAX][2]; static seg_t pr_s[PR_MAX]; static const char *pr_lbl[PR_MAX]; static int pr_n;
static void pr_mark(const char *lbl, seg_t s, int r0) { if (sv_n >= 0 && pr_n < PR_MAX) { pr_lbl[pr_n] = lbl; pr_s[pr_n] = s; pr_seg[pr_n][0] = r0; pr_seg[pr_n][1] = sv_n; pr_n++; } }
static volatile u64 *pr_ts; static u64 pr_ts_va; static u32 pr_ts0, pr_tslen;
static void seg_end(seg_t *s) { s->b = PB.n; }
static void sub(seg_t s) { nvp_submit(&PB, s.a, s.b); }
// GPU busy / idle accounting (agent mode's ASCHED): time inside sem_submit_wait = a submitted pass running; time
// between two of them while SW_PENDING (an agent has work it could run) = host-side gap, the GPU sits idle
static double SW_BUSY, SW_IDLE, SW_GAPMAX, SW_LAST; static int SW_PENDING;
static void sem_submit_wait(const char *what) {
    double sw_t = now_s();
    if (SW_PENDING && SW_LAST > 0) { double g = sw_t - SW_LAST; SW_IDLE += g; if (g > SW_GAPMAX) SW_GAPMAX = g; }
    u32 save = PB.n; PB.n = SEMR; pb_sem_release(&PB, SEM_VA, ++SEQ); u32 e = PB.n; PB.n = save;
    wmb(); nvp_submit(&PB, SEMR, e);
    // spin briefly, then poll every 50 us: a pass takes ~10-30 ms, and a core spinning for the whole
    // generation heats the laptop's CPU for nothing
    double t0 = now_s();
    while ((int32_t)(*SEM - SEQ) < 0) {
        double dt = now_s() - t0;
        if (dt > 60.0) nvp_wait(SEM, SEQ, 0.0, what);   // reports the timeout and exits
        if (dt > 2e-4) usleep(50);
    }
    SW_LAST = now_s(); SW_BUSY += SW_LAST - sw_t;
}
// decode tail: MTP over the Tc columns (draft 1 for the next pass), optionally the chained step (draft 2), accept
static void emit_tail(u32 Tc, int chain) {
    params_t p;
    if (MTP) {
        EM_CHAIN = chain;
        kcopy(hnT, hT, (u64)Tc * D * 4);
        emit_mtp(0, Tc, 0);
        if (chain) emit_mtp(1, 1, 0);
        if (chain && ND == 3) {   // third draft: chain step 1's MTP hidden (hnT column 0) -> hc, one position further
            kcopy(hnT, hc, (u64)D * 4);
            p = (params_t){0}; P_u64(&p, st_va); P_u32(&p, 1); LA("k_sv_posadd", 1, 1, 32, 0, &p);
            emit_mtp(2, 1, 0);
        }
        if (PM) { p = (params_t){0}; P_u64(&p, st_va); P_u32(&p, -1); LA("k_sv_setpend", 1, 1, 32, 0, &p); }   // pending iff the draft was accepted
        EM_CHAIN = ND >= 2;
    } else { p = (params_t){0}; P_u64(&p, st_va); P_u64(&p, info_va); P_u32(&p, Tc); P_u32(&p, 0); LA("k_sv_accept", 1, 1, 32, 0, &p); }
}
static void build_segments(void) {
    PB.n = SEMR + 64; QP.used = 0;
    params_t p;
    int r0;
    for (u32 t = 1; t <= TMAXR; t++) {   // prompt passes: trunk over t prompt columns (+ MTP KV), no head
        S_PF[t] = seg_begin();
        emit_trunk(t);
        p = (params_t){0}; P_u64(&p, st_va); P_u64(&p, zin); P_u32(&p, t); LA("k_sv_take", 1, 1, 32, 0, &p);   // nxt = next prompt tokens
        if (MTP) emit_mtp(0, t, 1);
        p = (params_t){0}; P_u64(&p, st_va); P_u64(&p, info_va); P_u32(&p, t); P_u32(&p, 0); LA("k_sv_accept", 1, 1, 32, 0, &p);
        if (PM) { p = (params_t){0}; P_u64(&p, st_va); P_u32(&p, 0); LA("k_sv_setpend", 1, 1, 32, 0, &p); }   // the pass applied any pending update
        seg_end(&S_PF[t]);
    }
    if (PF) for (u32 w = PF; w >= 1; w--) {   // batched prefill pass of w prompt columns (w = PF; BONSAI_PF_NARROW: also 1..PF-1):
        // state in place in slot `ring`, KV, then MTP KV in groups of 4. The narrow passes run the same kernels with
        // the 16-column GEMM for every width (PC.g16), so a column's result does not depend on the pass width
        if (w < PF && (!PF_NARROW || w % PF_NQ)) continue;   // widths that keep pos mod NCS (one-slot state), see PF_NQ
        int prof = w == PF, sv_keep = sv_n;
        if (!prof) sv_n = -1;   // the profile covers the PF pass only
        int r0_pf = sv_n;
        seg_t sg = seg_begin();
        if (sv_n >= 0) pf_rec_n = 0;
        if (PM) {   // apply the pending draft-column update, then conv slot = pos & 3
            p = (params_t){0}; P_u64(&p, st_va); P_u64(&p, sslots); P_u64(&p, (u64)NVH * 128 * 128); P_u64(&p, pendb); P_u64(&p, (u64)NVH * PM_PEND);
            LA("k_delta_commit", NVH, NREC, 512, 0, &p);
            p = (params_t){0}; P_u64(&p, st_va); P_u32(&p, 0); LA("k_sv_setpend", 1, 1, 32, 0, &p);
            p = (params_t){0}; P_u64(&p, st_va); P_u32(&p, NCS); LA("k_sv_ring_mod", 1, 1, 32, 0, &p);
        } else if (IP) { p = (params_t){0}; P_u64(&p, st_va); LA("k_sv_ring_par", 1, 1, 32, 0, &p); }   // conv slot = pos & 1
        int nl = pf_emit_pass(&PC, w);
        if (pf_rec_n >= 0) {   // the pass builder records its own launches: merge them into the profile list
            if (pf_rec_n >= PF_REC_MAX) DIE("profile: too many prefill launches");
            for (int i = 0; i < pf_rec_n && sv_n < SV_REC_MAX; i++) { sv_lb[sv_n] = pf_rec_lb[i]; sv_nm[sv_n++] = pf_rec_name[i]; }
            pf_rec_n = -1;
        }
        if (!MTP) { p = (params_t){0}; P_u64(&p, st_va); P_u64(&p, info_va); P_u32(&p, w); P_u32(&p, w); LA("k_sv_pf_adv", 1, 1, 32, 0, &p); }
        else for (u32 c0 = 0; c0 < w; c0 += TMAX) {
            u32 tc = w - c0 < TMAX ? w - c0 : TMAX;
            kcopy(hpf + (u64)c0 * D * 4, hnT, (u64)tc * D * 4);
            p = (params_t){0}; P_u64(&p, st_va); P_u64(&p, zin); P_u32(&p, tc); LA("k_sv_take", 1, 1, 32, 0, &p);   // nxt = next prompt tokens
            emit_mtp(0, tc, 1);
            p = (params_t){0}; P_u64(&p, st_va); P_u64(&p, info_va); P_u32(&p, tc); P_u32(&p, c0 + tc == w ? w : 0); LA("k_sv_pf_adv", 1, 1, 32, 0, &p);
        }
        seg_end(&sg);
        if (prof) { S_PFB = sg; pr_mark("prefill pass", S_PFB, r0_pf); printf("[serve] prefill pass of %u tokens: %d trunk launches\n", PF, nl); }
        else { S_PFN[w] = sg; sv_n = sv_keep; if (w == 1 || ((IP || PM) && w == NCS)) printf("[serve] narrow prefill passes (BONSAI_PF_NARROW): widths 1..%u on the 16-column GEMM\n", PF - 1); }
    }
    r0 = sv_n; S_TRUNK = seg_begin(); emit_trunk(T); seg_end(&S_TRUNK); pr_mark("decode trunk", S_TRUNK, r0);
    r0 = sv_n; S_HEADG = seg_begin();
    gemvch("arg", OUT, st_va, T, TW_HEAD);
    p = (params_t){0}; P_u64(&p, st_va); P_u32(&p, T); LA("k_spec_amax", 1, 1, 32, 0, &p);
    seg_end(&S_HEADG); pr_mark("decode head (greedy)", S_HEADG, r0);
    S_HEADS = seg_begin();
    gemvc("set", OUT, logits, T);
    p = (params_t){0}; P_u64(&p, logits); P_u32(&p, V); P_u32(&p, TOPK); P_u64(&p, cand_va); LA("k_topk_partial", NB, T, 1024, 0, &p);
    seg_end(&S_HEADS);
    S_TAKE = seg_begin();
    p = (params_t){0}; P_u64(&p, st_va); P_u64(&p, hostin_va); P_u32(&p, T); LA("k_sv_take", 1, 1, 32, 0, &p);
    seg_end(&S_TAKE);
    if (offsetof(struct State, amax) % 16) DIE("State.amax not 16-byte aligned");
    S_HEADC = seg_begin();   // GEN C: the greedy head, then st->amax (16 bytes) -> info[64..68) for the host
    gemvch("arg", OUT, st_va, T, TW_HEAD);
    p = (params_t){0}; P_u64(&p, st_va); P_u32(&p, T); LA("k_spec_amax", 1, 1, 32, 0, &p);
    kcopy(st_va + offsetof(struct State, amax), info_va + 64 * 4, 16);
    seg_end(&S_HEADC);
    r0 = sv_n; S_TAIL = seg_begin(); emit_tail(T, ND >= 2); seg_end(&S_TAIL); pr_mark("decode tail (MTP + accept)", S_TAIL, r0);
    if (ND_ADAPT) {   // the other greedy pass shapes: T = 2 trunk + head, and the tails with / without the chained draft
        S_TRUNK2 = seg_begin(); emit_trunk(2); seg_end(&S_TRUNK2);
        S_HEADG2 = seg_begin();
        gemvch("arg", OUT, st_va, 2, TW_HEAD);
        p = (params_t){0}; P_u64(&p, st_va); P_u32(&p, 2); LA("k_spec_amax", 1, 1, 32, 0, &p);
        seg_end(&S_HEADG2);
        S_HEADC2 = seg_begin();
        gemvch("arg", OUT, st_va, 2, TW_HEAD);
        p = (params_t){0}; P_u64(&p, st_va); P_u32(&p, 2); LA("k_spec_amax", 1, 1, 32, 0, &p);
        kcopy(st_va + offsetof(struct State, amax), info_va + 64 * 4, 16);
        seg_end(&S_HEADC2);
        S_TAKE2 = seg_begin();
        p = (params_t){0}; P_u64(&p, st_va); P_u64(&p, hostin_va); P_u32(&p, 2); LA("k_sv_take", 1, 1, 32, 0, &p);
        seg_end(&S_TAKE2);
        if (K2) {   // host drafts -> State.vtok[1..2] (16-byte window vtok[1..3], nacc)
            if ((offsetof(struct State, vtok) + 4) % 16 || offsetof(struct State, nacc) != offsetof(struct State, vtok) + 16) DIE("K2: State layout changed");
            S_K2 = seg_begin(); kcopy(k2buf_va, st_va + offsetof(struct State, vtok) + 4, 16); seg_end(&S_K2);
        }
        if (NDA_D0) {   // depth 0: 1-column trunk + greedy head + MTP tail (draft 1 only)
            S_TRUNK1 = seg_begin(); emit_trunk(1); seg_end(&S_TRUNK1);
            S_HEADG1 = seg_begin();
            gemvch("arg", OUT, st_va, 1, TW_HEAD);
            p = (params_t){0}; P_u64(&p, st_va); P_u32(&p, 1); LA("k_spec_amax", 1, 1, 32, 0, &p);
            seg_end(&S_HEADG1);
            S_TAIL1 = seg_begin(); emit_tail(1, 0); seg_end(&S_TAIL1);
        }
        for (u32 t = 2; t <= 3; t++)
            for (int c = 0; c < 2; c++) {
                if (t == 3 && c == 1) { S_TAILV[1][1] = S_TAIL; continue; }
                S_TAILV[t - 2][c] = seg_begin(); emit_tail(t, c); seg_end(&S_TAILV[t - 2][c]);
            }
    }
    lv_build();   // BONSAI_LV=1: long-verify segments (NCM bridge B0); nothing without it
    if (sv_n >= 0) {   // timestamp releases for the profile: one per launch of the largest segment, + 1
        int mx = 0; for (int i = 0; i < pr_n; i++) if (pr_seg[i][1] - pr_seg[i][0] > mx) mx = pr_seg[i][1] - pr_seg[i][0];
        pr_ts = nvp_sys(((u64)(mx + 2) * 16 + 4095) & ~4095ull); pr_ts_va = (u64)(uintptr_t)pr_ts;
        pr_ts0 = PB.n;
        for (int j = 0; j <= mx; j++) {   // 16-byte release: payload + GPU ns timer, waits for idle (as prof.h)
            u64 va = pr_ts_va + 16ull * j;
            pb_mthd(&PB, 0, C06F_SEMAPHOREA, 4); pb_push(&PB, (u32)(va >> 32)); pb_push(&PB, (u32)va); pb_push(&PB, 0x7000u + j); pb_push(&PB, 0x2u);
        }
        pr_tslen = (PB.n - pr_ts0) / (mx + 1);
    }
    wmb();
    printf("[serve] pushbuffer %u dwords, QMD pool %u KiB of %u\n", PB.n, QP.used >> 10, QP.cap >> 10);
    PB.n = 0;
}

// ---- host-side cache bookkeeping ----
static u32 *seq;          // seq[i] = token at position i (known prompt + generated)
static u32 live_n;        // positions [0, live_n) are processed: KV + state (slot `ring`) valid
static u32 ring;          // current ring slot
static u32 hv[4];         // State.vtok as of the last pass
typedef struct { u64 va; u32 n; u64 used; } ck_t;   // state after n processed tokens of seq
static ck_t *CK; static int NCK; static u64 ck_clock; static u64 ck_bytes;
static u32 ck_req[8]; static int n_ck_req;
static u64 conv_slot(u32 r, u32 s) { return cslots + ((u64)r * NCS + s) * 3 * CC * 4; }
static u64 s_slot(u32 r, u32 s) { return sslots + ((u64)r * NSS + (NSS == 1 ? 0 : s)) * NVH * 128 * 128 * 4; }   // in place: one slot
static u32 ring_after(u32 rb, u32 k) { return IP ? live_n & (NCS - 1) : (rb + k) % NRING; }   // call after live_n is updated
// copy the recurrent state of every layer between ring slot `slot` and checkpoint buffer `ck`
static void ck_xfer(u64 ck, u32 slot, int save) {
    u32 qs = QP.used; PB.n = 0;
    u64 cb = 3ull * CC * 4, sb = (u64)NVH * 128 * 128 * 4;
    for (u32 r = 0; r < NREC; r++) {
        u64 c0 = ck + r * (cb + sb), s0 = c0 + cb;
        if (save) { kcopy(conv_slot(r, slot), c0, cb); kcopy(s_slot(r, slot), s0, sb); }
        else { kcopy(c0, conv_slot(r, slot), cb); kcopy(s0, s_slot(r, slot), sb); }
    }
    run_now(0); QP.used = qs;
}
static void ck_save(u32 n, u32 slot) {
    if (!NCK || (PM && PEND)) return;   // PM: only states without a pending draft update are saved (after prompt passes)
    for (int i = 0; i < NCK; i++) if (CK[i].n == n && CK[i].used) { CK[i].used = ++ck_clock; return; }
    int vi = 0; for (int i = 1; i < NCK; i++) if (CK[i].used < CK[vi].used) vi = i;
    ck_xfer(CK[vi].va, slot, 1); CK[vi].n = n; CK[vi].used = ++ck_clock;
}
// after a pass that took positions [pb, pa) with ring slot rb: save requested checkpoints in that range
static void ck_after_pass(u32 pb, u32 pa, u32 rb) {
    if (IP) { for (int i = 0; i < n_ck_req; i++) if (ck_req[i] == pa) ck_save(pa, pa & (NCS - 1)); return; }   // only the state after the pass exists
    for (int i = 0; i < n_ck_req; i++) { u32 n = ck_req[i]; if (n > pb && n <= pa) ck_save(n, (rb + 1 + (n - 1 - pb)) % NRING); }
}
static struct State *hst;
static void write_state(u32 np, u32 pos, u32 from) {   // header + prompt[from..np)
    u64 pva = hst->prompt_va, ova = hst->out_va;
    memset(hst, 0, sizeof *hst); hst->prompt_va = pva; hst->out_va = ova;
    hst->n_prompt = np; hst->pos = pos; hst->ring = ring; hst->token = dtok(seq[pos]); hst->pend = PEND;
    for (u32 c = 0; c < 4; c++) hv[c] = hst->vtok[c] = pos + c < np ? dtok(seq[pos + c]) : 0;
    PB.n = 0;
    copy_to_gpu(st_va, hst, (sizeof *hst + 15) & ~15ull);
    u32 a = from & ~3u, b = (np + 3) & ~3u;   // seq has max_ctx + 16 entries, so the rounded slice stays inside
    if (b > a && IMG_ROWS) {   // image rows -> BONSAI_IMG_PAD in the device prompt (vis carries the rows)
        static u32 *dseq; if (!dseq) dseq = malloc(4ull * (MAXCTX + 16));
        for (u32 i = a; i < b; i++) dseq[i] = dtok(seq[i]);
        copy_to_gpu(hst->prompt_va + 4ull * a, dseq + a, 4ull * (b - a));
    } else if (b > a) copy_to_gpu(hst->prompt_va + 4ull * a, seq + a, 4ull * (b - a));
}

// PROF: time every launch of the profiled segments with GPU timestamps (3 runs each, medians per kernel name).
// Runs the decode segments, then the prefill pass, from the current State: that advances pos and leaves the
// caches inconsistent, so the engine forgets them afterwards (as RESET).
static int pr_cmp(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
static double pr_med(double *v, int n) { qsort(v, n, sizeof(double), pr_cmp); return n & 1 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]); }
static void cmd_prof(void) {
    if (sv_n < 0) { printf("ERR profiling needs BONSAI_SV_PROFILE=1\n"); fflush(stdout); return; }
    enum { REPS = 3 };
    printf("[prof] context: pos %u of %u\n", live_n, MAXCTX);
    for (int sg = 0; sg < pr_n; sg++) {
        int j0 = pr_seg[sg][0], n = pr_seg[sg][1] - j0;
        if (n <= 0) continue;
        static double dur[SV_REC_MAX][REPS]; double tot[REPS];
        for (int r = 0; r < REPS; r++) {
            for (int j = 0; j <= n; j++) pr_ts[2 * j] = 0;
            wmb();
            nvp_submit(&PB, pr_ts0, pr_ts0 + pr_tslen);
            for (int j = 0; j < n; j++) {
                u32 a = sv_lb[j0 + j], b = j + 1 < n ? sv_lb[j0 + j + 1] : pr_s[sg].b;
                nvp_submit(&PB, a, b); nvp_submit(&PB, pr_ts0 + (j + 1) * pr_tslen, pr_ts0 + (j + 2) * pr_tslen);
            }
            nvp_wait((volatile u32 *)&pr_ts[2 * n], 0x7000u + n, 60.0, "profile");
            for (int j = 0; j < n; j++) dur[j][r] = (pr_ts[2 * j + 3] - pr_ts[2 * j + 1]) / 1e3;
            tot[r] = (pr_ts[2 * n + 1] - pr_ts[1]) / 1e3;
        }
        const char *nm[128]; double sum[128][REPS]; int cnt[128], nn = 0;
        memset(sum, 0, sizeof sum);
        for (int j = 0; j < n; j++) {
            int k = 0; while (k < nn && strcmp(nm[k], sv_nm[j0 + j])) k++;
            if (k == nn) { if (nn == 128) continue; nm[nn] = sv_nm[j0 + j]; cnt[nn] = 0; nn++; }
            cnt[k]++; for (int r = 0; r < REPS; r++) sum[k][r] += dur[j][r];
        }
        double tm = pr_med(tot, REPS);
        printf("[prof] %s: %d launches, %.0f us on the GPU (median of %d runs, timestamp after every launch)\n", pr_lbl[sg], n, tm, REPS);
        for (int k = 0; k < nn; k++) {
            double m = pr_med(sum[k], REPS);
            printf("[prof]   %-22s x%4d %9.0f us %5.1f%% %8.1f us/launch\n", nm[k], cnt[k], m, 100 * m / tm, m / cnt[k]);
        }
    }
    live_n = 0; for (int i = 0; i < NCK; i++) CK[i].used = 0;
    printf("OK prof\n"); fflush(stdout);
}

// ---- stdin line reader ----
static char *ibuf; static size_t ilen, icap;
static char *line_get(int timeout_ms) {   // NULL on timeout; exits on EOF
    for (;;) {
        char *nl = ilen ? memchr(ibuf, '\n', ilen) : NULL;
        if (nl) {
            size_t n = nl - ibuf + 1; static char *out; static size_t ocap;
            if (n > ocap) { ocap = n * 2; out = realloc(out, ocap); }
            memcpy(out, ibuf, n - 1); out[n - 1] = 0;
            memmove(ibuf, ibuf + n, ilen - n); ilen -= n;
            return out;
        }
        struct pollfd pf = {0, POLLIN, 0};
        int r = poll(&pf, 1, timeout_ms);
        if (r == 0) return NULL;
        if (icap - ilen < 65536) { icap = icap * 2 + 65536; ibuf = realloc(ibuf, icap); }
        ssize_t k = read(0, ibuf + ilen, icap - ilen);
        if (k <= 0) { fprintf(stderr, "[serve] stdin closed, exiting\n"); exit(0); }
        ilen += k;
    }
}
static u32 parse_list(char **s, u32 *out, u32 max) {   // "a,b,c" or "-"
    u32 n = 0; char *p = *s; while (*p == ' ') p++;
    if (*p == '-') { p++; *s = p; return 0; }
    while (*p && *p != ' ') { u32 v = strtoul(p, &p, 10); if (n < max) out[n] = v; n++; if (*p == ',') p++; }
    *s = p; return n;
}

static int PASS_LOG;   // BONSAI_PASS_LOG=1: one "[pass]" / "[prompt]" line per pass on stdout (identity tests: which pass shape made which token)
static int DBG = -1;   // BONSAI_SV_DEBUG=n: trace the first n passes of each GEN (State, logits argmax, candidates, picks)
static void dbg_state(const char *tag) {
    static struct State h; PB.n = 0; gpu_read(&h, st_va, sizeof h);
    printf("[dbg] %s: pos %u ring %u n_prompt %u vtok %u,%u,%u,%u amax %u,%u,%u nxt %u,%u,%u | host live %u ring %u hv %u,%u,%u\n", tag,
           h.pos, h.ring, h.n_prompt, h.vtok[0], h.vtok[1], h.vtok[2], h.vtok[3], h.amax[0], h.amax[1], h.amax[2], h.nxt[0], h.nxt[1], h.nxt[2],
           live_n, ring, hv[0], hv[1], hv[2]);
}
static void dbg_logits(float cs[][4096 * 2]) {
    static float *lg; if (!lg) lg = malloc((u64)TMAX * V * 4 + 64);
    PB.n = 0; gpu_read(lg, logits, ((u64)T * V * 4 + 15) & ~15ull);
    for (u32 c = 0; c < T; c++) {
        u32 bi = 0; for (u32 i = 1; i < V; i++) if (lg[(u64)c * V + i] > lg[(u64)c * V + bi]) bi = i;
        u32 id; memcpy(&id, &cs[c][1], 4);
        printf("[dbg]   col %u: logits argmax %u (%.4f), candidate top %u (%.4f), logits[cand] %.4f\n", c, bi, lg[(u64)c * V + bi], id, cs[c][0], lg[(u64)c * V + id]);
    }
}
static u32 np_req;        // known tokens of the current request
static int is_stop(u32 t, const u32 *stops, u32 ns) { for (u32 i = 0; i < ns; i++) if (stops[i] == t) return 1; return 0; }
static int cand_cmp(const void *a, const void *b) { float x = ((const float *)a)[0], y = ((const float *)b)[0]; return x < y ? 1 : x > y ? -1 : 0; }

// host pick over the candidates of the head pass just run (S_HEADS, Tc columns used): S/K/E, then P (-> hostin,
// returns n), W (resend all) or X (returns -1)
static int host_exchange(u32 Tc, int dbg_on) {
    static char obuf[1 << 16];
    int want_all = 0;
    static float cs[TMAX][4096 * 2];
    u32 nc = NB * TOPK;
    for (u32 c = 0; c < Tc; c++) { memcpy(cs[c], cand + (u64)c * nc * 2, nc * 8); qsort(cs[c], nc, 8, cand_cmp); }
    if (dbg_on) dbg_logits(cs);
    for (;;) {
        int o = snprintf(obuf, sizeof obuf, "S %u", Tc);
        for (u32 c = 1; c < Tc; c++) o += snprintf(obuf + o, sizeof obuf - o, " %u", hv[c]);
        puts(obuf);
        u32 nsend = want_all ? nc : 64;
        for (u32 c = 0; c < Tc; c++) {
            o = snprintf(obuf, sizeof obuf, "K %u", c);
            for (u32 i = 0; i < nsend && o < (int)sizeof obuf - 40; i++) {
                u32 id; memcpy(&id, &cs[c][2 * i + 1], 4);
                o += snprintf(obuf + o, sizeof obuf - o, " %u:%.5g", id, cs[c][2 * i]);
            }
            puts(obuf);
        }
        if (KQ_LSE) { kq_lse(logits, Tc, V); for (u32 c = 0; c < Tc; c++) printf("Z %u %.6f\n", c, KQ_LSEV[c]); }   // PR 33/43 LSE command
        puts("E"); fflush(stdout);
        char *ln = line_get(-1);
        if (ln[0] == 'W') { want_all = 1; continue; }
        if (ln[0] == 'X') return -1;
        if (ln[0] != 'P') DIE("sampled pass: expected P/W/X, got '%.40s'", ln);
        char *q = ln + 1; u32 n = strtoul(q, &q, 10);
        if (n < 1 || n > Tc) DIE("P: %u tokens", n);
        for (u32 i = 0; i < n; i++) hostin[i] = strtoul(q, &q, 10);
        for (u32 i = n; i < 4; i++) hostin[i] = 0;
        hostin[4] = n; wmb();
        if (KQ_LSE) { for (u32 i = 0; i < n; i++) printf("Y %u %.6f\n", i, kq_logit(logits, i, V, hostin[i])); fflush(stdout); }
        return (int)n;
    }
}
// GEN: prompt passes, then decode passes until a stop token, max_new, the context end, STOP (greedy) or X (sampled)
static void cmd_gen(char *args) {
    char mode = 0; u32 max_new = 0; u32 stops[64]; u32 ns;
    if (!np_req) { printf("ERR no SEQ yet\n"); fflush(stdout); return; }
    while (*args == ' ') args++;
    mode = *args++; max_new = strtoul(args, &args, 10); ns = parse_list(&args, stops, 64); if (ns > 64) ns = 64;
    if (mode != 'G' && mode != 'S' && mode != 'C') { printf("ERR mode\n"); fflush(stdout); return; }
    if (mode == 'C' && (!MTP || TW_HEAD.rows != V)) mode = 'S';   // C needs the full-vocabulary greedy head (and MTP shapes); S is its exact superset
    u32 np = np_req;
    double t0 = now_s(), t_first = 0;
    u32 pre0 = live_n;
    // prompt passes: every position before the last prompt token
    while (live_n + 1 < np) {
        if (PF && live_n + PF + 1 <= np) {   // a batched pass, unless a checkpoint falls strictly inside it
            int inside = 0; for (int i = 0; i < n_ck_req; i++) if (ck_req[i] > live_n && ck_req[i] < live_n + PF) inside = 1;
            if (!inside) {
                u32 pb = live_n;
                sub(S_PFB); sem_submit_wait("prefill pass");
                if (info[0] != pb || info[2] != pb + PF || info[3] != ring) DIE("prefill pass: pos %u -> %u ring %u, expected %u -> %u ring %u", info[0], info[2], info[3], pb, pb + PF, ring);
                live_n = info[2]; PEND = 0;
                if (PASS_LOG) printf("[prompt] pos %u cols %u kind pf\n", pb, PF);
                for (int c = 0; c < 4; c++) hv[c] = info[8 + c];
                for (int i = 0; i < n_ck_req; i++) if (ck_req[i] == live_n) ck_save(live_n, ring);
                continue;
            }
        }
        if (PF && PF_NARROW) {   // the rest of the prompt (or up to the next checkpoint) as one narrow PF-kernel pass
            u32 w = np - 1 - live_n; if (w >= PF) w = PF - 1;
            for (int i = 0; i < n_ck_req; i++) if (ck_req[i] > live_n && ck_req[i] - live_n < w) w = ck_req[i] - live_n;
            w -= w % PF_NQ;
            if (w >= 1 && S_PFN[w].b > S_PFN[w].a) {
                u32 pb = live_n;
                sub(S_PFN[w]); sem_submit_wait("narrow prefill pass");
                if (info[0] != pb || info[2] != pb + w || info[3] != ring) DIE("narrow prefill pass: pos %u -> %u ring %u, expected %u -> %u ring %u", info[0], info[2], info[3], pb, pb + w, ring);
                live_n = info[2]; PEND = 0;
                if (PASS_LOG) printf("[prompt] pos %u cols %u kind pfn\n", pb, w);
                for (int c = 0; c < 4; c++) hv[c] = info[8 + c];
                for (int i = 0; i < n_ck_req; i++) if (ck_req[i] == live_n) ck_save(live_n, ring);
                continue;
            }
        }
        u32 tp = np - 1 - live_n; if (tp > TMAXR) tp = TMAXR;
        if (PF) for (int i = 0; i < n_ck_req; i++) if (ck_req[i] > live_n && ck_req[i] - live_n < tp) tp = ck_req[i] - live_n;   // end at the next checkpoint, then batch again
        sub(S_PF[tp]); sem_submit_wait("prompt pass");
        u32 pb = info[0], k = info[1], rb = info[3];
        if (pb != live_n || k != tp) DIE("prompt pass: pos %u k %u, expected %u %u", pb, k, live_n, tp);
        live_n = info[2]; ring = ring_after(rb, k); PEND = 0;
        if (PASS_LOG) printf("[prompt] pos %u cols %u kind cols\n", pb, k);
        for (int c = 0; c < 4; c++) hv[c] = info[8 + c];
        ck_after_pass(pb, live_n, rb);
    }
    u32 ngen = 0, passes = 0, drafted = 0, accepted = 0, n_t3 = 0; const char *reason = "length";
    static char obuf[1 << 16];
    // ND_ADAPT: this pass's column count, and whether its tail drafts a second token (= the next pass runs 3 columns).
    // The first decode pass has no real drafts yet (the prompt passes leave none), so it runs 2 columns.
    int ada = ND_ADAPT && (mode == 'G' || mode == 'C'); u32 Tp = ada ? 2 : T; int want2 = 0;
    if (ada) want2 = 0;
    for (;;) {
        if (live_n + Tp + 1 > MAXCTX) { reason = "length"; break; }
        u32 pb = live_n, rb = ring, cols_used = ((ada && mode == 'G') || mode == 'C') ? Tp : T;
        int dbg_on = DBG > 0 && passes < (u32)DBG;
        if (dbg_on) dbg_state(mode == 'G' ? "G pass, before" : "S pass, before");
        double tpass = 0;
        int k2_on = 0;
        if (K2 && ada && mode == 'G' && Tp >= 2 && live_n >= np && live_n + 4 <= MAXCTX) {   // prompt-lookup drafts
            u32 d[2];
            if (k2_find(live_n, d) && (d[0] != hv[1] || Tp < 3 || d[1] != hv[2])) {
                k2buf[0] = d[0]; k2buf[1] = d[1]; k2buf[2] = hv[3]; k2buf[3] = info[1]; wmb();   // nacc of the last (decode) pass, unchanged
                sub(S_K2); hv[1] = d[0]; hv[2] = d[1]; Tp = 3; k2_on = 1; k2_passes++;
                cols_used = Tp;
            }
        }
        if (ada && mode == 'G') {   // GEN C adapts too, in its own branch below
            double ta = now_s();
            if (Tp == 1) { sub(S_TRUNK1); sub(S_HEADG1); sub(S_TAIL1); }
            else { sub(Tp == 3 ? S_TRUNK : S_TRUNK2); sub(Tp == 3 ? S_HEADG : S_HEADG2); sub(S_TAILV[Tp - 2][want2]); }
            sem_submit_wait("decode pass");
            tpass = (now_s() - ta) * 1e3;
        } else if (mode == 'G') {
            sub(S_TRUNK); sub(S_HEADG); sub(S_TAIL); sem_submit_wait("decode pass");
        } else if (mode == 'C') {
            double ta = now_s();
            sub(Tp == T ? S_TRUNK : S_TRUNK2); sub(Tp == T ? S_HEADC : S_HEADC2); sem_submit_wait("constrained pass (head)");
            double tg = now_s() - ta;
            int o = snprintf(obuf, sizeof obuf, "A %u", Tp);
            for (u32 c = 0; c < Tp; c++) o += snprintf(obuf + o, sizeof obuf - o, " %u", info[64 + c]);
            for (u32 c = 1; c < Tp; c++) o += snprintf(obuf + o, sizeof obuf - o, " %u", hv[c]);
            puts(obuf); fflush(stdout);
            char *ln = line_get(-1);
            int decided;
            if (ln[0] == 'X') decided = -1;
            else if (ln[0] == 'W') {   // argmax 0 breaks the schema: full logits + candidates, as an S pass
                double tb = now_s();
                sub(S_HEADS); sem_submit_wait("constrained pass (candidates)");
                tg += now_s() - tb;
                decided = host_exchange(Tp, dbg_on);
            } else if (ln[0] == 'P') {
                char *q = ln + 1; u32 n = strtoul(q, &q, 10);
                if (n < 1 || n > Tp) DIE("P: %u tokens", n);
                for (u32 i = 0; i < n; i++) hostin[i] = strtoul(q, &q, 10);
                for (u32 i = n; i < 4; i++) hostin[i] = 0;
                hostin[4] = n; wmb(); decided = (int)n;
            } else DIE("constrained pass: expected P/W/X, got '%.40s'", ln);
            if (decided < 0) { reason = "stop"; break; }
            double tc = now_s();
            sub(Tp == T ? S_TAKE : S_TAKE2); sub(ada ? S_TAILV[Tp - 2][want2] : S_TAIL); sem_submit_wait("constrained pass (tail)");
            tpass = (tg + now_s() - tc) * 1e3;   // GPU passes only: the host's wait does not steer the draft count
            if (info[1] != (u32)decided) DIE("constrained pass accepted %u of %d decided tokens", info[1], decided);
        } else {
            sub(S_TRUNK); sub(S_HEADS); sem_submit_wait("sampled pass (head)");
            int decided = host_exchange(T, dbg_on);
            if (decided < 0) { reason = "stop"; break; }
            sub(S_TAKE); sub(S_TAIL); sem_submit_wait("sampled pass (tail)");
            if (info[1] != (u32)decided) DIE("sampled pass accepted %u of %d decided tokens", info[1], decided);
        }
        u32 k = info[1];
        if (PASS_LOG) printf("[pass] %u mode %c pos %u cols %u accepted %u\n", passes, mode, pb, cols_used, k);
        if (dbg_on) { printf("[dbg]   after: info pos %u k %u newpos %u ring %u amax %u,%u,%u next vtok %u,%u,%u\n", info[0], info[1], info[2], info[3],
                             info[4], info[5], info[6], info[8], info[9], info[10]); dbg_state("after"); }
        if (info[0] != pb) DIE("pass at pos %u, expected %u", info[0], pb);
        live_n = info[2]; ring = ring_after(rb, k); passes++; PEND = PM && k == 2;
        for (int c = 0; c < 4; c++) hv[c] = info[8 + c];
        ck_after_pass(pb, live_n, rb);
        if (!t_first) t_first = now_s();
        if (pb >= np) { drafted += Tp - 1; accepted += k - 1; }
        if (k2_on) k2_acc += k - 1;
        if (ada) {   // update the acceptance EMA from this pass's drafts (draft c is seen only if drafts < c were accepted)
            if (pb >= np && !k2_on) {   // (prompt-lookup passes measure the lookup, not MTP: kept out of the EMAs)
                n_t3 += Tp == 3;
                for (u32 c = 1; c < Tp && c <= k; c++) { NDA_EMA += NDA_A * ((k > c ? 1.0 : 0.0) - NDA_EMA); nda_nobs++; }
                nda_p0 += Tp == 1;
            }
            if (pb >= np && tpass > 0 && !k2_on) {   // pass time EMAs (a 2-column pass rescales the 3- and 1-column estimates too)
                if (Tp == 2) { double n2 = NDA_T2 + 0.25 * (tpass - NDA_T2); NDA_T3 *= n2 / NDA_T2; NDA_T1 *= n2 / NDA_T2; NDA_T2 = n2; }
                else if (Tp == 1) NDA_T1 += 0.25 * (tpass - NDA_T1);
                else NDA_T3 += 0.25 * (tpass - NDA_T3);
            }
            Tp = Tp == 1 ? 2 : want2 ? 3 : 2;   // the tail just run drafted for this many columns (the 1-column tail: one draft)
            double a = NDA_EMA, r1 = (1 + a) / NDA_T2, r2 = (1 + a + a * a) / NDA_T3;
            want2 = want2 ? r2 > 0.98 * r1 : r2 > 1.02 * r1;
            if (NDA_D0 && mode == 'G') {   // depth-0 arm with hysteresis and probes
                double r0 = 1.0 / NDA_T1, rb = r1 > r2 ? r1 : r2;
                if (!nda_in0 && nda_nobs >= (u32)NDA_MIN && r0 > rb * (1 + NDA_MARGIN)) { nda_in0 = 1; nda_since_probe = 0; nda_enter++; }
                else if (nda_in0 && rb >= r0) nda_in0 = 0;
                if (nda_in0) {
                    if (++nda_since_probe >= NDA_PROBE) { nda_since_probe = 0; nda_probes++; Tp = 2; want2 = 0; }   // probe: 1 draft
                    else { Tp = 1; want2 = 0; }
                }
            }
        }
        // generated tokens: column c's pick is the token at position pb + c + 1
        int o = snprintf(obuf, sizeof obuf, "T"); int stop = 0; u32 c_last = 0;
        for (u32 c = 0; c < k; c++) {
            u32 t = info[4 + c];
            seq[pb + c + 1] = t;
            if (ngen < max_new && !stop) { o += snprintf(obuf + o, sizeof obuf - o, " %u", t); ngen++; c_last = c; if (is_stop(t, stops, ns)) stop = 1; }
        }
        puts(obuf); fflush(stdout);
        if (stop || ngen >= max_new) {
            // keep the cache exactly "prompt + emitted tokens": drop accepted columns after the last emitted
            // one (the state after column c is still in ring slot rb + 1 + c), so the next turn can continue it
            live_n = pb + c_last + 1; ring = ring_after(rb, 1 + c_last); PEND = PM && c_last + 1 == 2;
            reason = stop ? "stop" : "length"; break;
        }
        if (mode == 'G') { char *ln = line_get(0); if (ln) { if (!strncmp(ln, "STOP", 4)) { reason = "stop"; break; } printf("ERR only STOP during GEN G\n"); } }
    }
    double t1 = now_s();
    if (!t_first) t_first = t1;
    // ms to the first token (prompt passes + first decode pass), then the rest
    if (ada) printf("[serve] adaptive drafts: %u of %u passes with 2 drafts, acceptance EMA %.3f, pass ms t2 %.2f t3 %.2f\n", n_t3, passes, NDA_EMA, NDA_T2, NDA_T3);
    if (ada && K2) printf("[serve] prompt lookup (BONSAI_K2): %u passes with lookup drafts (total), %u of their drafts accepted\n", k2_passes, k2_acc);
    if (ada && NDA_D0) printf("[serve] depth 0: %u passes without drafts (total), %u probes, entered %u times, now %s, t1 %.2f ms, samples %u\n", nda_p0, nda_probes, nda_enter, nda_in0 ? "on" : "off", NDA_T1, nda_nobs);
    printf("DONE %u %s %u %.3f %.3f %u %u %u %u\n", ngen, reason, np - pre0, (t_first - t0) * 1e3, (t1 - t_first) * 1e3, passes, drafted, accepted, live_n);
    fflush(stdout);
}

// SEQ n ckpos tokens: set the known tokens; reuse the longest cached prefix (live cache or a checkpoint)
// image input: vis for seq[0, n) and the generation slots after it; ERR text (or NULL). An image run must be whole:
// rows first .. first + nx * ny - 1 of one IMG upload, in order. M-RoPE positions as llama.cpp's mtmd (qwen3vl): an
// image at position p0 gives token k (time p0, row p0 + k / nx, column p0 + k % nx), and the next position is
// p0 + max(nx, ny); a text token takes the next position in all three.
static const char *vis_update(u32 n) {
    u32 *mr = vis_h + VIS_HDR, *ir = vis_h + VIS_HDR + 3 * VIS_MAXS;
    int any = 0;
    for (u32 i = 0; i < n; i++) if (seq[i] >= IMG_BASE) { any = 1; break; }
    if (any && !IMG_ROWS) return "image rows need BONSAI_IMG_ROWS";
    if (!IMG_ROWS) return NULL;
    PB.n = 0;
    if (!any) { vis_h[0] = 0; copy_to_gpu(vis_va, vis_h, 16); return NULL; }
    u32 p = 0, s = 0;
    while (s < n) {
        u32 t = seq[s];
        if (t < IMG_BASE) { mr[3 * s] = mr[3 * s + 1] = mr[3 * s + 2] = p++; ir[s] = 0; s++; continue; }
        u32 r = t - IMG_BASE;
        if (r >= IMG_ROWS || !img_set[r]) return "image row not uploaded";
        if (img_first[r] != r) return "image run does not start at its first row";
        u32 nx = img_nx[r], ny = img_ny[r], ni = nx * ny;
        if (s + ni > n) return "image run cut short";
        for (u32 k = 0; k < ni; k++) {
            if (seq[s + k] != IMG_BASE + r + k) return "image run out of order";
            mr[3 * (s + k)] = p; mr[3 * (s + k) + 1] = p + k / nx; mr[3 * (s + k) + 2] = p + k % nx; ir[s + k] = r + k + 1;
        }
        p += nx > ny ? nx : ny; s += ni;
    }
    for (; s < VIS_MAXS; s++) { mr[3 * s] = mr[3 * s + 1] = mr[3 * s + 2] = p++; ir[s] = 0; }
    vis_h[0] = 1;
    copy_to_gpu(vis_va, vis_h, (4ull * (VIS_HDR + 4 * VIS_MAXS) + 15) & ~15ull);
    return NULL;
}
// IMG row n nx ny path: n = nx * ny rows of D float32 (row-major, the mmproj's output) from a file into the image pool
// at row; any cache that may hold earlier contents of those rows is dropped
static void cmd_img(char *args) {
    u32 row, n, nx, ny; char path[4096];
    if (!IMG_ROWS) { printf("ERR image input is off (BONSAI_IMG_ROWS)\n"); fflush(stdout); return; }
    if (sscanf(args, "%u %u %u %u %4095s", &row, &n, &nx, &ny, path) != 5 || !n || n != nx * ny || row >= IMG_ROWS || n > IMG_ROWS - row) {
        printf("ERR usage: IMG row n nx ny path (n = nx * ny, rows < %u)\n", IMG_ROWS); fflush(stdout); return; }
    FILE *f = fopen(path, "rb");
    if (!f) { printf("ERR cannot open %s\n", path); fflush(stdout); return; }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    if (sz != (long)n * D * 4) { fclose(f); printf("ERR %s: %ld bytes, expected %u rows of %u floats\n", path, sz, n, D); fflush(stdout); return; }
    int reused = 0; for (u32 i = row; i < row + n; i++) reused |= img_set[i];
    if (reused) { live_n = 0; for (int i = 0; i < NCK; i++) CK[i].used = 0; }
    static float *buf; if (!buf) buf = malloc((u64)D * 4 * 64);
    PB.n = 0;
    for (u32 i = 0; i < n; i += 64) {
        u32 k = n - i < 64 ? n - i : 64;
        if (fread(buf, (u64)D * 4, k, f) != k) { fclose(f); for (u32 j = row; j < row + n; j++) img_set[j] = 0; printf("ERR short read %s\n", path); fflush(stdout); return; }
        copy_to_gpu(img_pool + (u64)(row + i) * D * 4, buf, (u64)k * D * 4);
    }
    fclose(f);
    for (u32 i = row; i < row + n; i++) { img_set[i] = 1; img_first[i] = row; img_nx[i] = nx; img_ny[i] = ny; }
    printf("OK img %u %u%s\n", row, n, reused ? " reset" : ""); fflush(stdout);
}
static void cmd_seq(char *args) {
    char *s = args; u32 n = strtoul(s, &s, 10);
    if (n < 1 || n + T + 2 > MAXCTX) { printf("ERR context: %u tokens, max %u\n", n, MAXCTX - T - 2); fflush(stdout); return; }
    u32 ck[8]; u32 nck = parse_list(&s, ck, 8); if (nck > 6) nck = 6;
    static u32 *nt; if (!nt) nt = malloc(4ull * (MAXCTX + 16));
    u32 got = parse_list(&s, nt, MAXCTX + 16);
    if (got != n) { printf("ERR got %u tokens, header says %u\n", got, n); fflush(stdout); return; }
    u32 lcp = 0; while (lcp < live_n && lcp < n && seq[lcp] == nt[lcp]) lcp++;
    u32 r = lcp < n - 1 ? lcp : n - 1;   // at least one token must be processed (for its logits)
    const char *how;
    // invalidate checkpoints past the common prefix with the live sequence
    for (int i = 0; i < NCK; i++) if (CK[i].used && CK[i].n > lcp) CK[i].used = 0;
    u32 reuse;
    // r == 0 must start from zero state: after RESET (live_n = 0) slot `ring` still holds the previous
    // run's recurrent state, which the first laptop run used as if it were empty
    if (r == live_n && r > 0) { reuse = live_n; how = "live"; }
    else {
        PEND = 0;
        int bi = -1; for (int i = 0; i < NCK; i++) if (CK[i].used && CK[i].n <= r && (bi < 0 || CK[i].n > CK[bi].n)) bi = i;
        if (bi >= 0) { ring = IP ? CK[bi].n & (NCS - 1) : 0; ck_xfer(CK[bi].va, ring, 0); reuse = CK[bi].n; CK[bi].used = ++ck_clock; how = "checkpoint"; }
        else {
            ring = 0; PB.n = 0;
            zero_gpu(cslots, (u64)NREC * NCS * 3 * CC * 4); zero_gpu(sslots, (u64)NREC * NSS * NVH * 128 * 128 * 4);
            reuse = 0; how = "none";
        }
    }
    memcpy(seq + reuse, nt + reuse, 4ull * (n - reuse));
    live_n = reuse; np_req = n;
    const char *ve = vis_update(n);
    if (ve) { live_n = 0; for (int i = 0; i < NCK; i++) CK[i].used = 0; printf("ERR %s\n", ve); fflush(stdout); return; }
    write_state(n, reuse, reuse);
    // checkpoints for this request: the positions the front end asked for and n - 1 (a repeat of the
    // same prompt then reprocesses one token)
    n_ck_req = 0;
    for (u32 i = 0; i < nck; i++) if (ck[i] > reuse && ck[i] < n) ck_req[n_ck_req++] = ck[i];
    if (n - 1 > reuse) ck_req[n_ck_req++] = n - 1;
    printf("OK %u %s\n", reuse, how); fflush(stdout);
}

// HASH: fingerprints of what the engine holds now (identity tests, stage 1 P1 2026-12-13): the recurrent state of the
// current slot (conv + DeltaNet, every recurrent layer), the K/V rows [0, live_n) of every attention layer, and column 0
// of the head logits buffer (valid after a GEN S pass: the full-vocabulary logits of the last pass's first column).
// Reply: "H n <live_n> ring <ring> state <hex> kv <hex> logits <hex>". Read-only; the next request is unaffected.
static u64 fnv_buf(u64 h, const u8 *b, u64 n) {
    const u64 *w = (const u64 *)b; u64 nw = n / 8;
    for (u64 i = 0; i < nw; i++) { h ^= w[i]; h *= 0x100000001b3ull; }
    for (u64 i = nw * 8; i < n; i++) { h ^= b[i]; h *= 0x100000001b3ull; }
    return h;
}
static u64 fnv_gpu(u64 h, u64 va, u64 n) {   // n multiple of 16
    static u8 *buf; if (!buf) buf = malloc(STG_SIZE);
    for (u64 o = 0; o < n; o += STG_SIZE) { u64 c = n - o < STG_SIZE ? n - o : STG_SIZE; gpu_read(buf, va + o, c); h = fnv_buf(h, buf, c); }
    return h;
}
static void cmd_hash(void) {
    u32 qs = QP.used; PB.n = 0;
    u64 hs = 0xcbf29ce484222325ull, hk = hs, hl = hs;
    u64 cb = 3ull * CC * 4, sb = (u64)NVH * 128 * 128 * 4;
    for (u32 r = 0; r < NREC; r++) { hs = fnv_gpu(hs, conv_slot(r, ring), cb); hs = fnv_gpu(hs, s_slot(r, ring), sb); }
    u64 row = (u64)KV * HD * (KV16 ? 2 : 4), nb = ((u64)live_n * row + 15) & ~15ull;
    if (nb) for (u32 i = 0; i < L - NREC; i++) { hk = fnv_gpu(hk, KC[i], nb); hk = fnv_gpu(hk, VC[i], nb); }
    hl = fnv_gpu(hl, logits, ((u64)V * 4 + 15) & ~15ull);
    QP.used = qs;
    printf("H %u ring %u state %016llx kv %016llx logits %016llx\n", live_n, ring, (unsigned long long)hs, (unsigned long long)hk, (unsigned long long)hl);
    fflush(stdout);
}

// BONSAI_LV=1: long-verify mode + LVB cost benchmark for the NCM-to-LLM bridge (opt-in, lv_bench.h)
#include "lv_bench.h"

// BONSAI_AGENTS=N: several conversations decoded in lockstep over one copy of the weights (opt-in)
#include "multi_agent.h"

static void mtp_upload(const char *mtp_path) {   // the MTP layer (BONSAI_MTP): server mode
    if (ND < 1 || ND > 3) DIE("BONSAI_ND=%u: 1 or 2 drafts per pass (3: Track A test, needs BONSAI_ND_ADAPT=0 and q2width_test.cubin)", ND);
    munmap(G, G_size); GN = 0; KVN = 0;
    gguf_open(mtp_path);
    u32 nl = kv_num("qwen35.block_count", 0), nn = kv_num("qwen35.nextn_predict_layers", 1), ml = nl - nn;
    if (ml != L || nn != 1) DIE("%s: block_count %u, nextn layers %u; expected one MTP layer after %u trunk layers", mtp_path, nl, nn, L);
    gt_t *eh = need("blk.%d.nextn.eh_proj.weight", ml);
    if (eh->ne[0] != 2 * D || eh->ne[1] != D) DIE("eh_proj shape");
    if (gt("blk.%d.nextn.shared_head_head.weight", ml) || gt("blk.%d.nextn.embed_tokens.weight", ml)) DIE("MTP layer with its own head/embedding: unsupported");
    u64 b0 = BYTES;
    MTP_Q4 = opt_env("BONSAI_MTP_Q4", 1);   // before the MTP allocations
    MT.eh = alloc_mat8(D, 2 * D); upload_q8(eh, &MT.eh, 0);
    MT.qkv = alloc_mat8(QR, D);
    upload_q8(need("blk.%d.attn_q.weight", ml), &MT.qkv, 0); upload_q8(need("blk.%d.attn_k.weight", ml), &MT.qkv, H * 2 * HD);
    upload_q8(need("blk.%d.attn_v.weight", ml), &MT.qkv, H * 2 * HD + KV * HD);
    MT.wo = alloc_mat8(D, H * HD); upload_q8(need("blk.%d.attn_output.weight", ml), &MT.wo, 0);
    MT.gu = alloc_mat8(2 * F, D); upload_q8(need("blk.%d.ffn_gate.weight", ml), &MT.gu, 0); upload_q8(need("blk.%d.ffn_up.weight", ml), &MT.gu, F);
    MT.down = alloc_mat8(D, F); upload_q8(need("blk.%d.ffn_down.weight", ml), &MT.down, 0);
    MT.enorm = upload_f32(need("blk.%d.nextn.enorm.weight", ml)); MT.hnorm = upload_f32(need("blk.%d.nextn.hnorm.weight", ml));
    MT.an = upload_f32(need("blk.%d.attn_norm.weight", ml)); MT.pn = upload_f32(need("blk.%d.post_attention_norm.weight", ml));
    MT.qn = upload_f32(need("blk.%d.attn_q_norm.weight", ml)); MT.kn = upload_f32(need("blk.%d.attn_k_norm.weight", ml));
    gt_t *shn = gt("blk.%d.nextn.shared_head_norm.weight", ml);
    MT.shn = shn ? upload_f32(shn) : out_norm;
    printf("[serve] MTP layer uploaded (%.2f GB), %u draft%s per pass\n", (BYTES - b0) / 1e9, ND, ND > 1 ? "s" : "");
}
int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s model.gguf bonsai_kernels.cubin [max_ctx=32768]\n"
                                    "env: BONSAI_MTP=<PQ2_0-MTP gguf> BONSAI_ND=1|2 BONSAI_NCK=checkpoints (4)\n", argv[0]); return 2; }
    // protocol on stdout; route the driver layer's progress lines there too (they start with '[')
    setvbuf(stdout, NULL, _IOFBF, 1 << 16);
    double T_START = now_s(), T_INIT = 0, T_EMB = 0, T_W = 0, T_MTP = 0, T_BUF = 0;   // start-up phases (printed before READY)
    // 32K default for Q2_0 (up to 48K fits the 6 GB 1060, fp16 KV, 2026-12-06); PTQ1_0 (27B) and "auto": the
    // largest context the VRAM left after everything else holds (BONSAI_VRAM_RESERVE_MB kept free, default 64)
    MAXCTX = argc > 3 && strcmp(argv[3], "auto") ? (u32)atoi(argv[3]) : 0;
    gguf_open(argv[1]); light_init();
    if (!kv_str_eq("general.architecture", "qwen35")) DIE("not a qwen35 GGUF");
#define H_(k, d) kv_num("qwen35." k, d)
    L = H_("block_count", 0); D = H_("embedding_length", 0); F = H_("feed_forward_length", 0); H = H_("attention.head_count", 0);
    KV = H_("attention.head_count_kv", 0); HD = H_("attention.key_length", 256); NROT = H_("rope.dimension_count", 64);
    u32 DCONV = H_("ssm.conv_kernel", 4), DST = H_("ssm.state_size", 0), FAI = H_("full_attention_interval", 4);
    DIN = H_("ssm.inner_size", 0); NVH = H_("ssm.time_step_rank", 0); NKH = H_("ssm.group_count", 0);
    eps = H_("attention.layer_norm_rms_epsilon", 1e-6); theta = H_("rope.freq_base", 1e7);
    gt_t *emb = need("token_embd.weight", 0); V = emb->ne[1];
    tweaks_init(L, V);
    u32 KD = DST * NKH; CC = 2 * KD + DIN; QR = H * 2 * HD + 2 * KV * HD;
    WT = need("blk.%d.ffn_down.weight", 0)->type;
    if (WT != 42 && WT != PTQ1_TYPE) DIE("matmul weight type %u: only Q2_0 (42) and PTQ1_0 (143) are supported", WT);
    if (WT == PTQ1_TYPE && !ptq1_init_tables()) DIE("PTQ1_0 encode tables incomplete");
    const int agents_mode = getenv("BONSAI_AGENTS") && *getenv("BONSAI_AGENTS");
    // agent mode sets its own context (BONSAI_AGENT_CTX, ma_main); PTQ1_0 has no default here (auto context, later), so give it Q2_0's
    if (!MAXCTX && (WT != PTQ1_TYPE || agents_mode) && !(argc > 3)) MAXCTX = 32768;
    if (MAXCTX) {
        if (MAXCTX < 256 || MAXCTX > 4095u * 256) DIE("max_ctx %u: 256 .. %u", MAXCTX, 4095u * 256);   // grid y limit; otherwise VRAM is the limit
        MAXCTX = (MAXCTX + 255) & ~255u; NS = MAXCTX / ATT_S_HOST;
    }
    if (HD != 256 || DST != 128 || DIN / NVH != 128 || DCONV != 4 || D > (WT == PTQ1_TYPE ? 8192u : 4096u) || D % 32 || F % 32) DIE("shape not supported by these kernels");
    HB = kv_num("prism.hadamard.block_size", 0);
    grouped = kv_num("prism.hadamard.gdn_v_grouped", 0) != 0;
    int tied = kv_num("prism.hadamard.tied_output", 0) != 0;
    explicit_signs = kv_str_eq("prism.hadamard.sign_mode", "explicit");
    double *sw = NULL, *sv = NULL; u64 nsw = kv_arr("prism.hadamard.sign_widths", &sw); kv_arr("prism.hadamard.sign_values", &sv);
    if (HB && (HB > 4096 || (HB & (HB - 1)))) DIE("hadamard block %u unsupported", HB);
    #define FOLDED(name) (HB && kv_str_in("prism.hadamard.weight_names", name))
    for (u64 i = 0; i < nsw && i < 3; i++) SIGNW[i] = (u32)sw[i];
    if (HB) {
        const char *chk[] = {"blk.0.ffn_gate.weight", "blk.0.ffn_down.weight", "blk.0.attn_qkv.weight", "blk.0.ssm_out.weight"};
        for (int i = 0; i < 4; i++) if (!FOLDED(chk[i])) DIE("%s is not Hadamard-folded: mixed models unsupported", chk[i]);
        if (FOLDED("blk.0.ssm_beta.weight") || FOLDED("blk.0.ssm_alpha.weight")) DIE("folded ssm_beta/alpha unsupported");
    }
    emb_inverse = HB && kv_str_in("prism.hadamard.inverse_weight_names", "token_embd.weight");
    gt_t *outw = gt("output.weight", 0);
    int out_folded = outw ? FOLDED("output.weight") : (tied || FOLDED("token_embd.weight"));
    if (HB && !out_folded) DIE("unfolded output head with a folded model: unsupported");
    printf("[serve] %u layers, D %u, F %u, attn %u/%u, vocab %u, weights %s, max_ctx %s\n", L, D, F, H, KV, V,
           WT == PTQ1_TYPE ? "PTQ1_0" : "Q2_0", MAXCTX ? "as given" : "auto (fits the free VRAM)");
    if (WT == PTQ1_TYPE) ptq1_plan(emb, "[serve]");

    double smi0 = WT == PTQ1_TYPE || getenv("BONSAI_VRAM_REPORT") ? smi_used_mib() : -1;   // before this process allocates anything
    nvp_init(0);
    double smi_ctx = smi0 >= 0 ? smi_used_mib() : -1;   // after the driver context + channel
    nvp_vram_tag("engine fixed");   // code, local memory, pushbuffer, QMD pool, staging
    mod_load(&M, argv[2], nvp_vram_mapped);
    u64 lmem = nvp_vram(NVP_LMEM_BYTES);
    PBMEM = nvp_vram_mapped(4u << 20); pb_init(&PB, PBMEM, (u64)(uintptr_t)PBMEM, (4u << 20) / 4);
    {   // agent mode (multi_agent.h) holds up to 16 prefill passes + 21 lockstep passes + room for a fused pass built
        // at run time: 24 MiB of QMDs
        u32 qc = getenv("BONSAI_AGENTS") && *getenv("BONSAI_AGENTS") ? 24u << 20 : getenv("BONSAI_MTP") && *getenv("BONSAI_MTP") ? 12u << 20 : 8u << 20;   // MTP: adaptive drafts (default) prebuild extra pass shapes
        LV = getenv("BONSAI_LV") && atoi(getenv("BONSAI_LV")) == 1;
        LV_NARROW = LV && getenv("BONSAI_LV_NARROW") && atoi(getenv("BONSAI_LV_NARROW")) == 1;
        if (LV) qc += 24u << 20;   // long-verify segments (38 prefill-sized passes)
        if (LV_NARROW) qc += 8u << 20;   // 8 narrow-tile verify passes
        if (!(getenv("BONSAI_PF_NARROW") && !atoi(getenv("BONSAI_PF_NARROW")))) qc += 2u << 20;   // narrow prefill passes (default on): +3.6-4.3 MiB measured, fits the 8 / 12 MiB pools; 2 MiB margin (12 cost the 9B 256 auto-ctx positions)
        QP.mem = nvp_vram_mapped(qc); QP.va = (u64)(uintptr_t)QP.mem; QP.cap = qc; QP.used = 0;
    }
    SEM = nvp_sys(4096); SEM_VA = (u64)(uintptr_t)SEM; *SEM = 0;
    STG = nvp_vram_mapped(STG_SIZE); STG_VA = (u64)(uintptr_t)STG;
    nvp_compute_init(&PB, lmem, NVP_LMEM_BYTES, M.code_va);
    run_now(0);
    { u64 off = 0; for (u64 i = 0; i < nsw && i < 3; i++) { u32 w = SIGNW[i]; float *f = malloc(w * 4); for (u32 j = 0; j < w; j++) f[j] = (float)sv[off + j];
        SIGN[i] = upload_floats(f, w); off += w; free(f); } }
    if (HB && explicit_signs && (!SIGNS_FOR(D) || !SIGNS_FOR(F))) DIE("missing sign vector for width %u or %u", D, F);

    nvp_vram_tag("weights");
    double t0 = now_s(); T_INIT = t0;
    if (WT == PTQ1_TYPE) {   // embedding table in host RAM; the head is a repacked VRAM copy (tied) or output.weight
        E = ptq1_embedding(emb, V, D); T_EMB = now_s();
        OUT = alloc_mat(V, D); upload_q2(outw ? outw : emb, &OUT, 0);
    } else {
        E = alloc_mat(V, D); upload_q2(emb, &E, 0);
        OUT = E;
        if (outw) { OUT = alloc_mat(V, D); upload_q2(outw, &OUT, 0); }
    }
    out_norm = upload_f32(need("output_norm.weight", 0));
    Ly = calloc(L, sizeof(layer_t));
    for (u32 l = 0; l < L; l++) {
        layer_t *y = &Ly[l];
        y->rec = (l + 1) % FAI != 0;
        y->an = upload_f32(need("blk.%d.attn_norm.weight", l)); y->pn = upload_f32(need("blk.%d.post_attention_norm.weight", l));
        if (y->rec) {
            y->in = alloc_mat(CC + DIN, D);
            upload_q2(need("blk.%d.attn_qkv.weight", l), &y->in, 0); upload_q2(need("blk.%d.attn_gate.weight", l), &y->in, CC);
            y->out = alloc_mat(D, DIN); upload_q2(need("blk.%d.ssm_out.weight", l), &y->out, 0);
            y->conv_w = upload_f32(need("blk.%d.ssm_conv1d.weight", l)); y->dt = upload_f32(need("blk.%d.ssm_dt.bias", l));
            y->a = upload_f32(need("blk.%d.ssm_a", l)); y->nw = upload_f32(need("blk.%d.ssm_norm.weight", l));
            y->wb = upload_f32(need("blk.%d.ssm_beta.weight", l)); y->wa = upload_f32(need("blk.%d.ssm_alpha.weight", l));
        } else {
            y->in = alloc_mat(QR, D);
            upload_q2(need("blk.%d.attn_q.weight", l), &y->in, 0); upload_q2(need("blk.%d.attn_k.weight", l), &y->in, H * 2 * HD);
            upload_q2(need("blk.%d.attn_v.weight", l), &y->in, H * 2 * HD + KV * HD);
            y->out = alloc_mat(D, H * HD); upload_q2(need("blk.%d.attn_output.weight", l), &y->out, 0);
            y->qn = upload_f32(need("blk.%d.attn_q_norm.weight", l)); y->kn = upload_f32(need("blk.%d.attn_k_norm.weight", l));
        }
        y->gu = alloc_mat(2 * F, D); upload_q2(need("blk.%d.ffn_gate.weight", l), &y->gu, 0); upload_q2(need("blk.%d.ffn_up.weight", l), &y->gu, F);
        y->down = alloc_mat(D, F); upload_q2(need("blk.%d.ffn_down.weight", l), &y->down, 0);
    }
    T_W = now_s();
    printf("[serve] weights uploaded in %.1f s (%.2f GB); light upload %s, host RSS now %.2f GB\n", now_s() - t0, BYTES / 1e9, LIGHT ? "on" : "off", rss_kb() / 1048576.0);
    if (WT == PTQ1_TYPE) printf("[serve] upload: PTQ1 read+repack %.1f s, copies to the GPU %.1f s\n", UP_T_CPU, UP_T_GPU);
    // one-column PTQ1_0 mat-vecs: default k_ptq1d_* with 8 rows per warp (laptop 2026-12-07 run_matvec27: 27B decode
    // 17.15 -> 17.82 tok/s, ids identical); BONSAI_PTQ1_DYN=0 BONSAI_PTQ1_R=4 = the old k_ptq1_r4 path
    PTQ1_R8 = opt_env("BONSAI_PTQ1_R", 8) == 8;
    PTQ1_DYN = opt_env("BONSAI_PTQ1_DYN", 1);
    { const char *d = getenv("BONSAI_PTQ1_DEC"); PTQ1_DEC = d && *d == 't'; }
    PTQ1_SMALL = opt_env("BONSAI_PTQ1_SMALL", 0);
    PTQ1_VEC = opt_env("BONSAI_PTQ1_VEC", 0);   // one column: no gain on the laptop (17.84 vs 17.89 tok/s), stays off
    // two columns (MTP verify pass): vc2 for the 27B (21.54 -> 22.33 tok/s), c2 for the 9B (2026-12-08 mtp run: 69.3 -> 73.4 tok/s); both bit-identical
    PTQ1_VEC2 = opt_env("BONSAI_PTQ1_VEC2", D > 4096 ? 1 : 0);
    PTQ1_C34 = opt_env("BONSAI_PTQ1_C34", 0);
    PTQ1_RS = opt_env("BONSAI_PTQ1_RS", 1);   // default since 2026-12-08 (laptop A/B mtp-20261208T210510Z: 9B MTP 80.9 -> 83.9 tok/s, exact per column); 0 = g8w4
    if (getenv("BONSAI_AGENTS") && *getenv("BONSAI_AGENTS")) {   // Q2_0 or PTQ1_0 (PTQ1_0 port 2026-12-08)
        if (getenv("BONSAI_UPSKIP_T") && atof(getenv("BONSAI_UPSKIP_T")) > 0) DIE("BONSAI_UPSKIP_T: not in agent mode");
        // LOSSY per-64 scales in the 1-4 agent mat-vec passes (prepc / gemvc): OPT-IN (BONSAI_SV_SCALE=64, Workbench "fast" profile). Was the agent-mode default for Q2_0 from
        // 2026-12-13 (bundle 3: 4 agents 1.129x, GSM8K 41/50 + code 10/10 = per 32) to 2026-12-15 (user: daily = exact). PTQ1_0 has no per-64 mat-vecs, so it stays per 32.
        SV_SCALE = opt_env("BONSAI_SV_SCALE", 0); if (SV_SCALE == 32) SV_SCALE = 0;   // per-32 (EXACT) default again by user decision 2026-12-15 (Workbench: daily = exact); BONSAI_SV_SCALE=64 opts in
        if (SV_SCALE && SV_SCALE != 64) DIE("BONSAI_SV_SCALE=%d: 32 or (LOSSY) 64", SV_SCALE);
        if (SV_SCALE == 64) printf("[agents] LOSSY mat-vec pass activation scale per 64 (BONSAI_SV_SCALE=64)\n");
        if (!MAXCTX) DIE("BONSAI_AGENTS: needs a given context (not auto)");
        if (getenv("BONSAI_IMG_ROWS") && atoi(getenv("BONSAI_IMG_ROWS")) > 0) DIE("BONSAI_IMG_ROWS: image input is not in agent mode");
        { const char *kb = getenv("BONSAI_KV"); if (kb && (atoi(kb) == 8 || atoi(kb) == 4 || atoi(kb) == 3)) DIE("BONSAI_KV=%s: not in agent mode", kb); }
        return ma_main();   // multi_agent.h: own buffers and protocol, no MTP (per-agent MTP measured 2026-12-07: 1-4% slower, removed)
    }
    const char *mtp_path = getenv("BONSAI_MTP");
    MTP = mtp_path && *mtp_path;
    if (MTP && WT == PTQ1_TYPE && TW_DRAFT.rows != V) DIE("BONSAI_DRAFT_VOCAB: not supported for PTQ1_0 models");
    if (WT == PTQ1_TYPE && TW_HEAD.rows != V) DIE("BONSAI_HEAD_VOCAB: not supported for PTQ1_0 models");
    {   // recurrent state layout (see NRING)
        // PTQ1_0: one slot (27B memory); the 9B with MTP takes the ring = adaptive 1-2 drafts (2026-12-08 mtp run: 73.4 one-slot
        // one draft -> 80.5 tok/s ring adaptive, ~200 MB more DeltaNet state)
        int rg = opt_env("BONSAI_SV_RING", WT == PTQ1_TYPE && !(MTP && D <= 4096) ? 1 : NRING);
        if (rg != 1 && rg != NRING) DIE("BONSAI_SV_RING=%d: 1 (one slot in place) or %d (ring)", rg, NRING);
        if (rg == 1 && MTP && WT != PTQ1_TYPE) DIE("BONSAI_SV_RING=1: MTP needs the %d-slot ring (the deferred one-slot path is PTQ1_0 only)", NRING);
        IP = rg == 1; PM = IP && MTP; NCS = PM ? 4 : IP ? 2 : NRING; NSS = IP ? 1 : NRING; TMAXR = IP ? 1 : TMAX;
    }
    ND = MTP ? (getenv("BONSAI_ND") ? atoi(getenv("BONSAI_ND")) : PM ? 1 : 2) : 0;
    if (PM && ND != 1) DIE("BONSAI_ND=%u: the one-slot MTP path (27B) runs one draft per pass", ND);
    T = 1 + ND;
    // adaptive drafts: default since the 2026-12-07 A/B (mtp_ab_runs/20261207T1501Z, 3 rounds, 18/18 texts identical to
    // ND 1): vs fixed ND 1, short prompts 1.010x, after 8K 1.106x, after 16K 1.111x (fixed ND 2: 0.982x / 1.114x / 1.121x).
    // It replaces the fixed draft count, so BONSAI_ND is ignored while it is on (greedy passes adapt; host-sampled passes
    // run 2 drafts). BONSAI_ND_ADAPT=0 reverts to fixed BONSAI_ND drafts. Not on the 27B one-slot path (PM).
    ND_ADAPT = MTP && !PM ? opt_env("BONSAI_ND_ADAPT", 1) : 0;
    if (ND_ADAPT && ND == 3) DIE("BONSAI_ND=3 (Track A 3-draft test) needs BONSAI_ND_ADAPT=0");
    if (ND_ADAPT) {
        if (PM) DIE("BONSAI_ND_ADAPT=1: not on the 27B one-slot MTP path");
        ND = 2; T = 3;
        printf("[serve] adaptive drafts: 1 or 2 per pass from acceptance and measured pass times (BONSAI_ND_ADAPT=0: fixed BONSAI_ND)\n");
        K2 = opt_env("BONSAI_K2", 0); K2_MIN = opt_env("BONSAI_K2_MIN", 4);
        if (K2 && K2_MIN < 3) DIE("BONSAI_K2_MIN=%d: at least 3", K2_MIN);
        if (K2) printf("[serve] prompt lookup drafts (BONSAI_K2): matches of >= %d tokens replace the MTP drafts\n", K2_MIN);
        NDA_D0 = opt_env("BONSAI_ND_DEPTH0", 0);
        if (NDA_D0) {
            NDA_MIN = opt_env("BONSAI_ND_D0_MIN", 32); NDA_PROBE = opt_env("BONSAI_ND_D0_PROBE", 8);
            if (getenv("BONSAI_ND_D0_MARGIN")) NDA_MARGIN = atof(getenv("BONSAI_ND_D0_MARGIN"));
            if (getenv("BONSAI_ND_D0_T1")) NDA_T1 = atof(getenv("BONSAI_ND_D0_T1"));
            if (NDA_PROBE < 2) DIE("BONSAI_ND_D0_PROBE=%d: at least 2", NDA_PROBE);
            printf("[serve] depth 0 arm (BONSAI_ND_DEPTH0): min %d samples, margin %.2f, probe every %d passes, t1 start %.1f ms\n", NDA_MIN, NDA_MARGIN, NDA_PROBE, NDA_T1);
        }
    }
    if ((H / KV) * (TMAXR > T ? TMAXR : T) > 16) DIE("k_attn_split handles at most 16 query heads x columns per KV head");
    OUTD = OUT;
    if (MTP) mtp_upload(mtp_path);
    T_MTP = now_s();
    // ---- buffers ----
    BIG = 2 * F; if (CC + DIN > BIG) BIG = CC + DIN; if (QR > BIG) BIG = QR;
    NREC = 0; for (u32 l = 0; l < L; l++) NREC += Ly[l].rec;
    u64 vb = 0;
    #define Z(n) (vb += (n), zalloc(n))
    nvp_vram_tag("activations");
    xT = Z((u64)TMAX * D * 4); hnT = Z((u64)TMAX * D * 4); xqT = Z((u64)TMAX * BIG); xfT = Z((u64)TMAX * (BIG / 32) * 8 + 16);
    if (WT == PTQ1_TYPE && MTP && !PM) PTQ1_SCR = Z((u64)4 * V * 4);   // 3-4 column argmax head passes (adaptive drafts)
    bigT = Z((u64)TMAX * BIG * 4); cvT = Z((u64)TMAX * CC * 4); attT = Z((u64)TMAX * (DIN > H * HD ? DIN : H * HD) * 4); qT = Z((u64)TMAX * H * HD * 4);
    nvp_vram_tag("DeltaNet state");
    cslots = Z((u64)NREC * NCS * 3 * CC * 4); sslots = Z((u64)NREC * NSS * NVH * 128 * 128 * 4);
    if (PM) pendb = Z((u64)NREC * NVH * PM_PEND * 4);
    { const char *kv = getenv("BONSAI_KV"); int b = kv && *kv ? atoi(kv) : 16; if (b != 16 && b != 32 && b != 8 && b != 4 && b != 3) DIE("BONSAI_KV=%d: 16, 32, or (LOSSY) 8 / 4 / 3", b); KV16 = b != 32; }
    if (L - NREC + 1 > 64) DIE("too many attention layers");
    kq_config(L - NREC + (MTP ? 1 : 0));   // BONSAI_KV=8|4|3 (kv8.h); KV16 stays set for the layers it leaves in fp16
    if (L - NREC > 64) DIE("too many attention layers");
    PF = getenv("BONSAI_PREFILL") ? (u32)atoi(getenv("BONSAI_PREFILL")) : 16;
    if (PF > 16) DIE("BONSAI_PREFILL=%u: 0 (off) or up to 16", PF);
    if (PF <= TMAXR) PF = 0;   // no gain over the 4-column prompt passes
    // DEFAULT since 2026-12-13 (user: default after a PTQ1_0 check; laptop runs 20261213T1847Z / 1944Z / 2052Z): prompt
    // passes shorter than PF on the PF kernels. Q2_0 prompt 0.93x, 27B 0.85x, 9B PTQ1_0 0.85x, ids identical except
    // near-ties; checkpoint restore / cuts layout-invariant. BONSAI_PF_NARROW=0 reverts (1-4 column prompt passes).
    PF_NARROW = PF ? opt_env("BONSAI_PF_NARROW", 1) : 0;
    PF_NQ = WT == PTQ1_TYPE || IP || PM ? 4 : 1;
    if (IP && (PF % NCS)) DIE("BONSAI_PREFILL=%u: the one-slot state needs prefill passes of a multiple of %u tokens (conv slot = position mod %u)", PF, NCS, NCS);
    u32 TA = PF > TMAX ? PF : TMAX;   // columns of the split-attention partials
    // attention kernels: the tiled ones need 16 (decode) / 64 (prefill) query rows to be whole KV-head groups
    // (27B: 6 query heads per KV head), else the split kernels
    u32 GQ = H / KV;
    nvp_vram_tag("prefill bufs");
    if (PF) {
        PC = (pf_ctx_t){ .L = L, .D = D, .F = F, .H = H, .KV = KV, .HD = HD, .NROT = NROT, .CC = CC, .DIN = DIN, .NVH = NVH, .NKH = NKH,
            .HB = HB, .grouped = grouped, .eps = eps, .theta = theta, .emb_inverse = emb_inverse, .Ly = Ly, .E = E,
            .conv0 = cslots, .conv_layer_stride = (u64)NCS * 3 * CC * 4, .S0 = sslots, .S_layer_stride = (u64)NSS * NVH * 128 * 128 * 4,
            // ring: in place at slot st->ring; one-slot mode: conv slot st->ring (= pos & 1, k_sv_ring_par), DeltaNet slot 0
            .ring = 1, .conv_slot_floats = 3ull * CC, .S_slot_floats = IP ? 0 : (u64)NVH * 128 * 128,
            .kcs = KC, .vcs = VC, .kv16 = KV16, .kq_emit = KQB ? kq_pf_emit : NULL, .skip = TW_NSKIP ? TW_SKIP : NULL,
            .out_norm = out_norm, .r4 = getenv("BONSAI_PF_R4") && PF <= 8, .wr = opt_env("BONSAI_PF_WR", 4), .prep_g = opt_env("BONSAI_PF_PREP_G", 1),
            .delta_ver = opt_env("BONSAI_PF_DELTA", 4), .pf_scale = opt_env("BONSAI_PF_SCALE", WT == PTQ1_TYPE ? 32 : 64),   /* merge wave 1 (2026-12-13): PTQ1_0 prompts per-32 by default again (exact vs gkdu7e, attribution run w1-20261213T124609Z); BONSAI_PF_SCALE=64 = PR 32 per-64 (lossy) */   /* LOSSY per-64 prompt scales: user decision 2026-12-07 (9B only; 32 reverts); PTQ1_0: 9B (D 4096) too, the 27B stays per-32 */ .pf_scale_gemm32 = opt_env("BONSAI_PF_SCALE_GEMM32", 0), .prep_ver = opt_env("BONSAI_PF_PREP", 3),   // measured defaults (PF_DELTA 4: tune run 11, bit-identical to 2, TTFT 1.04x)
            .att_ver = opt_env("BONSAI_PF_ATT", 64 % GQ ? 1 : 3), .ptq1_g = getenv("BONSAI_PF_PTQ1G") ? getenv("BONSAI_PF_PTQ1G") : WT == PTQ1_TYPE ? "k_ptq1g16w4" : NULL };   /* wave 1: full-block GEMM default (bit-identical to gkdu7e); BONSAI_PF_PTQ1G=k_ptq1h16r2w4 = PR 32 half-block (float order differs) */   // tune thread: tiled prefill attention
        PC.g16 = PF_NARROW;   // narrow prompt passes: the 16-column GEMM at every width (unchanged at width PF = 16)
        if (PC.pf_scale && PC.pf_scale != 32)
            fprintf(stderr, "[serve] prefill activation scale per %d (lossy vs per 32; BONSAI_PF_SCALE=32 reverts), %s GEMM\n", PC.pf_scale, PC.pf_scale_gemm32 ? "per-32" : "per-64");
        for (int i = 0; i < 3; i++) { PC.sign[i] = SIGN[i]; PC.signw[i] = SIGNW[i]; }
        u64 sz[9]; pf_buffer_sizes(&PC, PF, sz);
        PC.xT = Z(sz[0]); PC.hn = Z(sz[1]); PC.xq = Z(sz[2]); PC.xf = Z(sz[3]); PC.big = Z(sz[4]);
        PC.cv = Z(sz[5]); PC.att = Z(sz[6]); PC.q = Z(sz[7]); PC.tok = Z(sz[8]);
        if (MTP) { hpf = Z((u64)PF * D * 4); PC.hout = hpf; }
    }
    lv_alloc();   // BONSAI_LV=1 only
    nvp_vram_tag("other");
    if (MTP) {
        u32 K8 = 2 * D > F ? 2 * D : F;
        hT = Z((u64)TMAX * D * 4); eT = Z((u64)TMAX * D * 4); catT = Z((u64)TMAX * 2 * D * 4); xm = Z((u64)TMAX * D * 4);
        xq8 = Z((u64)TMAX * K8); xs8 = Z((u64)TMAX * K8 / 32 * 4 + 16); hmT = Z((u64)TMAX * D * 4); hc = Z((u64)D * 4);
    }
    logits = Z((u64)T * V * 4 + 16);
    u32 zh[8] = {0, 0, 0, 0, TMAX, 0, 0, 0}; zin = nvp_vram(4096); copy_to_gpu(zin, zh, 32);
    NB = (V + 4095) / 4096;
    if (NB * TOPK > 4096) DIE("vocab %u too large for the candidate buffers", V);
    cand = nvp_sys(((u64)T * NB * TOPK * 8 + 4095) & ~4095ull); cand_va = (u64)(uintptr_t)cand;
    info = nvp_sys(4096); info_va = (u64)(uintptr_t)info; memset(info, 0, 4096);
    hostin = nvp_vram_mapped(4096); hostin_va = (u64)(uintptr_t)hostin; memset(hostin, 0, 64);
    if (K2) { k2buf = nvp_vram_mapped(4096); k2buf_va = (u64)(uintptr_t)k2buf; memset(k2buf, 0, 64); }
    DBG = getenv("BONSAI_SV_DEBUG") ? atoi(getenv("BONSAI_SV_DEBUG")) : 0;
    SV_SCALE = opt_env("BONSAI_SV_SCALE", 0); UPSKIP_T = getenv("BONSAI_UPSKIP_T") ? atof(getenv("BONSAI_UPSKIP_T")) : 0.f;
    if (SV_SCALE && SV_SCALE != 32 && SV_SCALE != 64) DIE("BONSAI_SV_SCALE=%d: 32 or (LOSSY) 64", SV_SCALE);
    if (SV_SCALE == 32) SV_SCALE = 0;
    if (SV_SCALE == 64 && WT == PTQ1_TYPE) printf("[serve] BONSAI_SV_SCALE=64 on PTQ1_0: the prep rounds per 64, the PTQ1_0 mat-vecs still scale per 32 (no speed change)\n");
    if (SV_SCALE == 64) printf("[serve] LOSSY decode activation scale per 64 (BONSAI_SV_SCALE; 32 or unset reverts)\n");
    uskip_cnt = nvp_sys(4096); uskip_va = (u64)(uintptr_t)uskip_cnt; memset(uskip_cnt, 0, 4096);
    if (UPSKIP_T > 0.f) printf("[serve] LOSSY up-row mask: up[j] = 0 where |silu(gate[j])| < %g (BONSAI_UPSKIP_T, quality only)\n", UPSKIP_T);
    PC.upskip_t = UPSKIP_T; PC.upskip_cnt = uskip_va;
    PASS_LOG = opt_env("BONSAI_PASS_LOG", 0);
    SV_PREP = opt_env("BONSAI_SV_PREP", 3); FUSE_DELTA = opt_env("BONSAI_FUSE_DELTA", 1); SV_ATT = opt_env("BONSAI_SV_ATT", 16 % GQ ? 1 : 2); MTP_PICK = opt_env("BONSAI_MTP_PICK", 1);
    kq_check_runtime(0, SV_ATT, PF ? PC.att_ver : 0, PF);
    if (SV_ATT == 2 && 16 % GQ) DIE("BONSAI_SV_ATT=2: tiled decode attention needs 16 %% (H / KV) == 0 (H / KV = %u)", GQ);
    if (PF && PC.att_ver >= 2 && 64 % GQ) DIE("BONSAI_PF_ATT=%u: tiled prefill attention needs 64 %% (H / KV) == 0 (H / KV = %u)", PC.att_ver, GQ);
    if (PF && PC.att_ver > 3) DIE("BONSAI_PF_ATT=%u: 1, 2 or 3", PC.att_ver);
    if (IP && !FUSE_DELTA) DIE("BONSAI_FUSE_DELTA=0: the one-slot state (BONSAI_SV_RING=1) uses the fused kernel");
    { const char *g = getenv("BONSAI_SV_GEMV"); if (g && *g) { if (strcmp(g, "hb")) DIE("BONSAI_SV_GEMV=%s: only hb", g); if (WT == PTQ1_TYPE) DIE("BONSAI_SV_GEMV=hb: Q2_0 only"); SV_HB = 1; } }
    if (getenv("BONSAI_SV_PROFILE") && atoi(getenv("BONSAI_SV_PROFILE"))) sv_n = 0;
    printf("[serve] tuning: prep %s, conv+DeltaNet %s, decode attention %s, prefill attention %s, trunk mat-vec %s, MTP draft head %s, MTP layer %s%s\n",
           SV_PREP == 3 ? "cols3" : "cols", FUSE_DELTA ? "fused" : "separate", SV_ATT == 2 ? "tiled" : "split",
           PF && PC.att_ver == 3 ? "tiled, V staged" : PF && PC.att_ver == 2 ? "tiled" : "split", SV_HB ? "hb (half block per lane)" : "default", MTP_PICK ? "picked column" : "all columns", MTP_Q4 ? "Q4_0 (requantized)" : "Q8_0", sv_n >= 0 ? ", profiling on" : "");
    // checkpoints: default 4 (Q2_0, ~53 MB each for 9B); PTQ1_0 0 (150 MiB each for 27B: the live cache still
    // continues a conversation, only switching between conversations reprocesses the prompt)
    int nck_min = WT == PTQ1_TYPE ? 0 : 1;
    NCK = getenv("BONSAI_NCK") ? atoi(getenv("BONSAI_NCK")) : (WT == PTQ1_TYPE ? 0 : 4); if (NCK < nck_min) NCK = nck_min; if (NCK > 16) NCK = 16;
    ck_bytes = (u64)NREC * (3ull * CC * 4 + (u64)NVH * 128 * 128 * 4);
    CK = calloc(NCK ? NCK : 1, sizeof(ck_t));
    nvp_vram_tag("checkpoints");
    for (int i = 0; i < NCK; i++) CK[i].va = Z(ck_bytes);
    nvp_vram_tag("other");
    hst = calloc(1, sizeof(struct State) + 16);
    st_va = nvp_vram((sizeof(struct State) + 0xfff) & ~0xfffull);
    PC.st_va = st_va;
    IMG_ROWS = getenv("BONSAI_IMG_ROWS") ? (u32)atoi(getenv("BONSAI_IMG_ROWS")) : 0;
    if (IMG_ROWS) {   // image pool before the context, so "auto" sizes the KV cache to what is left
        if (KQB || PM || IP || LV) DIE("BONSAI_IMG_ROWS: image input needs the default fp16/fp32 K/V cache, the ring state and no LV mode");
        if (IMG_ROWS > (1u << 20)) DIE("BONSAI_IMG_ROWS=%u: at most %u", IMG_ROWS, 1u << 20);
        IMG_PAD = getenv("BONSAI_IMG_PAD") ? (u32)atoi(getenv("BONSAI_IMG_PAD")) : 0;
        if (IMG_PAD >= V) DIE("BONSAI_IMG_PAD=%u: not a token id", IMG_PAD);
        nvp_vram_tag("image pool");
        img_pool = Z((u64)IMG_ROWS * D * 4);
        img_first = calloc(IMG_ROWS, 4); img_nx = calloc(IMG_ROWS, 4); img_ny = calloc(IMG_ROWS, 4); img_set = calloc(IMG_ROWS, 1);
        nvp_vram_tag("other");
        printf("[serve] image input on: pool of %u rows (%.1f MB), pad token %u\n", IMG_ROWS, (double)IMG_ROWS * D * 4 / 1e6, IMG_PAD);
    }
    // ---- context: KV cache + attention partials last, so "auto" can size them to the VRAM that is left ----
    // per attention layer i (MTP last): cache bytes per position of K (= V) and of the K / V scales (kv8.h; 0 when not quantized)
    u32 nkv = L - NREC + (MTP ? 1 : 0);
    u64 kbl[65], vbl[65], sbk[65], sbv[65], kv_tok = 0;
    for (u32 i = 0; i < nkv; i++) { kq_bpp(i, &kbl[i], &vbl[i], &sbk[i], &sbv[i], KV16); kv_tok += kbl[i] + vbl[i] + sbk[i] + sbv[i]; }
    u64 att_tok = (u64)TA * H * (8 + HD * 4) / ATT_S_HOST;
    if (!MAXCTX) {
        // auto (2026-12-06 laptop: sizing from nvidia-smi alone left ~15 MiB too little and the 32 per-layer KV
        // allocations failed part-way): estimate from nvidia-smi, then ONE allocation holding every
        // context-sized buffer, retried 256 positions smaller until the driver grants it
        double used = smi_used_mib(), tot = smi_total_mib();
        u64 reserve = getenv("BONSAI_VRAM_RESERVE_MB") ? strtoull(getenv("BONSAI_VRAM_RESERVE_MB"), NULL, 10) : 64;
        u64 c = 4096;
        if (used >= 0 && tot > 0) {
            double avail = (tot - used - reserve) * 1048576.0;
            c = avail > 0 ? (u64)(avail / (kv_tok + att_tok)) : 0;
        } else printf("[serve] max_ctx auto: nvidia-smi unavailable, trying from 4096\n");
        c &= ~255ull; if (c > 4095ull * 256) c = 4095ull * 256;
        u64 A4 = 4096, va = 0, sz = 0, tried = 0;
        #define AL(x) (((x) + A4 - 1) & ~(A4 - 1))
        for (; c >= 256; c -= 256, tried++) {
            u64 ns = c / ATT_S_HOST; sz = 0;
            for (u32 i = 0; i < nkv; i++) sz += AL(c * kbl[i]) + AL(c * vbl[i]) + AL(c * sbk[i]) + AL(c * sbv[i]);
            sz += AL((u64)TA * H * ns * 8) + AL((u64)TA * H * ns * HD * 4) + 2 * AL(4 * (c + 16));
            nvp_vram_tag("KV cache");
            va = gpu_alloc(sz, 0, 0, 0, 0, NULL);
            if (va) break;
        }
        if (!va) DIE("max_ctx auto: no VRAM for even 256 positions (%.0f of %.0f MiB used)", used, tot);
        MAXCTX = (u32)c; NS = MAXCTX / ATT_S_HOST; vb += sz;
        printf("[serve] max_ctx auto: %u positions (%.0f of %.0f MiB used before the KV cache, %llu MiB kept free, %.1f KiB per position; %llu smaller tries)\n",
               MAXCTX, used, tot, (unsigned long long)reserve, (kv_tok + att_tok) / 1024.0, (unsigned long long)tried);
        PB.n = 0; zero_gpu(va, sz & ~15ull);
        u64 o = va;
        for (u32 i = 0; i < nkv; i++) {
            u64 *kc_ = i < L - NREC ? &KC[i] : &mkc, *vc_ = i < L - NREC ? &VC[i] : &mvc;
            *kc_ = o; o += AL(MAXCTX * kbl[i]); *vc_ = o; o += AL(MAXCTX * vbl[i]);
            if (sbk[i]) { KQ[i].ksc = o; o += AL(MAXCTX * sbk[i]); KQ[i].vsc = o; o += AL(MAXCTX * sbv[i]); }
        }
        pml = o; o += AL((u64)TA * H * NS * 8); pacc = o; o += AL((u64)TA * H * NS * HD * 4);
        hst->prompt_va = o; o += AL(4ull * (MAXCTX + 16)); hst->out_va = o; o += AL(4ull * (MAXCTX + 16));
        #undef AL
        nvp_vram_tag("other");
        seq = calloc(MAXCTX + 16, 4);
    } else {
    nvp_vram_tag("KV cache");
    for (u32 i = 0; i < nkv; i++) {   // one allocation per layer and side
        u64 *kc_ = i < L - NREC ? &KC[i] : &mkc, *vc_ = i < L - NREC ? &VC[i] : &mvc;
        *kc_ = Z((u64)MAXCTX * kbl[i]); *vc_ = Z((u64)MAXCTX * vbl[i]);
        if (sbk[i]) { KQ[i].ksc = Z((u64)MAXCTX * sbk[i]); KQ[i].vsc = Z((u64)MAXCTX * sbv[i]); }
    }
    nvp_vram_tag("attention partials");
    pml = Z((u64)TA * H * NS * 8); pacc = Z((u64)TA * H * NS * HD * 4);
    nvp_vram_tag("other");
    seq = calloc(MAXCTX + 16, 4);
    hst->prompt_va = Z(4ull * (MAXCTX + 16)); hst->out_va = Z(4ull * (MAXCTX + 16));
    }
    kvl = 0; for (u32 i = 0; i < nkv; i++) kvl += (u64)MAXCTX * (kbl[i] + vbl[i] + sbk[i] + sbv[i]);   // all K/V bytes (incl. MTP, scales)
    PC.max_ctx = MAXCTX; PC.pml = pml; PC.pacc = pacc; PC.att_ns = NS;
    if (IMG_ROWS) {   // M-RoPE positions + image row per slot (vision_kernels.cuh)
        VIS_MAXS = MAXCTX + 16;
        u64 vbytes = (4ull * (VIS_HDR + 4 * VIS_MAXS) + 15) & ~15ull;
        vis_va = Z(vbytes); vis_h = calloc(1, vbytes);
        PC.vis = vis_va; PC.img_pool = img_pool; PC.vis_maxs = VIS_MAXS;
    }
    printf("[serve] buffers %.2f GB (KV fp%d %.2f GB for %u positions, %d checkpoints of %.1f MB, recurrent state %s %.1f MB); total on the GPU %.2f GB\n",
           vb / 1e9, KQB ? KQB : KV16 ? 16 : 32, kvl / 1e9, MAXCTX, NCK, ck_bytes / 1e6,
           IP ? "1 slot in place" : "5-slot ring", NREC * (NCS * 3.0 * CC * 4 + NSS * (double)NVH * 128 * 128 * 4) / 1e6, (vb + BYTES) / 1e9);
    if (smi0 >= 0) {
        vram_reconcile("serve", smi0, smi_ctx);
        printf("[serve] kv cache: ctx %u x %u attention layers x %llu B/position (%d-bit%s) = %.1f MiB\n", MAXCTX, nkv,
               (unsigned long long)(kv_tok / nkv), KQB ? KQB : KV16 ? 16 : 32, KQB ? ", incl. scales" : "", (double)kvl / 1048576.0);
    }
    write_state(1, 0, 0);
    T_BUF = now_s();
    build_segments();
    if (GUARD_MATS) printf("[serve] identity guard: %u multi-column PTQ1_0 mat-vecs in the built passes have no per-column-identical multi-column kernel; they run as %u one-column kernels (exact vs plain decoding)\n", GUARD_MATS, GUARD_COLS);
    { double e = now_s();
      printf("[serve] startup %.1f s: open+GPU init %.1f, embedding %.1f, weights %.1f, MTP %.1f, buffers+context %.1f, pushbuffer %.1f\n",
             e - T_START, T_INIT - T_START, T_EMB ? T_EMB - T_INIT : 0, T_W - (T_EMB ? T_EMB : T_INIT), T_MTP - T_W, T_BUF - T_MTP, e - T_BUF); }
    printf("READY %u %u %u %u\n", V, MAXCTX, T, MTP); fflush(stdout);
    for (;;) {
        char *ln = line_get(-1);
        if (!strncmp(ln, "SEQ ", 4)) cmd_seq(ln + 4);
        else if (!strncmp(ln, "GEN ", 4)) cmd_gen(ln + 4);
        else if (!strncmp(ln, "STOP", 4)) continue;   // late STOP after a finished generation
        else if (!strncmp(ln, "RESET", 5)) { live_n = 0; for (int i = 0; i < NCK; i++) CK[i].used = 0; printf("OK 0 reset\n"); fflush(stdout); }
        else if (!strncmp(ln, "QUIT", 4)) break;
        else if (!strncmp(ln, "IMG ", 4)) cmd_img(ln + 4);
        else if (!strncmp(ln, "PROF", 4)) cmd_prof();
        else if (!strncmp(ln, "HASH", 4)) cmd_hash();
        else if (!strncmp(ln, "LVB", 3)) cmd_lvb(ln + 3);
        else if (!strncmp(ln, "USKIP", 5)) { __sync_synchronize(); printf("OK uskip %llu %llu\n", uskip_cnt[0], uskip_cnt[1]); uskip_cnt[0] = uskip_cnt[1] = 0; wmb(); fflush(stdout); }
        else if (!strncmp(ln, "LSE ", 4)) { KQ_LSE = atoi(ln + 4); printf("OK lse %d\n", KQ_LSE); fflush(stdout); }
        else if (!strncmp(ln, "KVDUMP ", 7)) { u64 kcs[65], vcs[65]; for (u32 i = 0; i < nkv; i++) { kcs[i] = i < L - NREC ? KC[i] : mkc; vcs[i] = i < L - NREC ? VC[i] : mvc; } cmd_kvdump(ln + 7, nkv, kcs, vcs, KV16); }
        else if (ln[0]) { printf("ERR unknown command\n"); fflush(stdout); }
    }
    return 0;
}
