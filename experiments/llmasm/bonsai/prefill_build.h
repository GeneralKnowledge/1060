// prefill_build.h - emits one batched-prefill pass (prefill_kernels.cuh) into a pushbuffer, for any
// engine front end over the same model (bonsai_pascal.c, the server). Include after nvp.h, the
// engine's PB / QP / M globals, mat_t and hetero_opts.h.
//
// A pass of T <= 16 tokens (T <= 8 with r4): tokens st->prompt[st->pos .. +T) -> embedding -> all
// layers with the Q2_0 GEMM -> conv / DeltaNet state and KV cache at positions pos .. pos+T-1.
// It does NOT advance st->pos (emit pf_emit_advance, or do your own bookkeeping after the pass).
// State targets: per recurrent layer i, conv state at conv0 + i * conv_layer_stride (bytes) and
// DeltaNet state at S0 + i * S_layer_stride (bytes); with ring = 1 the kernels add st->ring *
// conv_slot_floats / S_slot_floats floats (a ring of slots, updated in place at the current slot).
// hout != 0: also writes output_norm(x) of the T columns to hout [T][D] (the trunk's h, e.g. for
// an MTP layer), else the pass ends after the last layer.
#ifndef PREFILL_BUILD_H
#define PREFILL_BUILD_H
#ifndef PTQ1_TYPE
#define PTQ1_TYPE 143   // PrismML PTQ1_0 (27B): mat_t.type; weights repacked by ptq1_repack.h, GEMM in ptq1_kernels.cuh
#endif
typedef struct { int rec; mat_t in, out, gu, down; u64 an, pn, qn, kn, conv_w, dt, a, nw, wb, wa; } layer_t;
typedef struct {
    u32 L, D, F, H, KV, HD, NROT, CC, DIN, NVH, NKH, HB, grouped, max_ctx; float eps, theta;
    u64 sign[3]; u32 signw[3]; int emb_inverse;      // prism.hadamard sign vectors by width
    const layer_t *Ly; mat_t E; u64 st_va;
    u64 xT, hn, xq, xf, big, cv, att, q, tok;          // column buffers for T <= Tmax (see pf_buffers)
    u64 conv0, conv_layer_stride, S0, S_layer_stride; int ring; u64 conv_slot_floats, S_slot_floats;
    u64 kc, vc, kv_layer_bytes;                        // KV cache: layer j (j-th attention layer) at kc + j * kv_layer_bytes
    u64 out_norm, hout;
    int r4, nogemm;                                    // GEMM choice (r4: 128 rows per CTA, T <= 8), timing-only skip
    int wr;                                            // T > 8: row groups per GEMM CTA (1 = k_q2g16, 2 / 4 = k_q2g16w2 / w4)
    int prep_g;                                        // CTAs per 4096 chunk in the prep (0 = the one-token default)
    int delta_ver;                                     // k_delta_pf 1 / 2 / 3 / 4 (0 = 3; engine default 4 since 2026-12-07 (agent mode 2); v3 measured the same as 2;
                                                       // 4 = k_delta_pre4 + k_delta_pf4, bit-identical to 2, needs the q buffer >= T * 2 * NVH floats)
    int prep_ver;                                      // 2 = k_prep_cols2, 0 / 3 = k_prep_cols3 where B = chunk = 4096
    // server front end (bonsai_serve.c): per-layer KV allocations, split attention for long contexts
    const u64 *kcs, *vcs;                              // != 0: KV of attention layer j at kcs[j] / vcs[j] (else kc / vc above)
    u64 pml, pacc; u32 att_ns;                         // att_ns != 0: k_attn_split / k_attn_combine (ATT_S chunks, att_ns of them)
                                                       // instead of k_attn_cols (shared memory max_ctx * 4 bytes)
    int kv16;                                          // K/V cache in fp16 (k_qk_rope_cols_h / k_attn_split_h; needs att_ns)
    const unsigned char *skip;                         // != 0: layers with skip[l] set are left out (BONSAI_SKIP_LAYERS)
    const char *ptq1_g;                                // PTQ1_0 GEMM for T > 8 (0 = "k_ptq1g16w4"; BONSAI_PF_PTQ1G); T <= 8 uses k_ptq1g8w4
    int att_ver;                                       // 2: k_attn_fl64[_h] (tiled, K/V read once per pass); 3: k_attn_fl64v[_h] (same, V via shared memory); else k_attn_split[_h]
    u64 kv_bt, kv_blk;                                 // != 0: paged K/V (multi_agent.h BONSAI_AGENT_PAGED): the sequence's block table
                                                       // (32-position blocks, kv_blk rows each); kcs / vcs = this layer's K / V in block 0
    int pf_scale;                                      // BONSAI_PF_SCALE (LOSSY, tune thread 2026-12-07; engines default 64 for Q2_0 by user decision, 32 for PTQ1_0): 0 / 32 = one activation scale per
                                                       // 32; 64 / 4096 = per 64 / per 4096-chunk (k_prep_cols3c*), and the GEMM sums 64
                                                       // weights per scale (k_q2g16w4c) unless pf_scale_gemm32
    int pf_scale_gemm32;                               // 1: coarse scales but the per-32 GEMM (isolates the quantization change from the GEMM's order)
    int (*kq_emit)(const void *c, u32 ai, u32 T, u64 qn, u64 kn, u64 kcl, u64 vcl);   // != 0: emits attention layer ai itself when its K/V cache is
                                                       // quantized (bonsai_serve kv8.h, BONSAI_KV=8|4|3) and returns the launch count, else 0
    int g16;                                           // 1: the 16-column GEMM (k_q2g16w4 with wr 4) also for T <= 8 (agent mode's fused
                                                       // prefill + decode passes: each column's result does not depend on T)
} pf_ctx_t;

static u64 pf_sign(const pf_ctx_t *c, u32 w) { for (int i = 0; i < 3; i++) if (c->signw[i] == w) return c->sign[i]; return 0; }

// bytes of each column buffer for Tmax columns (allocate them before building any pushbuffer)
static void pf_buffer_sizes(const pf_ctx_t *c, u32 Tmax, u64 sz[9]) {
    u32 BIG = 2 * c->F; if (c->CC + c->DIN > BIG) BIG = c->CC + c->DIN;
    u32 QR = c->H * 2 * c->HD + 2 * c->KV * c->HD; if (QR > BIG) BIG = QR;
    u32 AW = c->DIN > c->H * c->HD ? c->DIN : c->H * c->HD;
    u64 s[9] = {(u64)Tmax * c->D * 4, (u64)Tmax * c->D * 4, (u64)Tmax * BIG, (u64)Tmax * (BIG / 32) * 8 + 16, (u64)Tmax * BIG * 4,
                (u64)Tmax * c->CC * 4, (u64)Tmax * AW * 4, (u64)Tmax * c->H * c->HD * 4, 256};
    memcpy(sz, s, sizeof s);
}

// launch recorder for the prefill profile (BONSAI_PF_PROFILE): pushbuffer offset before each launch
#define PF_REC_MAX 4096
static u32 pf_rec_lb[PF_REC_MAX + 1]; static const char *pf_rec_name[PF_REC_MAX]; static int pf_rec_n = -1;   // -1 = off
static void (*pf_launch_hook)(const char *k);   // != 0: called before every launch (agent-mode profile records names + offsets)
static int pf_launch(const char *k, u32 gx, u32 gy, u32 bx, u32 sh, params_t *p) {
    if (pf_launch_hook) pf_launch_hook(k);
    if (pf_rec_n >= 0 && pf_rec_n < PF_REC_MAX) { pf_rec_lb[pf_rec_n] = PB.n; pf_rec_name[pf_rec_n++] = k; }
    nvp_launch(&PB, &QP, &M, mod_get(&M, k), gx, gy, bx, sh, p->b, p->n); return 1;
}
// prep of T columns of width n (stride in floats between columns), optional RMSNorm weight w (then
// hn_out gets the normed values), optional swiglu over [gate | up]
static int pf_coarse;   // the last pf_prep wrote coarse (>= 64) activation scales: k_q2g16w4c may consume them
static int pf_prep(const pf_ctx_t *c, u32 T, u64 src, u32 stride, u64 w, u64 hn_out, u32 n, int swiglu) {
    pf_coarse = 0;
    u32 u = c->HB ? c->HB : 32, ch = 0;
    for (u32 k = u; k <= 4096 && k <= n; k += u) if (n % k == 0) ch = k;
    if (!ch) DIE("prefill prep for width %u", n);
    params_t p = {0}; P_u64(&p, src); P_u32(&p, stride); P_u64(&p, w); P_u64(&p, pf_sign(c, n)); P_u64(&p, c->xq); P_u64(&p, c->xf);
    P_u64(&p, w ? hn_out : 0); P_u32(&p, n); P_u32(&p, ch); P_u32(&p, c->HB); P_f32(&p, c->eps); P_u32(&p, swiglu);
    if (w && ch != n) return pf_launch("k_prep_cols_n", n / ch, T, 1024, 0, &p);   // RMSNorm wider than one chunk (27B: D 5120)
    if (c->prep_ver != 2 && c->HB == 4096 && ch == 4096) {   // 64 x 64 FWHT version (prefill_kernels.cuh)
        P_u32(&p, 1);
        if (c->pf_scale == 64 || c->pf_scale == 4096) { pf_coarse = 1; return pf_launch(c->pf_scale == 64 ? "k_prep_cols3c64" : "k_prep_cols3c4k", n / ch, T, 1024, 0, &p); }
        return pf_launch("k_prep_cols3", n / ch, T, 1024, 0, &p);
    }
    u32 g = opt_prep2_g(ch, c->HB);
    if (g && c->prep_g) { u32 R = c->HB / 64; if (R % c->prep_g || (ch / c->prep_g) % 32) DIE("prefill prep: G %d", c->prep_g); g = c->prep_g; }
    if (g) { P_u32(&p, g); return pf_launch("k_prep_cols2", n / ch * g, T, 1024, 0, &p); }
    return pf_launch("k_prep_cols", n / ch, T, 1024, 0, &p);
}
// BONSAI_PF_MMA (Kaggle thread, after T4 bundle v5): 1 = Q2_0 prefill GEMM on int8 tensor cores (k_q2m16, 128 rows per
// CTA), 2 = k_q2m16r2 (64 rows per CTA); 0 / unset = k_q2g16w4 (dp4a). Turing+ only (the runtime is kaggle/nvt.h);
// meant to be bit-identical to k_q2g16w4 (same exact per-32 integer sums, same float order), checked by q2_bench.
static int pf_mma(void) {
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("BONSAI_PF_MMA"); v = e ? atoi(e) : 0;
#ifndef NVT_SHARED_WINDOW
        if (v) DIE("BONSAI_PF_MMA needs a Turing or newer GPU (integer mma; this runtime is the Pascal one)");
#endif
        if (v) printf("[prefill] GEMM on tensor cores: %s\n", v == 2 ? "k_q2m16r2" : "k_q2m16");
    }
    return v;
}
static int pf_gemm(const pf_ctx_t *c, u32 T, const mat_t *m, u64 y, int add) {
    if (m->K % 128) DIE("prefill GEMM: K %u not a multiple of 128", m->K);
    if (T > 64 || (c->r4 && T > 8) || (T > 16 && (m->type == PTQ1_TYPE || c->g16))) DIE("prefill GEMM: T %u too large", T);
    if (c->nogemm) return 0;
    if (T > 16) {   // wider passes (Kaggle v7): one weight read for 32 / 64 columns on tensor cores, else 16-column slices
        params_t p = {0}; P_u64(&p, m->qs); P_u64(&p, m->d); P_u64(&p, c->xq); P_u64(&p, c->xf); P_u64(&p, y);
        P_u32(&p, m->rows); P_u32(&p, m->K); P_u32(&p, T);
        if (pf_mma() && T <= 32) return pf_launch(add ? "k_q2m32_add" : "k_q2m32_set", (m->rows + 63) / 64, 1, 256, 0, &p);
        if (pf_mma()) return pf_launch(add ? "k_q2m64_add" : "k_q2m64_set", (m->rows + 63) / 64, 1, 256, 0, &p);
        // no tensor cores: the 16-column GEMM on column slices (activations at xq + c K, scales at xf + c K / 32 float2,
        // outputs at y + c rows); each column's result is the same as in a 16-column pass
        int n = 0;
        for (u32 c0 = 0; c0 < T; c0 += 16) {
            u32 tc = T - c0 < 16 ? T - c0 : 16;
            pf_ctx_t cs = *c; cs.xq = c->xq + (u64)c0 * m->K; cs.xf = c->xf + (u64)c0 * (m->K / 32) * 8;
            n += pf_gemm(&cs, tc, m, y + (u64)c0 * m->rows * 4, add);
        }
        return n;
    }
    if (m->type == PTQ1_TYPE) {   // ptq1_kernels.cuh gemm_ptq1: rows per CTA = 32 R WR of the variant
        // default T > 8: half-block GEMM, 2 rows per lane (hgemm run 2026-12-08: 9B 1024-token prompt 4.18 -> 3.93 s per-32,
        // 3.63 s per-64; 27B 512 tokens 7.19 -> 6.74 s). BONSAI_PF_PTQ1G=k_ptq1g16w4 reverts to the full-block GEMM.
        // c->g16 (agent fused / uniform passes): the 16-column kernel for every width, as k_q2g16w4 below, so a
        // column's result does not depend on how many columns the pass has (gemm_ptq1h zero-pads columns >= T)
        const char *g = T > 8 || c->g16 ? (c->ptq1_g ? c->ptq1_g : pf_coarse && !c->pf_scale_gemm32 ? "k_ptq1h16r2w4c" : "k_ptq1h16r2w4") : "k_ptq1g8w4";
        u32 rpc = strstr(g, "w8") ? 256 : strstr(g, "w2") ? 64 : strstr(g, "r2w4") ? 256 : 128;
        // interned name: the profiler (sv_nm) keeps the pointer, a stack buffer showed up as an unnamed kernel
        static char names[16][48]; static int nn; char k0[48]; snprintf(k0, sizeof k0, "%s_%s", g, add ? "add" : "set");
        const char *k = 0; for (int i = 0; i < nn; i++) if (!strcmp(names[i], k0)) k = names[i];
        if (!k) { if (nn == 16) DIE("prefill GEMM: too many PTQ1_0 kernel names"); strcpy(names[nn], k0); k = names[nn++]; }
        params_t p = {0}; P_u64(&p, m->qs); P_u64(&p, c->xq); P_u64(&p, c->xf); P_u64(&p, y);
        P_u32(&p, m->rows); P_u32(&p, m->K); P_u32(&p, T);
        return pf_launch(k, (m->rows + rpc - 1) / rpc, 1, 256, 0, &p);
    }
    params_t p = {0}; P_u64(&p, m->qs); P_u64(&p, m->d); P_u64(&p, c->xq); P_u64(&p, c->xf); P_u64(&p, y);
    P_u32(&p, m->rows); P_u32(&p, m->K); P_u32(&p, T);
    if (c->r4) return pf_launch(add ? "k_q2g8r4_add" : "k_q2g8r4_set", (m->rows + 127) / 128, 1, 256, 0, &p);
    if (c->g16 && c->wr != 4) DIE("prefill GEMM: g16 needs wr 4");
    if (c->g16) T = 16;   // (T only picks the kernel below; the launch passes the real column count)
    if (T > 8 && c->wr == 2) return pf_launch(add ? "k_q2g16w2_add" : "k_q2g16w2_set", (m->rows + 127) / 128, 1, 256, 0, &p);
    if (T > 8 && c->wr == 4 && pf_coarse && !c->pf_scale_gemm32) return pf_launch(add ? "k_q2g16w4c_add" : "k_q2g16w4c_set", (m->rows + 255) / 256, 1, 256, 0, &p);
    if (T > 8 && c->wr == 4 && pf_mma()) {   // Turing tensor cores, bit-identical to k_q2g16w4 (tc_kernels.cuh)
        if (pf_mma() == 2) return pf_launch(add ? "k_q2m16r2_add" : "k_q2m16r2_set", (m->rows + 63) / 64, 1, 256, 0, &p);
        return pf_launch(add ? "k_q2m16_add" : "k_q2m16_set", (m->rows + 127) / 128, 1, 256, 0, &p);
    }
    if (T > 8 && c->wr == 4) return pf_launch(add ? "k_q2g16w4_add" : "k_q2g16w4_set", (m->rows + 255) / 256, 1, 256, 0, &p);
    return pf_launch(T > 8 ? (add ? "k_q2g16_add" : "k_q2g16_set") : (add ? "k_q2g8_add" : "k_q2g8_set"), (m->rows + 63) / 64, 1, 256, 0, &p);
}

// emit one pass of T tokens; returns the number of launches
static int pf_emit_pass(const pf_ctx_t *c, u32 T) {
    int n = 0; params_t p;
    u32 QR = c->H * 2 * c->HD + 2 * c->KV * c->HD, R = c->CC + c->DIN;
    p = (params_t){0}; P_u64(&p, c->st_va); P_u64(&p, c->tok); P_u32(&p, T); n += pf_launch("k_pf_tokens", 1, 1, 64, 0, &p);
    if (c->E.type == PTQ1_TYPE) {   // natural-order PTQ1_0 rows (host or VRAM), as k_embed_ptq1
        p = (params_t){0}; P_u64(&p, c->tok); P_u64(&p, c->E.qs); P_u64(&p, c->emb_inverse ? pf_sign(c, c->D) : 0);
        P_u64(&p, c->xT); P_u32(&p, c->D); P_u32(&p, c->emb_inverse ? c->HB : 0); n += pf_launch("k_embed_ptq1_cols", 1, T, 1024, 0, &p);
    } else {
    p = (params_t){0}; P_u64(&p, c->tok); P_u64(&p, c->E.qs); P_u64(&p, c->E.d); P_u64(&p, c->emb_inverse ? pf_sign(c, c->D) : 0);
    P_u64(&p, c->xT); P_u32(&p, c->D); P_u32(&p, c->emb_inverse ? c->HB : 0); n += pf_launch("k_embed_cols", 1, T, 1024, 0, &p);
    }
    u32 ri = 0, ai = 0;
    for (u32 l = 0; l < c->L; l++) {
        const layer_t *y = &c->Ly[l];
        if (c->skip && c->skip[l]) { if (y->rec) ri++; else ai++; continue; }
        n += pf_prep(c, T, c->xT, c->D, y->an, c->hn, c->D, 0);
        n += pf_gemm(c, T, &y->in, c->big, 0);
        if (y->rec) {
            p = (params_t){0}; P_u64(&p, c->ring ? c->st_va : 0); P_u64(&p, c->conv_slot_floats); P_u64(&p, c->big); P_u32(&p, R);
            P_u64(&p, c->conv0 + ri * c->conv_layer_stride); P_u64(&p, y->conv_w); P_u64(&p, c->cv); P_u32(&p, c->CC); P_u32(&p, T);
            n += pf_launch("k_conv_pf", (c->CC + 255) / 256, 1, 256, 0, &p);
            p = (params_t){0}; P_u64(&p, c->ring ? c->st_va : 0); P_u64(&p, c->S_slot_floats); P_u64(&p, c->cv); P_u32(&p, c->CC); P_u64(&p, c->hn);
            P_u64(&p, y->wb); P_u64(&p, y->wa); P_u64(&p, y->dt); P_u64(&p, y->a); P_u64(&p, c->S0 + ri * c->S_layer_stride);
            P_u64(&p, c->big + (u64)c->CC * 4); P_u32(&p, R); P_u64(&p, y->nw); P_u64(&p, c->att); P_u32(&p, c->D); P_u32(&p, c->NKH);
            P_u32(&p, c->grouped); P_f32(&p, c->eps); P_u32(&p, T);
            if (c->delta_ver == 1 || c->delta_ver == 2) n += pf_launch(c->delta_ver == 1 ? "k_delta_pf" : "k_delta_pf2", c->NVH, 1, 512, 0, &p);
            else if (c->delta_ver == 4) {   // state-free work for all (head, token) pairs first (beta / decay into the free q buffer,
                                            // normed q / k over cv in place), then one 256-thread CTA per head (bit-identical to v2)
                if (c->NVH % 4 || T > 64) DIE("prefill DeltaNet v4: NVH %u (needs a multiple of 4), T %u", c->NVH, T);
                params_t p0 = {0}; P_u64(&p0, c->cv); P_u32(&p0, c->CC); P_u64(&p0, c->hn); P_u64(&p0, y->wb); P_u64(&p0, y->wa); P_u64(&p0, y->dt);
                P_u64(&p0, y->a); P_u64(&p0, c->q); P_u32(&p0, c->D); P_u32(&p0, c->NKH); P_f32(&p0, c->eps); P_u32(&p0, T);
                n += pf_launch("k_delta_pre4", c->NVH / 4, (T + 3) / 4, 128, 0, &p0);
                if (T <= 16) { P_u64(&p, c->q); n += pf_launch("k_delta_pf4", c->NVH, 1, 256, 0, &p); }
                else for (u32 c0 = 0; c0 < T; c0 += 16) {   // the scan in 16-token pieces, state carried in place: the same
                    u32 tc = T - c0 < 16 ? T - c0 : 16;      // per-token operations as one pass (k_delta_pf4 holds 16 tokens)
                    params_t pc = {0}; P_u64(&pc, c->ring ? c->st_va : 0); P_u64(&pc, c->S_slot_floats); P_u64(&pc, c->cv + (u64)c0 * c->CC * 4);
                    P_u32(&pc, c->CC); P_u64(&pc, c->hn + (u64)c0 * c->D * 4);
                    P_u64(&pc, y->wb); P_u64(&pc, y->wa); P_u64(&pc, y->dt); P_u64(&pc, y->a); P_u64(&pc, c->S0 + ri * c->S_layer_stride);
                    P_u64(&pc, c->big + (u64)c->CC * 4 + (u64)c0 * R * 4); P_u32(&pc, R); P_u64(&pc, y->nw); P_u64(&pc, c->att + (u64)c0 * c->NVH * 128 * 4);
                    P_u32(&pc, c->D); P_u32(&pc, c->NKH); P_u32(&pc, c->grouped); P_f32(&pc, c->eps); P_u32(&pc, tc);
                    P_u64(&pc, c->q + (u64)c0 * 2 * c->NVH * 4);
                    n += pf_launch("k_delta_pf4", c->NVH, 1, 256, 0, &pc);
                }
            } else {
                n += pf_launch("k_delta_pf3", c->NVH * 4, 1, 128, 0, &p);
                p = (params_t){0}; P_u64(&p, c->big + (u64)c->CC * 4); P_u32(&p, R); P_u64(&p, y->nw); P_u64(&p, c->att);
                P_u32(&p, c->NKH); P_u32(&p, c->grouped); P_f32(&p, c->eps); n += pf_launch("k_gnorm_pf", c->NVH, T, 128, 0, &p);
            }
            n += pf_prep(c, T, c->att, c->DIN, 0, 0, c->DIN, 0);
            ri++;
        } else {
            u64 kcl = c->kcs ? c->kcs[ai] : c->kc + ai * c->kv_layer_bytes, vcl = c->vcs ? c->vcs[ai] : c->vc + ai * c->kv_layer_bytes;
            int kqn = c->kq_emit ? c->kq_emit(c, ai, T, y->qn, y->kn, kcl, vcl) : 0;   // quantized K/V layer (bonsai_serve kv8.h): rope + attention + combine
            if (kqn) n += kqn;
            else {
            p = (params_t){0}; P_u64(&p, c->st_va); P_u64(&p, c->big); P_u32(&p, QR); P_u64(&p, y->qn); P_u64(&p, y->kn); P_u64(&p, c->q);
            P_u64(&p, kcl); P_u64(&p, vcl); P_u32(&p, c->H); P_u32(&p, c->KV); P_u32(&p, c->NROT); P_f32(&p, c->eps); P_f32(&p, c->theta);
            if (c->kv16 && !c->att_ns) DIE("prefill: fp16 KV needs the split attention");
            if (c->kv_bt && (!c->kv16 || c->att_ver < 2)) DIE("prefill: paged K/V needs fp16 K/V and the tiled attention");
            if (c->kv_bt) { P_u64(&p, c->kv_bt); P_u64(&p, c->kv_blk); }
            n += pf_launch(c->kv_bt ? "k_qk_rope_cols_hp" : c->kv16 ? "k_qk_rope_cols_h" : "k_qk_rope_cols", c->H + c->KV, T, 256, 0, &p);
            if (c->att_ns) {   // column groups of 16 / (H / KV) columns in grid y (k_attn_split)
                u32 G = c->H / c->KV, cpg = 16 / G, ng = (T + cpg - 1) / cpg;
                if (!cpg) DIE("prefill split attention: %u query heads per KV head", G);
                p = (params_t){0}; P_u64(&p, c->st_va); P_u64(&p, c->q); P_u64(&p, kcl); P_u64(&p, vcl); P_u64(&p, c->pml); P_u64(&p, c->pacc);
                P_u32(&p, c->H); P_u32(&p, c->KV); P_u32(&p, T); P_u32(&p, c->att_ns);
                if (c->att_ver >= 2) {   // tiled (tune thread): 64 query rows (16 columns x 4 heads) per CTA; 3: V staged in shared memory (bit-identical)
                    u32 cpg2 = 64 / G, ng2 = (T + cpg2 - 1) / cpg2;
                    if (!cpg2 || 64 % G) DIE("prefill tiled attention: %u query heads per KV head", G);
                    if (c->kv_bt) { P_u64(&p, c->kv_bt); P_u64(&p, c->kv_blk); }
                    int v3 = c->att_ver == 3;
                    n += pf_launch(c->kv_bt ? (v3 ? "k_attn_fl64v_hp" : "k_attn_fl64_hp") : c->kv16 ? (v3 ? "k_attn_fl64v_h" : "k_attn_fl64_h") : (v3 ? "k_attn_fl64v" : "k_attn_fl64"),
                                   c->KV, c->att_ns * ng2, 256, 0, &p);
                } else n += pf_launch(c->kv16 ? "k_attn_split_h" : "k_attn_split", c->KV, c->att_ns * ng, 256, 0, &p);
                p = (params_t){0}; P_u64(&p, c->st_va); P_u64(&p, c->pml); P_u64(&p, c->pacc); P_u64(&p, c->big); P_u32(&p, QR); P_u64(&p, c->att);
                P_u32(&p, c->H); P_u32(&p, c->att_ns); n += pf_launch("k_attn_combine", c->H, T, 256, 0, &p);
            } else {
            p = (params_t){0}; P_u64(&p, c->st_va); P_u64(&p, c->q); P_u64(&p, c->big); P_u32(&p, QR); P_u64(&p, kcl); P_u64(&p, vcl); P_u64(&p, c->att);
            P_u32(&p, c->H); P_u32(&p, c->KV); n += pf_launch("k_attn_cols", c->H, T, 256, c->max_ctx * 4, &p);
            }
            }
            n += pf_prep(c, T, c->att, c->H * c->HD, 0, 0, c->H * c->HD, 0);
            ai++;
        }
        n += pf_gemm(c, T, &y->out, c->xT, 1);
        n += pf_prep(c, T, c->xT, c->D, y->pn, c->hn, c->D, 0);
        n += pf_gemm(c, T, &y->gu, c->big, 0);
        n += pf_prep(c, T, c->big, 2 * c->F, 0, 0, c->F, 1);
        n += pf_gemm(c, T, &y->down, c->xT, 1);
    }
    if (c->hout) n += pf_prep(c, T, c->xT, c->D, c->out_norm, c->hout, c->D, 0);
    return n;
}
// st->pos += T, st->token = prompt[pos], st->best = 0 (the one-token path's bookkeeping)
static int pf_emit_advance(const pf_ctx_t *c, u32 T) {
    params_t p = {0}; P_u64(&p, c->st_va); P_u32(&p, T); return pf_launch("k_pf_advance", 1, 1, 32, 0, &p);
}
#endif
