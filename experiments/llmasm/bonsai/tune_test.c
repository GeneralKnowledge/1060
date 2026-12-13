// tune_test.c - kernel-level checks and timings for the tuning thread's new kernels (tune_kernels.cuh), with
// random data in the 9B's shapes and no model file, through the no-CUDA driver path:
//   1. attention: k_attn_fl64[_h] / k_attn_fl16[_h] vs k_attn_split[_h] (+ k_attn_combine both), prefill
//      passes of 16 columns and decode passes of 3 at several context lengths: worst difference of the
//      outputs relative to their largest magnitude, and the GPU time of each
//   2. decode prep: k_prep_cols3 vs k_prep_cols (int8 codes may differ by one where rounding ties move)
//   3. fused conv + DeltaNet (k_cdelta_cols) vs k_conv_cols + k_delta_cols: outputs and every state slot
//      written must be bit-identical
//   5. coarse-scale prefill prep (BONSAI_PF_SCALE 64 / 4096, lossy) vs k_prep_cols3: shared scales, sums, half-step bounds
//   4. prefill DeltaNet v4 (k_delta_pre4 + k_delta_pf4) vs k_delta_pf2: bit-identical outputs and state; time of v2 / v3 / v4
// Usage: tune_test bonsai_kernels.cubin   (REPS=n timing repeats, default 20)
#include "../pascal/nvp.h"
#include <math.h>
#include <stddef.h>

static module_t M; static qpool_t QP; static pb_t PB; static u32 *PBMEM; static volatile u32 *SEM; static u64 SEM_VA; static u32 SEQ;
static u8 *STG; static u64 STG_VA; static const u64 STG_SIZE = 4u << 20;
static void run_now(double timeout) {
    pb_sem_release(&PB, SEM_VA, ++SEQ);
    nvp_submit(&PB, 0, PB.n);
    nvp_wait(SEM, SEQ, timeout, "run");
    PB.n = 0; QP.used = 0;
}
static void L(const char *k, u32 gx, u32 gy, u32 bx, params_t *p) { nvp_launch(&PB, &QP, &M, mod_get(&M, k), gx, gy, bx, 0, p->b, p->n); }
static void put(u64 dst, const void *src, u64 n) {   // n multiple of 16
    for (u64 o = 0; o < n; o += STG_SIZE) {
        u64 c = n - o < STG_SIZE ? n - o : STG_SIZE;
        memcpy(STG, (const u8 *)src + o, c); wmb();
        params_t p = {0}; P_u64(&p, STG_VA); P_u64(&p, dst + o); P_u64(&p, (c + 15) / 16);
        L("k_copy", 128, 1, 256, &p); run_now(10.0);
    }
}
static void get(void *dst, u64 src, u64 n) {
    for (u64 o = 0; o < n; o += STG_SIZE) {
        u64 c = n - o < STG_SIZE ? n - o : STG_SIZE;
        params_t p = {0}; P_u64(&p, src + o); P_u64(&p, STG_VA); P_u64(&p, (c + 15) / 16);
        L("k_copy", 128, 1, 256, &p); run_now(10.0);
        memcpy((u8 *)dst + o, STG, c);
    }
}
static u64 galloc(u64 n) { return nvp_vram((n + 0xfff) & ~0xfffull); }
static u32 rs = 12345;
static float frand(void) { rs = rs * 1664525u + 1013904223u; return ((rs >> 8) & 0xffff) / 65536.f - 0.5f; }
static void fill(float *v, u64 n, float sc) { for (u64 i = 0; i < n; i++) v[i] = frand() * sc; }
static u64 upf(const float *v, u64 n) { u64 va = galloc(n * 4 + 16); put(va, v, (n * 4 + 15) & ~15ull); return va; }
static uint16_t f2h(float f) {   // round to nearest even, finite normal range only (test data)
    u32 x; memcpy(&x, &f, 4); u32 s = (x >> 16) & 0x8000; int e = (int)((x >> 23) & 255) - 127 + 15; u32 m = x & 0x7fffff;
    if (e <= 0) return (uint16_t)s;
    u32 h = s | (e << 10) | (m >> 13); u32 rem = m & 0x1fff;
    if (rem > 0x1000 || (rem == 0x1000 && (h & 1))) h++;
    return (uint16_t)h;
}

struct State { u32 token, pos, n_prompt, n_stop; unsigned long long best;
               unsigned long long bestc[4]; u32 ring, vtok[4], nacc;
               unsigned long long bestm[4]; u32 amax[4], nxt[4];
               u64 prompt_va, out_va; u32 pend, pad_; };
static u64 st_va; static struct State *hst;
static void set_state(u32 pos, u32 ring) {
    u64 pva = hst->prompt_va, ova = hst->out_va;
    memset(hst, 0, sizeof *hst); hst->pos = pos; hst->ring = ring; hst->prompt_va = pva; hst->out_va = ova;
    put(st_va, hst, (sizeof *hst + 15) & ~15ull);
}
static double timed(int reps, void (*emit)(void *), void *arg) {   // GPU time of one emit(), median-ish (mean of reps after a warm-up)
    emit(arg); run_now(30.0);
    for (int i = 0; i < reps; i++) emit(arg);
    double t = now_s(); run_now(60.0); return (now_s() - t) / reps;
}

// ---- 1. attention ----
#define ATT_S 256
static const u32 H = 16, KVH = 4, HD = 256;
static u32 NS, A_T, A_kv16, A_fl, MAXCTX;
static u64 A_q, A_kc, A_vc, A_kh, A_vh, A_pml, A_pacc, A_qkv, A_out;
static void emit_att(void *unused) {
    (void)unused;
    u32 G = H / KVH;
    params_t p = {0}; P_u64(&p, st_va); P_u64(&p, A_q); P_u64(&p, A_kv16 ? A_kh : A_kc); P_u64(&p, A_kv16 ? A_vh : A_vc); P_u64(&p, A_pml); P_u64(&p, A_pacc);
    P_u32(&p, H); P_u32(&p, KVH); P_u32(&p, A_T); P_u32(&p, NS);
    if (A_fl) {
        u32 MR = A_T > 4 ? 64 : 16, ng = (A_T * G + MR - 1) / MR;
        char k[32]; snprintf(k, sizeof k, "k_attn_fl%u%s%s", MR, A_fl == 2 ? "v" : "", A_kv16 ? "_h" : "");   // A_fl 2: V staged (64 rows only)
        L(k, KVH, NS * ng, 256, &p);
    } else {
        u32 cpg = 16 / G, ng = (A_T + cpg - 1) / cpg;
        L(A_kv16 ? "k_attn_split_h" : "k_attn_split", KVH, NS * ng, 256, &p);
    }
    p = (params_t){0}; P_u64(&p, st_va); P_u64(&p, A_pml); P_u64(&p, A_pacc); P_u64(&p, A_qkv); P_u32(&p, H * 2 * HD + 2 * KVH * HD); P_u64(&p, A_out);
    P_u32(&p, H); P_u32(&p, NS); L("k_attn_combine", H, A_T, 256, &p);
}
static int test_attention(int reps) {
    int ok = 1;
    MAXCTX = 65536; NS = MAXCTX / ATT_S;   // the autotuned server runs at ctx 65280
    u64 nkv = (u64)MAXCTX * KVH * HD, QR = H * 2 * HD + 2 * KVH * HD;
    float *kv = malloc(nkv * 4); uint16_t *kvh = malloc(nkv * 2);
    fill(kv, nkv, 2.0f); for (u64 i = 0; i < nkv; i++) kvh[i] = f2h(kv[i]);
    A_kc = upf(kv, nkv); A_kh = galloc(nkv * 2); put(A_kh, kvh, nkv * 2);
    fill(kv, nkv, 2.0f); for (u64 i = 0; i < nkv; i++) kvh[i] = f2h(kv[i]);
    A_vc = upf(kv, nkv); A_vh = galloc(nkv * 2); put(A_vh, kvh, nkv * 2);
    float *q = malloc(16 * H * HD * 4); fill(q, 16 * H * HD, 6.0f); A_q = upf(q, 16 * H * HD);   // larger q: peaked softmax rows too
    float *qkv = malloc(16 * QR * 4); fill(qkv, 16 * QR, 4.0f); A_qkv = upf(qkv, 16 * QR);
    A_pml = galloc((u64)16 * H * NS * 8); A_pacc = galloc((u64)16 * H * NS * HD * 4); A_out = galloc((u64)16 * H * HD * 4);
    float *o1 = malloc(16 * H * HD * 4), *o2 = malloc(16 * H * HD * 4);
    struct { u32 T, pos; } cs[] = {{16, 0}, {16, 5}, {16, 250}, {16, 1000}, {16, 4000}, {16, 16000}, {16, 30000}, {16, 45000}, {16, 60000},
                                   {3, 0}, {3, 300}, {3, 4000}, {3, 16000}, {3, 30000}, {3, 45000}, {3, 60000}};
    for (u32 kv16 = 0; kv16 < 2; kv16++)
        for (u32 i = 0; i < sizeof cs / sizeof *cs; i++) {
            A_T = cs[i].T; A_kv16 = kv16;
            set_state(cs[i].pos, 0);
            A_fl = 0; double t1 = timed(reps, emit_att, 0); get(o1, A_out, (u64)A_T * H * HD * 4);
            A_fl = 1; double t2 = timed(reps, emit_att, 0); get(o2, A_out, (u64)A_T * H * HD * 4);
            double mx = 0, worst = 0;
            for (u64 j = 0; j < (u64)A_T * H * HD; j++) { if (fabs(o1[j]) > mx) mx = fabs(o1[j]); }
            int nan = 0;
            for (u64 j = 0; j < (u64)A_T * H * HD; j++) { if (!isfinite(o2[j])) nan++; double e = fabs(o1[j] - o2[j]) / (mx + 1e-30); if (e > worst) worst = e; }
            int good = !nan && worst < 2e-5;
            ok &= good;
            printf("%s attention %s T %2u pos %5u: split %8.1f us  tiled %8.1f us  (%.2fx)  worst diff %.1e of max |out| %.3f%s\n",
                   good ? "PASS" : "FAIL", kv16 ? "fp16 KV" : "fp32 KV", A_T, cs[i].pos, t1 * 1e6, t2 * 1e6, t1 / t2, worst, mx, nan ? "  NON-FINITE" : "");
            if (A_T > 4) {   // BONSAI_PF_ATT=3: V staged in shared memory, must be bit-identical to the tiled kernel
                A_fl = 2; double t3 = timed(reps, emit_att, 0); get(o1, A_out, (u64)A_T * H * HD * 4);
                int same = !memcmp(o1, o2, (u64)A_T * H * HD * 4);
                ok &= same;
                printf("%s attention %s T %2u pos %5u: tiled %8.1f us  V-staged %8.1f us  (%.2fx)  %s\n", same ? "PASS" : "FAIL",
                       kv16 ? "fp16 KV" : "fp32 KV", A_T, cs[i].pos, t2 * 1e6, t3 * 1e6, t2 / t3, same ? "bit-identical" : "OUTPUT DIFFERS");
            }
        }
    return ok;
}

// ---- 2. decode prep ----
static int test_prep(void) {
    int ok = 1;
    const u32 T = 3;
    struct { u32 n, swiglu, norm; } cs[] = {{4096, 0, 1}, {4096, 0, 0}, {12288, 1, 0}};
    float *signs = malloc(12288 * 4); for (u32 i = 0; i < 12288; i++) signs[i] = frand() > 0 ? 1.f : -1.f;
    u64 sg4 = upf(signs, 4096), sg12 = upf(signs, 12288);
    float *w = malloc(4096 * 4); for (u32 i = 0; i < 4096; i++) w[i] = 1.f + frand();
    u64 wv = upf(w, 4096);
    for (u32 ci = 0; ci < 3; ci++) {
        u32 n = cs[ci].n, in_n = cs[ci].swiglu ? 2 * n : n;
        float *x = malloc((u64)T * in_n * 4); fill(x, (u64)T * in_n, 3.f);
        u64 xv = upf(x, (u64)T * in_n), xq = galloc((u64)T * n), xf = galloc((u64)T * n / 32 * 8), hn = galloc((u64)T * n * 4);
        int8_t *q1 = malloc((u64)T * n), *q2 = malloc((u64)T * n); float *f1 = malloc((u64)T * n / 4), *f2 = malloc((u64)T * n / 4);
        double tt[2];
        for (int v = 0; v < 2; v++) {
            params_t p = {0}; P_u64(&p, xv); P_u32(&p, in_n); P_u64(&p, cs[ci].norm ? wv : 0); P_u64(&p, n == 4096 ? sg4 : sg12); P_u64(&p, xq); P_u64(&p, xf);
            P_u64(&p, cs[ci].norm ? hn : 0); P_u32(&p, n); P_u32(&p, 4096); P_u32(&p, 4096); P_f32(&p, 1e-6f); P_u32(&p, cs[ci].swiglu);
            if (v) P_u32(&p, 1);
            const char *k = v ? "k_prep_cols3" : "k_prep_cols";
            L(k, n / 4096, T, 1024, &p); run_now(10.0);
            for (int r = 0; r < 20; r++) L(k, n / 4096, T, 1024, &p);
            double t0 = now_s(); run_now(10.0); tt[v] = (now_s() - t0) / 20;
            get(v ? q2 : q1, xq, ((u64)T * n + 15) & ~15ull); get(v ? f2 : f1, xf, (u64)T * n / 32 * 8);
        }
        u64 off1 = 0, offbig = 0; double fe = 0;
        for (u64 i = 0; i < (u64)T * n; i++) { int d = abs(q1[i] - q2[i]); if (d == 1) off1++; else if (d > 1) offbig++; }
        for (u64 i = 0; i < (u64)T * n / 16; i++) { double e = fabs(f1[i] - f2[i]) / (fabs(f1[i]) + 1e-6); if (e > fe) fe = e; }
        int good = offbig == 0 && off1 * 1000 < (u64)T * n && fe < 1e-3;
        ok &= good;
        printf("%s decode prep n %5u%s%s: k_prep_cols %6.1f us, k_prep_cols3 %6.1f us (%.2fx); int8 codes off by one %llu of %llu, more %llu; scales worst %.1e\n",
               good ? "PASS" : "FAIL", n, cs[ci].swiglu ? " swiglu" : "", cs[ci].norm ? " rmsnorm" : "", tt[0] * 1e6, tt[1] * 1e6, tt[0] / tt[1],
               (unsigned long long)off1, (unsigned long long)T * n, (unsigned long long)offbig, fe);
    }
    return ok;
}

// ---- 3. fused conv + DeltaNet ----
#define NRING 5
static int test_cdelta(void) {
    const u32 D = 4096, NVH = 32, NKH = 16, DIN = NVH * 128, CC = 2 * NKH * 128 + DIN, R = CC + DIN;
    int ok = 1;
    float *big = malloc((u64)4 * R * 4); fill(big, (u64)4 * R, 2.f);
    float *hn = malloc((u64)4 * D * 4); fill(hn, (u64)4 * D, 1.f);
    float *wb = malloc((u64)NVH * D * 4); fill(wb, (u64)NVH * D, 0.05f);
    float *wa = malloc((u64)NVH * D * 4); fill(wa, (u64)NVH * D, 0.05f);
    float *cw = malloc((u64)CC * 4 * 4); fill(cw, (u64)CC * 4, 1.f);
    float *dt = malloc(NVH * 4), *a = malloc(NVH * 4), *nw = malloc(128 * 4);
    for (u32 i = 0; i < NVH; i++) { dt[i] = frand(); a[i] = -0.5f - frand(); }
    for (u32 i = 0; i < 128; i++) nw[i] = 1.f + frand() * 0.2f;
    u64 cs_n = (u64)NRING * 3 * CC, ss_n = (u64)NRING * NVH * 128 * 128;
    float *cs0 = malloc(cs_n * 4); fill(cs0, cs_n, 1.f);
    float *ss0 = malloc(ss_n * 4); fill(ss0, ss_n, 0.2f);
    u64 vbig = upf(big, (u64)4 * R), vhn = upf(hn, (u64)4 * D), vwb = upf(wb, (u64)NVH * D), vwa = upf(wa, (u64)NVH * D), vcw = upf(cw, (u64)CC * 4);
    u64 vdt = upf(dt, NVH), va = upf(a, NVH), vnw = upf(nw, 128);
    u64 cvT = galloc((u64)4 * CC * 4), att = galloc((u64)4 * DIN * 4);
    float *outA = malloc((u64)4 * DIN * 4), *outB = malloc((u64)4 * DIN * 4), *csA = malloc(cs_n * 4), *csB = malloc(cs_n * 4), *ssA = malloc(ss_n * 4), *ssB = malloc(ss_n * 4);
    for (u32 T = 1; T <= 4; T++)
        for (u32 grouped = 0; grouped < 2; grouped++) {
            u32 ring = (T * 3 + grouped) % NRING;
            double tt[2];
            for (int v = 0; v < 2; v++) {
                u64 vcs = upf(cs0, cs_n), vss = upf(ss0, ss_n);
                set_state(100, ring);
                params_t p;
                double t0 = 0;
                for (int pass = 0; pass < 2; pass++) {   // pass 0: the checked run; pass 1: timing (state already updated, same work)
                    if (pass == 1) t0 = now_s();
                    if (!v) {
                        p = (params_t){0}; P_u64(&p, st_va); P_u64(&p, vbig); P_u32(&p, R); P_u64(&p, vcs); P_u64(&p, vcw); P_u64(&p, cvT); P_u32(&p, CC); P_u32(&p, T);
                        L("k_conv_cols", (CC + 255) / 256, 1, 256, &p);
                        p = (params_t){0}; P_u64(&p, st_va); P_u64(&p, cvT); P_u32(&p, CC); P_u64(&p, vhn); P_u64(&p, vwb); P_u64(&p, vwa); P_u64(&p, vdt); P_u64(&p, va);
                        P_u64(&p, vss); P_u64(&p, vbig + (u64)CC * 4); P_u32(&p, R); P_u64(&p, vnw); P_u64(&p, att); P_u32(&p, D); P_u32(&p, NKH); P_u32(&p, grouped);
                        P_f32(&p, 1e-6f); P_u32(&p, T);
                        L("k_delta_cols", NVH, 1, 512, &p);
                    } else {
                        p = (params_t){0}; P_u64(&p, st_va); P_u64(&p, vbig); P_u32(&p, R); P_u64(&p, vcs); P_u64(&p, vcw); P_u32(&p, CC); P_u64(&p, vhn); P_u64(&p, vwb);
                        P_u64(&p, vwa); P_u64(&p, vdt); P_u64(&p, va); P_u64(&p, vss); P_u64(&p, vnw); P_u64(&p, att); P_u32(&p, D); P_u32(&p, NKH); P_u32(&p, grouped);
                        P_f32(&p, 1e-6f); P_u32(&p, T);
                        L("k_cdelta_cols", NVH, 1, 512, &p);
                    }
                    run_now(10.0);
                    if (pass == 0) { get(v ? outB : outA, att, (u64)T * DIN * 4); get(v ? csB : csA, vcs, cs_n * 4); get(v ? ssB : ssA, vss, ss_n * 4); }
                }
                tt[v] = now_s() - t0;
            }
            u64 dout = 0, dcs = 0, dss = 0;
            for (u64 i = 0; i < (u64)T * DIN; i++) dout += memcmp(&outA[i], &outB[i], 4) != 0;
            for (u64 i = 0; i < cs_n; i++) dcs += memcmp(&csA[i], &csB[i], 4) != 0;
            for (u64 i = 0; i < ss_n; i++) dss += memcmp(&ssA[i], &ssB[i], 4) != 0;
            int good = !dout && !dcs && !dss;
            ok &= good;
            printf("%s conv+DeltaNet T %u grouped %u ring %u: bit-identical outputs (%llu differ), conv slots (%llu differ), state slots (%llu differ); "
                   "separate %.0f us, fused %.0f us (host clock, one pass incl. submit)\n", good ? "PASS" : "FAIL", T, grouped, ring,
                   (unsigned long long)dout, (unsigned long long)dcs, (unsigned long long)dss, tt[0] * 1e6, tt[1] * 1e6);
        }
    return ok;
}

// ---- 4. prefill DeltaNet v4 (k_delta_pre4 + k_delta_pf4) vs k_delta_pf2: outputs and state bit-identical;
// GPU time of a pass for v2, v3 (k_delta_pf3 + k_gnorm_pf) and v4, at the 9B's and the 27B's shapes
typedef struct { u32 D, NVH, NKH, T, grouped, ver; u64 cv, hn, wb, wa, dt, a, S, big, nw, att, q; u32 CC, R; } dpf_t;
static void emit_dpf(void *arg) {
    dpf_t *d = arg; params_t p = {0};
    if (d->ver == 4) {
        P_u64(&p, d->cv); P_u32(&p, d->CC); P_u64(&p, d->hn); P_u64(&p, d->wb); P_u64(&p, d->wa); P_u64(&p, d->dt); P_u64(&p, d->a); P_u64(&p, d->q);
        P_u32(&p, d->D); P_u32(&p, d->NKH); P_f32(&p, 1e-6f); P_u32(&p, d->T);
        L("k_delta_pre4", d->NVH / 4, (d->T + 3) / 4, 128, &p);
        p = (params_t){0};
    }
    P_u64(&p, st_va); P_u64(&p, 0); P_u64(&p, d->cv); P_u32(&p, d->CC); P_u64(&p, d->hn); P_u64(&p, d->wb); P_u64(&p, d->wa); P_u64(&p, d->dt); P_u64(&p, d->a);
    P_u64(&p, d->S); P_u64(&p, d->big + (u64)d->CC * 4); P_u32(&p, d->R); P_u64(&p, d->nw); P_u64(&p, d->att); P_u32(&p, d->D); P_u32(&p, d->NKH);
    P_u32(&p, d->grouped); P_f32(&p, 1e-6f); P_u32(&p, d->T);
    if (d->ver == 2) L("k_delta_pf2", d->NVH, 1, 512, &p);
    else if (d->ver == 3) {
        L("k_delta_pf3", d->NVH * 4, 1, 128, &p);
        p = (params_t){0}; P_u64(&p, d->big + (u64)d->CC * 4); P_u32(&p, d->R); P_u64(&p, d->nw); P_u64(&p, d->att); P_u32(&p, d->NKH); P_u32(&p, d->grouped);
        P_f32(&p, 1e-6f); L("k_gnorm_pf", d->NVH, d->T, 128, &p);
    } else { P_u64(&p, d->q); L("k_delta_pf4", d->NVH, 1, 256, &p); }
}
static int test_delta_pf(int reps) {
    static const u32 shapes[2][3] = {{4096, 32, 16}, {5120, 48, 16}};   // D, NVH, NKH: 9B, 27B
    int ok = 1;
    for (int si = 0; si < 2; si++) {
        u32 D = shapes[si][0], NVH = shapes[si][1], NKH = shapes[si][2], DIN = NVH * 128, CC = 2 * NKH * 128 + DIN, R = CC + DIN;
        float *big = malloc((u64)16 * R * 4); fill(big, (u64)16 * R, 2.f);
        float *cv = malloc((u64)16 * CC * 4); fill(cv, (u64)16 * CC, 1.f);
        float *hn = malloc((u64)16 * D * 4); fill(hn, (u64)16 * D, 1.f);
        float *wb = malloc((u64)NVH * D * 4); fill(wb, (u64)NVH * D, 0.05f);
        float *wa = malloc((u64)NVH * D * 4); fill(wa, (u64)NVH * D, 0.05f);
        float *dt = malloc(NVH * 4), *a = malloc(NVH * 4), *nw = malloc(128 * 4);
        for (u32 i = 0; i < NVH; i++) { dt[i] = frand(); a[i] = -0.5f - frand(); }
        for (u32 i = 0; i < 128; i++) nw[i] = 1.f + frand() * 0.2f;
        u64 ss_n = (u64)NVH * 128 * 128;
        float *ss0 = malloc(ss_n * 4); fill(ss0, ss_n, 0.2f);
        dpf_t d = { .D = D, .NVH = NVH, .NKH = NKH, .CC = CC, .R = R };
        d.big = upf(big, (u64)16 * R); d.hn = upf(hn, (u64)16 * D); d.wb = upf(wb, (u64)NVH * D); d.wa = upf(wa, (u64)NVH * D);
        d.dt = upf(dt, NVH); d.a = upf(a, NVH); d.nw = upf(nw, 128);
        d.att = galloc((u64)16 * DIN * 4); d.q = galloc((u64)16 * 2 * NVH * 4 + 16); d.cv = galloc((u64)16 * CC * 4 + 16); d.S = galloc(ss_n * 4 + 16);
        float *outA = malloc((u64)16 * DIN * 4), *outB = malloc((u64)16 * DIN * 4), *ssA = malloc(ss_n * 4), *ssB = malloc(ss_n * 4);
        static const u32 Ts[3] = {1, 5, 16};
        for (int ti = 0; ti < 3; ti++)
            for (u32 grouped = 0; grouped < 2; grouped++) {
                d.T = Ts[ti]; d.grouped = grouped;
                set_state(100, 0);
                for (int v = 0; v < 2; v++) {   // v2, then v4, each from the same state and conv output
                    put(d.cv, cv, (u64)16 * CC * 4); put(d.S, ss0, ss_n * 4);
                    d.ver = v ? 4 : 2; emit_dpf(&d); run_now(10.0);
                    get(v ? outB : outA, d.att, (u64)d.T * DIN * 4); get(v ? ssB : ssA, d.S, ss_n * 4);
                }
                u64 dout = 0, dss = 0;
                for (u64 i = 0; i < (u64)d.T * DIN; i++) dout += memcmp(&outA[i], &outB[i], 4) != 0;
                for (u64 i = 0; i < ss_n; i++) dss += memcmp(&ssA[i], &ssB[i], 4) != 0;
                double tv[3] = {0, 0, 0};
                if (d.T == 16)
                    for (int v = 0; v < 3; v++) {   // timing (state and cv drift over the repeats; same work)
                        put(d.cv, cv, (u64)16 * CC * 4); put(d.S, ss0, ss_n * 4);
                        d.ver = 2 + v; tv[v] = timed(reps, emit_dpf, &d);
                    }
                int good = !dout && !dss;
                ok &= good;
                printf("%s prefill DeltaNet v4 vs v2, %s D %u NVH %u T %u grouped %u: outputs %llu differ, state %llu differ",
                       good ? "PASS" : "FAIL", si ? "27B" : "9B", D, NVH, d.T, grouped, (unsigned long long)dout, (unsigned long long)dss);
                if (d.T == 16) printf("; v2 %.1f us, v3 %.1f us, v4 %.1f us (v4 %.2fx v2)", tv[0] * 1e6, tv[1] * 1e6, tv[2] * 1e6, tv[0] / tv[2]);
                printf("\n");
            }
        free(big); free(cv); free(hn); free(wb); free(wa); free(dt); free(a); free(nw); free(ss0); free(outA); free(outB); free(ssA); free(ssB);
    }
    return ok;
}

// ---- 5. coarse-scale prefill prep (lossy toggle BONSAI_PF_SCALE): k_prep_cols3c64 / c4k vs k_prep_cols3 on the same input:
// the group shares d (pair / whole chunk), d = the group's largest per-32 d, xf.y = d * sum of the group-32's codes, and every
// dequantized value within half a step of each path's of the per-32 path's value
static int test_prep_coarse(void) {
    int ok = 1;
    const u32 T = 3, n = 4096;
    float *signs = malloc(n * 4); for (u32 i = 0; i < n; i++) signs[i] = frand() > 0 ? 1.f : -1.f;
    float *w = malloc(n * 4); for (u32 i = 0; i < n; i++) w[i] = 1.f + frand();
    u64 sg = upf(signs, n), wv = upf(w, n);
    float *x = malloc((u64)T * n * 4); fill(x, (u64)T * n, 3.f);
    for (u64 i = 0; i < (u64)T * n; i += 97) x[i] *= 20.f;   // outliers, so group maxima differ
    u64 xv = upf(x, (u64)T * n), xq = galloc((u64)T * n), xf = galloc((u64)T * n / 32 * 8), hn = galloc((u64)T * n * 4);
    int8_t *q[3]; float *f[3]; double tt[3];
    const char *ks[3] = {"k_prep_cols3", "k_prep_cols3c64", "k_prep_cols3c4k"};
    for (int v = 0; v < 3; v++) {
        q[v] = malloc((u64)T * n); f[v] = malloc((u64)T * n / 4);
        params_t p = {0}; P_u64(&p, xv); P_u32(&p, n); P_u64(&p, wv); P_u64(&p, sg); P_u64(&p, xq); P_u64(&p, xf);
        P_u64(&p, hn); P_u32(&p, n); P_u32(&p, 4096); P_u32(&p, 4096); P_f32(&p, 1e-6f); P_u32(&p, 0); P_u32(&p, 1);
        L(ks[v], n / 4096, T, 1024, &p); run_now(10.0);
        for (int r = 0; r < 20; r++) L(ks[v], n / 4096, T, 1024, &p);
        double t0 = now_s(); run_now(10.0); tt[v] = (now_s() - t0) / 20;
        get(q[v], xq, (u64)T * n); get(f[v], xf, (u64)T * n / 32 * 8);
    }
    for (int v = 1; v < 3; v++) {
        u32 G = v == 1 ? 64 : 4096; u64 bad_d = 0, bad_y = 0, bad_v = 0; double rms32 = 0, rmsc = 0, rmsx = 0;
        for (u32 c = 0; c < T; c++) for (u32 b = 0; b < n / 32; b++) {
            u64 fb = ((u64)c * (n / 32) + b) * 2, g0 = ((u64)c * (n / 32) + b / (G / 32) * (G / 32)) * 2;
            float d = f[v][fb], d32 = f[0][fb];
            float dmax = 0; for (u32 k = 0; k < G / 32; k++) dmax = fmaxf(dmax, f[0][g0 + 2 * k]);
            if (d != f[v][g0] || fabsf(d - dmax) > 1e-6f * dmax) bad_d++;
            long sq = 0;
            for (u32 i = 0; i < 32; i++) {
                u64 e = (u64)b * 32 + i, idx = (u64)c * n + (e & ~15ull) + (e & 3) * 4 + ((e & 15) >> 2);
                sq += q[v][idx];
                double a = (double)d * q[v][idx], a32 = (double)d32 * q[0][idx];
                if (fabs(a - a32) > 0.5 * (d + d32) * 1.001 + 1e-6) bad_v++;
                rmsx += a32 * a32; rmsc += (a - a32) * (a - a32); rms32 += 0.25 * d32 * d32 / 3.0;   // per-32 step^2 / 12
            }
            if (fabsf(f[v][fb + 1] - d * (float)sq) > 1e-5f * (fabsf(d * (float)sq) + d)) bad_y++;
        }
        int good = !bad_d && !bad_y && !bad_v;
        ok &= good;
        printf("%s coarse prep per %u (%s): shared scale wrong %llu, xf.y wrong %llu, values off by more than half a step %llu; RMS change vs per-32 %.2e "
               "of RMS %.2e; time %.1f us vs k_prep_cols3 %.1f us\n", good ? "PASS" : "FAIL", G, ks[v], (unsigned long long)bad_d, (unsigned long long)bad_y,
               (unsigned long long)bad_v, sqrt(rmsc / ((double)T * n)), sqrt(rmsx / ((double)T * n)), tt[v] * 1e6, tt[0] * 1e6);
        (void)rms32;
    }
    for (int v = 0; v < 3; v++) { free(q[v]); free(f[v]); }
    free(signs); free(w); free(x);
    return ok;
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s bonsai_kernels.cubin\n", argv[0]); return 2; }
    int reps = getenv("REPS") ? atoi(getenv("REPS")) : 20;
    nvp_init(0);
    mod_load(&M, argv[1], nvp_vram_mapped);
    u64 lmem = nvp_vram(NVP_LMEM_BYTES);
    PBMEM = nvp_vram_mapped(4u << 20); pb_init(&PB, PBMEM, (u64)(uintptr_t)PBMEM, (4u << 20) / 4);
    QP.cap = NVP_QMD_POOL(8u << 20); QP.mem = nvp_vram_mapped(QP.cap); QP.va = (u64)(uintptr_t)QP.mem; QP.used = 0;
    SEM = nvp_sys(4096); SEM_VA = (u64)(uintptr_t)SEM; *SEM = 0;
    STG = nvp_vram_mapped(STG_SIZE); STG_VA = (u64)(uintptr_t)STG;
    nvp_compute_init(&PB, lmem, NVP_LMEM_BYTES, M.code_va);
    run_now(5.0);
    hst = calloc(1, sizeof(struct State) + 16);
    st_va = galloc(sizeof(struct State));
    hst->prompt_va = galloc(4 * 4096); hst->out_va = galloc(4 * 4096);   // tests stay well below 4096 positions
    int ok = 1;
    if (!getenv("SKIP_DELTA")) ok &= test_cdelta();
    if (!getenv("SKIP_DPF")) ok &= test_delta_pf(reps);
    if (!getenv("SKIP_PREP")) ok &= test_prep();
    if (!getenv("SKIP_COARSE")) ok &= test_prep_coarse();
    if (!getenv("SKIP_ATT")) ok &= test_attention(reps);
    printf("%s\n", ok ? "TUNE KERNEL TESTS: ALL PASS" : "TUNE KERNEL TESTS: SOME FAILED");
    return ok ? 0 : 1;
}
