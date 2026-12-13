// kv8.h - quantized K/V cache for bonsai_serve (8 / 4 / 3 bits), LOSSY and opt-in: BONSAI_KV=8|4|3.
// Thread "Test 8-bit KV cache quality on the 9B" (2026-12-08). Kernels: kv8_kernels.cuh. Default stays fp16
// (user rule: lossy changes only once quality is proven equal and the gain is worth it). Not in agent mode.
//
// Env (read by kq_config, before any allocation):
//   BONSAI_KV=8|4|3          bits per K/V value
//   BONSAI_KV_V=4|3          V bits when K has 8 (mixed K 8 bits / V 4 or 3 bits); default = BONSAI_KV
//   BONSAI_KVQ_K, BONSAI_KVQ_V  scale scheme of K / V, a comma list: one of
//       tok      dynamic scale per (token, KV head) row of 256 values (default for 8 bits)
//       g32      dynamic scale per 32 values (default for 4 and 3 bits)
//       tensor   static scale per layer (calibrated; 8 bits only)
//       head     static scale per layer and KV head (calibrated; 8 bits only)
//       chan     static scale per layer, KV head and channel (calibrated; 8 bits only)
//       tokchan  per-channel smoothing (calibrated, sqrt of the channel absmax) + dynamic per-row scale
//     plus flags: rot (randomized Hadamard rotation of the row first; not with chan / tokchan), lm (Lloyd-Max
//     Gaussian levels + RMS scale instead of uniform levels + absmax; 4 / 3 bits)
//   BONSAI_KVQ_CAL=file      calibration (kv8_eval.py calib): per-channel absmax of K / V per attention layer
//   BONSAI_KVQ_MARGIN=x      static scales x times the calibrated absmax (default 1)
//   BONSAI_KVQ_LAYERS=0,3,.. attention layers to quantize (default all; the others stay fp16); "m" = the MTP layer
// Commands: LSE 1|0 (host-sampled passes also print "Z c lse" per column and, after P, "Y c logit" of each pick),
//   KVDUMP path n (dequantized K / V of every attention layer, positions 0..n-1, fp16 file; header below).

static int KQB, KQBV;                 // 0 = off, else K bits 8 / 4 / 3, V bits (= KQB, or 4 / 3 under 8-bit K)
typedef struct { int on, ngk, ngv; u64 ksc, vsc, kcf, vcf, kst, vst; } kq_layer_t;
static kq_layer_t KQ[65];             // per attention layer (index L - NREC = the MTP layer)
static struct { int g32, stat, chan, tokchan, rot, lm; const char *spec; } KQS[2];   // K, V scheme
static u64 KQ_CB; static float KQ_CBH[16]; static int KQ_LM;
static int KQ_LSE; static u64 KQ_LSEBUF;

static int kq_rb(void) { return 256 * KQB / 8; }
static int kq_rbv(void) { return 256 * KQBV / 8; }
static const char *kq_suffix(void) { static char b[8]; if (KQB == KQBV) snprintf(b, sizeof b, "%d", KQB); else snprintf(b, sizeof b, "%d%d", KQB, KQBV); return b; }
static void kq_parse(int kv, const char *s) {
    int bits = kv ? KQBV : KQB;
    KQS[kv].spec = s;
    char b[128]; snprintf(b, sizeof b, "%s", s);
    int base = 0;
    for (char *t = strtok(b, ","); t; t = strtok(NULL, ",")) {
        if (!strcmp(t, "tok")) base = 1;
        else if (!strcmp(t, "g32")) { base = 1; KQS[kv].g32 = 1; }
        else if (!strcmp(t, "tensor")) { base = 1; KQS[kv].stat = 1; }
        else if (!strcmp(t, "head")) { base = 1; KQS[kv].stat = 2; }
        else if (!strcmp(t, "chan")) { base = 1; KQS[kv].chan = 1; }
        else if (!strcmp(t, "tokchan")) { base = 1; KQS[kv].tokchan = 1; }
        else if (!strcmp(t, "rot")) KQS[kv].rot = 1;
        else if (!strcmp(t, "lm")) KQS[kv].lm = 1;
        else DIE("BONSAI_KVQ_%c=%s: unknown item %s", kv ? 'V' : 'K', s, t);
    }
    if (!base) DIE("BONSAI_KVQ_%c=%s: needs a scale (tok, g32, tensor, head, chan, tokchan)", kv ? 'V' : 'K', s);
    if ((KQS[kv].stat || KQS[kv].chan) && (bits != 8 || KQS[kv].g32)) DIE("BONSAI_KVQ_%c=%s: static scales need 8 bits, one scale per row", kv ? 'V' : 'K', s);
    if ((KQS[kv].chan || KQS[kv].tokchan) && KQS[kv].rot) DIE("BONSAI_KVQ_%c=%s: per-channel factors and rotation do not combine", kv ? 'V' : 'K', s);
    if (KQS[kv].lm && bits == 8) DIE("BONSAI_KVQ_%c=%s: lm (Lloyd-Max levels) is for 4 / 3 bits", kv ? 'V' : 'K', s);
    if (KQS[kv].lm && (KQS[kv].stat || KQS[kv].chan)) DIE("BONSAI_KVQ_%c=%s: lm needs dynamic scales", kv ? 'V' : 'K', s);
}
// per-channel absmax from the calibration file: cal[layer][kv][kh * HD + d]
static float *KQ_CAL[65][2];
static void kq_load_cal(const char *path, u32 nattn) {
    FILE *f = fopen(path, "r"); if (!f) DIE("BONSAI_KVQ_CAL=%s: cannot open", path);
    u32 na, kv, hd, ntok; char tag[16];
    if (fscanf(f, "%15s %u %u %u %u", tag, &na, &kv, &hd, &ntok) != 5 || strcmp(tag, "KVQCAL")) DIE("%s: not a KVQCAL file", path);
    if (kv != KV || hd != HD) DIE("%s: KV %u HD %u, model has %u %u", path, kv, hd, KV, HD);
    char w[4]; u32 l, kh;
    while (fscanf(f, "%3s %u %u", w, &l, &kh) == 3) {
        int which = w[0] == 'V';
        if (l >= 65 || kh >= KV) DIE("%s: layer %u head %u", path, l, kh);
        if (!KQ_CAL[l][which]) KQ_CAL[l][which] = calloc(KV * HD, 4);
        for (u32 d = 0; d < HD; d++) if (fscanf(f, "%f", &KQ_CAL[l][which][kh * HD + d]) != 1) DIE("%s: short row", path);
    }
    fclose(f);
    printf("[kvq] calibration %s: %u attention layers, %u tokens\n", path, na, ntok);
    (void)nattn;
}
static u64 kq_upload_f(const float *v, u32 n) { u64 va = zalloc((u64)n * 4 + 16); copy_to_gpu(va, v, ((u64)n * 4 + 15) & ~15ull); return va; }

// after the model is known, before the KV allocation
static void kq_config(u32 nattn) {   // nattn: attention layers incl. the MTP layer
    KQ_LSEBUF = zalloc(64);   // LSE command (any cache format)
    const char *b = getenv("BONSAI_KV");
    KQB = b && *b ? atoi(b) : 0;
    if (KQB != 8 && KQB != 4 && KQB != 3) { KQB = 0; return; }
    { const char *bv = getenv("BONSAI_KV_V"); KQBV = bv && *bv ? atoi(bv) : KQB; }
    if (KQBV != KQB && !(KQB == 8 && (KQBV == 4 || KQBV == 3))) DIE("BONSAI_KV_V=%d with BONSAI_KV=%d: mixed widths are K 8 bits with V 4 or 3", KQBV, KQB);
    if (HD != 256) DIE("BONSAI_KV=%d: head dim %u (kernels assume 256)", KQB, HD);
    const char *ks = getenv("BONSAI_KVQ_K"), *vs = getenv("BONSAI_KVQ_V");
    kq_parse(0, ks && *ks ? ks : KQB == 8 ? "tok" : "g32"); kq_parse(1, vs && *vs ? vs : KQBV == 8 ? "tok" : "g32");
    int need_cal = 0; for (int i = 0; i < 2; i++) need_cal |= KQS[i].stat || KQS[i].chan || KQS[i].tokchan;
    const char *cal = getenv("BONSAI_KVQ_CAL");
    if (need_cal) { if (!cal || !*cal) DIE("BONSAI_KVQ_K/V %s / %s need BONSAI_KVQ_CAL", KQS[0].spec, KQS[1].spec); kq_load_cal(cal, nattn); }
    float margin = getenv("BONSAI_KVQ_MARGIN") ? atof(getenv("BONSAI_KVQ_MARGIN")) : 1.f;
    // which layers
    int sel[65]; const char *ly = getenv("BONSAI_KVQ_LAYERS");
    for (u32 i = 0; i < nattn; i++) sel[i] = !ly || !*ly;
    if (ly && *ly) { char bb[256]; snprintf(bb, sizeof bb, "%s", ly); for (char *t = strtok(bb, ","); t; t = strtok(NULL, ",")) { if (t[0] == 'm') { if (MTP) sel[nattn - 1] = 1; } else { u32 i = atoi(t); if (i < nattn) sel[i] = 1; } } }
    // codebook (4 / 3 bits)
    int bcb = KQB < 8 ? KQB : KQBV;   // the codebook's width (the narrower side below 8 bits)
    int lmcb = KQB < 8 ? KQS[0].lm : KQS[1].lm;
    u32 Lv = 1u << bcb;
    static const float lm3[8] = {-2.1520f, -1.3440f, -0.7560f, -0.2451f, 0.2451f, 0.7560f, 1.3440f, 2.1520f};
    static const float lm4[16] = {-2.7326f, -2.0691f, -1.6181f, -1.2563f, -0.9424f, -0.6568f, -0.3881f, -0.1284f,
                                  0.1284f, 0.3881f, 0.6568f, 0.9424f, 1.2563f, 1.6181f, 2.0691f, 2.7326f};
    if (KQS[0].lm != KQS[1].lm && KQB < 8) DIE("BONSAI_KVQ_K/V: lm for both or neither (one codebook)");
    for (u32 c = 0; c < 16; c++) KQ_CBH[c] = bcb == 3 && lmcb ? (c < 8 ? lm3[c] : 0) : bcb == 4 && lmcb ? lm4[c] : c < Lv ? (float)c - (Lv - 1) * 0.5f : 0.f;
    KQ_LM = lmcb;
    KQ_CB = kq_upload_f(KQ_CBH, 16);
    float *tmp = malloc(KV * HD * 4);
    for (u32 i = 0; i < nattn; i++) {
        kq_layer_t *q = &KQ[i];
        q->on = sel[i]; if (!q->on) continue;
        for (int kv = 0; kv < 2; kv++) {
            const float *c = KQ_CAL[i][kv];
            int st = KQS[kv].stat, ch = KQS[kv].chan, tc = KQS[kv].tokchan;
            int ng = KQS[kv].g32 ? 8 : 1;
            u64 cf = 0, sv = 0;
            if ((st || ch || tc) && !c) {
                if (i == nattn - 1 && MTP) { printf("[kvq] MTP layer: no calibration, %c uses dynamic per-row scales\n", kv ? 'V' : 'K'); st = ch = tc = 0; }
                else DIE("BONSAI_KVQ_CAL: no %c statistics for attention layer %u", kv ? 'V' : 'K', i);
            }
            if (st) {   // static row scale per head (tensor: the max over heads)
                float m = 0;
                for (u32 kh = 0; kh < KV; kh++) { float mh = 0; for (u32 d = 0; d < HD; d++) mh = fmaxf(mh, c[kh * HD + d]); tmp[kh] = mh; m = fmaxf(m, mh); }
                for (u32 kh = 0; kh < KV; kh++) tmp[kh] = (st == 1 ? m : tmp[kh]) * margin / 127.f;
                sv = kq_upload_f(tmp, KV);
            } else if (ch) {   // static per channel: cf = absmax / 127, row scale 1
                for (u32 j = 0; j < KV * HD; j++) tmp[j] = fmaxf(c[j], 1e-6f) * margin / 127.f;
                cf = kq_upload_f(tmp, KV * HD);
                for (u32 kh = 0; kh < KV; kh++) tmp[kh] = 1.f;
                sv = kq_upload_f(tmp, KV);
            } else if (tc) {   // smoothing sqrt(absmax), normalised to mean 1 per head, then dynamic scale
                for (u32 kh = 0; kh < KV; kh++) {
                    double s = 0; for (u32 d = 0; d < HD; d++) s += sqrtf(fmaxf(c[kh * HD + d], 1e-6f));
                    for (u32 d = 0; d < HD; d++) tmp[kh * HD + d] = sqrtf(fmaxf(c[kh * HD + d], 1e-6f)) / (float)(s / HD);
                }
                cf = kq_upload_f(tmp, KV * HD);
            }
            if (kv) { q->vcf = cf; q->vst = sv; q->ngv = ng; } else { q->kcf = cf; q->kst = sv; q->ngk = ng; }
        }
    }
    free(tmp);
    printf("[kvq] K/V cache K %d-bit, V %d-bit (LOSSY, opt-in): K %s, V %s, codebook %s, layers %s%s\n", KQB, KQBV, KQS[0].spec, KQS[1].spec,
           KQB == 8 && KQBV == 8 ? "int8" : lmcb ? "Lloyd-Max" : "uniform", ly && *ly ? ly : "all", MTP ? " (incl. MTP layer)" : "");
}
// bytes per position of one layer's K (= V) cache and of its K (= V... per side) scales
static void kq_bpp(u32 i, u64 *kb, u64 *vb, u64 *sbk, u64 *sbv, int kv16) {   // cache bytes per position: K, V, K scales, V scales
    if (KQB && KQ[i].on) { *kb = (u64)KV * kq_rb(); *vb = (u64)KV * kq_rbv(); *sbk = (u64)KV * KQ[i].ngk * 4; *sbv = (u64)KV * KQ[i].ngv * 4; }
    else { *kb = *vb = (u64)KV * HD * (kv16 ? 2 : 4); *sbk = *sbv = 0; }
}
static void kq_check_runtime(int agents, int sv_att, int pf_att, int pf) {
    if (!KQB) return;
    if (agents) DIE("BONSAI_KV=%d: not in agent mode", KQB);
    if (sv_att != 2) DIE("BONSAI_KV=%d: needs the tiled decode attention (BONSAI_SV_ATT=2)", KQB);
    if (pf && pf_att < 2) DIE("BONSAI_KV=%d: needs the tiled prefill attention (BONSAI_PF_ATT=2 or 3)", KQB);
}
// K/V write of Tc columns of attention layer li (q, k, v from the qkv buffer `big` with row stride qr)
static void kq_rope(void (*la)(const char *, u32, u32, u32, u32, params_t *), u32 li, u64 big, u32 qr, u64 qn, u64 kn, u64 q, u64 kcl, u64 vcl, u32 Tc) {
    kq_layer_t *y = &KQ[li]; char k[40]; snprintf(k, sizeof k, "k_qk_rope_cols_kq%s", kq_suffix());
    params_t p = {0}; P_u64(&p, st_va); P_u64(&p, big); P_u32(&p, qr); P_u64(&p, qn); P_u64(&p, kn); P_u64(&p, q);
    P_u64(&p, kcl); P_u64(&p, vcl); P_u32(&p, H); P_u32(&p, KV); P_u32(&p, NROT); P_f32(&p, eps); P_f32(&p, theta);
    P_u64(&p, y->ksc); P_u64(&p, y->vsc); P_u64(&p, y->kcf); P_u64(&p, y->vcf); P_u64(&p, y->kst); P_u64(&p, y->vst);
    P_u64(&p, KQ_CB); P_u32(&p, y->ngk); P_u32(&p, y->ngv); P_u32(&p, KQ_LM); P_u32(&p, KQS[0].rot); P_u32(&p, KQS[1].rot);
    la(k, H + KV, Tc, 256, 0, &p);
}
// attention + combine over the quantized cache; mr 16 (decode) or 64 (prefill), vs: V staging (8 bits only)
static void kq_attn(void (*la)(const char *, u32, u32, u32, u32, params_t *), u32 li, u64 q, u64 kcl, u64 vcl, u64 pml_, u64 pacc_,
                    u64 big, u32 qr, u64 att, u32 Tc, u32 ns, u32 mr, int vs) {
    kq_layer_t *y = &KQ[li]; char k[40];
    snprintf(k, sizeof k, "k_attn_fl%u%s_kq%s", mr, vs && KQB == 8 && KQBV == 8 ? "v" : "", kq_suffix());
    u32 G = H / KV, cpg = mr / G, ng = (Tc + cpg - 1) / cpg;
    params_t p = {0}; P_u64(&p, st_va); P_u64(&p, q); P_u64(&p, kcl); P_u64(&p, vcl); P_u64(&p, pml_); P_u64(&p, pacc_);
    P_u32(&p, H); P_u32(&p, KV); P_u32(&p, Tc); P_u32(&p, ns);
    P_u64(&p, y->ksc); P_u64(&p, y->vsc); P_u64(&p, y->kcf); P_u64(&p, y->vcf); P_u64(&p, KQ_CB); P_u32(&p, y->ngk); P_u32(&p, y->ngv);
    la(k, KV, ns * ng, 256, 0, &p);
    p = (params_t){0}; P_u64(&p, st_va); P_u64(&p, pml_); P_u64(&p, pacc_); P_u64(&p, big); P_u32(&p, qr); P_u64(&p, att);
    P_u32(&p, H); P_u32(&p, ns); P_u32(&p, KQS[1].rot); la("k_attn_combine_kq", H, Tc, 256, 0, &p);
}

// ---- KVDUMP: dequantized cache to a file. Header: "KVDUMP1\n" then u32 nattn, KV, HD, n, bits; then for each
// layer, K then V, n * KV * HD fp16 values ([pos][kh][d]), in the original (unrotated) space.
static uint16_t kq_f2h(float f) {
    u32 x; memcpy(&x, &f, 4); u32 s = (x >> 16) & 0x8000; int e = (int)((x >> 23) & 255) - 127 + 15; u32 m = x & 0x7fffff;
    if (e <= 0) { if (e < -10) return s; m |= 0x800000; u32 sh = 14 - e; u32 r = m >> sh; if ((m >> (sh - 1)) & 1) r++; return s | r; }
    if (e >= 31) return s | 0x7c00;
    u32 r = s | (e << 10) | (m >> 13); if (m & 0x1000) r++; return r;
}
static float kq_sign_h(int t) { return ((u32)(t * 0x9E3779B1u) >> 31) ? -1.f : 1.f; }
static void kq_fwht_inv_h(float *x) {   // inverse of kq_fwht: x = s * (H y) / 16
    for (int h = 1; h < 256; h <<= 1) for (int i = 0; i < 256; i++) if (!(i & h)) { float a = x[i], b = x[i + h]; x[i] = a + b; x[i + h] = a - b; }
    for (int i = 0; i < 256; i++) x[i] = x[i] * 0.0625f * kq_sign_h(i);
}
static void kq_decode_row(int bits, const u8 *row, const float *sc, int ng, const float *cf, int rot, float *o) {
    for (int e = 0; e < 256; e++) {
        float v;
        if (bits == 8) v = (float)(int8_t)row[e];
        else if (bits == 4) v = KQ_CBH[(row[e / 2] >> (4 * (e & 1))) & 15];
        else v = KQ_CBH[((row[e / 4] >> (2 * (e & 3))) & 3) | (((row[64 + e / 8] >> (e & 7)) & 1) << 2)];
        o[e] = v * sc[ng == 1 ? 0 : e / 32];
    }
    if (rot) kq_fwht_inv_h(o);
    if (cf) for (int e = 0; e < 256; e++) o[e] *= cf[e];
}
static void cmd_kvdump(char *args, u32 nattn, const u64 *kc, const u64 *vc, int kv16) {
    char path[512]; u32 n = 0;
    if (sscanf(args, "%511s %u", path, &n) != 2 || !n || n > MAXCTX) { printf("ERR KVDUMP path n\n"); fflush(stdout); return; }
    FILE *f = fopen(path, "wb"); if (!f) { printf("ERR KVDUMP open %s\n", path); fflush(stdout); return; }
    u32 hdr[5] = {nattn, KV, HD, n, KQB ? (u32)(KQB * 100 + KQBV) : kv16 ? 16u : 32u};
    fwrite("KVDUMP1\n", 1, 8, f); fwrite(hdr, 4, 5, f);
    u64 rows = (u64)n * KV, CH = 4096;   // rows per chunk
    u8 *raw = malloc(CH * HD * 4 + 64); float *sc = malloc(CH * 8 * 4 + 64), *o = malloc(HD * 4); uint16_t *out = malloc(CH * HD * 2);
    float *cfh = malloc(KV * HD * 4);
    for (u32 i = 0; i < nattn; i++) for (int kv = 0; kv < 2; kv++) {
        kq_layer_t *y = &KQ[i]; int q8 = KQB && y->on, ng = kv ? y->ngv : y->ngk;
        u64 cfv = kv ? y->vcf : y->kcf; int rot = KQS[kv].rot;
        if (q8 && cfv) { PB.n = 0; gpu_read(cfh, cfv, ((u64)KV * HD * 4 + 15) & ~15ull); }
        u64 rb = q8 ? (u64)(kv ? kq_rbv() : kq_rb()) : (u64)HD * (kv16 ? 2 : 4);
        for (u64 r0 = 0; r0 < rows; r0 += CH) {
            u64 nr = rows - r0 < CH ? rows - r0 : CH;
            PB.n = 0; gpu_read(raw, (kv ? vc[i] : kc[i]) + r0 * rb, (nr * rb + 15) & ~15ull);
            if (q8) { PB.n = 0; gpu_read(sc, (kv ? y->vsc : y->ksc) + r0 * ng * 4, (nr * ng * 4 + 15) & ~15ull); }
            for (u64 r = 0; r < nr; r++) {
                if (q8) kq_decode_row(kv ? KQBV : KQB, raw + r * rb, sc + r * ng, ng, cfv ? cfh + ((r0 + r) % KV) * HD : NULL, rot, o);
                else if (kv16) { for (u32 e = 0; e < HD; e++) out[r * HD + e] = ((uint16_t *)raw)[r * HD + e]; continue; }
                else memcpy(o, raw + r * rb, HD * 4);
                for (u32 e = 0; e < HD; e++) out[r * HD + e] = kq_f2h(o[e]);
            }
            fwrite(out, 2, nr * HD, f);
        }
    }
    fclose(f); free(raw); free(sc); free(o); free(out); free(cfh);
    printf("OK kvdump %u positions %u layers\n", n, nattn); fflush(stdout);
}
// ---- LSE: log-sum-exp of the T columns' logits (after a host-sampled head pass)
static float KQ_LSEV[4];
static void kq_lse(u64 logits_, u32 Tc, u32 V_) {
    params_t p = {0}; P_u64(&p, logits_); P_u32(&p, V_); P_u64(&p, KQ_LSEBUF);
    PB.n = 0;
    if (QP.used + NVP_QMD_SLOT > QP.cap) DIE("QMD pool full");
    u32 save = QP.used;
    nvp_launch(&PB, &QP, &M, mod_get(&M, "k_lse_cols"), Tc, 1, 1024, 0, p.b, p.n);
    run_now(0); QP.used = save;
    PB.n = 0; gpu_read(KQ_LSEV, KQ_LSEBUF, 16);
}
static float kq_logit(u64 logits_, u32 c, u32 V_, u32 id) {
    float b[4]; u64 off = ((u64)c * V_ + id) * 4, a = off & ~15ull;
    PB.n = 0; gpu_read(b, logits_ + a, 16);
    return b[(off - a) / 4];
}
// prefill hook (pf_ctx_t.kq_emit): quantized attention layer ai of a T-column prefill pass
static int kq_pf_la_n;
static void kq_pf_la(const char *k, u32 gx, u32 gy, u32 bx, u32 sh, params_t *p) { pf_launch(k, gx, gy, bx, sh, p); kq_pf_la_n++; }
static int kq_pf_emit(const void *cv, u32 ai, u32 Tn, u64 qn, u64 kn, u64 kcl, u64 vcl) {
    const pf_ctx_t *c = cv;
    if (!KQ[ai].on) return 0;
    u32 qr = c->H * 2 * c->HD + 2 * c->KV * c->HD;
    kq_pf_la_n = 0;
    kq_rope(kq_pf_la, ai, c->big, qr, qn, kn, c->q, kcl, vcl, Tn);
    kq_attn(kq_pf_la, ai, c->q, kcl, vcl, c->pml, c->pacc, c->big, qr, c->att, Tn, c->att_ns, 64, c->att_ver == 3);
    return kq_pf_la_n;
}
