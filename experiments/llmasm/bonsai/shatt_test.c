// shatt_test.c - kernel-level check and timing of shared-tile attention (BONSAI_AGENT_SHATT, multi_kernels.cuh)
// with random data in the 9B's attention shapes (16 query heads, 4 KV heads, head dim 256, fp16 K / V in a
// paged pool of 32-position blocks), no model file, through the no-CUDA driver path.
//
// For each case, W agents decode one token each over a 64K-position context whose first SHARED positions are
// the same pool blocks for all agents (a shared context generation) and whose tails are private blocks:
//   A  k_attn_tp (every column reads all of its splits)                      + k_attn_combine_t
//   B  plan (as ma_shatt_plan) + k_attn_tps (shared splits once) + k_attn_tpx + k_attn_combine_t
//   C  as B with the variable-width tiles (k_attn_tps16 / 32 / k_attn_tps all launched; only the one whose class
//      holds the run's column count gets the shared splits: 1-4 / 5-8 / 9-16)
// PASS = the attention outputs of every column are bit-identical AND every split partial (max, sum, acc) that
// A wrote is bit-identical in B. pml / pacc are filled with a NaN pattern before each run, so a split B failed
// to write cannot pass. Times are GPU time of one attention layer of one decode pass (the 9B has 8).
// Usage: shatt_test bonsai_kernels.cubin   (REPS=n timing repeats, default 20)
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
static uint16_t f2h(float f) {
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
#define MT 16
typedef struct { u32 W, pad; u64 st[MT], cs[MT], ss[MT], kv[MT], info[MT], bt[MT]; u32 sk[MT], sc0, snc, sP, smin, sv16, sv32; } matab_t;   // = struct MaTab

#define ATT_S 256
static const u32 H = 16, KVH = 4, HD = 256, MAXCTX = 65536, NS = MAXCTX / ATT_S, MAXB = MAXCTX / 32;
static const u64 BLK = 2ull * 32 * 4;   // rows (of HD halfs) per block: K then V of 32 positions x 4 KV heads (one layer)
static matab_t *TAB; static u64 TAB_VA, POOL, Q, PML, PACC, QKV, OUT, ST[MT], BT[MT];
static u32 W, pos[MT], *bth[MT];
static const u32 QR = 16 * 2 * 256 + 2 * 4 * 256;

static u32 planP;   // the plan's shared splits (emit hands them to the kernel(s) of the mode)
static void plan(void) {   // = ma_shatt_plan (multi_agent.h), nb = blocks covering pos + 1
    u32 bc0 = 0, bn = 0, bP = 0, bmin = 0; u64 best = 0, bpb = ATT_S / 32;
    for (u32 c0 = 0; c0 + 1 < W; c0++) {
        u32 P = pos[c0] / ATT_S, mn = c0;
        for (u32 c1 = c0 + 1; c1 < W && P; c1++) {
            u32 pb = pos[c1] / ATT_S; if (pb < P) P = pb;
            u32 k = 0; while (k < P * bpb && bth[c0][k] == bth[c1][k]) k++;
            if (k / bpb < P) P = k / bpb;
            if (pos[c1] < pos[mn]) mn = c1;
            u64 sc = (u64)(c1 - c0) * P;
            if (P && sc > best) { best = sc; bc0 = c0; bn = c1 - c0 + 1; bP = P; bmin = mn; }
        }
    }
    for (u32 j = 0; j < MT; j++) TAB->sk[j] = 0;
    TAB->sc0 = bc0; TAB->snc = bn; TAB->sP = bP; TAB->smin = bmin; TAB->sv16 = TAB->sv32 = 0; planP = bP;
    for (u32 j = bc0; j < bc0 + bn; j++) TAB->sk[j] = bP;
    wmb();
}
static int MODE;   // 0 = A, 1 = B, 2 = C (variable width)
static void emit(void *u) {
    (void)u;
    u64 kc = POOL, vc = POOL + 32ull * KVH * HD * 2;
    params_t p = {0}; P_u64(&p, TAB_VA); P_u64(&p, kc); P_u64(&p, vc); P_u64(&p, BLK); P_u64(&p, Q); P_u64(&p, PML); P_u64(&p, PACC);
    P_u32(&p, H); P_u32(&p, KVH); P_u32(&p, NS);
    if (!MODE) L("k_attn_tp", KVH, NS * W, 256, &p);
    else if (MODE == 1) {
        TAB->sP = planP; TAB->sv16 = TAB->sv32 = 0; wmb();
        L("k_attn_tps", KVH, NS, 256, &p); L("k_attn_tpx", KVH, NS * W, 256, &p);
    }
    else {   // MODE 2: variable-width tile (BONSAI_AGENT_SHATT_VW), as mt_att picks it
        u32 P = planP;   // as ma_sh_set: the run's splits go to exactly one shared kernel
        TAB->sP = TAB->sv16 = TAB->sv32 = 0;
        if (TAB->snc > 8) TAB->sP = P; else if (TAB->snc <= 4) TAB->sv16 = P; else TAB->sv32 = P;
        wmb();
        L("k_attn_tps16", KVH, NS, 256, &p); L("k_attn_tps32", KVH, NS, 256, &p); L("k_attn_tps", KVH, NS, 256, &p);
        L("k_attn_tpx", KVH, NS * W, 256, &p);
    }
    p = (params_t){0}; P_u64(&p, TAB_VA); P_u64(&p, PML); P_u64(&p, PACC); P_u64(&p, QKV); P_u32(&p, QR); P_u64(&p, OUT); P_u32(&p, H); P_u32(&p, NS);
    L("k_attn_combine_t", H, W, 256, &p);
}
static double timed(int reps) {
    emit(0); run_now(30.0);
    for (int i = 0; i < reps; i++) emit(0);
    double t = now_s(); run_now(60.0); return (now_s() - t) / reps;
}
static void nan_fill(void) {   // poison the partials: a split that is not written cannot match
    static u32 *buf; u64 n = (u64)MT * H * NS * HD * 4;
    if (!buf) { buf = malloc(n); for (u64 i = 0; i < n / 4; i++) buf[i] = 0x7fc0dead; }
    put(PACC, buf, n); put(PML, buf, (u64)MT * H * NS * 8);
}

static void cmp(const float *oa, const float *ob, const uint64_t *ma, const uint64_t *mb, const float *aa, const float *ab,
                u64 nv, u64 *bad_out, u64 *bad_part, u64 *nsplit) {
    for (u64 i = 0; i < nv; i++) if (memcmp(&oa[i], &ob[i], 4)) (*bad_out)++;
    for (u32 j = 0; j < W; j++) {
        u32 ns = (pos[j] + 1 + ATT_S - 1) / ATT_S;
        for (u32 h = 0; h < H; h++)
            for (u32 s = 0; s < ns; s++) {
                u64 o = ((u64)j * H + h) * NS + s;
                (*nsplit)++;
                if (memcmp(&ma[o], &mb[o], 8) || memcmp(&aa[o * HD], &ab[o * HD], HD * 4)) (*bad_part)++;
            }
    }
}
// one case: W agents, the first `shared` positions in common blocks (groups of agents share different contexts when
// groups > 1), agent j at position pos[j]
static int run_case(const char *name, u32 w, u32 shared, u32 groups, const u32 *ps, int reps) {
    W = w;
    u32 next = 0, nsb = (shared + 31) / 32;
    u32 gbase[4];
    for (u32 g = 0; g < groups; g++) { gbase[g] = next; next += nsb; }
    for (u32 j = 0; j < W; j++) {
        pos[j] = ps[j];
        u32 g = j * groups / W, nb = pos[j] / 32 + 1;
        for (u32 k = 0; k < nb; k++) bth[j][k] = (k < shared / 32) ? gbase[g] + k : next++;   // a partly shared block: private copy
        put(BT[j], bth[j], ((u64)MAXB * 4 + 15) & ~15ull);
        struct State s = {0}; s.pos = pos[j]; s.n_prompt = pos[j] + 1;
        put(ST[j], &s, (sizeof s + 15) & ~15ull);
        TAB->st[j] = ST[j]; TAB->bt[j] = BT[j];
    }
    TAB->W = W;
    if (next * BLK * HD * 2 > 1400ull << 20) DIE("pool too small for case %s (%u blocks)", name, next);
    u64 nv = (u64)W * H * HD;
    float *oa = malloc(nv * 4), *ob = malloc(nv * 4);
    uint64_t *ma = malloc((u64)W * H * NS * 8), *mb = malloc((u64)W * H * NS * 8);
    float *aa = malloc((u64)W * H * NS * HD * 4), *ab = malloc((u64)W * H * NS * HD * 4);
    // A
    for (u32 j = 0; j < MT; j++) TAB->sk[j] = 0;
    TAB->sP = 0; wmb();
    MODE = 0; nan_fill(); emit(0); run_now(30.0);
    get(oa, OUT, nv * 4); get(ma, PML, (u64)W * H * NS * 8); get(aa, PACC, (u64)W * H * NS * HD * 4);
    double ta = timed(reps);
    // B
    plan();
    MODE = 1; nan_fill(); emit(0); run_now(30.0);
    get(ob, OUT, nv * 4); get(mb, PML, (u64)W * H * NS * 8); get(ab, PACC, (u64)W * H * NS * HD * 4);
    double tb = timed(reps);
    u64 bad_out = 0, bad_part = 0, nsplit = 0;
    cmp(oa, ob, ma, mb, aa, ab, nv, &bad_out, &bad_part, &nsplit);
    // C: variable-width tile, same plan, compared with A
    MODE = 2; nan_fill(); emit(0); run_now(30.0);
    get(ob, OUT, nv * 4); get(mb, PML, (u64)W * H * NS * 8); get(ab, PACC, (u64)W * H * NS * HD * 4);
    double tc = timed(reps);
    u64 bad_out_c = 0, bad_part_c = 0, nsplit_c = 0;
    cmp(oa, ob, ma, mb, aa, ab, nv, &bad_out_c, &bad_part_c, &nsplit_c);
    bad_out += bad_out_c; bad_part += bad_part_c;
    int nonfin = 0; for (u64 i = 0; i < nv; i++) if (!isfinite(oa[i])) nonfin++;
    int ok = !bad_out && !bad_part && !nonfin;
    double kv_pos_a = 0; for (u32 j = 0; j < W; j++) kv_pos_a += pos[j] + 1;
    double kv_pos_b = kv_pos_a - (double)(TAB->snc ? TAB->snc - 1 : 0) * planP * ATT_S;
    printf("%s %-26s W %2u: plan cols %u..%u splits %3u | tp %8.1f us  tps+tpx %8.1f us  (%.2fx)  vw %8.1f us  (%.2fx) | K/V read %.2f -> %.2f GB/layer-pass | "
           "out diff %llu/%llu, split partials diff %llu/%llu (B and C vs A)%s\n",
           ok ? "PASS" : "FAIL", name, W, TAB->sc0, TAB->sc0 + (TAB->snc ? TAB->snc - 1 : 0), planP, ta * 1e6, tb * 1e6, ta / tb, tc * 1e6, ta / tc,
           kv_pos_a * KVH * HD * 2 * 2 / 1e9, kv_pos_b * KVH * HD * 2 * 2 / 1e9,
           (unsigned long long)bad_out, (unsigned long long)(2 * nv), (unsigned long long)bad_part, (unsigned long long)(nsplit + nsplit_c), nonfin ? "  NON-FINITE" : "");
    free(oa); free(ob); free(ma); free(mb); free(aa); free(ab);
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
    TAB = nvp_vram_mapped(4096); TAB_VA = (u64)(uintptr_t)TAB; memset(TAB, 0, sizeof *TAB);
    for (u32 j = 0; j < MT; j++) { ST[j] = galloc(sizeof(struct State) + 16); BT[j] = galloc((u64)MAXB * 4); bth[j] = calloc(MAXB, 4); }
    // pool: 1.4 GB of random fp16 K / V (one attention layer; blocks of 32 positions x 4 KV heads, K then V)
    u64 pool_b = 1400ull << 20, nh = pool_b / 2;
    POOL = galloc(pool_b);
    { uint16_t *h = malloc(STG_SIZE); for (u64 o = 0; o < nh; o += STG_SIZE / 2) {
        u64 c = nh - o < STG_SIZE / 2 ? nh - o : STG_SIZE / 2;
        for (u64 i = 0; i < c; i++) h[i] = f2h(frand() * 2.f);
        put(POOL + o * 2, h, (c * 2 + 15) & ~15ull);
    } free(h); }
    float *q = malloc((u64)MT * H * HD * 4); for (u64 i = 0; i < (u64)MT * H * HD; i++) q[i] = frand() * 6.f;   // peaked rows too
    Q = galloc((u64)MT * H * HD * 4); put(Q, q, (u64)MT * H * HD * 4);
    float *qkv = malloc((u64)MT * QR * 4); for (u64 i = 0; i < (u64)MT * QR; i++) qkv[i] = frand() * 4.f;
    QKV = galloc((u64)MT * QR * 4); put(QKV, qkv, (u64)MT * QR * 4);
    PML = galloc((u64)MT * H * NS * 8); PACC = galloc((u64)MT * H * NS * HD * 4); OUT = galloc((u64)MT * H * HD * 4);
    int ok = 1;
    u32 ps[MT];
    // 1. one shared 60K context (ends mid-split), private tails of different lengths: 4 / 8 / 16 agents
    for (u32 w = 4; w <= 16; w *= 2) {
        for (u32 j = 0; j < w; j++) ps[j] = 60000 + 97 * j + (j % 3) * 1000;
        char nm[64]; snprintf(nm, sizeof nm, "shared 60K + tails");
        ok &= run_case(nm, w, 60000, 1, ps, reps);
    }
    // 1a. a 16-wide pass with only 4 / 8 agents sharing (the benchmark's exactness arms pad every pass to width 16)
    for (u32 j = 0; j < 16; j++) ps[j] = 60000 + 97 * j + (j % 3) * 1000;
    ok &= run_case("16 cols, 4 share (vw by run)", 16, 60000, 4, ps, reps);
    ok &= run_case("16 cols, 8 share (vw by run)", 16, 60000, 2, ps, reps);
    // 1b. variable-width boundaries: 2 / 3 / 5 / 6 agents (tps16 with 2-3 columns, tps32 with 5-6)
    for (u32 w = 2; w <= 6; w += (w == 3 ? 2 : 1)) {
        for (u32 j = 0; j < w; j++) ps[j] = 60000 + 97 * j + (j % 3) * 1000;
        ok &= run_case("shared 60K + tails (vw)", w, 60000, 1, ps, reps);
    }
    // 2. whole context shared up to each agent's own position (agents that just forked from one 64K generation)
    for (u32 j = 0; j < 16; j++) ps[j] = 63488 + j;
    ok &= run_case("shared 62K, tails 0..15", 16, 63488, 1, ps, reps);
    // 3. two different contexts (agents 0-7 / 8-15): one run is planned, the other group goes through k_attn_tpx
    for (u32 j = 0; j < 16; j++) ps[j] = 30000 + 50 * j;
    ok &= run_case("two 30K contexts", 16, 30000, 2, ps, reps);
    // 4. nothing shared (every block private): plan finds nothing, B = A
    for (u32 j = 0; j < 4; j++) ps[j] = 8000 + 300 * j;
    ok &= run_case("private 8K", 4, 0, 1, ps, reps);
    // 5. short shared context: positions below one split, then just over
    for (u32 j = 0; j < 8; j++) ps[j] = 200 + j;
    ok &= run_case("shared 200 (< 1 split)", 8, 200, 1, ps, reps);
    for (u32 j = 0; j < 8; j++) ps[j] = 600 + 40 * j;
    ok &= run_case("shared 512 + tails", 8, 512, 1, ps, reps);
    printf("%s\n", ok ? "SHATT KERNEL TESTS: ALL PASS" : "SHATT KERNEL TESTS: SOME FAILED");
    return ok ? 0 : 1;
}
