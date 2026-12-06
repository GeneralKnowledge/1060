// bonsai_pascal.c - Qwen3.5 dense (Ternary-Bonsai Q2_0, prism.hadamard) greedy decode on a GTX 10xx
// with no libcuda. Step 3 of porting llm.asm's GPU path to Pascal. Driver layer: ../pascal/nvp.h;
// kernels: bonsai_kernels.cu (sm_61). Like the Qwen3 engine, one token is one static pushbuffer
// whose dynamic inputs (token, pos) live in VRAM, so N tokens are N GPFIFO entries.
//
// Usage: bonsai_pascal MODEL.gguf bonsai_kernels.cubin "tok,tok,..." [n_gen=128] [max_ctx=1024]
// BONSAI_T=1..4: teacher-forced multi-token (T-column) check. BONSAI_MTP=MTP.gguf: speculative decoding
// with the MTP (nextn) layer of that file as the drafter (BONSAI_ND=1|2 drafts per pass, default 1).
// Speed toggles (all off by default): BONSAI_SKIP_LAYERS, BONSAI_HEAD_VOCAB, BONSAI_DRAFT_VOCAB, see tweaks.h.
// BONSAI_IMPORTANCE=k: run the prompt launch by launch and print each layer's block influence
// (1 - cos(x before, x after)) averaged over every k-th position, then exit (ranks layers for skipping).
// BONSAI_DUMP=file: run the prompt's last token launch by launch (earlier tokens normally) and dump x after the embedding and each layer
// (check_layers.py compares them with ref_qwen35.py).
#include "../pascal/nvp.h"
#include <math.h>
#include <stddef.h>
#include "prof.h"          // BONSAI_PROFILE: per-kernel GPU timeline (hetero stage 1)
#include "hetero_opts.h"   // BONSAI_PREP2 / BONSAI_ADD_R kernel choices (hetero GPU audit)
#include "ptq1_repack.h"   // PTQ1_0 (27B) weights: host repack for k_ptq1_*

#include "../pascal/gguf_min.h"
#include "tweaks.h"
static gt_t *need(const char *fmt, int l) { gt_t *t = gt(fmt, l); if (!t) { char n[96]; snprintf(n, sizeof n, fmt, l); DIE("missing tensor %s", n); } return t; }

// ---------------- upload ----------------
static module_t M; static qpool_t QP; static pb_t PB; static u32 *PBMEM; static volatile u32 *SEM; static u64 SEM_VA; static u32 SEQ;
static u8 *STG; static u64 STG_VA; static const u64 STG_SIZE = 4u << 20;
static void run_now(u32 start) {
    // scratch work lives in PB[0..4096); the built token / pass pushbuffers start at 4096. A scratch run with
    // PB.n past that would replay them (and the zero gap): Pascal shrugged it off, Turing faults (T4, 2026-12-06)
    if (PB.n > 4096) DIE("scratch run with PB.n %u > 4096 (set PB.n = 0 before copies once a pushbuffer is built)", PB.n);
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
// PTQ1_0 matrix (type 143, 27B): repacked 28-byte blocks [rows][K/128] at qs (d unused), placed
// first-fit in VRAM arenas instead of one 2 MiB-rounded allocation per matrix (hetero vram_budget.py).
typedef struct { u64 qs, d; u32 rows, K, type; } mat_t;
#include "prefill_build.h"   // BONSAI_PREFILL pass builder (shared with the server front end)
static u64 BYTES;
static u32 WT = 42;   // the model's matmul weight type: 42 = Q2_0, 143 = PTQ1_0
#define ARENA_MAX 64
static struct { u64 va, size, used; } ARENA[ARENA_MAX]; static int NARENA;
// ARENA_PLAN: bytes the arenas will hold in total (sum of the model's PTQ1_0 matrices, set before the upload).
// A new arena is then no bigger than what is still to come (2026-12-06 laptop: fixed 512 MiB arenas left
// 292 MiB unused at the end, which is what made batched prefill and the fork's MTP graft run out of VRAM).
static u64 ARENA_PLAN, ARENA_REQ, ARENA_ALIGN;   // ARENA_ALIGN: bytes lost to the 256-byte rounding of each matrix
static u64 arena_alloc(u64 n) {
    ARENA_ALIGN += ((n + 255) & ~255ull) - n;
    n = (n + 255) & ~255ull;
    ARENA_REQ += n;
    for (int i = 0; i < NARENA; i++) if (ARENA[i].size - ARENA[i].used >= n) { u64 va = ARENA[i].va + ARENA[i].used; ARENA[i].used += n; return va; }
    if (NARENA == ARENA_MAX) DIE("arena: too many chunks");
    u64 mb = getenv("BONSAI_ARENA_MB") ? strtoull(getenv("BONSAI_ARENA_MB"), NULL, 10) : 512, size = mb << 20;
    if (ARENA_PLAN && !getenv("BONSAI_ARENA_MB")) {
        u64 left = ARENA_PLAN > ARENA_REQ - n ? ARENA_PLAN - (ARENA_REQ - n) : 0;   // still to come, this one included
        left += 4u << 20;                                                          // a little room for first-fit gaps
        if (left < size) size = left;
    }
    if (size < n) size = n;
    size = (size + 0x1fffff) & ~0x1fffffull;
    u64 va = gpu_alloc(size, 0, 0, 0, 0, NULL);
    if (!va && size > n) { size = (n + 0x1fffff) & ~0x1fffffull; va = gpu_alloc(size, 0, 0, 0, 0, NULL); }   // the last free VRAM
    if (!va) DIE("vram arena alloc of %llu MiB failed (%d arenas, %llu MiB so far)", (unsigned long long)(size >> 20), NARENA,
                 (unsigned long long)(({ u64 t = 0; for (int i = 0; i < NARENA; i++) t += ARENA[i].size; t; }) >> 20));
    ARENA[NARENA].va = va; ARENA[NARENA].size = size; ARENA[NARENA].used = n; NARENA++;
    return va;
}
static mat_t alloc_mat(u32 rows, u32 K) {
    mat_t m = { .rows = rows, .K = K, .type = WT };
    if (WT == PTQ1_TYPE) {
        if (K % 512 || K > 20480) DIE("PTQ1_0 matrix K %u: need a multiple of 512, <= 20480", K);
        m.qs = arena_alloc((u64)rows * (K / 128) * PTQ1_BLOCK_BYTES); m.d = 0;
        BYTES += (u64)rows * (K / 128) * PTQ1_BLOCK_BYTES;
        return m;
    }
    m.qs = nvp_vram(((u64)rows * K / 4 + 0x1fffff) & ~0x1fffffull);
    m.d = nvp_vram(((u64)rows * (K / 64) * 2 + 0x10000 + 0xfff) & ~0xfffull);
    BYTES += (u64)rows * K / 4 + (u64)rows * (K / 64) * 2;
    return m;
}
// Host-RAM-light upload (2026-12-06, 27B: host RSS was 6.1 GB of 8 because every GGUF page read through
// the mmap stayed mapped): the next chunk of the tensor is asked for ahead (MADV_WILLNEED: big
// sequential reads from the HDD while the CPU repacks the current one) and each chunk's pages are
// dropped from the process once uploaded (MADV_DONTNEED: clean file pages, a later read refaults them).
// BONSAI_LIGHT_UPLOAD=0 restores the plain mmap reads. UP_T_CPU / UP_T_GPU split the upload time.
static int LIGHT = 1; static double UP_T_CPU, UP_T_GPU;
static u64 PREFETCH = 64u << 20;   // BONSAI_PREFETCH_MB: read-ahead window (first run: 2 chunks ahead within a tensor, 149 s vs 124 s plain)
static void gg_advise(const u8 *p, u64 n, int adv) {
    if (!LIGHT || !n) return;
    uintptr_t pg = 4096, a = (uintptr_t)p, b = a + n;
    if (adv == MADV_DONTNEED) { a = (a + pg - 1) & ~(pg - 1); b &= ~(pg - 1); }   // only whole pages inside the range
    else { a &= ~(pg - 1); b = (b + pg - 1) & ~(pg - 1); }
    uintptr_t g0 = (uintptr_t)G, g1 = g0 + G_size; if (a < g0) a = g0; if (b > g1) b = g1;
    if (b > a) madvise((void *)a, b - a, adv);
}
static double smi_used_mib(void) {   // nvidia-smi memory.used of GPU 0 (includes our no-libcuda process), -1 if unavailable
    FILE *f = popen("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0 2>/dev/null", "r"); double v = -1;
    if (f) { if (fscanf(f, "%lf", &v) != 1) v = -1; pclose(f); }
    return v;
}
static long rss_kb(void) {   // VmRSS of this process
    FILE *f = fopen("/proc/self/status", "r"); char l[256]; long v = -1;
    if (f) { while (fgets(l, sizeof l, f)) if (!strncmp(l, "VmRSS:", 6)) { v = atol(l + 6); break; } fclose(f); }
    return v;
}
static void upload_ptq1(gt_t *t, mat_t *m, u32 row0) {
    if (t->type != PTQ1_TYPE) DIE("%s: type %u, the model's matmuls are PTQ1_0", t->name, t->type);
    u64 K = t->ne[0], rows = t->ne[1], nb = K / 128, rb = nb * PTQ1_BLOCK_BYTES;
    if (K != m->K || row0 + rows > m->rows) DIE("%s: shape mismatch", t->name);
    const u8 *src = G + G_data + t->off;
    u64 chunk = STG_SIZE / rb; if (chunk > rows) chunk = rows;
    u8 *buf = malloc(chunk * rb);
    gg_advise(src, (2 * chunk < rows ? 2 * chunk : rows) * rb, MADV_WILLNEED);   // the first two chunks
    for (u64 r = 0; r < rows; r += chunk) {   // rb is a multiple of 16 (K % 512 == 0)
        u64 n = rows - r < chunk ? rows - r : chunk;
        gg_advise(src + r * rb, PREFETCH, MADV_WILLNEED);   // the next PREFETCH bytes of the FILE (runs into the following tensors)
        double t0 = now_s();
        for (u64 i = 0; i < n * nb; i++) ptq1_repack_block(src + r * rb + i * PTQ1_BLOCK_BYTES, buf + i * PTQ1_BLOCK_BYTES);
        double t1 = now_s();
        copy_to_gpu(m->qs + (row0 + r) * rb, buf, n * rb);
        UP_T_CPU += t1 - t0; UP_T_GPU += now_s() - t1;
        gg_advise(src + r * rb, n * rb, MADV_DONTNEED);
    }
    free(buf);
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
    else if (t->type == 30) for (u64 i = 0; i < n; i++) { u32 b = (u32)((const uint16_t *)src)[i] << 16; memcpy(&v[i], &b, 4); }   // BF16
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
// Q8_0 matrix (MTP layer): qs [rows][K] int8, d [rows][K/32] fp16
static mat_t alloc_mat8(u32 rows, u32 K) {
    mat_t m = { .rows = rows, .K = K };
    m.qs = nvp_vram(((u64)rows * K + 0x1fffff) & ~0x1fffffull);
    m.d = nvp_vram(((u64)rows * (K / 32) * 2 + 0x10000 + 0xfff) & ~0xfffull);
    BYTES += (u64)rows * K + (u64)rows * (K / 32) * 2;
    return m;
}
static void upload_q8(gt_t *t, mat_t *m, u32 row0) {
    if (t->type != 8) DIE("%s: type %u, the MTP layer must be Q8_0", t->name, t->type);
    u64 K = t->ne[0], rows = t->ne[1], nb = K / 32;
    if (K != m->K || row0 + rows > m->rows) DIE("%s: shape mismatch (%llu x %llu)", t->name, (unsigned long long)K, (unsigned long long)rows);
    if (K % 256) DIE("%s: K %llu not a multiple of 256", t->name, (unsigned long long)K);
    const u8 *src = G + G_data + t->off;
    u64 chunk = STG_SIZE / K; if (chunk > rows) chunk = rows;
    u8 *qs = malloc(chunk * K); uint16_t *d = malloc(rows * nb * 2 + 32);
    for (u64 r = 0; r < rows; r += chunk) {
        u64 n = rows - r < chunk ? rows - r : chunk;
        for (u64 i = 0; i < n; i++) for (u64 b = 0; b < nb; b++) {
            const u8 *blk = src + ((r + i) * nb + b) * 34;
            memcpy(&d[(r + i) * nb + b], blk, 2);
            memcpy(qs + i * K + b * 32, blk + 2, 32);
        }
        copy_to_gpu(m->qs + (row0 + r) * K, qs, n * K);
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

#define MAXSEQ 65536
struct State { u32 token, pos, n_prompt, n_stop; unsigned long long best;
               unsigned long long bestc[4]; u32 ring, vtok[4], nacc;
               unsigned long long bestm[4]; u32 amax[4], nxt[4];
               u32 prompt[MAXSEQ]; u32 out[MAXSEQ]; };   // must match bonsai_kernels.cu
#define NRING 5

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: %s model.gguf bonsai_kernels.cubin tok,tok,... [n_gen] [max_ctx]\n", argv[0]); return 2; }
    int n_gen = argc > 4 ? atoi(argv[4]) : 128, max_ctx = argc > 5 ? atoi(argv[5]) : 1024;
    gguf_open(argv[1]);
    if (getenv("BONSAI_LIGHT_UPLOAD")) LIGHT = atoi(getenv("BONSAI_LIGHT_UPLOAD")) != 0;
    if (getenv("BONSAI_PREFETCH_MB")) PREFETCH = strtoull(getenv("BONSAI_PREFETCH_MB"), NULL, 10) << 20;
    if (!kv_str_eq("general.architecture", "qwen35")) DIE("not a qwen35 GGUF");
#define H_(k, d) kv_num("qwen35." k, d)
    u32 L = H_("block_count", 0), D = H_("embedding_length", 0), F = H_("feed_forward_length", 0), H = H_("attention.head_count", 0),
        KV = H_("attention.head_count_kv", 0), HD = H_("attention.key_length", 256), NROT = H_("rope.dimension_count", 64),
        DCONV = H_("ssm.conv_kernel", 4), DIN = H_("ssm.inner_size", 0), DST = H_("ssm.state_size", 0),
        NVH = H_("ssm.time_step_rank", 0), NKH = H_("ssm.group_count", 0), FAI = H_("full_attention_interval", 4);
    float eps = H_("attention.layer_norm_rms_epsilon", 1e-6), theta = H_("rope.freq_base", 1e7);
    gt_t *emb = need("token_embd.weight", 0); u32 V = emb->ne[1];
    tweaks_init(L, V);
    u32 KD = DST * NKH, CC = 2 * KD + DIN;
    printf("[bonsai] %u layers, D %u, F %u, attn %u/%u x %u (rot %u), ssm conv %u inner %u state %u heads v%u/k%u, vocab %u\n",
           L, D, F, H, KV, HD, NROT, DCONV, DIN, DST, NVH, NKH, V);
    WT = need("blk.%d.ffn_down.weight", 0)->type;
    if (WT != 42 && WT != PTQ1_TYPE) DIE("matmul weight type %u: only Q2_0 (42) and PTQ1_0 (143) are supported", WT);
    if (WT == PTQ1_TYPE && !ptq1_init_tables()) DIE("PTQ1_0 encode tables incomplete");
    if (WT == PTQ1_TYPE) printf("[bonsai] PTQ1_0 weights (k_ptq1_* kernels, packed VRAM arenas, embedding in %s)\n", getenv("BONSAI_EMB_VRAM") ? "VRAM" : "host RAM");
    if (WT == PTQ1_TYPE) {   // arena plan: every PTQ1_0 matrix of the trunk, the head (a copy of the tied embedding), the embedding if in VRAM
        u32 nl = kv_num("qwen35.block_count", 0) - kv_num("qwen35.nextn_predict_layers", 0);
        for (int i = 0; i < GN; i++) {
            gt_t *t = &GT[i]; int lay = -1;
            if (t->type != PTQ1_TYPE) continue;
            if (!strncmp(t->name, "blk.", 4)) { lay = atoi(t->name + 4); if (lay >= (int)nl) continue; }   // nextn layer: not in the arenas
            if (!strcmp(t->name, "token_embd.weight") && !getenv("BONSAI_EMB_VRAM")) continue;
            ARENA_PLAN += (t->ne[1] * (t->ne[0] / 128) * PTQ1_BLOCK_BYTES + 255) & ~255ull;
        }
        if (!gt("output.weight", 0)) ARENA_PLAN += (emb->ne[1] * (emb->ne[0] / 128) * PTQ1_BLOCK_BYTES + 255) & ~255ull;   // tied head copy
        printf("[bonsai] arena plan: %.1f MiB of PTQ1_0 matrices\n", ARENA_PLAN / 1048576.0);
    }
    if (HD != 256 || DST != 128 || DIN / NVH != 128 || DCONV != 4 || D > 8192u || D % 32 || F % 32)
        DIE("shape not supported by these kernels");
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

    double smi0 = smi_used_mib();   // before this process allocates anything (other users, driver)
    nvp_init(0);
    double smi_ctx = smi_used_mib();   // after the driver context + channel, before our first allocation
    nvp_vram_tag("engine fixed");   // code, local memory, pushbuffer, QMD pool, staging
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
    nvp_vram_tag("weights");
    double t0 = now_s();
    mat_t E, OUT;
    if (WT == PTQ1_TYPE) {
        // token embedding: PTQ1_0 rows in natural order (k_embed_ptq1 decodes one row per token). Default in
        // host memory: the GPU reads one 1-2 KB row per token over PCIe and the table costs no VRAM.
        if (emb->type != PTQ1_TYPE) DIE("token_embd.weight: type %u, expected PTQ1_0", emb->type);
        u64 eb = (emb->bytes + 15) & ~15ull;
        E = (mat_t){ .rows = V, .K = D, .type = PTQ1_TYPE };
        if (getenv("BONSAI_EMB_VRAM")) {
            E.qs = arena_alloc(eb);
            for (u64 o = 0; o < emb->bytes; o += STG_SIZE) {
                u64 c = emb->bytes - o < STG_SIZE ? emb->bytes - o : STG_SIZE; u8 *tmp = calloc(1, (c + 15) & ~15ull);
                memcpy(tmp, G + G_data + emb->off + o, c); copy_to_gpu(E.qs + o, tmp, (c + 15) & ~15ull); free(tmp);
            }
            BYTES += emb->bytes;
        } else {
            u8 *h = nvp_sys((eb + 0xfff) & ~0xfffull);
            for (u64 o = 0; o < emb->bytes; o += 16u << 20) {   // in 16 MB steps, read ahead / dropped like the matrices
                u64 c = emb->bytes - o < (16u << 20) ? emb->bytes - o : (16u << 20);
                if (o + c < emb->bytes) gg_advise(G + G_data + emb->off + o + c, emb->bytes - o - c < (16u << 20) ? emb->bytes - o - c : (16u << 20), MADV_WILLNEED);
                memcpy(h + o, G + G_data + emb->off + o, c); gg_advise(G + G_data + emb->off + o, c, MADV_DONTNEED);
            }
            E.qs = (u64)(uintptr_t)h;
        }
        OUT = alloc_mat(V, D); upload_q2(outw ? outw : emb, &OUT, 0);   // tied: a repacked VRAM copy for the head
    } else {
        E = alloc_mat(V, D); upload_q2(emb, &E, 0);
        OUT = E;
        if (outw) { OUT = alloc_mat(V, D); upload_q2(outw, &OUT, 0); }
    }
    u64 out_norm = upload_f32(need("output_norm.weight", 0));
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
    if (WT == PTQ1_TYPE) printf("[bonsai] upload: PTQ1 read+repack %.1f s, copies to the GPU %.1f s; light upload %s; host RSS now %.2f GB\n",
                                UP_T_CPU, UP_T_GPU, LIGHT ? "on" : "off", rss_kb() / 1048576.0);

    // ---- MTP (nextn) layer from a second GGUF (e.g. the PQ2_0-MTP file: its blk.<L> is plain Q8_0) ----
    const char *mtp_path = getenv("BONSAI_MTP");
    nvp_vram_tag("mtp layer");
    u32 ND = getenv("BONSAI_ND") ? atoi(getenv("BONSAI_ND")) : 1;
    struct { mat_t eh, qkv, wo, gu, down; u64 enorm, hnorm, an, pn, qn, kn, shn; } MT;
    if (mtp_path) {
        if (ND < 1 || ND > 2) DIE("BONSAI_ND=%u: 1 or 2 drafts per pass", ND);
        munmap(G, G_size); GN = 0; KVN = 0;
        gguf_open(mtp_path);
        if (!kv_str_eq("general.architecture", "qwen35")) DIE("%s: not a qwen35 GGUF", mtp_path);
        u32 nl = kv_num("qwen35.block_count", 0), nn = kv_num("qwen35.nextn_predict_layers", 1);
        u32 ml = nl - nn;
        if (ml != L || nn != 1) DIE("%s: block_count %u, nextn layers %u; expected one MTP layer after %u trunk layers", mtp_path, nl, nn, L);
        if (HB && kv_str_in("prism.hadamard.weight_names", "blk.32.nextn.eh_proj.weight")) DIE("Hadamard-folded MTP layer unsupported");
        gt_t *eh = need("blk.%d.nextn.eh_proj.weight", ml);
        if (eh->ne[0] != 2 * D || eh->ne[1] != D) DIE("eh_proj shape");
        if (gt("blk.%d.nextn.shared_head_head.weight", ml) || gt("blk.%d.nextn.embed_tokens.weight", ml))
            DIE("MTP layer with its own head/embedding: unsupported (the trunk's are used)");
        double tm = now_s(); u64 b0 = BYTES;
        MT.eh = alloc_mat8(D, 2 * D); upload_q8(eh, &MT.eh, 0);
        MT.qkv = alloc_mat8(H * 2 * HD + 2 * KV * HD, D);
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
        printf("[bonsai] MTP layer blk.%u uploaded in %.1f s (%.2f GB), %u draft%s per pass\n", ml, now_s() - tm, (BYTES - b0) / 1e9, ND, ND > 1 ? "s" : "");
    }

    // ---- activations, state ----
    nvp_vram_tag("activations");
    u32 BIG = 2 * F; if (CC + DIN > BIG) BIG = CC + DIN; if (H * 2 * HD + 2 * KV * HD > BIG) BIG = H * 2 * HD + 2 * KV * HD;
    u64 x = zeros(D * 4), hn = zeros(D * 4), xq = zeros(BIG), xf = zeros(BIG / 32 * 8 + 16), big = zeros(BIG * 4),
        cv = zeros(CC * 4), att = zeros((DIN > H * HD ? DIN : H * HD) * 4), q = zeros(H * HD * 4);
    u32 NREC = 0; for (u32 l = 0; l < L; l++) NREC += Ly[l].rec;
    nvp_vram_tag("deltanet state");
    u64 convst = zeros((u64)NREC * 3 * CC * 4), Sst = zeros((u64)NREC * NVH * 128 * 128 * 4);
    nvp_vram_tag("kv cache");
    u64 kvl = (u64)max_ctx * KV * HD * 4;
    u64 kc = zeros(kvl * (L - NREC)), vc = zeros(kvl * (L - NREC));
    // BONSAI_PREFILL column buffers (allocated here: copies go through the scratch pushbuffer, so not after the token pushbuffer is built)
    // default 16 for Q2_0 models (2026-12-06 laptop: 256-token prompt 1.18 s vs 4.20 s token by token, same
    // ids); token by token for PTQ1_0, D > 4096 (27B: prefill kernels are sized for the 9B), the BONSAI_T / MTP paths, and BONSAI_DUMP layer checks (the per-layer
    // references were made token by token). BONSAI_PREFILL=0 forces token by token.
    // PTQ1_0 (27B, 2026-12-06 "make the 27B practical"): k_ptq1g* GEMM + k_prep_cols_n / k_embed_ptq1_cols, same default.
    u32 PF = getenv("BONSAI_PREFILL") ? (u32)atoi(getenv("BONSAI_PREFILL"))
           : ((WT == 42 && D <= 4096) || WT == PTQ1_TYPE) && !getenv("BONSAI_T") && !mtp_path && !getenv("BONSAI_DUMP") ? 16 : 0;
    pf_ctx_t PC = {0};
    if (PF >= 1 && PF <= 16) {
        PC = (pf_ctx_t){ .L = L, .D = D, .F = F, .H = H, .KV = KV, .HD = HD, .NROT = NROT, .CC = CC, .DIN = DIN, .NVH = NVH, .NKH = NKH,
            .HB = HB, .grouped = grouped, .max_ctx = max_ctx, .eps = eps, .theta = theta, .emb_inverse = emb_inverse, .Ly = Ly, .E = E,
            .conv0 = convst, .conv_layer_stride = 3ull * CC * 4, .S0 = Sst, .S_layer_stride = (u64)NVH * 128 * 128 * 4, .ring = 0,
            .kc = kc, .vc = vc, .kv_layer_bytes = kvl, .out_norm = out_norm, .hout = 0, .skip = TW_NSKIP ? TW_SKIP : NULL,
            .r4 = getenv("BONSAI_PF_R4") && PF <= 8, .nogemm = getenv("BONSAI_PF_NOGEMM") != NULL,
            .wr = opt_env("BONSAI_PF_WR", 4), .prep_g = opt_env("BONSAI_PF_PREP_G", 1),
            .delta_ver = opt_env("BONSAI_PF_DELTA", 2), .prep_ver = opt_env("BONSAI_PF_PREP", 3), .ptq1_g = getenv("BONSAI_PF_PTQ1G") };   // WR 4 / prep G 1: 2026-12-06 A/B -86 / -84 ms of 1086
        for (int i = 0; i < 3; i++) { PC.sign[i] = SIGN[i]; PC.signw[i] = SIGNW[i]; }
        nvp_vram_tag("prefill bufs");
        u64 sz[9]; pf_buffer_sizes(&PC, PF, sz);
        PC.xT = zeros(sz[0]); PC.hn = zeros(sz[1]); PC.xq = zeros(sz[2]); PC.xf = zeros(sz[3]); PC.big = zeros(sz[4]);
        PC.cv = zeros(sz[5]); PC.att = zeros(sz[6]); PC.q = zeros(sz[7]); PC.tok = zeros(sz[8]);
    }
    nvp_vram_tag("other");
    struct State *st = calloc(1, sizeof(struct State) + 16);
    u64 st_va = nvp_vram((sizeof(struct State) + 0xfff) & ~0xfffull);
    u32 *host_out = nvp_sys(4u << 14); u64 host_out_va = (u64)(uintptr_t)host_out;
    u32 np = 0;
    for (char *s = argv[3]; *s; ) { st->prompt[np++] = strtoul(s, &s, 10); if (*s == ',') s++; }
    if (np == 0 || np + n_gen > (u32)max_ctx || np + n_gen > 4096) DIE("bad prompt/ctx sizes");
    st->token = st->prompt[0]; st->n_prompt = np;
    u32 *host_prompt = malloc(4 * np); memcpy(host_prompt, st->prompt, 4 * np);
    copy_to_gpu(st_va, st, (sizeof(struct State) + 15) & ~15ull);

    if (getenv("BONSAI_VRAM_REPORT") || WT == PTQ1_TYPE) {
        nvp_vram_report("bonsai");
        u64 asz = 0, aus = 0; for (int i = 0; i < NARENA; i++) { asz += ARENA[i].size; aus += ARENA[i].used; }
        if (NARENA) {
            printf("[bonsai] vram arenas: %d, %.1f MiB allocated, %.1f MiB used, %.1f MiB slack (part of weights above); 256 B rounding %.2f MiB; plan %.1f MiB\n",
                   NARENA, asz / 1048576.0, aus / 1048576.0, (asz - aus) / 1048576.0, ARENA_ALIGN / 1048576.0, ARENA_PLAN / 1048576.0);
            printf("[bonsai] vram arena sizes / unused (MiB):");
            for (int i = 0; i < NARENA; i++) printf(" %.0f/%.1f", ARENA[i].size / 1048576.0, (ARENA[i].size - ARENA[i].used) / 1048576.0);
            printf("\n");
        }
        // reconciliation (user, 2026-12-06): every MiB nvidia-smi reports, from our own ledger outward
        double smi1 = smi_used_mib(), ours = 0, wt = 0;
        for (int i = 0; i < nvp_vtags; i++) { ours += nvp_vtag_bytes[i] / 1048576.0; if (!strcmp(nvp_vtag_name[i], "weights")) wt = nvp_vtag_bytes[i] / 1048576.0; }
        double cap = asz / 1048576.0, cont = (aus - ARENA_ALIGN) / 1048576.0, al = ARENA_ALIGN / 1048576.0, slack = (asz - aus) / 1048576.0;
        printf("[bonsai] VRAM RECONCILIATION (MiB)\n");
        printf("[bonsai]   nvidia-smi used before start (driver, other processes)  %8.1f\n", smi0);
        printf("[bonsai]   nvidia-smi used now                                     %8.1f  of 6144\n", smi1);
        printf("[bonsai]   total allocated by the engine (ledger)                  %8.1f\n", ours);
        printf("[bonsai]     arena capacity                                        %8.1f\n", cap);
        printf("[bonsai]       actual matrix contents                              %8.1f\n", cont);
        printf("[bonsai]       alignment / padding (256 B per matrix)              %8.2f\n", al);
        printf("[bonsai]       unused arena space (slack)                          %8.1f\n", slack);
        printf("[bonsai]     non-arena weights (norms, fp32 small tensors, signs)  %8.1f\n", wt - cap);
        for (int i = 0; i < nvp_vtags; i++) if (strcmp(nvp_vtag_name[i], "weights"))
            printf("[bonsai]     %-22s                                %8.1f\n", nvp_vtag_name[i], nvp_vtag_bytes[i] / 1048576.0);
        double ctx = smi_ctx >= 0 && smi0 >= 0 ? smi_ctx - smi0 : -1;
        printf("[bonsai]   driver context + channel (smi after init - before)      %8.1f\n", ctx);
        printf("[bonsai]   unaccounted (now - before - ledger - context; page tables, RM rounding) %5.1f\n", smi1 >= 0 && ctx >= 0 ? smi1 - smi0 - ours - ctx : -1);
        printf("[bonsai]   free                                                    %8.1f\n", smi1 >= 0 ? 6144 - smi1 : -1);
        printf("[bonsai] kv cache: ctx %d x %u attention layers x %u B/token (fp32) = %.1f MiB; deltanet state %.1f MiB\n", max_ctx, L - NREC,
               KV * HD * 4 * 2, (double)kvl * 2 * (L - NREC) / 1048576.0, (double)NREC * (NVH * 128 * 128 * 4 + 3 * CC * 4) / 1048576.0);
    }
    // ---- the static per-token pushbuffer ----
    u32 tok_start = 4096; PB.n = tok_start;
    params_t p; int launches = 0; static u32 lb[2048]; static int layer_end[256];
#define L_(k, gx, bx, sh) do { lb[launches] = PB.n; PROF_NOTE(launches, k); nvp_launch(&PB, &QP, &M, mod_get(&M, k), gx, 1, bx, sh, p.b, p.n); launches++; } while (0)
    // prep(src, norm w or 0, n, swiglu): chunk = largest multiple of HB (or 32) dividing n, <= 4096
    #define PREP(src, w, n, swiglu) do { u32 _n = (n), _u = HB ? HB : 32, _c = 0; \
        for (u32 c = _u; c <= 4096 && c <= _n; c += _u) { if (_n % c == 0) _c = c; } \
        if (!_c) DIE("no prep chunk for %u", _n); \
        if (HB && explicit_signs && !SIGNS_FOR(_n)) DIE("no Hadamard sign vector for width %u", _n); \
        p = (params_t){0}; P_u64(&p, src); P_u64(&p, w); P_u64(&p, SIGNS_FOR(_n)); P_u64(&p, xq); P_u64(&p, xf); P_u64(&p, (w) ? hn : 0); \
        P_u32(&p, _n); P_u32(&p, _c); P_u32(&p, HB); P_f32(&p, eps); P_u32(&p, swiglu); \
        if ((w) && _c != _n) L_("k_prep_n", _n / _c, 1024, 0);   /* RMSNorm wider than one chunk (27B) */ \
        else { u32 _g = opt_prep2_g(_c, HB); if (_g) { P_u32(&p, _g); L_("k_prep2", _n / _c * _g, 1024, 0); } else L_("k_prep", _n / _c, 1024, 0); } } while (0)
    // PTQ1_0: k_q2_r4 / k_q2_argmax / adds -> k_ptq1_r4 / k_ptq1_argmax / k_ptq1_add (8 warps x 4 rows per CTA)
    // BONSAI_PTQ1_R=8: k_ptq1_r8 / k_ptq1_add_r8 (64 rows per CTA) for the trunk mat-vecs (the head keeps k_ptq1_argmax)
    const int ptq1_r8 = getenv("BONSAI_PTQ1_R") && atoi(getenv("BONSAI_PTQ1_R")) == 8;
    #define GEMV_PTQ1(k, m, y) do { const char *_k = (k); u32 _rpc = 32; \
        if (ptq1_r8 && !strcmp(_k, "k_ptq1_r4")) { _k = "k_ptq1_r8"; _rpc = 64; } \
        if (ptq1_r8 && !strcmp(_k, "k_ptq1_add")) { _k = "k_ptq1_add_r8"; _rpc = 64; } \
        p = (params_t){0}; P_u64(&p, (m).qs); P_u64(&p, xq); P_u64(&p, xf); P_u64(&p, y); \
        P_u32(&p, (m).rows); P_u32(&p, (m).K); L_(_k, ((m).rows + _rpc - 1) / _rpc, 256, 0); \
        prof_bytes[launches - 1] = (u64)(m).rows * ((m).K / 128) * PTQ1_BLOCK_BYTES; } while (0)
    #define GEMV(k, m, y) do { if ((m).type == PTQ1_TYPE) { GEMV_PTQ1(!strcmp(k, "k_q2_argmax") ? "k_ptq1_argmax" : "k_ptq1_r4", m, y); break; } \
        p = (params_t){0}; P_u64(&p, (m).qs); P_u64(&p, (m).d); P_u64(&p, xq); P_u64(&p, xf); P_u64(&p, y); \
        P_u32(&p, (m).rows); P_u32(&p, (m).K); L_(k, ((m).rows + 15) / 16, 128, 0); \
        prof_bytes[launches - 1] = (u64)(m).rows * (m).K / 4 + (u64)(m).rows * ((m).K / 64) * 2; } while (0)
    #define GEMV_ADD(m, y) do { if ((m).type == PTQ1_TYPE) { GEMV_PTQ1(getenv("BONSAI_PTQ1_ADD") ? getenv("BONSAI_PTQ1_ADD") : "k_ptq1_add", m, y); break; } \
        u32 _rpc; const char *_k = opt_add_kernel(&_rpc); p = (params_t){0}; P_u64(&p, (m).qs); P_u64(&p, (m).d); \
        P_u64(&p, xq); P_u64(&p, xf); P_u64(&p, y); P_u32(&p, (m).rows); P_u32(&p, (m).K); L_(_k, ((m).rows + _rpc - 1) / _rpc, 128, 0); \
        prof_bytes[launches - 1] = (u64)(m).rows * (m).K / 4 + (u64)(m).rows * ((m).K / 64) * 2; } while (0)
    if (HB && explicit_signs && (!SIGNS_FOR(D) || !SIGNS_FOR(F))) DIE("missing sign vector for width %u or %u", D, F);

    // ================= BONSAI_T=T: the T-column (multi-token) trunk path =================
    // Teacher-forced test of the verify / batched-prefill machinery: the prompt is processed T tokens
    // per pass (one weight read per pass), and the argmax per position must equal the one-token path's.
    if ((getenv("BONSAI_T") || mtp_path) && WT == PTQ1_TYPE) DIE("BONSAI_T / BONSAI_MTP: not supported for PTQ1_0 models yet");
    if ((getenv("BONSAI_T") || mtp_path) && D > 4096) DIE("BONSAI_T / BONSAI_MTP: D %u > 4096 not supported yet (27B)", D);
    if (getenv("BONSAI_T") || mtp_path) {
        u32 T = mtp_path ? 1 + ND : (u32)atoi(getenv("BONSAI_T"));
        if (T < 1 || T > 4 || (!mtp_path && np % T)) DIE("BONSAI_T=%u: need 1..4 dividing the prompt length %u", T, np);
        if (mtp_path && max_ctx > 4096) DIE("MTP mode: max_ctx <= 4096");
        if (mtp_path && np + n_gen + 16 > (u32)max_ctx) DIE("prompt + n_gen + 16 must fit max_ctx %d", max_ctx);
        PB.n = 0;   // the one-token build set PB.n = 4096: the zeros() below are scratch runs
        u64 xT = zeros((u64)T * D * 4), hnT = zeros((u64)T * D * 4), xqT = zeros((u64)T * BIG), xfT = zeros((u64)T * (BIG / 32) * 8 + 16),
            bigT = zeros((u64)T * BIG * 4), cvT = zeros((u64)T * CC * 4), attT = zeros((u64)T * (DIN > H * HD ? DIN : H * HD) * 4),
            qT = zeros((u64)T * H * HD * 4);
        u64 cslots = zeros((u64)NREC * NRING * 3 * CC * 4), sslots = zeros((u64)NREC * NRING * NVH * 128 * 128 * 4);
        u32 QR = H * 2 * HD + 2 * KV * HD;
        u64 hT = 0, eT = 0, catT = 0, xm = 0, xq8 = 0, xs8 = 0, hmT = 0, hc = 0, mkc = 0, mvc = 0;
        if (mtp_path) {
            u32 K8 = 2 * D > F ? 2 * D : F;
            hT = zeros((u64)T * D * 4); eT = zeros((u64)T * D * 4); catT = zeros((u64)T * 2 * D * 4); xm = zeros((u64)T * D * 4);
            xq8 = zeros((u64)T * K8); xs8 = zeros((u64)T * K8 / 32 * 4 + 16); hmT = zeros((u64)T * D * 4); hc = zeros((u64)D * 4);
            mkc = zeros(kvl); mvc = zeros(kvl);
            if (2 * F > BIG || QR > BIG) DIE("MTP buffers");
        }
        // State first: copies go through the scratch pushbuffer at PB[0..), and the pass semaphores
        // below must be numbered after the copies' own semaphores
        for (u32 c = 0; c < 4; c++) st->vtok[c] = c < np ? st->prompt[c] : 0;
        st->ring = 0; st->pos = 0;
        memset((void *)host_out, 0, 4u << 14);
        PB.n = 0; copy_to_gpu(st_va, st, (sizeof(struct State) + 15) & ~15ull);
        static const char *gset[] = {0, "k_q2c1_set", "k_q2c2_set", "k_q2c3_set", "k_q2c4_set"}, *gadd[] = {0, "k_q2c1_add", "k_q2c2_add", "k_q2c3_add", "k_q2c4_add"},
                          *garg[] = {0, "k_q2c1_arg", "k_q2c2_arg", "k_q2c3_arg", "k_q2c4_arg"};
        #define L2_(k, gx, gy, bx, sh) do { nvp_launch(&PB, &QP, &M, mod_get(&M, k), gx, gy, bx, sh, p.b, p.n); launches++; } while (0)
        #define PREPC(src, stride, w, n, swiglu) do { u32 _n = (n), _u = HB ? HB : 32, _c = 0; \
            for (u32 c = _u; c <= 4096 && c <= _n; c += _u) { if (_n % c == 0) _c = c; } \
            if (!_c) DIE("no prep chunk for %u", _n); \
            if (HB && explicit_signs && !SIGNS_FOR(_n)) DIE("no Hadamard sign vector for width %u", _n); \
            if ((w) && _c != _n) DIE("rmsnorm prep needs n <= 4096"); \
            p = (params_t){0}; P_u64(&p, src); P_u32(&p, stride); P_u64(&p, w); P_u64(&p, SIGNS_FOR(_n)); P_u64(&p, xqT); P_u64(&p, xfT); \
            P_u64(&p, (w) ? hnT : 0); P_u32(&p, _n); P_u32(&p, _c); P_u32(&p, HB); P_f32(&p, eps); P_u32(&p, swiglu); \
            { u32 _g = opt_prep2_g(_c, HB); if (_g) { P_u32(&p, _g); L2_("k_prep_cols2", _n / _c * _g, TG, 1024, 0); } \
              else L2_("k_prep_cols", _n / _c, TG, 1024, 0); } } while (0)
        u32 TG = T;   // grid-y (column count) of PREPC
        #define GEMVC(k, m, y) do { p = (params_t){0}; P_u64(&p, (m).qs); P_u64(&p, (m).d); P_u64(&p, xqT); P_u64(&p, xfT); P_u64(&p, y); \
            P_u32(&p, (m).rows); P_u32(&p, (m).K); L2_(k, ((m).rows + 15) / 16, 1, 128, 0); } while (0)
        // argmax over the (possibly trimmed, tweaks.h) head: the *_h kernel variant when trimmed
        #define GEMVCH(k, m, y, h) do { if ((h).rows == (m).rows) { GEMVC(k, m, y); break; } \
            char _kn[64]; snprintf(_kn, sizeof _kn, "%s_h", k); \
            p = (params_t){0}; P_u64(&p, (m).qs); P_u64(&p, (m).d); P_u64(&p, xqT); P_u64(&p, xfT); P_u64(&p, y); \
            P_u32(&p, (h).rows); P_u32(&p, (m).K); P_u32(&p, (h).split); P_u32(&p, (h).tail0); L2_(_kn, ((h).rows + 15) / 16, 1, 128, 0); } while (0)
        u32 tstart = 4096; PB.n = tstart; QP.used = 0;
        p = (params_t){0}; P_u64(&p, st_va + offsetof(struct State, vtok)); P_u64(&p, E.qs); P_u64(&p, E.d); P_u64(&p, emb_inverse ? SIGNS_FOR(D) : 0);
        P_u64(&p, xT); P_u32(&p, D); P_u32(&p, emb_inverse ? HB : 0); L2_("k_embed_cols", 1, T, 1024, 0);
        u32 ri2 = 0, ai2 = 0;
        for (u32 l = 0; l < L; l++) {
            layer_t *y = &Ly[l];
            if (TW_SKIP[l]) { if (y->rec) ri2++; else ai2++; continue; }   // BONSAI_SKIP_LAYERS
            PREPC(xT, D, y->an, D, 0);
            if (y->rec) {
                u32 R = CC + DIN;
                GEMVC(gset[T], y->in, bigT);
                p = (params_t){0}; P_u64(&p, st_va); P_u64(&p, bigT); P_u32(&p, R); P_u64(&p, cslots + (u64)ri2 * NRING * 3 * CC * 4);
                P_u64(&p, y->conv_w); P_u64(&p, cvT); P_u32(&p, CC); P_u32(&p, T); L2_("k_conv_cols", (CC + 255) / 256, 1, 256, 0);
                p = (params_t){0}; P_u64(&p, st_va); P_u64(&p, cvT); P_u32(&p, CC); P_u64(&p, hnT); P_u64(&p, y->wb); P_u64(&p, y->wa);
                P_u64(&p, y->dt); P_u64(&p, y->a); P_u64(&p, sslots + (u64)ri2 * NRING * NVH * 128 * 128 * 4); P_u64(&p, bigT + (u64)CC * 4);
                P_u32(&p, R); P_u64(&p, y->nw); P_u64(&p, attT); P_u32(&p, D); P_u32(&p, NKH); P_u32(&p, grouped); P_f32(&p, eps); P_u32(&p, T);
                L2_("k_delta_cols", NVH, 1, 512, 0);
                PREPC(attT, DIN, 0, DIN, 0);
                ri2++;
            } else {
                u64 kcl = kc + ai2 * kvl, vcl = vc + ai2 * kvl;
                GEMVC(gset[T], y->in, bigT);
                p = (params_t){0}; P_u64(&p, st_va); P_u64(&p, bigT); P_u32(&p, QR); P_u64(&p, y->qn); P_u64(&p, y->kn); P_u64(&p, qT);
                P_u64(&p, kcl); P_u64(&p, vcl); P_u32(&p, H); P_u32(&p, KV); P_u32(&p, NROT); P_f32(&p, eps); P_f32(&p, theta);
                L2_("k_qk_rope_cols", H + KV, T, 256, 0);
                p = (params_t){0}; P_u64(&p, st_va); P_u64(&p, qT); P_u64(&p, bigT); P_u32(&p, QR); P_u64(&p, kcl); P_u64(&p, vcl); P_u64(&p, attT);
                P_u32(&p, H); P_u32(&p, KV); L2_("k_attn_cols", H, T, 256, max_ctx * 4);
                PREPC(attT, H * HD, 0, H * HD, 0);
                ai2++;
            }
            GEMVC(gadd[T], y->out, xT);
            PREPC(xT, D, y->pn, D, 0);
            GEMVC(gset[T], y->gu, bigT);
            PREPC(bigT, 2 * F, 0, F, 1);
            GEMVC(gadd[T], y->down, xT);
        }
        PREPC(xT, D, out_norm, D, 0);
        if (mtp_path) {
            // trunk h = output_norm(x) per column (in hnT) feeds the MTP layer
            p = (params_t){0}; P_u64(&p, hnT); P_u64(&p, hT); P_u64(&p, (u64)T * D * 4 / 16); L2_("k_copy", 32, 1, 256, 0);
            GEMVCH(garg[T], OUT, st_va, TW_HEAD);
            p = (params_t){0}; P_u64(&p, st_va); P_u32(&p, T); L2_("k_spec_amax", 1, 1, 32, 0);
            // BONSAI_DRAFT_VOCAB=N: the MTP head scores only token ids < N (Qwen's BPE ids roughly follow
            // frequency) plus the special tokens, cutting the head's weight read. Only drafts change; the trunk verifies.
            static const char *q8set[] = {0, "k_q8c1_set", "k_q8c2_set", "k_q8c3_set"}, *q8add[] = {0, "k_q8c1_add", "k_q8c2_add", "k_q8c3_add"},
                              *gargm[] = {0, "k_q2c1_argm", "k_q2c2_argm", "k_q2c3_argm"};
            #define Q8PREP(src, stride, w, n, swiglu) do { if ((n) % 1024) DIE("Q8 prep width %u", (u32)(n)); \
                p = (params_t){0}; P_u64(&p, src); P_u32(&p, stride); P_u64(&p, w); P_u64(&p, xq8); \
                P_u64(&p, xs8); P_u32(&p, n); P_f32(&p, eps); P_u32(&p, swiglu); L2_("k_q8prep_cols", (w) ? 1 : (n) / 1024, TG, 1024, 0); } while (0)
            #define GEMV8(k, m, y) do { p = (params_t){0}; P_u64(&p, (m).qs); P_u64(&p, (m).d); P_u64(&p, xq8); P_u64(&p, xs8); P_u64(&p, y); \
                P_u32(&p, (m).rows); P_u32(&p, (m).K); L2_(k, ((m).rows + 7) / 8, 1, 128, 0); } while (0)
            for (u32 sg = 0; sg < (ND == 2 ? 2u : 1u); sg++) {
                // stage 0: the T columns, pairs (h_c, token after column c), MTP KV at pos + c
                // stage 1 (chain): one column, (MTP hidden of the last accepted column, draft 1) at the new pos
                u32 Tc = sg ? 1 : T; TG = Tc;
                u64 tokp = sg ? st_va + offsetof(struct State, vtok) + 4 : st_va + offsetof(struct State, nxt), hp = sg ? hc : hT;
                if (sg) { p = (params_t){0}; P_u64(&p, st_va); P_u64(&p, hmT); P_u64(&p, hc); P_u32(&p, D); L2_("k_pick", 1, 1, 1024, 0); }
                p = (params_t){0}; P_u64(&p, tokp); P_u64(&p, E.qs); P_u64(&p, E.d); P_u64(&p, emb_inverse ? SIGNS_FOR(D) : 0);
                P_u64(&p, eT); P_u32(&p, D); P_u32(&p, emb_inverse ? HB : 0); L2_("k_embed_cols", 1, Tc, 1024, 0);
                p = (params_t){0}; P_u64(&p, eT); P_u64(&p, hp); P_u64(&p, MT.enorm); P_u64(&p, MT.hnorm); P_u64(&p, catT); P_u32(&p, D); P_f32(&p, eps);
                L2_("k_mtp_cat", Tc, 1, 1024, 0);
                Q8PREP(catT, 2 * D, 0, 2 * D, 0);
                GEMV8(q8set[Tc], MT.eh, xm);
                Q8PREP(xm, D, MT.an, D, 0);
                GEMV8(q8set[Tc], MT.qkv, bigT);
                p = (params_t){0}; P_u64(&p, st_va); P_u64(&p, bigT); P_u32(&p, QR); P_u64(&p, MT.qn); P_u64(&p, MT.kn); P_u64(&p, qT);
                P_u64(&p, mkc); P_u64(&p, mvc); P_u32(&p, H); P_u32(&p, KV); P_u32(&p, NROT); P_f32(&p, eps); P_f32(&p, theta);
                L2_("k_qk_rope_cols", H + KV, Tc, 256, 0);
                p = (params_t){0}; P_u64(&p, st_va); P_u64(&p, qT); P_u64(&p, bigT); P_u32(&p, QR); P_u64(&p, mkc); P_u64(&p, mvc); P_u64(&p, attT);
                P_u32(&p, H); P_u32(&p, KV); L2_("k_attn_cols", H, Tc, 256, max_ctx * 4);
                Q8PREP(attT, H * HD, 0, H * HD, 0);
                GEMV8(q8add[Tc], MT.wo, xm);
                Q8PREP(xm, D, MT.pn, D, 0);
                GEMV8(q8set[Tc], MT.gu, bigT);
                Q8PREP(bigT, 2 * F, 0, F, 1);
                GEMV8(q8add[Tc], MT.down, xm);
                PREPC(xm, D, MT.shn, D, 0);   // MTP hidden = shared_head_norm(x) -> hnT, then the trunk's (folded) head
                if (!sg && ND == 2) { p = (params_t){0}; P_u64(&p, hnT); P_u64(&p, hmT); P_u64(&p, (u64)T * D * 4 / 16); L2_("k_copy", 32, 1, 256, 0); }
                GEMVCH(gargm[Tc], OUT, st_va, TW_DRAFT);   // drafts may use a trimmed head (BONSAI_DRAFT_VOCAB)
                if (!sg) { p = (params_t){0}; P_u64(&p, st_va); P_u64(&p, host_out_va); P_u32(&p, T); L2_("k_spec_accept", 1, 1, 32, 0); }
                else { p = (params_t){0}; P_u64(&p, st_va); L2_("k_spec_draft2", 1, 1, 32, 0); }
            }
            TG = T;
        }
        else {
            GEMVCH(garg[T], OUT, st_va, TW_HEAD);
            p = (params_t){0}; P_u64(&p, st_va); P_u64(&p, host_out_va); P_u32(&p, T); P_u32(&p, 0); L2_("k_accept", 1, 1, 32, 0);
        }
        u32 tend = PB.n, npass = np / T;
        prof_patch_range(&PB, tstart, tend, &QP);   // constant-cache invalidate default (prof.h)
        if (mtp_path) {
            // passes until the generated count is reached: pass i releases semaphore SEQ+i; 2 passes in flight
            u32 maxp = np + n_gen + 8, s0m = PB.n;
            for (u32 i = 1; i <= maxp; i++) pb_sem_release(&PB, SEM_VA, SEQ + i);
            u32 slen = (PB.n - s0m) / maxp;
            wmb();
            printf("[bonsai] MTP pass pushbuffer: T=%u (%u draft%s), %d launches, %u dwords, QMD pool %u KiB\n", T, ND, ND > 1 ? "s" : "",
                   launches, tend - tstart, QP.used >> 10);
            volatile u32 *hpos = (volatile u32 *)host_out + 8192;
            int repeat = getenv("BONSAI_REPEAT") ? atoi(getenv("BONSAI_REPEAT")) : 1; if (repeat < 1) repeat = 1;
            u32 *first = malloc(4 * (np + n_gen)); int same = 1;
            u32 target = np - 1 + n_gen, b0 = SEQ;
            for (int rep = 0; rep < repeat; rep++) {
            if (rep) {   // reset: ring-slot states to zero, State and counters; KV entries are overwritten by position
                // scratch copies run PB[0..PB.n): reset PB.n first, or they replay the whole built pushbuffer
                // (stale scratch + zero dwords; Pascal tolerated it, Turing faults: Kaggle T4 2026-12-06)
                PB.n = 0; SEQ = b0 + maxp;
                zero_gpu(cslots, (u64)NREC * NRING * 3 * CC * 4); zero_gpu(sslots, (u64)NREC * NRING * NVH * 128 * 128 * 4);
                memset(st, 0, sizeof *st); st->n_prompt = np;
                for (u32 i = 0; i < np; i++) st->prompt[i] = host_prompt[i];
                for (u32 c = 0; c < 4; c++) st->vtok[c] = c < np ? st->prompt[c] : 0;
                st->token = st->prompt[0];
                PB.n = 0; copy_to_gpu(st_va, st, (sizeof(struct State) + 15) & ~15ull);
                memset((void *)host_out, 0, 4u << 14);
                *SEM = 0; wmb();
            }
            u32 sub = 0, done = 0, pref_pos = 0, pref_pass = 0;
            double ta = now_s(), tpre = 0, ca = cpu_s(), wa = g_wait_s;
            for (;;) {
                while (sub < done + 2 && sub < maxp) { nvp_submit(&PB, tstart, tend); nvp_submit(&PB, s0m + sub * slen, s0m + (sub + 1) * slen); sub++; }
                nvp_wait(SEM, b0 + done + 1, 30.0, "MTP pass");
                done++;
                u32 pnow = *hpos;
                if (!tpre && pnow >= np) { tpre = now_s(); pref_pos = pnow; pref_pass = done; }
                if (pnow >= target || done == maxp) break;
            }
            nvp_wait(SEM, b0 + sub, 30.0, "MTP drain");
            double tb = now_s(), cb = cpu_s(), wb = g_wait_s;
            printf("[bonsai] MTP host: %.2f us active per pass (%.2f%% of wall), CPU %.0f%% of a core (NVP_WAIT_US=%d)\n",
                   ((tb - ta) - (wb - wa)) * 1e6 / (sub ? sub : 1), 100 * (1 - (wb - wa) / (tb - ta)), 100 * (cb - ca) / (tb - ta), g_wait_us);
            u32 fin = *hpos;
            if (fin < target) DIE("MTP: only reached position %u of %u in %u passes", fin, target, done);
            u32 dec_pos = fin - pref_pos, dec_pass = sub - pref_pass, hist_n = 0, hist_t = 0;
            for (u32 k = 1; k <= 4; k++) { hist_n += host_out[8200 + k]; hist_t += k * host_out[8200 + k]; }
            printf("[bonsai] run %d: MTP prompt %u tokens: %.2f ms (%u passes)\n", rep + 1, np, (tpre - ta) * 1e3, pref_pass);
            printf("[bonsai] run %d: MTP decode: %u tokens in %u passes, %.2f ms = %.2f tok/s, %.2f ms per pass\n",
                   rep + 1, dec_pos, dec_pass, (tb - tpre) * 1e3, dec_pos / (tb - tpre), (tb - tpre) * 1e3 / dec_pass);
            printf("[bonsai] MTP accepted tokens per decode pass: 1:%u 2:%u 3:%u 4:%u, mean %.3f; draft acceptance %.1f%%\n",
                   host_out[8201], host_out[8202], host_out[8203], host_out[8204], hist_n ? (double)hist_t / hist_n : 0,
                   hist_n ? 100.0 * (hist_t - hist_n) / (hist_n * (double)ND) : 0);
            if (rep == 0) memcpy(first, host_out, 4 * (np - 1 + n_gen)); else same &= !memcmp(first, host_out, 4 * (np - 1 + n_gen));
            }
            if (repeat > 1) printf("[bonsai] %d runs, token ids %s\n", repeat, same ? "identical in every run" : "DIFFER between runs");
            printf("[bonsai] argmax per position:");
            for (u32 i = 0; i < np - 1 + n_gen; i++) printf("%s%u", i ? "," : " ", host_out[i]);
            printf("\n[bonsai] generated:");
            for (u32 i = np - 1; i < np - 1 + n_gen; i++) printf("%s%u", i == np - 1 ? " " : ",", host_out[i]);
            printf("\n");
            return 0;
        }
        u32 s0 = PB.n;
        for (u32 i = 1; i <= npass; i++) pb_sem_release(&PB, SEM_VA, SEQ + i);
        u32 slen = (PB.n - s0) / npass;
        wmb();
        printf("[bonsai] T=%u pass pushbuffer: %d launches, %u dwords; %u passes over %u prompt tokens\n", T, launches, tend - tstart, npass, np);
        u32 b0 = SEQ; double ta = now_s();
        for (u32 i = 0; i < npass; i++) { nvp_submit(&PB, tstart, tend); nvp_submit(&PB, s0 + i * slen, s0 + (i + 1) * slen); }
        nvp_wait(SEM, b0 + npass, 120.0, "T-column passes");
        double tb = now_s();
        printf("[bonsai] T=%u: %u passes in %.2f ms = %.2f ms per pass, %.2f ms per token (%.1f tok/s)\n", T, npass, (tb - ta) * 1e3,
               (tb - ta) * 1e3 / npass, (tb - ta) * 1e3 / np, np / (tb - ta));
        printf("[bonsai] argmax per position:");
        for (u32 i = 0; i < np; i++) printf("%s%u", i ? "," : " ", host_out[i]);
        printf("\n");
        return 0;
    }
    if (E.type == PTQ1_TYPE) {
        p = (params_t){0}; P_u64(&p, st_va); P_u64(&p, E.qs); P_u64(&p, emb_inverse ? SIGNS_FOR(D) : 0); P_u64(&p, x);
        P_u32(&p, D); P_u32(&p, emb_inverse ? HB : 0); L_("k_embed_ptq1", 1, 1024, 0);
    } else {
    p = (params_t){0}; P_u64(&p, st_va); P_u64(&p, E.qs); P_u64(&p, E.d); P_u64(&p, emb_inverse ? SIGNS_FOR(D) : 0); P_u64(&p, x);
    P_u32(&p, D); P_u32(&p, emb_inverse ? HB : 0); L_("k_embed_q2", 1, 1024, 0);
    }
    int dump_emb = launches;
    u32 ri = 0, ai = 0;
    for (u32 l = 0; l < L; l++) {
        layer_t *y = &Ly[l]; prof_cur_layer = (int)l;
        if (TW_SKIP[l]) { if (y->rec) ri++; else ai++; layer_end[l] = launches; continue; }   // BONSAI_SKIP_LAYERS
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
        GEMV_ADD(y->out, x);
        PREP(x, y->pn, D, 0);
        GEMV("k_q2_r4", y->gu, big);
        PREP(big, 0, F, 1);
        GEMV_ADD(y->down, x);
        layer_end[l] = launches;
    }
    prof_cur_layer = -1;
    PREP(x, out_norm, D, 0);
    if (TW_HEAD.rows == OUT.rows) GEMV("k_q2_argmax", OUT, st_va);
    else { p = (params_t){0}; P_u64(&p, OUT.qs); P_u64(&p, OUT.d); P_u64(&p, xq); P_u64(&p, xf); P_u64(&p, st_va);
           P_u32(&p, TW_HEAD.rows); P_u32(&p, OUT.K); P_u32(&p, TW_HEAD.split); P_u32(&p, TW_HEAD.tail0); L_("k_q2_argmax_h", (TW_HEAD.rows + 15) / 16, 128, 0); }
    p = (params_t){0}; P_u64(&p, st_va); P_u64(&p, host_out_va); L_("k_finalize", 1, 32, 0);
    u32 tok_end = PB.n; lb[launches] = tok_end;
    u32 sem_start = PB.n;
    for (u32 i = 1; i <= np + n_gen; i++) pb_sem_release(&PB, SEM_VA, SEQ + i);
    u32 sem_len = (PB.n - sem_start) / (np + n_gen);
    wmb();
    prof_patch_variant(&PB, lb, launches, &QP);   // BONSAI_PB_VARIANT (prof.h), off by default
    printf("[bonsai] token pushbuffer: %d launches, %u dwords; QMD pool %u KiB\n", launches, tok_end - tok_start, QP.used >> 10);

    // BONSAI_IMPORTANCE=k: block influence per layer (ShortGPT): 1 - cos(x before the layer, x after it),
    // and the relative size of the layer's update, averaged over every k-th prompt position (and the last)
    const char *imp = getenv("BONSAI_IMPORTANCE");
    if (imp) {
        int every = atoi(imp); if (every < 1) every = 1;
        double *bi = calloc(L, sizeof(double)), *rel = calloc(L, sizeof(double)); u32 ns = 0;
        float *xa = malloc(D * 4), *xb = malloc(D * 4);
        double t0i = now_s();
        for (u32 t = 0; t < np; t++) {
            int sample = (t % every == (u32)every - 1) || t == np - 1;
            if (!sample) { nvp_submit(&PB, tok_start, tok_end); PB.n = 0; run_now(0); continue; }
            u32 li = 0; ns++;
            for (int i = 0; i < launches; i++) {
                nvp_submit(&PB, lb[i], lb[i + 1]); PB.n = 0; run_now(0);
                if (i + 1 == dump_emb) gpu_read(xa, x, D * 4);
                while (li < L && i + 1 == layer_end[li]) {
                    gpu_read(xb, x, D * 4);
                    double ab = 0, aa = 0, bb = 0, dd = 0;
                    for (u32 j = 0; j < D; j++) { ab += (double)xa[j] * xb[j]; aa += (double)xa[j] * xa[j]; bb += (double)xb[j] * xb[j];
                                                  dd += ((double)xb[j] - xa[j]) * ((double)xb[j] - xa[j]); }
                    bi[li] += 1 - ab / (sqrt(aa * bb) + 1e-30); rel[li] += sqrt(dd / (aa + 1e-30));
                    float *sw = xa; xa = xb; xb = sw; li++;
                }
            }
        }
        printf("[importance] %u prompt tokens, %u sampled positions, %.1f s\n", np, ns, now_s() - t0i);
        for (u32 l = 0; l < L; l++)
            printf("[importance] layer %2u %-5s bi %.5f rel %.4f%s\n", l, Ly[l].rec ? "delta" : "attn", bi[l] / ns, rel[l] / ns, TW_SKIP[l] ? " (skipped)" : "");
        printf("[importance] last token argmax %u\n", host_out[np - 1]);
        return 0;
    }

    // ---- BONSAI_PREFILL=8|16: prompt tokens 0..np-2 in passes of T columns through a Q2_0 dp4a GEMM
    // (prefill_kernels.cuh), writing the one-token path's conv/DeltaNet state and KV cache directly; the
    // last prompt token and decode then run on the token pushbuffer as before. Segment 0 = a pass of T,
    // segment 1 = the remainder pass (np - 1) % T.
    int pf_prof_n = 0;
    u32 pf_beg[2] = {0, 0}, pf_end[2] = {0, 0}, pf_T[2] = {0, 0}, pf_cnt[2] = {0, 0};
    if (PF) {
        if (PF < 1 || PF > 16 || (WT == 42 && D > 4096)) DIE("BONSAI_PREFILL=%u: 1..16; Q2_0 models with D <= 4096, or PTQ1_0", PF);
        u32 npf = np - 1; pf_T[0] = PF; pf_cnt[0] = npf / PF; pf_T[1] = npf % PF; pf_cnt[1] = pf_T[1] ? 1 : 0;
        PC.st_va = st_va;
        for (int sg = 0; sg < 2; sg++) {
            if (!pf_cnt[sg]) continue;
            pf_beg[sg] = PB.n;
            if (sg == 0 && getenv("BONSAI_PF_PROFILE")) pf_rec_n = 0;
            int pl = pf_emit_pass(&PC, pf_T[sg]) + pf_emit_advance(&PC, pf_T[sg]);
            pf_end[sg] = PB.n;
            if (sg == 0 && pf_rec_n >= 0) {
                if (pf_rec_n >= PF_REC_MAX) DIE("PF profile: too many launches");
                pf_rec_lb[pf_rec_n] = PB.n; pf_prof_n = pf_rec_n; pf_rec_n = -1;
            }
            printf("[bonsai] prefill pass of %u tokens: %d launches, %u dwords; %u such pass%s\n", pf_T[sg], pl, pf_end[sg] - pf_beg[sg], pf_cnt[sg], pf_cnt[sg] > 1 ? "es" : "");
        }
        prof_patch_range(&PB, pf_beg[pf_cnt[0] ? 0 : 1], PB.n, &QP);   // same constant-invalidate default as the token pushbuffer
        wmb();
    }
    // BONSAI_PF_PROFILE=1: GPU timestamps around every launch of the full-size prefill pass (3 passes),
    // per-kernel table (sum over the pass, median of the passes), then exit. Needs np > 3 * T.
    if (PF && pf_prof_n > 0) {
        int n = pf_prof_n, REPS = 3;
        if (pf_cnt[0] < (u32)REPS) DIE("BONSAI_PF_PROFILE: prompt too short (need %u tokens)", REPS * PF + 1);
        volatile u64 *ts = nvp_sys(((u64)(n + 2) * 16 + 4095) & ~4095ull); u64 ts_va = (u64)(uintptr_t)ts;
        u32 ts_start = PB.n;
        for (int j = 0; j <= n; j++) prof_ts_release(&PB, ts_va + 16ull * j, 0x7000u + j);
        u32 ts_len = (PB.n - ts_start) / (n + 1);
        wmb();
        double *dur = calloc((size_t)n * REPS, sizeof(double)), tot[8];
        for (int r = 0; r < REPS; r++) {
            for (int j = 0; j <= n; j++) ts[2 * j] = 0;
            wmb();
            nvp_submit(&PB, ts_start, ts_start + ts_len);
            for (int j = 0; j < n; j++) { nvp_submit(&PB, pf_rec_lb[j], pf_rec_lb[j + 1]); nvp_submit(&PB, ts_start + (j + 1) * ts_len, ts_start + (j + 2) * ts_len); }
            nvp_wait((volatile u32 *)&ts[2 * n], 0x7000u + n, 30.0, "PF profile");
            for (int j = 0; j < n; j++) dur[(size_t)j * REPS + r] = (ts[2 * j + 3] - ts[2 * j + 1]) / 1e3;
            tot[r] = (ts[2 * n + 1] - ts[1]) / 1e3;
        }
        // per kernel name: median over passes of the summed time
        const char *nm[64]; double sum[64][8]; int cnt[64], nn = 0;
        memset(sum, 0, sizeof sum);
        for (int j = 0; j < n; j++) {
            int k = 0; while (k < nn && strcmp(nm[k], pf_rec_name[j])) k++;
            if (k == nn) { if (nn == 64) continue; nm[nn] = pf_rec_name[j]; cnt[nn] = 0; nn++; }
            cnt[k]++; for (int r = 0; r < REPS; r++) sum[k][r] += dur[(size_t)j * REPS + r];
        }
        double tmed = prof_median(tot, REPS);
        printf("[bonsai] PF profile: pass of %u tokens, %d launches, %.0f us on the GPU (median of %d passes; host-clock TTFT is the real total)\n", PF, n, tmed, REPS);
        for (int k = 0; k < nn; k++) {
            double m = prof_median(sum[k], REPS);
            printf("[bonsai] PF profile: %-16s x%4d  %9.0f us  %5.1f%%  %7.1f us/launch\n", nm[k], cnt[k], m, 100 * m / tmed, m / cnt[k]);
        }
        return 0;
    }
    #define PF_SUBMIT() do { for (u32 _i = 0; _i < pf_cnt[0]; _i++) nvp_submit(&PB, pf_beg[0], pf_end[0]); \
                             if (pf_cnt[1]) nvp_submit(&PB, pf_beg[1], pf_end[1]); } while (0)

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
            if (PF) { PF_SUBMIT(); PB.n = 0; run_now(0); }   // prefix through the batched prefill
            else {
            for (u32 i = 0; i + 1 < np; i++) { nvp_submit(&PB, tok_start, tok_end); nvp_submit(&PB, sem_start + i * sem_len, sem_start + (i + 1) * sem_len); }
            nvp_wait(SEM, b0 + np - 1, 60.0, "prefix");
            SEQ = b0 + np - 1;
            }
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
            PB.n = 0;   // scratch copies run PB[0..PB.n): see the MTP reset above
            SEQ = base + np + n_gen;
            u64 sz[2] = {(u64)NREC * 3 * CC * 4, (u64)NREC * NVH * 128 * 128 * 4}; u64 va[2] = {convst, Sst};
            for (int b = 0; b < 2; b++) { u64 chunk = 1 << 20; void *z = calloc(1, chunk);
                for (u64 o = 0; o < sz[b]; o += chunk) { copy_to_gpu(va[b] + o, z, sz[b] - o < chunk ? ((sz[b] - o + 15) & ~15ull) : chunk); }
                free(z); }
            st->token = st->prompt[0]; st->pos = 0; st->best = 0;
            copy_to_gpu(st_va, st, (sizeof(struct State) + 15) & ~15ull);
            *SEM = 0; wmb();
        }
        double tp0 = now_s(), cp0 = cpu_s(), wp0 = g_wait_s;
        if (PF) PF_SUBMIT();
        for (u32 i = PF ? np - 1 : 0; i < np; i++) { nvp_submit(&PB, tok_start, tok_end); nvp_submit(&PB, sem_start + i * sem_len, sem_start + (i + 1) * sem_len); }
        nvp_wait(SEM, base + np, 120.0, "prefill");
        double tp1 = now_s(), cp1 = cpu_s(), wp1 = g_wait_s;
        for (u32 i = np; i < np + n_gen; i++) { nvp_submit(&PB, tok_start, tok_end); nvp_submit(&PB, sem_start + i * sem_len, sem_start + (i + 1) * sem_len); }
        nvp_wait(SEM, base + np + n_gen, 600.0, "decode");
        double tp2 = now_s(), cp2 = cpu_s(), wp2 = g_wait_s;
        // host overhead: wall time not spent waiting on the GPU (submit + bookkeeping), and CPU time
        // (with the default spin wait the CPU is busy the whole time; NVP_WAIT_US>0 sleeps instead)
        printf("[bonsai] run %d: host: prompt %.1f us active (%.2f%% of wall), CPU %.0f%% of a core; decode %.2f us/token active (%.2f%%), CPU %.0f%% of a core (NVP_WAIT_US=%d)\n",
               rep + 1, ((tp1 - tp0) - (wp1 - wp0)) * 1e6, 100 * (1 - (wp1 - wp0) / (tp1 - tp0)), 100 * (cp1 - cp0) / (tp1 - tp0),
               ((tp2 - tp1) - (wp2 - wp1)) * 1e6 / n_gen, 100 * (1 - (wp2 - wp1) / (tp2 - tp1)), 100 * (cp2 - cp1) / (tp2 - tp1), g_wait_us);
        if (PF) printf("[bonsai] run %d: prompt %u tokens: %.2f ms (%.1f tok/s, batched prefill T=%u + last token)\n", rep + 1, np, (tp1 - tp0) * 1e3, np / (tp1 - tp0), PF);
        else printf("[bonsai] run %d: prompt %u tokens: %.2f ms (%.1f tok/s, token by token)\n", rep + 1, np, (tp1 - tp0) * 1e3, np / (tp1 - tp0));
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
