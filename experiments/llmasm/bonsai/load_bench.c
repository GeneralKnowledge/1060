// load_bench.c - where does the 27B's load time go, and which upload path is fastest? (2026-12-06, user review:
// "benchmark CPU repacking, host-to-device transfer, GPU-side conversion, peak pinned RAM and total warm-load
// time; compare against a straightforward asynchronous upload of already-repacked buffers; measure under
// realistic memory pressure").
//
// Streams every PTQ1_0 matrix the engine uploads (trunk + the head copy of the embedding, ~5.4 GB) through
// several paths into a VRAM ring (the weights themselves are not kept), hashing what lands in VRAM on the GPU so
// every path is checked against the engine's current one (same bytes = same hash):
//   A1 / A4  the engine today: CPU repack (1 / 4 threads) -> 4 MB BAR1 staging -> k_copy, one chunk at a time
//   B4       CPU repack (4 threads) straight into pinned host buffers (3 x 16 MB), the GPU pulls them with
//            k_copy while the CPU repacks the next chunk ("async upload of already-repacked buffers")
//   C        pread of the raw GGUF bytes into pinned buffers, the GPU repacks them (k_ptq1_repack) while
//            reading over PCIe, CPU only copies
//   G        engine path with BONSAI_GPU_REPACK=1: raw blocks memcpy'd into the 4 MB BAR1 staging buffer, the GPU
//            repacks them into place (k_ptq1_repack), one chunk at a time; no CPU repack
//   H        as G with 3 x 16 MB BAR1 staging buffers in flight (CPU copies the next chunk while the GPU repacks)
//   T        transfer only (raw bytes, no repack; NOT a valid upload): the PCIe + page-cache ceiling
// plus k_ptq1_repack VRAM -> VRAM throughput, page-cache residency of the GGUF (mincore) before each path, host
// RSS / peak, pinned MB. PRESSURE_FILE=<another GGUF> (the 9B): after the warm runs, read that file through the
// page cache (as a 9B session would), show the 27B's residency, and time A4 / B4 / C again.
// Usage: load_bench MODEL.gguf bonsai_kernels.cubin [paths=A1,A4,G,H,B4,C,T]
#include "../pascal/nvp.h"
#include <math.h>
#include <fcntl.h>
#include <sys/resource.h>
#include "../pascal/gguf_min.h"
#include "ptq1_repack.h"

static module_t M; static qpool_t QP; static pb_t PB; static u32 *PBMEM; static volatile u32 *SEM; static u64 SEM_VA; static u32 SEQ;
static u8 *STG; static u64 STG_VA; static const u64 STG_SIZE = 4u << 20;
typedef struct { u64 qs, d; u32 rows, K, type; } mat_t;
static u64 BYTES;
static void run_now(u32 start) {
    pb_sem_release(&PB, SEM_VA, ++SEQ);
    nvp_submit(&PB, start, PB.n);
    nvp_wait(SEM, SEQ, 30.0, "run");
    PB.n = 0;
}
static void launch_at(u32 qoff, const char *k, u32 gx, u32 bx, params_t *p) { QP.used = qoff; nvp_launch(&PB, &QP, &M, mod_get(&M, k), gx, 1, bx, 0, p->b, p->n); }
static void copy_to_gpu(u64 dst, const void *src, u64 n) {
    for (u64 o = 0; o < n; o += STG_SIZE) {
        u64 c = n - o < STG_SIZE ? n - o : STG_SIZE;
        memcpy(STG, (const u8 *)src + o, c); wmb();
        params_t p = {0}; P_u64(&p, STG_VA); P_u64(&p, dst + o); P_u64(&p, (c + 15) / 16);
        launch_at(0, "k_copy", 128, 256, &p); run_now(0);
    }
}
static void scratch_launch(const char *k, u32 gx, u32 bx, params_t *p) { launch_at(0, k, gx, bx, p); run_now(0); }
#include "light_upload.h"
#include "ptq1_upload.h"   // ptq1_repack_par (BONSAI_REPACK_THREADS)

// ---- the stream: every PTQ1_0 matrix the engine uploads, in file order ----
typedef struct { u64 off, bytes, rb; } piece_t;
static piece_t PC_[1024]; static int NP; static u64 TOTAL;
static u64 RING_VA, RING_MOD, HASH_VA; static volatile unsigned long long *HASH;
static int FD;
static u64 dst_for(u64 goff) { return RING_VA + goff % RING_MOD; }
static double ms(double s) { return s * 1e3; }
static long peak_kb(void) { struct rusage r; getrusage(RUSAGE_SELF, &r); return r.ru_maxrss; }
static double resident_pct(void) {   // share of the matrices' file pages in the page cache
    long pg = 4096; u64 in = 0, all = 0; unsigned char *v = malloc((64u << 20) / pg + 1);
    for (int i = 0; i < NP; i++) {
        uintptr_t a = (uintptr_t)(G + G_data + PC_[i].off) & ~(uintptr_t)(pg - 1), b = (uintptr_t)(G + G_data + PC_[i].off + PC_[i].bytes);
        for (uintptr_t x = a; x < b; x += 64u << 20) {
            uintptr_t e = x + (64u << 20) < b ? x + (64u << 20) : b; u64 n = (e - x + pg - 1) / pg;
            if (mincore((void *)x, e - x, v)) continue;
            for (u64 j = 0; j < n; j++) in += v[j] & 1;
            all += n;
        }
    }
    free(v); return all ? 100.0 * in / all : -1;
}
static long meminfo_kb(const char *key) {
    FILE *f = fopen("/proc/meminfo", "r"); char l[256]; long v = -1; size_t n = strlen(key);
    if (f) { while (fgets(l, sizeof l, f)) if (!strncmp(l, key, n) && l[n] == ':') { v = atol(l + n + 1); break; } fclose(f); }
    return v;
}
static void hash_launch(u32 qoff, u64 dst, u64 bytes, u64 goff) {
    params_t p = {0}; P_u64(&p, dst); P_u64(&p, bytes / 4); P_u64(&p, goff / 4); P_u64(&p, HASH_VA);
    launch_at(qoff, "k_hash_words", 256, 256, &p);
}
typedef struct { double total, cpu, wait; unsigned long long hash; } res_t;

// A: the engine's path (upload_ptq1): repack a 4 MB chunk, BAR1 staging, k_copy, wait; + hash
static u64 TABS_VA;
static res_t path_A(int gpu) {   // gpu: raw blocks to the staging buffer, k_ptq1_repack into place (BONSAI_GPU_REPACK=1)
    res_t r = {0}; *HASH = 0; wmb();
    double t0 = now_s();
    for (int i = 0; i < NP; i++) {
        const u8 *src = G + G_data + PC_[i].off; u64 rb = PC_[i].rb, rows = PC_[i].bytes / rb;
        u64 chunk = STG_SIZE / rb; if (chunk > rows) chunk = rows;
        static u8 *buf; if (!buf) buf = malloc(STG_SIZE);
        gg_advise(src, (2 * chunk < rows ? 2 * chunk : rows) * rb, MADV_WILLNEED);
        for (u64 rr = 0; rr < rows; rr += chunk) {
            u64 n = rows - rr < chunk ? rows - rr : chunk, goff = PC_[i].off - PC_[0].off + rr * rb;   // stream offset (file order)
            gg_advise(src + rr * rb, PREFETCH, MADV_WILLNEED);
            double c0 = now_s();
            if (!gpu) ptq1_repack_par(src + rr * rb, buf, n * rb / PTQ1_BLOCK_BYTES);
            r.cpu += now_s() - c0;
            double w0 = now_s();
            memcpy(STG, gpu ? src + rr * rb : buf, n * rb); wmb();
            params_t p = {0};
            if (gpu) { P_u64(&p, STG_VA); P_u64(&p, dst_for(goff)); P_u64(&p, TABS_VA); P_u64(&p, n * rb / PTQ1_BLOCK_BYTES);
                       launch_at(0, "k_ptq1_repack", (u32)((n * rb / PTQ1_BLOCK_BYTES + 255) / 256), 256, &p); }
            else { P_u64(&p, STG_VA); P_u64(&p, dst_for(goff)); P_u64(&p, n * rb / 16); launch_at(0, "k_copy", 128, 256, &p); }
            hash_launch(NVP_QMD_SLOT, dst_for(goff), n * rb, goff);
            run_now(0);
            r.wait += now_s() - w0;
            gg_advise(src + rr * rb, n * rb, MADV_DONTNEED);
        }
    }
    r.total = now_s() - t0; r.hash = *HASH; return r;
}
// B / C / T: pinned host buffers, NB in flight; mode 'B' CPU repack into them + k_copy, 'C' pread raw + k_ptq1_repack,
// 'T' pread raw + k_copy (transfer only)
#define NB 3
static u8 *PIN[NB]; static u64 PIN_VA[NB], CH;
static u8 *BAR[NB]; static u64 BAR_VA[NB];   // mode 'H': BAR1-mapped VRAM staging (what the engine's STG is), 3 in flight
static res_t path_pinned(char mode) {
    res_t r = {0}; *HASH = 0; wmb();
    u32 base_seq = SEQ; u64 ci = 0;   // chunk i releases SEM = base_seq + i + 1
    double t0 = now_s();
    for (int i = 0; i < NP; i++) {
        const u8 *src = G + G_data + PC_[i].off; u64 rb = PC_[i].rb, rows = PC_[i].bytes / rb;
        u64 chunk = CH / rb; if (chunk > rows) chunk = rows;
        if (mode == 'B' || mode == 'H') gg_advise(src, (2 * chunk < rows ? 2 * chunk : rows) * rb, MADV_WILLNEED);
        for (u64 rr = 0; rr < rows; rr += chunk, ci++) {
            u64 n = rows - rr < chunk ? rows - rr : chunk, bytes = n * rb, goff = PC_[i].off - PC_[0].off + rr * rb;
            int s = ci % NB;
            if (ci >= NB) { double w0 = now_s(); nvp_wait(SEM, base_seq + (u32)(ci - NB) + 1, 30.0, "pinned slot"); r.wait += now_s() - w0; }
            double c0 = now_s();
            if (mode == 'H') {
                gg_advise(src + rr * rb, PREFETCH, MADV_WILLNEED);
                memcpy(BAR[s], src + rr * rb, bytes);
                gg_advise(src + rr * rb, bytes, MADV_DONTNEED);
            } else if (mode == 'B') {
                gg_advise(src + rr * rb, PREFETCH, MADV_WILLNEED);
                ptq1_repack_par(src + rr * rb, PIN[s], bytes / PTQ1_BLOCK_BYTES);
                gg_advise(src + rr * rb, bytes, MADV_DONTNEED);
            } else {
                u64 got = 0; while (got < bytes) { ssize_t k = pread(FD, PIN[s] + got, bytes - got, G_data + PC_[i].off + rr * rb + got); if (k <= 0) DIE("pread"); got += k; }
            }
            r.cpu += now_s() - c0;
            wmb();
            PB.n = 8192 + s * 512; u32 a = PB.n, q = 4096 * (u32)(s + 1);
            params_t p = {0};
            if (mode == 'H') { P_u64(&p, BAR_VA[s]); P_u64(&p, dst_for(goff)); P_u64(&p, TABS_VA); P_u64(&p, bytes / PTQ1_BLOCK_BYTES);
                launch_at(q, "k_ptq1_repack", (u32)((bytes / PTQ1_BLOCK_BYTES + 255) / 256), 256, &p); }
            else if (mode == 'C') { P_u64(&p, PIN_VA[s]); P_u64(&p, dst_for(goff)); P_u64(&p, TABS_VA); P_u64(&p, bytes / PTQ1_BLOCK_BYTES);
                launch_at(q, "k_ptq1_repack", (u32)((bytes / PTQ1_BLOCK_BYTES + 255) / 256), 256, &p); }
            else { P_u64(&p, PIN_VA[s]); P_u64(&p, dst_for(goff)); P_u64(&p, bytes / 16); launch_at(q, "k_copy", 128, 256, &p); }
            hash_launch(q + NVP_QMD_SLOT, dst_for(goff), bytes, goff);
            pb_sem_release(&PB, SEM_VA, base_seq + (u32)ci + 1);
            nvp_submit(&PB, a, PB.n);
        }
    }
    double w0 = now_s(); nvp_wait(SEM, base_seq + (u32)ci, 60.0, "pinned end"); r.wait += now_s() - w0;
    SEQ = base_seq + (u32)ci; PB.n = 0;
    r.total = now_s() - t0; r.hash = *HASH; return r;
}

static unsigned long long HREF; static int HREF_SET;
static int mode_is_t(const char *n) { return n[0] == 'T'; }
static void report(const char *name, res_t r, double res_before) {
    const char *ok = mode_is_t(name) ? "transfer only (not a valid upload)" : !HREF_SET ? "reference" : r.hash == HREF ? "SAME bytes as the engine path" : "DIFFERENT BYTES";
    printf("[load] %-4s %6.1f s  %5.2f GB/s | CPU work %6.1f s, waiting on the GPU %6.1f s | 27B pages cached before %5.1f%% | RSS %4.0f MB, peak %4.0f MB | %s (hash %016llx)\n",
           name, r.total, TOTAL / 1e9 / r.total, r.cpu, r.wait, res_before, rss_kb() / 1024.0, peak_kb() / 1024.0, ok, r.hash);
    fflush(stdout);
}
static void run_path(const char *p) {
    double res = resident_pct(); res_t r;
    if (p[0] == 'A') { PTQ1_NT = p[1] ? atoi(p + 1) : 4; r = path_A(0); }
    else if (p[0] == 'G') r = path_A(1);
    else if (p[0] == 'B') { PTQ1_NT = p[1] ? atoi(p + 1) : 4; r = path_pinned('B'); }
    else r = path_pinned(p[0]);
    if (!HREF_SET && p[0] != 'T') { HREF = r.hash; HREF_SET = 1; }
    report(p, r, res);
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s model.gguf bonsai_kernels.cubin [A1,A4,G,H,B4,C,T]\n", argv[0]); return 2; }
    if (!ptq1_init_tables()) DIE("PTQ1_0 encode tables incomplete");
    gguf_open(argv[1]); light_init();
    FD = open(argv[1], O_RDONLY); if (FD < 0) DIE("open %s", argv[1]);
    const char *paths = argc > 3 ? argv[3] : "A1,A4,G,H,B4,C,T";
    u32 nl = kv_num("qwen35.block_count", 0) - kv_num("qwen35.nextn_predict_layers", 0);
    for (int i = 0; i < GN; i++) {   // the engine's arena plan: trunk matrices + the embedding (the tied head copy)
        gt_t *t = &GT[i];
        if (t->type != PTQ1_TYPE) continue;
        if (!strncmp(t->name, "blk.", 4) && atoi(t->name + 4) >= (int)nl) continue;
        if (NP == 1024) DIE("too many tensors");
        u64 rb = (t->ne[0] / 128) * PTQ1_BLOCK_BYTES;
        PC_[NP++] = (piece_t){t->off, t->ne[1] * rb, rb}; TOTAL += t->ne[1] * rb;
    }
    for (int i = 1; i < NP; i++) for (int j = i; j > 0 && PC_[j].off < PC_[j - 1].off; j--) { piece_t x = PC_[j]; PC_[j] = PC_[j - 1]; PC_[j - 1] = x; }
    printf("[load] %d PTQ1_0 matrices, %.2f GB (file order); repack threads default 4; RAM: MemTotal %.1f GB, MemAvailable %.1f GB, Cached %.1f GB\n",
           NP, TOTAL / 1e9, meminfo_kb("MemTotal") / 1048576.0, meminfo_kb("MemAvailable") / 1048576.0, meminfo_kb("Cached") / 1048576.0);

    nvp_init(0);
    mod_load(&M, argv[2], nvp_vram_mapped);
    u64 lmem = nvp_vram(NVP_LMEM_BYTES);
    PBMEM = nvp_vram_mapped(2u << 20); pb_init(&PB, PBMEM, (u64)(uintptr_t)PBMEM, (2u << 20) / 4);
    QP.cap = NVP_QMD_POOL(1u << 20); QP.mem = nvp_vram_mapped(QP.cap); QP.va = (u64)(uintptr_t)QP.mem; QP.used = 0;
    SEM = nvp_sys(4096); SEM_VA = (u64)(uintptr_t)SEM; *SEM = 0;
    STG = nvp_vram_mapped(STG_SIZE); STG_VA = (u64)(uintptr_t)STG;
    nvp_compute_init(&PB, lmem, NVP_LMEM_BYTES, M.code_va);
    run_now(0);
    u64 RING = 512ull << 20; RING_VA = nvp_vram(RING); RING_MOD = RING - (64ull << 20);
    HASH = nvp_sys(4096); HASH_VA = (u64)(uintptr_t)HASH;
    CH = getenv("LB_CHUNK_MB") ? strtoull(getenv("LB_CHUNK_MB"), NULL, 10) << 20 : 16u << 20;
    for (int s = 0; s < NB; s++) { PIN[s] = nvp_sys(CH); PIN_VA[s] = (u64)(uintptr_t)PIN[s]; BAR[s] = nvp_vram_mapped(CH); BAR_VA[s] = (u64)(uintptr_t)BAR[s]; }
    { u8 tabs[336] = {0}; memcpy(tabs, PTQ1_ENC5, 243); memcpy(tabs + 243, PTQ1_ENC4, 81);
      TABS_VA = nvp_vram(4096); copy_to_gpu(TABS_VA, tabs, 336); }
    printf("[load] pinned host buffers %d x %llu MB = %llu MB; VRAM ring %llu MB\n", NB, (unsigned long long)(CH >> 20), (unsigned long long)(NB * CH >> 20), (unsigned long long)(RING >> 20));

    // GPU repack throughput VRAM -> VRAM (no PCIe): 64 MB of the first matrix's raw blocks
    {
        u64 n = (64ull << 20) / PTQ1_BLOCK_BYTES, bytes = n * PTQ1_BLOCK_BYTES;
        if (bytes > PC_[0].bytes) { n = PC_[0].bytes / PTQ1_BLOCK_BYTES; bytes = n * PTQ1_BLOCK_BYTES; }
        bytes &= ~15ull; n = bytes / PTQ1_BLOCK_BYTES; bytes = n * PTQ1_BLOCK_BYTES;
        u64 raw = RING_VA + RING_MOD, out = RING_VA;
        u8 *tmp = malloc((bytes + 15) & ~15ull); memcpy(tmp, G + G_data + PC_[0].off, bytes); copy_to_gpu(raw, tmp, (bytes + 15) & ~15ull);
        // check: CPU repack of the same blocks vs GPU
        u8 *cpu = malloc(bytes); ptq1_repack_par(tmp, cpu, n);
        params_t p = {0}; P_u64(&p, raw); P_u64(&p, out); P_u64(&p, TABS_VA); P_u64(&p, n);
        launch_at(0, "k_ptq1_repack", (u32)((n + 255) / 256), 256, &p); run_now(0);
        u8 *back = malloc(bytes + 16);
        for (u64 o = 0; o < bytes; o += STG_SIZE) {
            u64 c = bytes - o < STG_SIZE ? bytes - o : STG_SIZE;
            params_t q = {0}; P_u64(&q, out + o); P_u64(&q, STG_VA); P_u64(&q, (c + 15) / 16); launch_at(0, "k_copy", 128, 256, &q); run_now(0);
            memcpy(back + o, STG, c);
        }
        printf("[load] k_ptq1_repack check on %llu blocks: %s\n", (unsigned long long)n, memcmp(back, cpu, bytes) ? "MISMATCH vs the CPU repack" : "identical to the CPU repack");
        double t0 = now_s(); int reps = 10;
        for (int r = 0; r < reps; r++) { launch_at(0, "k_ptq1_repack", (u32)((n + 255) / 256), 256, &p); run_now(0); }
        double dt = (now_s() - t0) / reps;
        printf("[load] k_ptq1_repack VRAM -> VRAM: %.2f ms per 64 MB = %.1f GB/s (the whole model would take %.1f s)\n", ms(dt), bytes / 1e9 / dt, TOTAL / (bytes / dt));
        free(tmp); free(cpu); free(back);
    }
    printf("[load] page cache: 27B matrices %.1f%% resident before the first path\n", resident_pct()); fflush(stdout);
    char buf[256]; snprintf(buf, sizeof buf, "%s", paths);
    for (char *tok = strtok(buf, ","); tok; tok = strtok(NULL, ",")) run_path(tok);

    const char *pf = getenv("PRESSURE_FILE");
    if (pf && *pf) {
        int fd = open(pf, O_RDONLY); if (fd < 0) DIE("open %s", pf);
        u8 *b = malloc(16u << 20); u64 tot = 0; ssize_t k; double t0 = now_s();
        while ((k = read(fd, b, 16u << 20)) > 0) tot += k;
        close(fd); free(b);
        printf("[load] PRESSURE: read %s (%.2f GB, %.1f s, %.0f MB/s) through the page cache, as a 9B session would; MemAvailable %.1f GB, Cached %.1f GB; 27B matrices now %.1f%% resident\n",
               pf, tot / 1e9, now_s() - t0, tot / 1e6 / (now_s() - t0), meminfo_kb("MemAvailable") / 1048576.0, meminfo_kb("Cached") / 1048576.0, resident_pct());
        fflush(stdout);
        const char *pp = getenv("PRESSURE_PATHS") ? getenv("PRESSURE_PATHS") : "C,A4";
        snprintf(buf, sizeof buf, "%s", pp);
        for (char *tok = strtok(buf, ","); tok; tok = strtok(NULL, ",")) { char nm[16]; snprintf(nm, sizeof nm, "%s", tok); run_path(nm); }
    }
    return 0;
}
