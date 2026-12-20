// nnue_pascal.c - batched NNUE evaluation on the GTX 1060 through the Bonsai engine's no-CUDA driver
// layer (nvp.h, experiments/llmasm/pascal on the engine branch). Nothing here re-implements the driver:
// bring-up, memory, module loading and launches are nvp.h's; this file only adds the NNUE workload.
//
//   gcc -O2 -Wall -Wno-unused-function -I$LLMASM/pascal -o nnue_pascal nnue_pascal.c
//   NVP_WAIT_US=0 ./nnue_pascal weights.gnue inputs.bin expected.bin nnue_kernels.cubin [batch ...]
//
// Prints one JSON object: correctness over every position (vs expected.bin = Stockfish's own
// outputs), dispatch overhead (empty kernel round trip), read bandwidth, and per batch size the
// median time of (a) resident: inputs already in VRAM, launch + wait; (b) end_to_end: host writes the
// batch through BAR1 (h2d), launch + wait, host copies the outputs out of system memory (d2h), each
// timed separately. kernel_us_est = resident minus the empty-kernel round trip. Every call in the
// sweep is checked against expected.bin (mismatches per batch size).
#ifndef NVP_HEADER
#define NVP_HEADER "nvp.h"
#endif
#include NVP_HEADER
#include <x86intrin.h>
#define NNUE_HOST
#include "nnue_body.h"
#include "nnue_io.h"
#ifndef NVP_QMD_SLOT
#define NVP_QMD_SLOT 768u   /* nvp.h (Pascal): 256 B QMD + 512 B cbuf0; nvt.h (Turing) defines its own */
#endif

static module_t M; static qpool_t QP; static pb_t PB; static u32 *PBMEM;
static volatile u32 *SEM; static u64 SEM_VA; static u32 SEQ; static u32 PIPE_START;

static void run_now(double timeout) {
    pb_sem_release(&PB, SEM_VA, ++SEQ);
    nvp_submit(&PB, 0, PB.n);
    nvp_wait(SEM, SEQ, timeout, "nnue");
    PB.n = 0;
    if (QP.used + NVP_QMD_SLOT > QP.cap) QP.used = 0;   // every launch takes a fresh QMD/cbuf0 slot until the pool wraps
}

static int cmp_d(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
static double median(double *v, int n) { qsort(v, n, sizeof *v, cmp_d); return v[n / 2]; }

// Readback from GPU-visible memory. glibc memcpy switches to `rep movsb` above ~4 KiB, which on uncached
// system memory turns into byte-sized bus reads (~100 ns/byte: the 1060 run's d2h cliff from batch 512 to
// 2048). Explicit 16-byte loads avoid it; for write-combined BAR1 VRAM, SSE4.1 streaming loads
// (movntdqa) read whole 64-byte lines. Both copy n bytes (n a multiple of 16; buffers 16-aligned).
#include <immintrin.h>
__attribute__((target("sse4.1")))
static void copy_vec16(void *dst, const volatile void *src, size_t n) {
    __m128i *d = dst; const __m128i *sp = (const __m128i *)src;
    // the empty asm keeps gcc from turning this loop back into a memcpy call (-O3 loop idiom recognition)
    for (size_t i = 0; i < n / 16; i++) { _mm_storeu_si128(d + i, _mm_load_si128(sp + i)); __asm__ volatile("" ::: "memory"); }
}
__attribute__((target("sse4.1")))
static void copy_stream16(void *dst, const volatile void *src, size_t n) {
    __m128i *d = dst; __m128i *sp = (__m128i *)src;
    _mm_mfence();
    for (size_t i = 0; i + 4 <= n / 16; i += 4) {
        __m128i a = _mm_stream_load_si128(sp + i), b = _mm_stream_load_si128(sp + i + 1);
        __m128i c = _mm_stream_load_si128(sp + i + 2), e = _mm_stream_load_si128(sp + i + 3);
        _mm_storeu_si128(d + i, a); _mm_storeu_si128(d + i + 1, b); _mm_storeu_si128(d + i + 2, c); _mm_storeu_si128(d + i + 3, e);
    }
    for (size_t i = (n / 16) & ~(size_t)3; i < n / 16; i++) _mm_storeu_si128(d + i, _mm_stream_load_si128(sp + i));
}

int main(int argc, char **argv) {
    if (argc < 5) { fprintf(stderr, "usage: %s weights.gnue inputs.bin expected.bin nnue_kernels.cubin [batch ...]\n", argv[0]); return 2; }
    gnue_t g; gnue_load(&g, argv[1]);
    int n_pos, n_exp; int *in = read_i32(argv[2], NNUE_REC, &n_pos); int *exp = read_i32(argv[3], 2, &n_exp);
    if (n_pos != n_exp) DIE("inputs %d != expected %d", n_pos, n_exp);
    int batches[32], nb = 0;
    for (int i = 5; i < argc && nb < 32; i++) batches[nb++] = atoi(argv[i]);
    if (!nb) { int d[] = {1, 8, 32, 128, 512, 2048, 8192, 32768}; for (int i = 0; i < 8; i++) batches[nb++] = d[i]; }
    int max_b = 4096; for (int i = 0; i < nb; i++) if (batches[i] > max_b) max_b = batches[i];

    g_verbose = 0;
    nvp_init(0);
    mod_load(&M, argv[4], nvp_vram_mapped);
    u64 lmem = nvp_vram(NVP_LMEM_BYTES);
    PBMEM = nvp_vram_mapped(2u << 20); pb_init(&PB, PBMEM, (u64)(uintptr_t)PBMEM, (2u << 20) / 4);
    QP.mem = nvp_vram_mapped(4u << 20); QP.va = (u64)(uintptr_t)QP.mem; QP.cap = 4u << 20; QP.used = 0;
    SEM = nvp_sys(4096); SEM_VA = (u64)(uintptr_t)SEM; *SEM = 0;
    nvp_compute_init(&PB, lmem, NVP_LMEM_BYTES, M.code_va);
    run_now(5.0);
    kern_t *ke = mod_get(&M, "k_nnue_eval"), *k0 = mod_get(&M, "k_empty"), *kr = mod_get(&M, "k_read");

    // weights: BAR1-mapped VRAM written directly by the CPU (6.5 MB, one time)
    nvp_vram_tag("nnue weights");
    u8 *wv = nvp_vram_mapped((g.blob_size + 4095) & ~4095ull);
    double t0 = now_s(); memcpy(wv, g.blob, g.blob_size); wmb(); double t_up = now_s() - t0;
    u64 wva = (u64)(uintptr_t)wv, A[9];
    for (int i = 0; i < 9; i++) A[i] = wva + g.off[i];

    // packed rows (NNUE_PACKED=<file.gpk>): k_nnue_eval_pk reads ft (and PSQT if packed) from the GPK1
    // blob in VRAM through descriptors that also live in VRAM; every other array comes from weights.gnue
    const char *pk_path = getenv("NNUE_PACKED");
    kern_t *kp = 0; u64 PT_VA[2] = {0, 0}; gpk_t pk = {0};
    if (pk_path && *pk_path) {
        gpk_load(&pk, pk_path);
        nvp_vram_tag("nnue packed rows");
        u8 *pv = nvp_vram_mapped((pk.size + 4095) & ~4095ull);
        memcpy(pv, pk.blob, pk.size);
        nnue_ptab pt[2];
        gpk_tables(&pk, (u64)(uintptr_t)pv, pt, (int)g.nf);
        nnue_ptab *dv = nvp_vram_mapped(4096);
        memcpy(dv, pt, sizeof(nnue_ptab) * pk.ntab); wmb();
        PT_VA[0] = (u64)(uintptr_t)dv; PT_VA[1] = pk.ntab > 1 ? PT_VA[0] + sizeof(nnue_ptab) : 0;
        kp = mod_get(&M, "k_nnue_eval_pk");
    }

    // inputs: BAR1 VRAM (the host writes them); outputs: system memory (the host reads them)
    u64 in_bytes = (u64)max_b * NNUE_REC * 4, all_bytes = (u64)n_pos * NNUE_REC * 4;
    u8 *inv = nvp_vram_mapped(((all_bytes > in_bytes ? all_bytes : in_bytes) + 4095) & ~4095ull);
    int *outs = nvp_sys((((u64)(n_pos > max_b ? n_pos : max_b) * 8) + 4095) & ~4095ull);
    // double-buffered stream (overlap): two input slots in VRAM, two output slots in system memory
    u8 *pin[2]; int *pout[2];
    for (int k = 0; k < 2; k++) { pin[k] = nvp_vram_mapped((in_bytes + 4095) & ~4095ull);
                                  pout[k] = nvp_sys((((u64)max_b * 8) + 4095) & ~4095ull); }
    int *outv = nvp_vram_mapped((((u64)max_b * 8) + 4095) & ~4095ull);   // outputs in VRAM, read through BAR1
    u64 in_va = (u64)(uintptr_t)inv, out_va = (u64)(uintptr_t)outs, outv_va = (u64)(uintptr_t)outv;

    #define LAUNCH(nposv, inva, outva) do { params_t p = {0}; \
        if (kp) { P_u64(&p, PT_VA[0]); P_u64(&p, PT_VA[1]); for (int i_ = 1; i_ < 9; i_++) P_u64(&p, A[i_]); } \
        else for (int i_ = 0; i_ < 9; i_++) P_u64(&p, A[i_]); \
        P_u64(&p, inva); P_u64(&p, outva); P_u32(&p, (u32)(nposv)); \
        nvp_launch(&PB, &QP, &M, kp ? kp : ke, (u32)(nposv), 1, NNUE_THREADS, 0, p.b, p.n); } while (0)

    // ---- correctness: every position, chunks of 4096 ----
    memcpy(inv, in, all_bytes); wmb();
    memset(outs, 0x7f, (u64)n_pos * 8);
    for (int s = 0; s < n_pos; s += 4096) {
        int c = n_pos - s < 4096 ? n_pos - s : 4096;
        LAUNCH(c, in_va + (u64)s * NNUE_REC * 4, out_va + (u64)s * 8);
        run_now(10.0);
    }
    int bad = 0;
    for (int i = 0; i < 2 * n_pos; i++) bad += outs[i] != exp[i];

    // ---- warm-up: ~1 s of full launches so clocks leave idle before anything is timed (the first
    //      1060 run timed batch 1 at 142 us vs 18 us for batch 8: clock ramp, not the kernel) ----
    { double w0 = now_s(); int c = n_pos < 4096 ? n_pos : 4096;
      while (now_s() - w0 < 1.0) { LAUNCH(c, in_va, out_va); run_now(10.0); } }

    // ---- dispatch overhead: empty kernel, launch + semaphore + wait ----
    double ts[400];
    for (int r = 0; r < 400; r++) {
        params_t p = {0}; P_u64(&p, 0);
        double a = now_s(); nvp_launch(&PB, &QP, &M, k0, 1, 1, 32, 0, p.b, p.n); run_now(5.0); ts[r] = now_s() - a;
    }
    double disp_us = median(ts + 50, 350) * 1e6;

    // ---- read bandwidth: 64 MiB of VRAM ----
    u64 rb = 64ull << 20; u64 rva = nvp_vram(rb); u32 *rout = nvp_sys(65536);
    for (int r = 0; r < 12; r++) {
        params_t p = {0}; P_u64(&p, rva); P_u64(&p, rb / 16); P_u64(&p, (u64)(uintptr_t)rout);
        double a = now_s(); nvp_launch(&PB, &QP, &M, kr, 1280, 1, 256, 0, p.b, p.n); run_now(5.0); ts[r] = now_s() - a;
    }
    double bw = rb / median(ts + 2, 10) / 1e9;

    printf("{\"engine\": \"no-CUDA nvp.h (Bonsai driver layer)\", \"positions\": %d, \"mismatches_vs_expected\": %d, "
           "\"weights_upload_s\": %.4f, \"dispatch_round_trip_us\": %.2f, \"read_bandwidth_gb_s\": %.1f, "
           "\"wait_us_env\": \"%s\", \"packed\": \"%s\", \"batches\": [", n_pos, bad, t_up, disp_us, bw,
           getenv("NVP_WAIT_US") ? getenv("NVP_WAIT_US") : "default 50", kp ? pk_path : "");

    // ---- batch sweep: every call's outputs are checked against expected (Gate A repeatability) ----
    int bad_batches = 0;
    for (int bi = 0; bi < nb; bi++) {
        int b = batches[bi];
        int reps = b <= 128 ? 300 : b <= 2048 ? 100 : 30;
        // input rows for this batch: cycle through the position set, starting at a batch-dependent offset
        int *host = malloc((size_t)b * NNUE_REC * 4), *want = malloc((size_t)b * 8), *got = malloc((size_t)b * 8 + 16);
        int off = (int)(((long long)bi * 7919) % n_pos);
        for (int i = 0; i < b; i++) {
            int src = (off + i) % n_pos;
            memcpy(host + (size_t)i * NNUE_REC, in + (size_t)src * NNUE_REC, NNUE_REC * 4);
            want[2 * i] = exp[2 * src]; want[2 * i + 1] = exp[2 * src + 1];
        }
        memcpy(inv, host, (size_t)b * NNUE_REC * 4); wmb();
        for (int r = 0; r < 20; r++) { LAUNCH(b, in_va, out_va); run_now(10.0); }   // per-batch warm-up
        double tr[300], te[300], th[300], tk[300], td[300], tm[300], tb[300], tbd[300];
        long long mism = 0, checked = 0;
        for (int r = 0; r < reps; r++) {
            memset(outs, 0x7f, (size_t)b * 8);
            double a = now_s(); LAUNCH(b, in_va, out_va); run_now(10.0); tr[r] = now_s() - a;
            for (int i = 0; i < 2 * b; i++) mism += outs[i] != want[i];
            checked += 2 * b;
        }
        // (1) outputs in system memory, read back with 16-byte loads (primary e2e)
        for (int r = 0; r < reps; r++) {
            memset(outs, 0x7f, (size_t)b * 8);
            double a = now_s();
            memcpy(inv, host, (size_t)b * NNUE_REC * 4); wmb();          // host -> device (BAR1 write)
            double k = now_s();
            LAUNCH(b, in_va, out_va); run_now(10.0);                      // launch + kernel + completion
            double d = now_s();
            copy_vec16(got, outs, ((size_t)b * 8 + 15) & ~(size_t)15);                         // device -> host (sysmem read)
            double e = now_s();
            te[r] = e - a; th[r] = k - a; tk[r] = d - k; td[r] = e - d;
            for (int i = 0; i < 2 * b; i++) mism += got[i] != want[i];
            checked += 2 * b;
        }
        // (2) same, but read back with glibc memcpy (the first 1060 run's method; kept for the record)
        for (int r = 0; r < reps; r++) {
            memset(outs, 0x7f, (size_t)b * 8);
            LAUNCH(b, in_va, out_va); run_now(10.0);
            double d = now_s(); memcpy(got, outs, (size_t)b * 8); tm[r] = now_s() - d;
            for (int i = 0; i < 2 * b; i++) mism += got[i] != want[i];
            checked += 2 * b;
        }
        // (3) outputs written to VRAM, read through BAR1 with streaming loads
        for (int r = 0; r < reps; r++) {
            memset(got, 0x7f, (size_t)b * 8);
            double a = now_s();
            memcpy(inv, host, (size_t)b * NNUE_REC * 4); wmb();
            LAUNCH(b, in_va, outv_va); run_now(10.0);
            double d = now_s();
            copy_stream16(got, outv, ((size_t)b * 8 + 15) & ~(size_t)15);
            double e = now_s();
            tb[r] = e - a; tbd[r] = e - d;
            for (int i = 0; i < 2 * b; i++) mism += got[i] != want[i];
            checked += 2 * b;
        }
        // (4) overlapped stream: chunk i's upload runs while the GPU computes chunk i-1; outputs of chunk
        //     i-2 are read before its slot is reused. Stream = max(16 batches, 65,536 positions).
        double tp = 0; int chunks = b >= 4096 ? (65536 + b - 1) / b : 16; if (chunks < 4) chunks = 4;
        // three different input sets cycled over two slots, so a stale output slot can never pass the check
        int *hv[3], *wv3[3];
        for (int v = 0; v < 3; v++) {
            hv[v] = malloc((size_t)b * NNUE_REC * 4); wv3[v] = malloc((size_t)b * 8);
            for (int i = 0; i < b; i++) {
                int src = (int)(((long long)off + (long long)(v + 1) * 104729 + i) % n_pos);
                memcpy(hv[v] + (size_t)i * NNUE_REC, in + (size_t)src * NNUE_REC, NNUE_REC * 4);
                wv3[v][2 * i] = exp[2 * src]; wv3[v][2 * i + 1] = exp[2 * src + 1];
            }
        }
        for (int rep = 0; rep < 3; rep++) {
            u32 seqs[2] = {0, 0};
            if (PB.n) DIE("pushbuffer not drained");
            double a = now_s();
            for (int i = 0; i < chunks + 2; i++) {
                const int k = i & 1;
                if (i >= 2) {                                        // drain chunk i-2 from slot k
                    nvp_wait(SEM, seqs[k], 10.0, "nnue pipe");
                    copy_vec16(got, pout[k], ((size_t)b * 8 + 15) & ~(size_t)15);
                    const int *w = wv3[(i - 2) % 3];
                    for (int j = 0; j < 2 * b; j++) mism += got[j] != w[j];
                    checked += 2 * b;
                }
                if (i < chunks) {
                    memcpy(pin[k], hv[i % 3], (size_t)b * NNUE_REC * 4); wmb();
                    LAUNCH(b, (u64)(uintptr_t)pin[k], (u64)(uintptr_t)pout[k]);
                    pb_sem_release(&PB, SEM_VA, ++SEQ); seqs[k] = SEQ;
                    nvp_submit(&PB, PIPE_START, PB.n); PIPE_START = PB.n;   // only the new commands
                    if (QP.used + NVP_QMD_SLOT > QP.cap) QP.used = 0;
                }
            }
            double el = now_s() - a;
            PB.n = 0; PIPE_START = 0;                                // all work drained: pushbuffer reusable
            if (rep == 0 || el < tp) tp = el;
        }
        double pipe_items = (double)chunks * b / tp;
        for (int v = 0; v < 3; v++) { free(hv[v]); free(wv3[v]); }
        bad_batches += mism != 0;
        double mr = median(tr, reps), me = median(te, reps), mh = median(th, reps), mk = median(tk, reps), md = median(td, reps);
        double mm = median(tm, reps), mb = median(tb, reps), mbd = median(tbd, reps);
        double kern = mr * 1e6 - disp_us; if (kern < 0) kern = 0;
        printf("%s{\"batch\": %d, \"reps\": %d, \"outputs_checked\": %lld, \"mismatches\": %lld, "
               "\"resident_us_per_call\": %.2f, \"resident_items_per_s\": %.0f, \"kernel_us_est\": %.2f, "
               "\"h2d_us\": %.2f, \"launch_wait_us\": %.2f, \"d2h_us\": %.2f, "
               "\"e2e_us_per_call\": %.2f, \"e2e_items_per_s\": %.0f, \"d2h_memcpy_us\": %.2f, "
               "\"bar1_d2h_us\": %.2f, \"bar1_e2e_us_per_call\": %.2f, \"bar1_e2e_items_per_s\": %.0f, "
               "\"overlap_chunks\": %d, \"overlap_e2e_items_per_s\": %.0f}",
               bi ? ", " : "", b, reps, checked, mism, mr * 1e6, b / mr, kern, mh * 1e6, mk * 1e6, md * 1e6,
               me * 1e6, b / me, mm * 1e6, mbd * 1e6, mb * 1e6, b / mb, chunks, pipe_items);
        fflush(stdout);
        free(host); free(want); free(got);
    }
    printf("], \"batches_with_mismatches\": %d}\n", bad_batches);
    return bad != 0 || bad_batches != 0;
}
