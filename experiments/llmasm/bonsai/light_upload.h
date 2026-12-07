// light_upload.h - host-RAM-light model upload, shared by bonsai_pascal.c and bonsai_serve.c (include after
// gguf_min.h). While a tensor is uploaded, the next PREFETCH bytes of the GGUF are asked for ahead
// (MADV_WILLNEED: large sequential reads from the HDD while the CPU repacks), and each chunk's pages are
// dropped from the process once they are on the GPU (MADV_DONTNEED: clean file pages, a later read simply
// refaults them, so the output cannot change). 2026-12-06: 27B host RSS 5.78 -> 0.29 GB; ported to the 9B
// (Q2_0 / Q8_0 / fp32 uploads) at the user's request. BONSAI_LIGHT_UPLOAD=0 restores plain mmap reads,
// BONSAI_PREFETCH_MB sets the window (default 64).
#pragma once
#include <sys/mman.h>
static int LIGHT = 1; static double UP_T_CPU __attribute__((unused)), UP_T_GPU __attribute__((unused));
static u64 PREFETCH = 64u << 20;
static void light_init(void) {
    if (getenv("BONSAI_LIGHT_UPLOAD")) LIGHT = atoi(getenv("BONSAI_LIGHT_UPLOAD")) != 0;
    if (getenv("BONSAI_PREFETCH_MB")) PREFETCH = strtoull(getenv("BONSAI_PREFETCH_MB"), NULL, 10) << 20;
}
static void gg_advise(const u8 *p, u64 n, int adv) {
    if (!LIGHT || !n) return;
    uintptr_t pg = 4096, a = (uintptr_t)p, b = a + n;
    if (adv == MADV_DONTNEED) { a = (a + pg - 1) & ~(pg - 1); b &= ~(pg - 1); }   // only whole pages inside the range
    else { a &= ~(pg - 1); b = (b + pg - 1) & ~(pg - 1); }
    uintptr_t g0 = (uintptr_t)G, g1 = g0 + G_size; if (a < g0) a = g0; if (b > g1) b = g1;
    if (b > a) madvise((void *)a, b - a, adv);
}
static long rss_kb(void) {   // VmRSS of this process
    FILE *f = fopen("/proc/self/status", "r"); char l[256]; long v = -1;
    if (f) { while (fgets(l, sizeof l, f)) if (!strncmp(l, "VmRSS:", 6)) { v = atol(l + 6); break; } fclose(f); }
    return v;
}
