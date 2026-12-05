// prof.h - per-kernel GPU timeline of one decode token for bonsai_pascal (stage 1 of the
// GPU-first pipeline programme, hetero/README.md). Self-contained: bonsai_pascal.c only records
// each launch's kernel name and weight bytes (PROF_NOTE) and calls prof_run() when BONSAI_PROFILE
// is set, so it rebases over changes to the per-token pushbuffer.
//
// How: the token pushbuffer is already one segment per launch (lb[i]..lb[i+1]), each ending in
// WAIT_FOR_IDLE. prof_run submits those segments one GPFIFO entry at a time with a 16-byte host
// semaphore release between them; a 16-byte release (RELEASE_SIZE 16BYTE, RELEASE_WFI on) waits
// for idle and writes the GPU's ns timer next to the payload. ts[j+1]-ts[j] is launch j's
// wall time on the GPU: front-end fetch + QMD + cache invalidates + the kernel + the drain.
//
// Also measured, so the overhead can be split from the kernels:
//   token_us_plain   the same token from the normal single-entry pushbuffer (host clock, median)
//   floor            k_finalize (1 CTA, 32 threads, ~nothing to do) launched `launches` times:
//                    with timestamps (per-launch GPU floor) and without (host clock)
// The floor runs last because each k_finalize advances st->pos; the process exits afterwards.
//
// BONSAI_PROFILE=out.json  BONSAI_PROFILE_TOKENS=8 (profiled tokens, medians over them)
#pragma once
#include <stdio.h>

#define PROF_MAX 2048
static const char *prof_name[PROF_MAX];
static u64 prof_bytes[PROF_MAX];
static int prof_layer[PROF_MAX];
static int prof_cur_layer = -1;
#define PROF_NOTE(idx, name) do { prof_name[idx] = (name); prof_layer[idx] = prof_cur_layer; } while (0)

// 16-byte semaphore release: payload at va, 64-bit GPU timestamp (ns) at va+8. Waits for idle.
static void prof_ts_release(pb_t *b, u64 va, u32 val) {
    pb_mthd(b, 0, C06F_SEMAPHOREA, 4); pb_push(b, (u32)(va >> 32)); pb_push(b, (u32)va); pb_push(b, val);
    pb_push(b, 0x2u);   // OPERATION_RELEASE, RELEASE_WFI_EN, RELEASE_SIZE_16BYTE
}

static int prof_cmp_d(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
static double prof_median(double *v, int n) { qsort(v, n, sizeof(double), prof_cmp_d); return n ? (n & 1 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2])) : 0; }

// pb/lb/launches: the token pushbuffer. sem_start/sem_len: the per-token completion releases
// (token i's is segment i). first_tok: index of the first unused completion segment.
// n_avail: how many token slots are left (profiled tokens + 1 for the plain timing).
static int prof_run(const char *out_path, pb_t *pb, const u32 *lb, int launches, u32 sem_start, u32 sem_len,
                    u32 *seq_base, u32 first_tok, u32 n_avail, double model_bytes, volatile u32 *sem) {
    int K = getenv("BONSAI_PROFILE_TOKENS") ? atoi(getenv("BONSAI_PROFILE_TOKENS")) : 8;
    int P = 8;   // plain tokens timed for the reference
    if (K < 1) K = 1;
    if ((u32)(K + P) > n_avail) { K = (int)n_avail / 2; P = (int)n_avail - K; }
    if (K < 1 || P < 1) DIE("profile: need n_gen >= 4 more tokens than the warm-up");
    if (launches + 2 > PROF_MAX) DIE("profile: too many launches");
    volatile u64 *ts = nvp_sys(((u64)(launches + 2) * 16 + 4095) & ~4095ull);
    u64 ts_va = (u64)(uintptr_t)ts;
    // timestamp segments after everything else in the pushbuffer
    u32 ts_start = pb->n;
    for (int j = 0; j <= launches; j++) prof_ts_release(pb, ts_va + 16ull * j, 0x7000u + j);
    u32 ts_len = (pb->n - ts_start) / (launches + 1);
    wmb();
    u32 tok = first_tok, done = *seq_base;
    #define TOKEN_DONE() do { nvp_submit(pb, sem_start + tok * sem_len, sem_start + (tok + 1) * sem_len); tok++; } while (0)

    // 1) plain tokens, one at a time, host clock (the engine's normal path, minus pipelining across tokens)
    double plain[64]; int np_ = P < 64 ? P : 64;
    for (int t = 0; t < np_; t++) {
        double t0 = now_s();
        nvp_submit(pb, lb[0], lb[launches]); TOKEN_DONE();
        nvp_wait(sem, ++done, 10.0, "profile plain");
        plain[t] = (now_s() - t0) * 1e6;
    }
    double plain_us = prof_median(plain, np_);

    // 2) profiled tokens
    double *dur = calloc((size_t)K * launches, sizeof(double));
    double *tot = calloc(K, sizeof(double));
    u64 ts_min_step = ~0ull;
    for (int t = 0; t < K; t++) {
        for (int j = 0; j <= launches; j++) ts[2 * j] = 0;
        wmb();
        nvp_submit(pb, ts_start, ts_start + ts_len);
        for (int j = 0; j < launches; j++) {
            nvp_submit(pb, lb[j], lb[j + 1]);
            nvp_submit(pb, ts_start + (j + 1) * ts_len, ts_start + (j + 2) * ts_len);
        }
        TOKEN_DONE();
        nvp_wait(sem, ++done, 10.0, "profile token");
        for (int j = 0; j < launches; j++) {
            if ((u32)ts[2 * j] != 0x7000u + (u32)j || (u32)ts[2 * j + 2] != 0x7000u + (u32)j + 1) DIE("profile: timestamp %d not written", j);
            u64 d = ts[2 * j + 3] - ts[2 * j + 1];
            if (d && d < ts_min_step) ts_min_step = d;
            dur[(size_t)j * K + t] = d / 1e3;
        }
        tot[t] = (ts[2 * launches + 1] - ts[1]) / 1e3;
    }

    // 3) launch floor: k_finalize (the last launch) `launches` times, with and without timestamps
    int fin = launches - 1;
    double *fl = calloc(launches, sizeof(double));
    for (int j = 0; j <= launches; j++) ts[2 * j] = 0;
    wmb();
    nvp_submit(pb, ts_start, ts_start + ts_len);
    for (int j = 0; j < launches; j++) { nvp_submit(pb, lb[fin], lb[fin + 1]); nvp_submit(pb, ts_start + (j + 1) * ts_len, ts_start + (j + 2) * ts_len); }
    TOKEN_DONE(); nvp_wait(sem, ++done, 10.0, "profile floor");
    for (int j = 0; j < launches; j++) fl[j] = (ts[2 * j + 3] - ts[2 * j + 1]) / 1e3;
    double floor_ts_us = prof_median(fl, launches);
    double t0 = now_s();
    for (int j = 0; j < launches; j++) nvp_submit(pb, lb[fin], lb[fin + 1]);
    TOKEN_DONE(); nvp_wait(sem, ++done, 10.0, "profile floor plain");
    double floor_plain_us = (now_s() - t0) * 1e6 / launches;
    *seq_base = done;

    // ---- report
    FILE *f = fopen(out_path, "w"); if (!f) DIE("open %s", out_path);
    double sum_med = 0, *tmp = malloc(sizeof(double) * (K > launches ? K : launches));
    double kmed[PROF_MAX];
    for (int j = 0; j < launches; j++) { memcpy(tmp, dur + (size_t)j * K, K * sizeof(double)); kmed[j] = prof_median(tmp, K); sum_med += kmed[j]; }
    memcpy(tmp, tot, K * sizeof(double)); double tot_med = prof_median(tmp, K);
    fprintf(f, "{\n \"schema\": \"hetero.kernel_profile/1\", \"engine\": \"bonsai_pascal\", \"launches\": %d, \"profiled_tokens\": %d,\n", launches, K);
    fprintf(f, " \"token_us_plain\": %.1f, \"token_us_profiled\": %.1f, \"sum_kernel_us\": %.1f,\n", plain_us, tot_med, sum_med);
    fprintf(f, " \"floor_us_per_launch_ts\": %.2f, \"floor_us_per_launch_plain\": %.2f, \"timer_min_step_ns\": %llu,\n",
            floor_ts_us, floor_plain_us, (unsigned long long)ts_min_step);
    fprintf(f, " \"model_weight_bytes\": %.0f,\n \"per_launch\": [\n", model_bytes);
    for (int j = 0; j < launches; j++)
        fprintf(f, "  {\"i\": %d, \"layer\": %d, \"kernel\": \"%s\", \"bytes\": %llu, \"us\": %.2f}%s\n", j, prof_layer[j],
                prof_name[j] ? prof_name[j] : "?", (unsigned long long)prof_bytes[j], kmed[j], j + 1 < launches ? "," : "");
    fprintf(f, " ],\n \"by_kernel\": {\n");
    // aggregate by name (first-seen order)
    int seen = 0; const char *names[64]; double kus[64], kb[64]; int kn[64];
    for (int j = 0; j < launches; j++) {
        int s = 0; while (s < seen && strcmp(names[s], prof_name[j] ? prof_name[j] : "?")) s++;
        if (s == seen) { if (seen == 64) continue; names[seen] = prof_name[j] ? prof_name[j] : "?"; kus[seen] = kb[seen] = 0; kn[seen] = 0; seen++; }
        kus[s] += kmed[j]; kb[s] += prof_bytes[j]; kn[s]++;
    }
    printf("[profile] token %.1f us plain, %.1f us profiled, kernels sum %.1f us; floor %.2f us/launch (%.2f with timestamps), %d launches\n",
           plain_us, tot_med, sum_med, floor_plain_us, floor_ts_us, launches);
    printf("[profile] %-16s %6s %10s %7s %9s %8s\n", "kernel", "count", "us/token", "share", "GB/s", "us/each");
    for (int s = 0; s < seen; s++) {
        double gbs = kb[s] > 0 ? kb[s] / (kus[s] * 1e-6) / 1e9 : 0;
        fprintf(f, "  \"%s\": {\"count\": %d, \"us\": %.1f, \"share\": %.4f, \"weight_gbs\": %.1f}%s\n", names[s], kn[s], kus[s],
                kus[s] / sum_med, gbs, s + 1 < seen ? "," : "");
        printf("[profile] %-16s %6d %10.1f %6.1f%% %9.1f %8.2f\n", names[s], kn[s], kus[s], 100 * kus[s] / sum_med, gbs, kus[s] / kn[s]);
    }
    fprintf(f, " }\n}\n");
    fclose(f);
    printf("[profile] floor x launches = %.0f us (%.1f%% of the plain token); wrote %s\n", floor_plain_us * launches,
           100 * floor_plain_us * launches / plain_us, out_path);
    #undef TOKEN_DONE
    return 0;
}

// ---------------------------------------------------------------------------
// BONSAI_PB_VARIANT: patch the built token pushbuffer / QMDs to measure what the per-launch
// synchronisation costs (audit of nvp_launch). Comma list of:
//   nowfi        replace each launch's compute WAIT_FOR_IDLE with NO_OPERATION (same size, so the
//                segment offsets stay valid); the token-end semaphore release still waits for idle
//   noconstinv   clear INVALIDATE_SHADER_CONSTANT_CACHE (qmd[5] bit 31) on every token QMD
//   nodatainv    clear INVALIDATE_SHADER_DATA_CACHE (qmd[5] bit 29) on every token QMD
// The QMDs and their cbuf0 are written once and never change while tokens run, which is why the
// constant-cache invalidate may be redundant in steady state; the data-cache one guards L1 reads
// of data the previous kernel wrote. Correctness is checked by comparing generated token ids with
// an unpatched run (hetero/stage1/run_audit.sh). Fine-grained: BONSAI_PB_NOWFI_KERNELS=k_prep,...
// drops the wait only after launches of those kernels.
#define PROF_C1C0_NO_OPERATION 0x100
static void prof_patch_variant(pb_t *pb, const u32 *lb, int launches, qpool_t *qp) {
    // unset = noconstinv (validated 2026-12-05: +0.6%, same ids, layers OK); set but empty = no patch
    const char *v = getenv("BONSAI_PB_VARIANT"); if (!v) v = "noconstinv"; if (!*v) return;
    const char *only = getenv("BONSAI_PB_NOWFI_KERNELS");
    int nowfi = strstr(v, "nowfi") != NULL, nci = strstr(v, "noconstinv") != NULL, ndi = strstr(v, "nodatainv") != NULL;
    int n_wfi = 0, n_qmd = 0;
    const u32 wfi = HDR(1, C1C0_WAIT_FOR_IDLE, 1), pcas = HDR(1, C1C0_SEND_PCAS_A, 1);
    for (int j = 0; j < launches; j++) {
        for (u32 d = lb[j]; d + 1 < lb[j + 1]; d++) {
            if (nowfi && pb->p[d] == wfi && pb->p[d + 1] == 0) {
                int skip = 0;
                if (only) { const char *nm = prof_name[j] ? prof_name[j] : ""; skip = !strstr(only, nm); }
                if (!skip) { pb->p[d] = HDR(1, PROF_C1C0_NO_OPERATION, 1); n_wfi++; }
                d++;
            } else if ((nci || ndi) && pb->p[d] == pcas) {
                u64 qva = (u64)pb->p[d + 1] << 8;
                if (qva < qp->va || qva >= qp->va + qp->cap) DIE("variant: QMD va outside the pool");
                u32 *qmd = (u32 *)(qp->mem + (qva - qp->va));
                if (nci) qmd[5] &= ~0x80000000u;
                if (ndi) qmd[5] &= ~0x20000000u;
                n_qmd++; d++;
            }
        }
    }
    wmb();
    printf("[bonsai] pushbuffer variant '%s'%s%s: %d waits removed, %d QMDs patched\n", v, only ? " only after " : "", only ? only : "", n_wfi, n_qmd);
}

// Same constant-cache default for a pushbuffer range without launch offsets (the T-column / MTP pass):
// walks the method headers (all incrementing, HDR()) and clears INVALIDATE_SHADER_CONSTANT_CACHE on each
// QMD sent with SEND_PCAS_A. BONSAI_PB_VARIANT unset = on, set to anything without "noconstinv" = off.
static void prof_patch_range(pb_t *pb, u32 start, u32 end, qpool_t *qp) {
    const char *v = getenv("BONSAI_PB_VARIANT"); if (!v) v = "noconstinv";
    if (!strstr(v, "noconstinv")) return;
    int n_qmd = 0;
    for (u32 d = start; d < end;) {
        u32 h = pb->p[d], n = (h >> 16) & 0x1fff;
        if ((h >> 29) != 1) DIE("patch_range: unexpected header 0x%08x at %u", h, d);
        if (((h >> 13) & 7) == 1 && (h & 0x1fff) == (C1C0_SEND_PCAS_A >> 2) && n >= 1) {
            u64 qva = (u64)pb->p[d + 1] << 8;
            if (qva < qp->va || qva >= qp->va + qp->cap) DIE("patch_range: QMD va outside the pool");
            ((u32 *)(qp->mem + (qva - qp->va)))[5] &= ~0x80000000u;
            n_qmd++;
        }
        d += 1 + n;
    }
    wmb();
    printf("[bonsai] pass pushbuffer: constant-cache invalidate dropped on %d QMDs\n", n_qmd);
}
