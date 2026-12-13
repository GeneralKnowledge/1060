// lv_bench.h - long-verify mode and the B0 cost-curve benchmark for the NCM-to-LLM text bridge
// (plan: /mnt/project-files/ncm-bridge/plan.md v3.2, step B0). Opt-in with BONSAI_LV=1; without it
// nothing here is allocated, built or reachable, and the engine's default paths are unchanged.
//
// A verify pass of k drafts runs k + 1 columns (the last accepted token plus the drafts) through the
// batched prefill pass (prefill_build.h, up to 16 columns per pass, chained for more), then the head
// GEMM over every column and a per-column argmax. Columns use the 16-column GEMM for every width
// (pf_ctx_t.g16), so a column's result does not depend on how many columns its pass has: a replay of
// the first a + 1 columns rebuilds exactly the state the verify pass had after column a.
// No new GPU kernels: k_amax_cols writes st->bestc[c], so it gets a fake State pointer whose bestc
// array lands on lv_best (any number of columns).
//
// DeltaNet rollback is measured two ways:
//   save-and-replay: save the recurrent state before the pass (T_save), on a rejection after a accepted
//     drafts restore it (T_restore) and replay a + 1 columns (T_replay(a + 1)).
//   ring (one state slot per column, as the engine's 5-slot MTP ring): rollback is free, but every
//     column writes a full state; proxy cost = (k + 1) x T_save (a full-state copy reads and writes;
//     an in-kernel write only writes, so the true cost is between half and all of this). The largest
//     ring that fits is reported from free VRAM / slot size.
//
// Protocol (after "SEQ n - prompt" and a "GEN G m" whose emitted tokens are the reference):
//   LVB reps k1,k2,... ref0,ref1,...
// The state after the prompt's first n - 1 positions comes from the checkpoint at n - 1 that SEQ asks
// for. Prints "[lvb] ..." lines and ends with "LVB done". Afterwards the caches are forgotten (as RESET).
#ifndef LV_BENCH_H
#define LV_BENCH_H
static int LV;                         // BONSAI_LV=1
#define LV_MAXC 48                     // most columns of one verify pass (k <= 47)
static u64 lv_logits, lv_best, lv_zero, lv_h, lv_ck, lv_ck2;
static u64 lv_slot_bytes;
// head segments: LVH[o][t] = pass of t columns + head (argmax into lv_best[16 o + c]) + advance t
// replay segments: LVR[t] = pass of t columns + advance t
static seg_t LVH[3][17], LVR[17];
static int LVH_ok[3][17];

static void lv_alloc(void) {   // before the KV cache is sized (it takes the VRAM that is left)
    if (!LV) return;
    if (PF != 16) DIE("BONSAI_LV needs BONSAI_PREFILL=16 (the batched pass), got %u", PF);
    if (OUT.type == PTQ1_TYPE) DIE("BONSAI_LV: the PTQ1_0 head is not wired (9B Q2_0 only for now)");
    lv_logits = zalloc((u64)16 * V * 4 + 16);
    lv_best = zalloc(LV_MAXC * 8 + 64); lv_zero = zalloc(LV_MAXC * 8 + 64);
    lv_h = hpf ? hpf : zalloc((u64)16 * D * 4);
    lv_slot_bytes = (u64)NREC * (3ull * CC * 4 + (u64)NVH * 128 * 128 * 4);
    lv_ck = zalloc(lv_slot_bytes); lv_ck2 = zalloc(lv_slot_bytes);
    printf("[lvb] long-verify buffers: logits %.1f MB, 2 state copies of %.1f MB\n", 16.0 * V * 4 / 1e6, lv_slot_bytes / 1e6);
}

static void lv_head(const pf_ctx_t *c, u32 t, u32 off) {   // head GEMM over t columns -> argmax into lv_best[off + col]
    kcopy(lv_zero, lv_best + (u64)off * 8, 16 * 8);
    pf_gemm(c, t, &OUT, lv_logits, 0);
    params_t p = {0}; P_u64(&p, lv_logits); P_u32(&p, V); P_u64(&p, lv_best + (u64)off * 8 - offsetof(struct State, bestc));
    LA("k_amax_cols", 64, t, 256, 0, &p);
}
// Verify-pass profile (BONSAI_SV_PROFILE=1 with BONSAI_LV=1; Track A, 2026-12-12): the PROF command also times the
// verify passes of 2 / 5 / 9 / 16 columns (k = 1 / 4 / 8 / 15 drafts, 16-column GEMM as B0 measured) and, built only
// while profiling, the same pass of 2 / 5 columns with the narrow 8-column GEMM (g16 0: k_q2g8, no 16-wide tile), so
// the ~29 ms fixed cost of a narrow verify pass can be split per kernel and the padded-tile share read off. Timing
// only: the narrow segments are never used for a result. Without profiling nothing here changes.
static void lv_rec_hook(const char *k) { sv_rec(k); }   // prefill-builder launches go into the profile list in order
static void lv_emit_verify(pf_ctx_t *c, u32 t, u32 off, seg_t *s, const char *prof_lbl) {
    params_t p;
    int prof = prof_lbl && sv_n >= 0, r0 = sv_n;
    void (*hook)(const char *) = pf_launch_hook;
    if (prof) pf_launch_hook = lv_rec_hook;
    c->hout = lv_h;
    *s = seg_begin();
    pf_emit_pass(c, t);
    lv_head(c, t, off);
    p = (params_t){0}; P_u64(&p, st_va); P_u32(&p, t); LA("k_pf_advance", 1, 1, 32, 0, &p);
    seg_end(s);
    if (prof) { pf_launch_hook = hook; pr_mark(prof_lbl, *s, r0); }
}
static seg_t LVN[9];   // profile only: narrow-GEMM verify passes
// BONSAI_LV_NARROW=1 (Track A verify test, 2026-12-12; needs the TEST cubin q2width_test.cubin): LVQ[t] = the LVH[0][t]
// verify pass with the narrow 4 / 6 / 8-column GEMM tiles (pf_ctx_t.narrow) for t <= 8. Same per-column arithmetic, so
// the argmax ids must equal LVH's bit for bit; LVB times both and counts the columns that agree.
static int LV_NARROW; static seg_t LVQ[9];
static void lv_build(void) {   // called inside build_segments (PB.n past the default segments)
    if (!LV) return;
    pf_ctx_t c = PC; c.g16 = 1; c.r4 = 0;
    params_t p;
    // which shapes B0 uses: first chunk any width, then 16-column chunks; replays any width
    for (u32 o = 0; o < 3; o++)
        for (u32 t = 1; t <= 16; t++) {
            if (o > 0 && t != 16 && t != 1 && t != 2) continue;
            const char *lbl = o ? 0 : t == 2 ? "lv verify 2 cols g16" : t == 5 ? "lv verify 5 cols g16" :
                              t == 9 ? "lv verify 9 cols g16" : t == 16 ? "lv verify 16 cols g16" : 0;
            lv_emit_verify(&c, t, 16 * o, &LVH[o][t], lbl);
            LVH_ok[o][t] = 1;
        }
    if (sv_n >= 0) {   // narrow-GEMM shapes, profile only
        pf_ctx_t cn = PC; cn.g16 = 0; cn.r4 = 0;
        lv_emit_verify(&cn, 2, 0, &LVN[2], "lv verify 2 cols g8");
        lv_emit_verify(&cn, 5, 0, &LVN[5], "lv verify 5 cols g8");
    }
    if (LV_NARROW) {
        pf_ctx_t cq = PC; cq.g16 = 1; cq.r4 = 0; cq.narrow = 1;
        for (u32 t = 1; t <= 8; t++)
            lv_emit_verify(&cq, t, 0, &LVQ[t], t == 2 ? "lv verify 2 cols narrow" : t == 4 ? "lv verify 4 cols narrow" : t == 5 ? "lv verify 5 cols narrow" : 0);
        printf("[lvb] narrow-tile verify segments built (1-8 columns)\n");
    }
    c.hout = 0;
    for (u32 t = 1; t <= 16; t++) {
        LVR[t] = seg_begin();
        pf_emit_pass(&c, t);
        p = (params_t){0}; P_u64(&p, st_va); P_u32(&p, t); LA("k_pf_advance", 1, 1, 32, 0, &p);
        seg_end(&LVR[t]);
    }
    printf("[lvb] long-verify segments built (16-column GEMM for every width)\n");
}

// submit a verify pass of n columns (chunks of 16, head over all) or a replay of n columns
static int lv_submit(u32 n, int head) {
    if (!n || n > LV_MAXC) return 0;
    u32 done = 0, o = 0;
    while (done < n) {
        u32 t = n - done > 16 ? 16 : n - done;
        if (head) { if (o > 2 || !LVH_ok[o][t]) return 0; sub(LVH[o][t]); }
        else sub(LVR[t]);
        done += t; o++;
    }
    sem_submit_wait(head ? "lv verify" : "lv replay");
    return 1;
}
static u32 lv_n0;   // base: state after positions [0, n0), column 0 = position n0
static void lv_set(u32 pos) {   // State header at pos (prompt array = seq), recurrent state as in slot `ring`
    write_state(MAXCTX - 2 < lv_n0 + LV_MAXC + 16 ? MAXCTX - 2 : lv_n0 + LV_MAXC + 16, pos, lv_n0);
    PB.n = 0;
}
static void lv_restore(void) { ck_xfer(lv_ck, ring, 0); }
static u32 lv_read_best(u64 *b, u32 n) {   // argmax ids of columns 0..n-1
    static u64 raw[LV_MAXC + 8];
    PB.n = 0; gpu_read(raw, lv_best, ((u64)n * 8 + 15) & ~15ull);
    for (u32 i = 0; i < n; i++) b[i] = 0xffffffffu - (u32)(raw[i] & 0xffffffffu);
    return n;
}
static int lv_cmp(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
static double lv_med(double *v, int n) { qsort(v, n, sizeof *v, lv_cmp); return n & 1 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]); }

// top-2 gap of column c of the last head chunk (for near-tie classification of a mismatch)
static void lv_gap(u32 col_in_chunk, u32 ref, double *gap, double *ref_gap) {
    static float *v; if (!v) v = malloc((size_t)V * 4 + 16);
    PB.n = 0; gpu_read(v, lv_logits + (u64)col_in_chunk * V * 4, ((u64)V * 4 + 15) & ~15ull);
    float b1 = -1e30f, b2 = -1e30f;
    for (u32 i = 0; i < V; i++) { if (v[i] > b1) { b2 = b1; b1 = v[i]; } else if (v[i] > b2) b2 = v[i]; }
    *gap = b1 - b2; *ref_gap = ref < V ? b1 - v[ref] : -1;
}

static void cmd_lvb(char *args) {
    if (!LV) { printf("ERR LVB needs BONSAI_LV=1\nLVB done\n"); fflush(stdout); return; }
    char *s = args; int reps = (int)strtol(s, &s, 10); if (reps < 1) reps = 1; if (reps > 50) reps = 50;
    u32 ks[32], ref[256];
    u32 nk = parse_list(&s, ks, 32); if (nk > 32) nk = 32;
    u32 nr = parse_list(&s, ref, 256); if (nr > 256) nr = 256;
    if (!np_req) { printf("ERR LVB: no SEQ yet\nLVB done\n"); fflush(stdout); return; }
    lv_n0 = np_req - 1;
    int bi = -1; for (int i = 0; i < NCK; i++) if (CK[i].used && CK[i].n == lv_n0) bi = i;
    if (bi < 0) { printf("ERR LVB: no checkpoint at %u (run SEQ + GEN first)\nLVB done\n", lv_n0); fflush(stdout); return; }
    u32 kmax = 0; for (u32 i = 0; i < nk; i++) if (ks[i] > kmax) kmax = ks[i];
    if (kmax + 1 > LV_MAXC) { printf("ERR LVB: k %u too large (max %d)\nLVB done\n", kmax, LV_MAXC - 1); fflush(stdout); return; }
    if (nr < kmax + 6) { printf("ERR LVB: %u reference tokens, need %u\nLVB done\n", nr, kmax + 6); fflush(stdout); return; }
    if (lv_n0 + 1 + nr + 2 > MAXCTX) { printf("ERR LVB: context\nLVB done\n"); fflush(stdout); return; }
    for (u32 i = 0; i < nr; i++) seq[lv_n0 + 1 + i] = ref[i];
    PEND = 0; ring = IP ? lv_n0 & (NCS - 1) : 0;
    ck_xfer(CK[bi].va, ring, 0); ck_xfer(lv_ck, ring, 1);   // own copy of the base state
    double smi_u = smi_used_mib(), smi_t = smi_total_mib();
    double free_mb = smi_u >= 0 && smi_t > 0 ? smi_t - smi_u : -1;
    printf("[lvb] base pos %u, %u reference tokens, reps %d; state slot %.1f MiB, free VRAM %.0f MiB -> ring of up to %d slots fits now\n",
           lv_n0, nr, reps, lv_slot_bytes / 1048576.0, free_mb, free_mb > 0 ? (int)(free_mb * 1048576.0 / lv_slot_bytes) : -1);
    // T_save / T_restore (full recurrent state, all layers)
    { double ts[50], tr[50];
      for (int r = 0; r < reps; r++) {
          double t0 = now_s(); ck_xfer(lv_ck2, ring, 1); double t1 = now_s(); ck_xfer(lv_ck, ring, 0); double t2 = now_s();
          ts[r] = (t1 - t0) * 1e3; tr[r] = (t2 - t1) * 1e3;
      }
      printf("[lvb] state save_ms %.3f restore_ms %.3f (median of %d)\n", lv_med(ts, reps), lv_med(tr, reps), reps); }
    u64 best[LV_MAXC];
    for (u32 ki = 0; ki < nk; ki++) {
        u32 k = ks[ki], n = k + 1;
        double tv[50];
        u32 match = 0;
        for (int r = 0; r < reps; r++) {
            lv_restore(); lv_set(lv_n0);
            double t0 = now_s();
            if (!lv_submit(n, 1)) { printf("ERR LVB: no segments for %u columns\n", n); break; }
            tv[r] = (now_s() - t0) * 1e3;
            if (r == 0) {
                lv_read_best(best, n);
                match = 0; while (match < n && best[match] == seq[lv_n0 + 1 + match]) match++;
                if (match < n) {
                    u32 cc = match, last0 = n > 16 ? ((n - 1) / 16) * 16 : 0;
                    double g = -1, rg = -1; if (cc >= last0) lv_gap(cc - last0, seq[lv_n0 + 1 + cc], &g, &rg);
                    printf("[lvb] k %u: verify argmax differs from the reference at column %u (got %llu, ref %u; top-2 gap %.4f, ref behind best by %.4f%s)\n",
                           k, cc, (unsigned long long)best[cc], seq[lv_n0 + 1 + cc], g, rg, g < 0 ? ", gap not read: earlier chunk" : "");
                }
            }
        }
        printf("[lvb] VERIFY k %u cols %u verify_ms %.3f match %u/%u\n", k, n, lv_med(tv, reps), match, n);
        if (LV_NARROW && n <= 8) {   // the same pass with the narrow tiles: time, ids vs the g16 pass (must be equal), vs the reference
            u64 bq[LV_MAXC]; double tq[50]; u32 same = 0, qmatch = 0;
            for (int r = 0; r < reps; r++) {
                lv_restore(); lv_set(lv_n0);
                double t0 = now_s(); sub(LVQ[n]); sem_submit_wait("lv verify narrow"); tq[r] = (now_s() - t0) * 1e3;
                if (r == 0) {
                    lv_read_best(bq, n);
                    for (u32 i = 0; i < n; i++) same += bq[i] == best[i];
                    while (qmatch < n && bq[qmatch] == seq[lv_n0 + 1 + qmatch]) qmatch++;
                }
            }
            printf("[lvb] NARROW k %u cols %u verify_ms %.3f g16_ms %.3f same_as_g16 %u/%u match %u/%u\n", k, n, lv_med(tq, reps), lv_med(tv, reps), same, n, qmatch, n);
        }
        // rollback after a accepted drafts: restore + replay a + 1 columns; positions first, k/4, k/2, 3k/4, last
        u32 as[5] = {0, k / 4, k / 2, (3 * k) / 4, k - 1}; u32 na = 0, uniq[5];
        for (int i = 0; i < 5; i++) { int dup = 0; for (u32 j = 0; j < na; j++) if (uniq[j] == as[i]) dup = 1; if (!dup && as[i] < k) uniq[na++] = as[i]; }
        for (u32 ai = 0; ai < na; ai++) {
            u32 a = uniq[ai];
            double tr[50], tp[50]; int ok = -1;
            for (int r = 0; r < reps; r++) {
                lv_set(lv_n0);
                double t0 = now_s(); lv_restore(); double t1 = now_s();
                lv_submit(a + 1, 0); double t2 = now_s();
                tr[r] = (t1 - t0) * 1e3; tp[r] = (t2 - t1) * 1e3;
                if (r == 0) {   // check: a 4-column verify from the rolled-back state must continue the reference
                    lv_set(lv_n0 + a + 1);
                    lv_submit(4, 1); lv_read_best(best, 4);
                    ok = 0; while (ok < 4 && best[ok] == seq[lv_n0 + a + 2 + ok]) ok++;
                }
            }
            printf("[lvb] ROLLBACK k %u accepted %u restore_ms %.3f replay_ms %.3f replay_cols %u check %d/4\n", k, a, lv_med(tr, reps), lv_med(tp, reps), a + 1, ok);
        }
        fflush(stdout);
    }
    // forget the caches (the passes above wrote KV and state that no request owns)
    live_n = 0; for (int i = 0; i < NCK; i++) CK[i].used = 0; np_req = 0;
    printf("LVB done\n"); fflush(stdout);
}
#endif
