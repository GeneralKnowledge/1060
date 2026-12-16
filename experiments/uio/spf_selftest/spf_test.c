// spf_test.c - CPU self-test of shared prefill (BONSAI_AGENT_SPF, experiments/uio/SHARED_PREFILL.md).
// Builds the REAL bonsai_serve.c + multi_agent.h with the GPU layer stubbed (nvp_shim.h; run.sh rewrites the
// nvp.h include), then drives the agent protocol (ASEQ / AGEN / ASTOP / ASPF / AFOLLOW) and simulates prefill
// progress (PF-token passes, never across a save point, as ma_needs_pf allows; then one token per pass).
// Checks the planner: who follows whom and at which position, snapshots taken at exactly that position, prompt
// tokens computed, counters, fallback, and that SPF off keeps FOLLOW's old behaviour. No ids: exactness of the
// prefix path itself is the laptop's job (spf_bench.py).
#define main bonsai_serve_main
#include "serve_shimmed.c"
#undef main

static int FAILS;
#define CHECK(c, ...) do { if (!(c)) { FAILS++; printf("  FAIL: "); printf(__VA_ARGS__); printf("\n"); } else { printf("  ok: "); printf(__VA_ARGS__); printf("\n"); } } while (0)

static u64 computed[MA_MAX], took_at[MA_MAX];
static void setup(int na, int paged) {
    static int once; char *z;
    if (!once) {
        once = 1;
        STG = malloc(STG_SIZE); hst = calloc(1, sizeof *hst + 64); QP.cap = 1u << 30;
        L = 4; NREC = 0; KV = 1; HD = 8; PF = 16; CC = 0; NVH = 0;
        z = getenv("SPF_DEBUG"); (void)z;
    }
    NA = na; MA_PAGED = paged; MA_FOLLOW = 1; MA_SPF = 0; MA_SPF_MIN = 64;
    NPX = 4; PX_CTX = 8192;
    spf_points = spf_follows = spf_took = spf_saved = spf_late = spf_fallback = 0;
    if (!PX) PX = calloc(8, sizeof(pfx_t));
    for (int i = 0; i < 8; i++) { free(PX[i].toks); free(PX[i].blocks); memset(&PX[i], 0, sizeof PX[i]); PX[i].toks = calloc(PX_CTX + 16, 4); }
    if (paged) {
        MAXB = 8192 / 32; NBLK = 16 * MAXB; BLK_BYTES = 16;
        free(bfree); free(bref); bfree = calloc(NBLK, 4); bref = calloc(NBLK, 2); nfree = 0;
        for (u32 b = NBLK; b-- > 0;) bfree[nfree++] = b;
    }
    for (int a = 0; a < MA_MAX; a++) {
        agent_t *A = &AG[a]; free(A->toks); free(A->bt); free(A->bth);
        memset(A, 0, sizeof *A);
        A->ctx = 8192; A->toks = calloc(A->ctx + 16, 4); A->follow = -1;
        if (paged) { A->bt = calloc(MAXB, 4); A->bth = calloc(MAXB, 4); }
        computed[a] = 0; took_at[a] = 0;
    }
}
static char cmdbuf[1 << 20];
static void cmd(const char *fmt, ...) { va_list ap; va_start(ap, fmt); vsnprintf(cmdbuf, sizeof cmdbuf, fmt, ap); va_end(ap); ma_command(cmdbuf); }
static void sseq(int a, const u32 *t, u32 n, u32 k) {
    char *p = cmdbuf; p += sprintf(p, "ASEQ %d %u ", a, n);
    for (u32 i = 0; i < n; i++) p += sprintf(p, i ? ",%u" : "%u", t[i]);
    if (k) sprintf(p, " K %u", k);
    ma_command(cmdbuf);
}
// one simulated main-loop iteration: every generating agent advances one prefill pass or one token
static int GEN = 4;
static void step(void) {
    if (MA_PAGED) ma_admit();   // as the engine's main loop: waiting requests get their blocks when some are free
    for (int a = 0; a < NA; a++) {
        agent_t *A = &AG[a];
        if (A->state != 2) continue;
        if (ma_needs_pf(A)) {
            if (A->save_at > A->pos && A->save_at < A->pos + PF) { FAILS++; printf("  FAIL: agent %d prefill pass across save point %u\n", a, A->save_at); }
            A->pos += PF; computed[a] += PF;
        } else {
            if (A->pos < A->np) computed[a]++;
            A->pos++;
        }
        ma_reached(A);
        if (A->pos >= A->np + GEN) ma_finish(A, a, "length");
    }
}
static void run_all(void) { for (int i = 0; i < 100000; i++) { int any = 0; for (int a = 0; a < NA; a++) if (AG[a].state == 2 || AG[a].state == 5 || AG[a].state == 4) any = 1; if (!any) return; step(); } FAILS++; printf("  FAIL: did not finish\n"); }
static u64 total(void) { u64 s = 0; for (int a = 0; a < NA; a++) s += computed[a]; return s; }

static u32 PT[MA_MAX][8192], TN[MA_MAX];
static void mk(int a, int nseg, ...) {   // prompt = concatenated segments (id base, length)
    va_list ap; va_start(ap, nseg); TN[a] = 0;
    for (int s = 0; s < nseg; s++) { u32 base = va_arg(ap, u32), n = va_arg(ap, u32); for (u32 i = 0; i < n; i++) PT[a][TN[a]++] = base + (i * 7919u) % 100000u; }
    va_end(ap);
}
static void start_all(int na, u32 khint) {
    for (int a = 0; a < na; a++) sseq(a, PT[a], TN[a], khint);
    for (int a = 0; a < na; a++) cmd("AGEN %d %d -", a, GEN);
}
static void counters(void) { ma_command("ASPF"); }

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    const u32 S = 100, Dn = 2000, Qn = 50;
    for (int paged = 0; paged <= 1; paged++) {
        u32 g = paged ? 32 : 16;
        printf("== %s K/V\n", paged ? "paged" : "contiguous");
        // W1 flat: system S + shared document D + private question
        for (int mode = 0; mode < 3; mode++) {   // 0 independent (AFOLLOW 0), 1 FOLLOW + server hint at |S|, 2 + SPF
            setup(16, paged);
            for (int a = 0; a < 16; a++) mk(a, 3, 1000000u, S, 2000000u, Dn, 3000000u + 1000u * a, Qn);
            MA_FOLLOW = mode >= 1; MA_SPF = mode == 2;
            start_all(16, mode >= 1 ? S / g * g : 0);
            run_all();
            printf("  W1 mode %d: prompt tokens computed %llu\n", mode, (unsigned long long)total());
            u64 c = (S + Dn) / g * g;   // shared fork point
            if (mode == 0) CHECK(total() == 16ull * (S + Dn + Qn), "W1 independent computes every prompt (%llu)", (unsigned long long)total());
            if (mode == 1) CHECK(total() == 16ull * (S + Dn + Qn) - 15ull * (S / g * g), "W1 FOLLOW + hint shares only the system prompt (%llu)", (unsigned long long)total());
            if (mode == 2) {
                CHECK(total() == 16ull * (S + Dn + Qn) - 15ull * c, "W1 SPF computes the shared %llu tokens once (%llu)", (unsigned long long)c, (unsigned long long)total());
                CHECK(spf_points == 1 && spf_follows == 15 && spf_took == 15 && spf_fallback == 0 && spf_saved == 15 * c, "W1 SPF counters points 1, follows %llu took %llu saved %llu fallback %llu",
                      (unsigned long long)spf_follows, (unsigned long long)spf_took, (unsigned long long)spf_saved, (unsigned long long)spf_fallback);
                counters();
            }
        }
        // W2 nested: 4 groups x 4 agents, S + D_g + Q_i
        setup(16, paged); MA_SPF = 1;
        for (int a = 0; a < 16; a++) mk(a, 3, 1000000u, S, 2000000u + 100000u * (a / 4), Dn, 3000000u + 1000u * a, Qn);
        start_all(16, S / g * g);
        int nested_ok = 1;
        for (int a = 0; a < 16; a++) {
            agent_t *A = &AG[a];
            int lead = a % 4 == 0;
            if (a == 0) { if (A->state != 2) nested_ok = 0; }
            else if (lead) { if (A->state != 5 || A->fwait != S / g * g) nested_ok = 0; }
            else if (A->state != 5 || A->follow != a / 4 * 4 || A->fwait != (S + Dn) / g * g) nested_ok = 0;
            printf("    agent %2d state %d follows %2d at %u, save points", a, A->state, A->follow, A->fwait);
            for (u32 i = 0; i < A->nsv; i++) printf(" %u%s", A->sv[i], A->sva[i] ? "a" : "k");
            printf("\n");
        }
        CHECK(nested_ok, "W2 plan: group leaders follow agent 0 at |S|, members follow their group leader at |S D|");
        run_all();
        u64 s0 = S / g * g, c = (S + Dn) / g * g;
        u64 expect = 16ull * (S + Dn + Qn) - 3ull * s0 - 12ull * c;
        CHECK(total() == expect, "W2 nested: computed %llu (expected %llu; independent %llu)", (unsigned long long)total(), (unsigned long long)expect, 16ull * (S + Dn + Qn));
        counters();
        // W3 staggered: agent 1 arrives mid-prefill (shares), agent 2 after agent 0 passed the point (late)
        setup(3, paged); MA_SPF = 1;
        for (int a = 0; a < 3; a++) mk(a, 2, 2000000u, Dn, 3000000u + 1000u * a, Qn);
        sseq(0, PT[0], TN[0], 0); cmd("AGEN 0 %d -", GEN);
        for (int i = 0; i < 40; i++) step();   // agent 0 at 640
        sseq(1, PT[1], TN[1], 0); cmd("AGEN 1 %d -", GEN);
        CHECK(AG[1].state == 5 && AG[1].fwait == Dn / g * g, "W3 mid-prefill arrival follows at %u (state %d, fwait %u)", Dn / g * g, AG[1].state, AG[1].fwait);
        for (int i = 0; i < 200 && AG[0].pos <= Dn; i++) step();
        ma_command("PCLEAR");   // else agent 2 simply starts from the saved entry (ASEQ prefix reuse)
        sseq(2, PT[2], TN[2], 0); cmd("AGEN 2 %d -", GEN);
        CHECK(AG[2].state == 2 && spf_late == 1, "W3 arrival after the point computes itself, counted late (state %d, late %llu)", AG[2].state, (unsigned long long)spf_late);
        run_all();
        counters();
        // W4 no overlap
        setup(8, paged); MA_SPF = 1;
        for (int a = 0; a < 8; a++) mk(a, 1, 5000000u + 100000u * a, 600);
        start_all(8, 0);
        int none = 1; for (int a = 0; a < 8; a++) if (AG[a].state != 2) none = 0;
        CHECK(none && spf_points == 0, "W4 no overlap: nobody waits, no save points");
        run_all();
        CHECK(total() == 8ull * 600, "W4 computes every prompt (%llu)", (unsigned long long)total());
        // fallback: the leader stops inside the shared part; followers compute it themselves
        setup(4, paged); MA_SPF = 1;
        for (int a = 0; a < 4; a++) mk(a, 2, 2000000u, Dn, 3000000u + 1000u * a, Qn);
        start_all(4, 0);
        for (int i = 0; i < 10; i++) step();
        for (int a = 0; a < 4; a++) printf("    agent %d state %d follows %d at %u spf %d\n", a, AG[a].state, AG[a].follow, AG[a].fwait, AG[a].fspf);
        cmd("ASTOP 0");
        int st = 1; for (int a = 1; a < 4; a++) if (AG[a].state != 2 || AG[a].pos != 0) st = 0;
        CHECK(st && spf_fallback == 3, "leader stopped: 3 followers compute from 0 themselves (fallback %llu)", (unsigned long long)spf_fallback);
        run_all();
        // follower stopped: the leader skips the automatic save nobody waits for
        setup(2, paged); MA_SPF = 1;
        for (int a = 0; a < 2; a++) mk(a, 2, 2000000u, Dn, 3000000u + 1000u * a, Qn);
        start_all(2, 0);
        cmd("ASTOP 1");
        run_all();
        int used = 0; for (int i = 0; i < NPX; i++) used += PX[i].used != 0;
        CHECK(used == 0, "follower stopped: no orphan prefix entry saved (%d entries)", used);
        // SPF off keeps FOLLOW's behaviour: K hint, one point, followers at K
        setup(4, paged);
        for (int a = 0; a < 4; a++) mk(a, 2, 2000000u, Dn, 3000000u + 1000u * a, Qn);
        start_all(4, 640);
        int off = 1; for (int a = 1; a < 4; a++) if (AG[a].state != 5 || AG[a].fwait != 640 || AG[a].fspf) off = 0;
        CHECK(off && AG[0].nsv == 1 && !AG[0].sva[0] && spf_points == 0, "SPF off: followers wait at the K hint 640, leader has only that point");
        run_all();
        CHECK(total() == 4ull * (Dn + Qn) - 3ull * 640, "SPF off: computed %llu", (unsigned long long)total());
        if (paged) {   // run_uio3 / run_recycle failure: followers' block reservations reclaim the entry being handed out
            setup(16, paged);
            NBLK = 2400; nfree = 0; for (u32 b = NBLK; b-- > 0;) bfree[nfree++] = b;   // ~11 of 16 requests fit
            for (int a = 0; a < 16; a++) mk(a, 2, 2000000u, 768, 3000000u + 10000u * a, 6000);
            start_all(16, 768);
            run_all();
            int bad = 0; for (int a = 1; a < 16; a++) if (computed[a] != TN[a] && computed[a] != TN[a] - 768) bad++;
            CHECK(!bad, "pool pressure: every follower computed its prompt or prompt - 768 (took the whole prefix or none)");
            printf("  pool pressure: %u blocks, followers that took the prefix: %d\n", NBLK, (int)((16ull * 6768 - total()) / 768));
        }
        if (paged) {
            u32 held = 0; for (u32 b = 0; b < NBLK; b++) held += bref[b] != 0;
            printf("  paged: %u blocks still referenced after all runs (idle agents' cached conversations + prefix entries)\n", held);
        }
    }
    printf("RESULT: %s (%d failures, %llu stub launches)\n", FAILS ? "FAIL" : "PASS", FAILS, (unsigned long long)STUB_LAUNCHES);
    return FAILS != 0;
}
