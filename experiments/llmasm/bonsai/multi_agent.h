// multi_agent.h - BONSAI_AGENTS=N (2..4): several independent conversations ("agents") on one copy of the
// weights, decoded in lockstep (thread "Run several 9B agents on one GPU", 2026-12-06). Opt-in; included by
// bonsai_serve.c, which hands over to ma_main() right after the trunk weights are uploaded.
//
// Why it is cheap: one-token decode is bound by reading the 2.6 GB of weights, not by the arithmetic. With
// k agents active, every mat-vec of a pass runs the k agents' tokens as k columns (the k_q2c{k}_* kernels
// MTP already uses), so the weights are read once for k tokens. What is per agent: a State, the conv /
// DeltaNet state (one slot in place, ~50 MB for 9B; BONSAI_AGENT_RING=5 = the server's 5-slot ring, ~250 MB) and an fp16 KV cache of its own length
// (BONSAI_AGENT_CTX, default 8192: ~34 MB per 1K positions); their kernels (fused conv + DeltaNet,
// attention) run once per agent, on that agent's column.
//
// Each agent's arithmetic is the server's one-token path (MTP off, T = 1) column for column, so an agent's
// ids should equal those of the same prompt run alone. Prompts: batched prefill passes of 16 per agent
// (BONSAI_PREFILL, its own segment per agent), the last < 17 prompt tokens go through the lockstep passes
// (one per pass, next to the other agents' decode columns).
//
// MTP is off in this mode: the mat-vec kernels go up to 4 columns, so N x (1 + drafts) columns would only
// fit 2 agents with 1 draft. Greedy agents take the GPU argmax; host-picked agents (AGEN ... S: sampling,
// JSON schema) get the server's candidate list (top 32 per 4096-row chunk of the full logits, merged; the
// head runs a second time, "set", only on passes that hold such an agent) and wait for the host's pick.
//
// Protocol (stdin/stdout, lines starting with '[' are logs), agent a in 0..N-1:
//   ASEQ a n t0,t1,... [K k]  new conversation for idle agent a -> "OK a reused ms": starts from the longest
//                             cached prefix of its tokens (reused = its length, 0 = cleared state); K k: save
//                             a snapshot at position k (rounded down to a prefill boundary) for later agents
//                             C c: also checkpoint the agent's own recurrent state at position c (rounded down
//                             likewise; typically the start of the assistant header): a next turn whose tokens
//                             share [0, c) but not the whole conversation (chat templates re-render the previous
//                             answer, e.g. without its thinking) restarts from there. Its K/V [0, c) stay in the
//                             agent's own cache, so the checkpoint is only the state (~50 MB for 9B). Reuse sources,
//                             longest first: "live" (the whole last conversation), "ckpt", "prefix", else "none".
//   PCLEAR                    drop the prefix cache
//   AGEN a max_new stop,ids|- [S]  start it: its prompt prefill runs now, then it joins the lockstep passes.
//                             S: the host picks each generated token (sampling, JSON schema):
//                             per generated token "A a C id:logit ..." (best 64 candidates, the first = argmax),
//                             then the agent waits for "APICK a id" (any id; "AALL a" resends every
//                             candidate, NB x 32). Passes wait up to BONSAI_AGENT_PICK_MS (100) for picks.
//   ASTOP a                   finish agent a after the current pass (also while it waits for a pick)
//   AGEN errors:              "A a ERR message"
//   per pass, per agent that produced a token: "A a T id"
//   when an agent finishes:   "A a DONE n_gen reason n_prompt prompt_ms decode_ms passes"
//                             (prompt_ms = start .. first token, as the server's DONE)
//   ASTAT                     -> "STAT passes active_passes[1..N] pass_ms_sum[1..N]" (lockstep passes by width)
//   QUIT
// Env: BONSAI_AGENT_CTX (8192), BONSAI_AGENT_RING (1 | 5), BONSAI_PREFIX_SLOTS (1) / BONSAI_PREFIX_CTX (4096),
// BONSAI_AGENT_CKPT (1: a turn-boundary checkpoint slot per agent, ~50 MB each; 0 off), BONSAI_AGENT_PICK_MS (100).
// serve.py --agents N drives this protocol (throughput mode of the HTTP server).
// Commands are read between passes, so agents can join and leave while others are generating.

#define MA_MAX 4
typedef struct {
    u64 st, cslots, sslots, kc[64], vc[64];
    u64 pva, ova;         // its State.prompt / State.out device arrays (ctx + 16 entries each)
    u32 nc, nsl;          // conv / DeltaNet state slots per layer this agent was allocated with (see MA_RING)
    u32 *info; u64 info_va;
    u32 ctx, ns;
    int state;            // 0 idle, 1 has a prompt (ASEQ), 2 generating, 3 waiting for the host's pick
    int pick;             // AGEN ... S: the host picks every generated token from the candidates
    float *cs;            // its candidates of the last pass, sorted (logit, id as float bits)
    u32 np, pos, max_new, ngen, nstop, stops[64], passes;
    u32 *toks;
    u32 save_at;          // ASEQ ... K k: snapshot the agent into the prefix cache when it reaches position k
    u32 ck_at, ck_n;      // ASEQ ... C c: turn-boundary checkpoint of its own recurrent state at position c (see ma_ck_save)
    u64 ck_cs, ck_ss;     // the checkpoint's conv / DeltaNet state (0: BONSAI_AGENT_CKPT=0 or ring 5)
    u32 live;             // after a finished turn: KV [0, live) and the state at `live` are valid for toks[0, live]
                          // (toks holds the prompt + the generated tokens), so a next turn that extends it continues
    double t0, t_first;
    seg_t pf;             // its batched prefill pass
} agent_t;
static agent_t AG[MA_MAX]; static int NA;
static seg_t S_MB[1 << MA_MAX];   // lockstep pass per non-empty subset of agents
static u64 bst_va;                // scratch State: head argmax per column
static u64 ma_passes_w[MA_MAX + 1]; static double ma_ms_w[MA_MAX + 1];
static seg_t S_HC[MA_MAX + 1];    // candidates for a pass of width w: head "set" into ma_logits + k_topk_partial
static u64 ma_logits; static float *ma_cand; static u64 ma_cand_va; static u32 ma_nc;   // ma_nc = NB * TOPK per column
static int MA_PICK_MS = 100;

// Recurrent state per agent (BONSAI_AGENT_RING): 1 (default) = one DeltaNet slot updated in place + 2 conv
// slots by position parity (k_cdelta_ip; nothing is rolled back without MTP), ~50 MB for 9B; 5 = the server's
// ring (k_cdelta_cols, NRING slots, ~250 MB), kept for A/B. The slot counts are stored per agent and every
// pass builder checks them against the kernel it emits, so a pass can never run on a smaller allocation.
static int MA_RING = 1;
static u32 ma_cslots_n(void) { return MA_RING == 1 ? 2 : NRING; }
static u32 ma_sslots_n(void) { return MA_RING == 1 ? 1 : NRING; }
static u64 ma_conv_bytes(void) { return (u64)NREC * ma_cslots_n() * 3 * CC * 4; }
static u64 ma_s_bytes(void) { return (u64)NREC * ma_sslots_n() * NVH * 128 * 128 * 4; }

// ---- shared prompt-prefix cache (BONSAI_PREFIX_SLOTS, default 1; BONSAI_PREFIX_CTX, default 4096 tokens) ----
// An entry is an immutable snapshot of one agent after exactly n prompt tokens: the K/V of positions [0, n)
// of every attention layer and the recurrent state (DeltaNet slot + both conv parity slots) at n. Agents
// never read an entry in place: ASEQ copies it into the agent's own KV and state, so nothing an agent does
// afterwards can change it (the DeltaNet state is rewritten every token, so it could not be shared by
// reference anyway). Identity: the engine key (model file size + hash of the GGUF metadata, which holds the
// tokenizer, + every setting that changes the numbers: KV precision, prefill width and kernel versions,
// state layout, rope) and the exact tokens. Only with the 1-slot state layout.
typedef struct { u64 kc[64], vc[64], cs, ss; u32 n, *toks; u64 used; char key[192]; } pfx_t;
static pfx_t *PX; static int NPX; static u32 PX_CTX; static u64 px_clock; static char MA_KEY[192];
static void gpu_copy(u64 src, u64 dst, u64 n) {   // scratch launch (after the pushbuffer is built: PB.n = 0 first)
    if (n % 16) DIE("gpu_copy: %llu bytes", (unsigned long long)n);
    params_t p = {0}; P_u64(&p, src); P_u64(&p, dst); P_u64(&p, n / 16); scratch_launch("k_copy", 128, 256, &p);
}
static void px_xfer(pfx_t *e, agent_t *A, u32 n, int save) {   // positions [0, n) of K/V + the recurrent state
    PB.n = 0;
    u64 kvb = (u64)n * KV * HD * 2;
    for (u32 i = 0; i < L - NREC; i++) {
        if (save) { gpu_copy(A->kc[i], e->kc[i], kvb); gpu_copy(A->vc[i], e->vc[i], kvb); }
        else { gpu_copy(e->kc[i], A->kc[i], kvb); gpu_copy(e->vc[i], A->vc[i], kvb); }
    }
    if (save) { gpu_copy(A->cslots, e->cs, ma_conv_bytes()); gpu_copy(A->sslots, e->ss, ma_s_bytes()); }
    else { gpu_copy(e->cs, A->cslots, ma_conv_bytes()); gpu_copy(e->ss, A->sslots, ma_s_bytes()); }
}
// longest stored prefix of toks[0, n) that leaves at least one token to process
static pfx_t *px_find(const u32 *toks, u32 n) {
    pfx_t *b = NULL;
    for (int i = 0; i < NPX; i++) {
        pfx_t *e = &PX[i];
        if (!e->used || e->n >= n || strcmp(e->key, MA_KEY) || memcmp(e->toks, toks, 4ull * e->n)) continue;
        if (!b || e->n > b->n) b = e;
    }
    return b;
}
static void px_save(agent_t *A, u32 n) {
    if (!NPX || n == 0 || n > PX_CTX) return;
    for (int i = 0; i < NPX; i++) if (PX[i].used && PX[i].n == n && !strcmp(PX[i].key, MA_KEY) && !memcmp(PX[i].toks, A->toks, 4ull * n)) { PX[i].used = ++px_clock; return; }
    int v = 0; for (int i = 1; i < NPX; i++) if (PX[i].used < PX[v].used) v = i;
    pfx_t *e = &PX[v];
    e->used = 0;   // invalid while it is rewritten
    px_xfer(e, A, n, 1);
    memcpy(e->toks, A->toks, 4ull * n); e->n = n; snprintf(e->key, sizeof e->key, "%s", MA_KEY); e->used = ++px_clock;
    printf("[agents] prefix of %u tokens saved (slot %d)\n", n, v);
}

// turn-boundary checkpoint: the state at position pos. Valid while the agent's K/V [0, ck_n) are untouched,
// i.e. until an ASEQ continues from anything but this checkpoint or the agent's own live conversation.
static void ma_ck_save(agent_t *A) {
    PB.n = 0;
    gpu_copy(A->cslots, A->ck_cs, ma_conv_bytes()); gpu_copy(A->sslots, A->ck_ss, ma_s_bytes());
    A->ck_n = A->pos; A->ck_at = 0;
}
static void ma_reached(agent_t *A) {   // between passes: KV [0, pos) and state at pos
    if (A->save_at && A->pos == A->save_at) px_save(A, A->pos);
    if (A->ck_at && A->pos == A->ck_at) ma_ck_save(A);
}

// one lockstep pass over the agents in `mask` (column j = j-th agent of the mask)
static void ma_emit_pass(u32 mask) {
    int ag[MA_MAX], k = 0;
    for (int a = 0; a < NA; a++) if (mask >> a & 1) ag[k++] = a;
    params_t p;
    for (int j = 0; j < k; j++) {   // embedding of each agent's input token into column j
        p = (params_t){0}; P_u64(&p, AG[ag[j]].st + offsetof(struct State, vtok)); P_u64(&p, E.qs); P_u64(&p, E.d);
        P_u64(&p, emb_inverse ? SIGNS_FOR(D) : 0); P_u64(&p, xT + (u64)j * D * 4); P_u32(&p, D); P_u32(&p, emb_inverse ? HB : 0);
        LA("k_embed_cols", 1, 1, 1024, 0, &p);
    }
    u32 ri = 0, ai = 0;
    for (u32 l = 0; l < L; l++) {
        layer_t *y = &Ly[l];
        prepc(xT, D, y->an, D, 0, k);
        gemvc("set", y->in, bigT, k);
        if (y->rec) {
            u32 R = CC + DIN;
            for (int j = 0; j < k; j++) {
                agent_t *A = &AG[ag[j]];
                int ip = MA_RING == 1;   // kernel needs: in place 2 conv + 1 S slots, ring NRING + NRING
                if (A->nc < (ip ? 2u : NRING) || A->nsl < (ip ? 1u : NRING)) DIE("agent pass: %u/%u state slots allocated, kernel needs %u/%u",
                                                                                A->nc, A->nsl, ip ? 2u : NRING, ip ? 1u : NRING);
                p = (params_t){0}; P_u64(&p, A->st); P_u64(&p, bigT + (u64)j * R * 4); P_u32(&p, R);
                P_u64(&p, A->cslots + (u64)ri * A->nc * 3 * CC * 4); P_u64(&p, y->conv_w); P_u32(&p, CC); P_u64(&p, hnT + (u64)j * D * 4);
                P_u64(&p, y->wb); P_u64(&p, y->wa); P_u64(&p, y->dt); P_u64(&p, y->a);
                P_u64(&p, A->sslots + (u64)ri * A->nsl * NVH * 128 * 128 * 4); P_u64(&p, y->nw); P_u64(&p, attT + (u64)j * DIN * 4);
                P_u32(&p, D); P_u32(&p, NKH); P_u32(&p, grouped); P_f32(&p, eps); P_u32(&p, 1);
                LA(ip ? "k_cdelta_ip" : "k_cdelta_cols", NVH, 1, 512, 0, &p);
            }
            prepc(attT, DIN, 0, DIN, 0, k);
            ri++;
        } else {
            for (int j = 0; j < k; j++) {
                agent_t *A = &AG[ag[j]];
                u64 qkv = bigT + (u64)j * QR * 4, q = qT + (u64)j * H * HD * 4;
                p = (params_t){0}; P_u64(&p, A->st); P_u64(&p, qkv); P_u32(&p, QR); P_u64(&p, y->qn); P_u64(&p, y->kn); P_u64(&p, q);
                P_u64(&p, A->kc[ai]); P_u64(&p, A->vc[ai]); P_u32(&p, H); P_u32(&p, KV); P_u32(&p, NROT); P_f32(&p, eps); P_f32(&p, theta);
                LA("k_qk_rope_cols_h", H + KV, 1, 256, 0, &p);
                p = (params_t){0}; P_u64(&p, A->st); P_u64(&p, q); P_u64(&p, A->kc[ai]); P_u64(&p, A->vc[ai]); P_u64(&p, pml); P_u64(&p, pacc);
                P_u32(&p, H); P_u32(&p, KV); P_u32(&p, 1); P_u32(&p, A->ns);
                LA("k_attn_fl16_h", KV, A->ns, 256, 0, &p);
                p = (params_t){0}; P_u64(&p, A->st); P_u64(&p, pml); P_u64(&p, pacc); P_u64(&p, qkv); P_u32(&p, QR);
                P_u64(&p, attT + (u64)j * H * HD * 4); P_u32(&p, H); P_u32(&p, A->ns);
                LA("k_attn_combine", H, 1, 256, 0, &p);
            }
            prepc(attT, H * HD, 0, H * HD, 0, k);
            ai++;
        }
        gemvc("add", y->out, xT, k);
        prepc(xT, D, y->pn, D, 0, k);
        gemvc("set", y->gu, bigT, k);
        prepc(bigT, 2 * F, 0, F, 1, k);
        gemvc("add", y->down, xT, k);
    }
    prepc(xT, D, out_norm, D, 0, k);
    gemvc("arg", OUT, bst_va, k);
    for (int j = 0; j < k; j++) {
        p = (params_t){0}; P_u64(&p, AG[ag[j]].st); P_u64(&p, bst_va); P_u32(&p, j); P_u64(&p, AG[ag[j]].info_va);
        LA("k_mb_accept", 1, 1, 32, 0, &p);
    }
}

static void ma_write_state(agent_t *A) {   // header + whole prompt; pos A->pos, ring 0
    memset(hst, 0, sizeof *hst); hst->prompt_va = A->pva; hst->out_va = A->ova;
    hst->n_prompt = A->np; hst->pos = A->pos; hst->ring = 0; hst->token = A->toks[A->pos];
    for (u32 c = 0; c < 4; c++) hst->vtok[c] = A->pos + c < A->np ? A->toks[A->pos + c] : 0;
    PB.n = 0;
    copy_to_gpu(A->st, hst, (sizeof *hst + 15) & ~15ull);
    u32 b = (A->np + 3) & ~3u;
    static u32 *buf; if (!buf) buf = malloc(4ull * (A->ctx + 16));   // all agents have the same context
    memcpy(buf, A->toks, 4ull * A->np); for (u32 i = A->np; i < b; i++) buf[i] = 0;
    copy_to_gpu(A->pva, buf, 4ull * b);
}

static void ma_seq(char *args) {
    char *s = args; int a = strtol(s, &s, 10); u32 n = strtoul(s, &s, 10);
    if (a < 0 || a >= NA) { printf("ERR agent %d: 0..%d\n", a, NA - 1); fflush(stdout); return; }
    agent_t *A = &AG[a];
    if (A->state >= 2) { printf("ERR agent %d is generating\n", a); fflush(stdout); return; }
    if (n < 1 || n + 2 > A->ctx) { printf("ERR context: %u tokens, agent max %u\n", n, A->ctx - 2); fflush(stdout); return; }
    static u32 *nt; if (!nt) nt = malloc(4ull * (A->ctx + 16));
    u32 got = parse_list(&s, nt, A->ctx);
    if (got != n) { printf("ERR got %u tokens, header says %u\n", got, n); fflush(stdout); return; }
    // the agent's own finished conversation: reusable if the new tokens extend everything it has processed
    u32 m = A->live > A->ck_n ? A->live : A->ck_n;
    u32 lcp = 0; while (lcp < m && lcp < n && A->toks[lcp] == nt[lcp]) lcp++;
    u32 live_ok = A->live && lcp >= A->live && n > A->live ? A->live : 0;
    u32 ck_ok = A->ck_n && lcp >= A->ck_n && n > A->ck_n ? A->ck_n : 0;
    memcpy(A->toks, nt, 4ull * n);
    A->save_at = 0; A->ck_at = 0;
    for (;;) {
        // snapshot / checkpoint points are rounded down to a prefill pass boundary (multiple of PF, so even): batched
        // prefill then stops exactly there and goes on after it, and the conv parity slot there is slot 0, where
        // the in-place prefill passes expect it
        while (*s == ' ') s++;
        if (*s != 'K' && *s != 'C') break;
        char w = *s; u32 v = strtoul(s + 1, &s, 10); if (v >= n) v = 0;
        v = PF ? v / PF * PF : v & ~1u;
        if (w == 'K') A->save_at = v; else if (A->ck_cs) A->ck_at = v;
    }
    A->np = n; A->pos = 0;
    double t0 = now_s();
    pfx_t *e = px_find(A->toks, n);
    u32 en = e ? e->n : 0;
    const char *how = "none";
    if (live_ok && live_ok >= ck_ok && live_ok >= en) { A->pos = live_ok; how = "live"; }   // nothing to copy: KV and state are in place
    else if (ck_ok && ck_ok >= en) {   // its K/V [0, ck_n) are in place; the state comes from the checkpoint
        PB.n = 0; gpu_copy(A->ck_cs, A->cslots, ma_conv_bytes()); gpu_copy(A->ck_ss, A->sslots, ma_s_bytes());
        A->pos = ck_ok; how = "ckpt";
    }
    else if (e) { px_xfer(e, A, e->n, 0); e->used = ++px_clock; A->pos = e->n; how = "prefix"; }
    else { PB.n = 0; zero_gpu(A->cslots, ma_conv_bytes()); zero_gpu(A->sslots, ma_s_bytes()); }
    // the checkpoint survives only if this turn keeps the agent's K/V [0, ck_n) as they were
    if (strcmp(how, "live") && strcmp(how, "ckpt")) A->ck_n = 0;
    if (A->ck_at && A->ck_at == A->ck_n) A->ck_at = 0;   // already there
    if (A->ck_at && A->ck_at <= A->pos) A->ck_at = 0;    // behind the reuse point: keep the old one
    A->live = 0;   // valid again when this turn finishes
    ma_write_state(A);
    A->state = 1;
    printf("OK %d %u %.1f %s\n", a, A->pos, (now_s() - t0) * 1e3, how); fflush(stdout);   // reused tokens, ms, from where
}

static void ma_finish(agent_t *A, int a, const char *reason) {
    double t1 = now_s(); if (!A->t_first) A->t_first = t1;
    printf("A %d DONE %u %s %u %.3f %.3f %u\n", a, A->ngen, reason, A->np, (A->t_first - A->t0) * 1e3, (t1 - A->t_first) * 1e3, A->passes);
    A->state = 0;
    // keep the conversation for a next turn: positions [0, pos) are processed, toks[pos] is the last emitted
    // token (not yet processed). A turn stopped inside its prompt (ASTOP) has nothing to continue.
    A->live = A->pos >= A->np ? A->pos : 0;
}

static void ma_gen(char *args) {
    char *s = args; int a = strtol(s, &s, 10);
    if (a < 0 || a >= NA) { printf("ERR agent %d\n", a); fflush(stdout); return; }
    agent_t *A = &AG[a];
    if (A->state != 1) { printf("A %d ERR %s\n", a, A->state ? "already generating" : "no ASEQ yet"); fflush(stdout); return; }
    A->max_new = strtoul(s, &s, 10); A->nstop = parse_list(&s, A->stops, 64); if (A->nstop > 64) A->nstop = 64;
    while (*s == ' ') s++;
    A->pick = *s == 'S';
    A->ngen = 0; A->passes = 0; A->t0 = now_s(); A->t_first = 0;
    A->state = 2;   // its prompt goes through the main loop: one batched prefill pass per iteration, between lockstep passes
    if (A->max_new == 0) ma_finish(A, a, "length");
    fflush(stdout);
}

// chunked prefill: an agent with at least PF + 1 prompt tokens left (and no snapshot point inside the next
// PF) gets one batched pass per main-loop iteration and sits out the lockstep passes meanwhile, so agents
// that are already generating keep going while a new prompt is processed
static int ma_needs_pf(const agent_t *A) {
    return PF && A->state == 2 && A->pos + PF + 1 <= A->np && !(A->save_at > A->pos && A->save_at < A->pos + PF)
        && !(A->ck_at > A->pos && A->ck_at < A->pos + PF);
}
// in-place state layout: prefill passes update conv slot 0, decode reads/writes the slot of the position's
// parity. At an odd position (a continued conversation, or after lockstep prompt tokens) the conv state is in
// slot 1: copy it to slot 0 for the pass and back afterwards (PF is even, so the parity stays odd).
static void ma_conv_par(agent_t *A, int to0) {
    u64 sb = 3ull * CC * 4;
    PB.n = 0;
    for (u32 r = 0; r < NREC; r++) {
        u64 base = A->cslots + (u64)r * A->nc * sb;
        if (to0) gpu_copy(base + sb, base, sb); else gpu_copy(base, base + sb, sb);
    }
}
static void ma_pf_pass(agent_t *A, int a) {
    u32 pb = A->pos;
    int odd = MA_RING == 1 && (pb & 1);
    if (odd) ma_conv_par(A, 1);
    sub(A->pf); sem_submit_wait("agent prefill pass");
    if (A->info[0] != pb || A->info[2] != pb + PF) DIE("agent %d prefill: pos %u -> %u, expected %u -> %u", a, A->info[0], A->info[2], pb, pb + PF);
    A->pos = A->info[2];
    if (odd) ma_conv_par(A, 0);
    ma_reached(A);
}

static void ma_send_cands(agent_t *A, int a, u32 n) {   // "A a C id:logit ..." best n candidates
    static char *ob; static size_t oc;
    if (!ob) { oc = (size_t)ma_nc * 24 + 64; ob = malloc(oc); }
    int o = snprintf(ob, oc, "A %d C", a);
    for (u32 i = 0; i < n && i < ma_nc; i++) {
        u32 id; memcpy(&id, &A->cs[2 * i + 1], 4);
        o += snprintf(ob + o, oc - o, " %u:%.5g", id, A->cs[2 * i]);
    }
    puts(ob);
}
// the generated token at A->pos is final (the GPU argmax, or the host's pick): count it, stop if needed
static void ma_took(agent_t *A, int a, u32 tok) {
    A->toks[A->pos] = tok;   // the conversation so far, for a next turn (pos < ctx)
    A->ngen++;
    if (is_stop(tok, A->stops, A->nstop)) ma_finish(A, a, "stop");
    else if (A->ngen >= A->max_new) ma_finish(A, a, "length");
    else if (A->pos + 2 > A->ctx) ma_finish(A, a, "context");
    else A->state = 2;
}
static void ma_pick(char *args) {
    char *s = args; int a = strtol(s, &s, 10); u32 t = strtoul(s, &s, 10);
    if (a < 0 || a >= NA) { printf("ERR agent %d\n", a); return; }
    agent_t *A = &AG[a];
    if (A->state != 3) { printf("A %d ERR not waiting for a pick\n", a); return; }
    if (t >= V) { printf("A %d ERR token %u: vocab %u\n", a, t, V); return; }
    if (t != A->info[4]) {   // the host chose another token than the argmax: replace it on the GPU
        params_t p = {0}; P_u64(&p, A->st); P_u32(&p, t); P_u64(&p, A->info_va);
        PB.n = 0; scratch_launch("k_mb_pick", 1, 32, &p);
        if (A->info[4] != t) DIE("agent %d: pick %u not taken", a, t);
    }
    ma_took(A, a, t);
}

static void ma_command(char *ln) {
    if (!strncmp(ln, "APICK ", 6)) { ma_pick(ln + 6); fflush(stdout); }
    else if (!strncmp(ln, "AALL ", 5)) {
        int a = atoi(ln + 5);
        if (a >= 0 && a < NA && AG[a].state == 3) ma_send_cands(&AG[a], a, ma_nc); else printf("A %d ERR not waiting for a pick\n", a);
        fflush(stdout);
    }
    else if (!strncmp(ln, "ASEQ ", 5)) ma_seq(ln + 5);
    else if (!strncmp(ln, "AGEN ", 5)) ma_gen(ln + 5);
    else if (!strncmp(ln, "ASTOP ", 6)) {
        int a = atoi(ln + 6);
        if (a >= 0 && a < NA && AG[a].state >= 2) ma_finish(&AG[a], a, "stop");
        fflush(stdout);
    } else if (!strncmp(ln, "ASTAT", 5)) {
        int o = printf("STAT"); (void)o;
        for (int w = 1; w <= NA; w++) printf(" %llu", (unsigned long long)ma_passes_w[w]);
        for (int w = 1; w <= NA; w++) printf(" %.1f", ma_ms_w[w]);
        printf("\n"); fflush(stdout);
    } else if (!strncmp(ln, "PCLEAR", 6)) {
        for (int i = 0; i < NPX; i++) PX[i].used = 0;
        printf("OK prefix cache cleared\n"); fflush(stdout);
    } else if (!strncmp(ln, "QUIT", 4)) exit(0);
    else if (ln[0]) { printf("ERR unknown command in agent mode\n"); fflush(stdout); }
}

static int ma_main(void) {
    NA = atoi(getenv("BONSAI_AGENTS"));
    if (NA < 1 || NA > MA_MAX) DIE("BONSAI_AGENTS=%d: 1..%d (the mat-vecs take up to 4 columns)", NA, MA_MAX);
    if (getenv("BONSAI_MTP") && *getenv("BONSAI_MTP")) printf("[agents] BONSAI_MTP ignored: MTP is off with several agents\n");
    if (TW_NSKIP || TW_HEAD.rows != OUT.rows) DIE("BONSAI_SKIP_LAYERS / BONSAI_HEAD_VOCAB are not supported with BONSAI_AGENTS");
    if (opt_env("BONSAI_FUSE_DELTA", 1) != 1 || opt_env("BONSAI_SV_ATT", 2) != 2) DIE("agent mode uses the default decode kernels (fused DeltaNet, tiled attention)");
    { const char *kv = getenv("BONSAI_KV"); if (kv && *kv && atoi(kv) != 16) DIE("agent mode keeps K/V in fp16"); }
    MA_RING = opt_env("BONSAI_AGENT_RING", 1);
    if (MA_RING != 1 && MA_RING != NRING) DIE("BONSAI_AGENT_RING=%d: 1 (in place, default) or %d (the server's ring)", MA_RING, NRING);
    KV16 = 1; SV_PREP = opt_env("BONSAI_SV_PREP", 3); MTP = 0; ND = 0; T = 1;
    u32 actx = getenv("BONSAI_AGENT_CTX") ? (u32)atoi(getenv("BONSAI_AGENT_CTX")) : 8192;
    if (actx < 256 || actx > 4095u * 256) DIE("BONSAI_AGENT_CTX=%u: 256 .. %u", actx, 4095u * 256);
    actx = (actx + 255) & ~255u;
    MAXCTX = actx; NS = actx / ATT_S_HOST;
    BIG = 2 * F; if (CC + DIN > BIG) BIG = CC + DIN; if (QR > BIG) BIG = QR;
    NREC = 0; for (u32 l = 0; l < L; l++) NREC += Ly[l].rec;
    if (L - NREC > 64) DIE("too many attention layers");
    u64 vb = 0;
    #define MZ(n) (vb += (n), zalloc(n))
    // shared column buffers (TMAX = 4 columns), as the server's
    xT = MZ((u64)TMAX * D * 4); hnT = MZ((u64)TMAX * D * 4); xqT = MZ((u64)TMAX * BIG); xfT = MZ((u64)TMAX * (BIG / 32) * 8 + 16);
    bigT = MZ((u64)TMAX * BIG * 4); attT = MZ((u64)TMAX * (DIN > H * HD ? DIN : H * HD) * 4); qT = MZ((u64)TMAX * H * HD * 4);
    PF = getenv("BONSAI_PREFILL") ? (u32)atoi(getenv("BONSAI_PREFILL")) : 16;
    if (PF > 16) DIE("BONSAI_PREFILL=%u: 0 (off) or up to 16", PF);
    if (PF <= TMAX) PF = 0;
    if (PF & 1) DIE("BONSAI_PREFILL=%u: agent mode needs an even prefill pass (conv slot parity)", PF);
    u32 TA = PF > 1 ? PF : 1;
    pml = MZ((u64)TA * H * NS * 8); pacc = MZ((u64)TA * H * NS * HD * 4);
    if (PF) {
        PC = (pf_ctx_t){ .L = L, .D = D, .F = F, .H = H, .KV = KV, .HD = HD, .NROT = NROT, .CC = CC, .DIN = DIN, .NVH = NVH, .NKH = NKH,
            .HB = HB, .grouped = grouped, .max_ctx = MAXCTX, .eps = eps, .theta = theta, .emb_inverse = emb_inverse, .Ly = Ly, .E = E,
            .conv_layer_stride = (u64)ma_cslots_n() * 3 * CC * 4, .S_layer_stride = (u64)ma_sslots_n() * NVH * 128 * 128 * 4,
            // ring 1: in place at slot st->ring (5-slot ring); in-place mode: slot 0 (conv slot 0 = even
            // position: prefill passes start at 0 and are PF long, PF even, checked below)
            .ring = MA_RING != 1, .conv_slot_floats = 3ull * CC, .S_slot_floats = (u64)NVH * 128 * 128,
            .kv16 = 1, .pml = pml, .pacc = pacc, .att_ns = NS, .skip = NULL, .out_norm = out_norm,
            .r4 = getenv("BONSAI_PF_R4") && PF <= 8, .wr = opt_env("BONSAI_PF_WR", 4), .prep_g = opt_env("BONSAI_PF_PREP_G", 1),
            .delta_ver = opt_env("BONSAI_PF_DELTA", 2), .prep_ver = opt_env("BONSAI_PF_PREP", 3), .att_ver = opt_env("BONSAI_PF_ATT", 2) };
        for (int i = 0; i < 3; i++) { PC.sign[i] = SIGN[i]; PC.signw[i] = SIGNW[i]; }
        u64 sz[9]; pf_buffer_sizes(&PC, PF, sz);
        PC.xT = MZ(sz[0]); PC.hn = MZ(sz[1]); PC.xq = MZ(sz[2]); PC.xf = MZ(sz[3]); PC.big = MZ(sz[4]);
        PC.cv = MZ(sz[5]); PC.att = MZ(sz[6]); PC.q = MZ(sz[7]); PC.tok = MZ(sz[8]);
    }
    bst_va = MZ(4096);
    NB = (V + 4095) / 4096; ma_nc = NB * TOPK;   // candidate buffers, as the server's sampled path
    if (ma_nc > 4096) DIE("vocab %u too large for the candidate buffers", V);
    ma_logits = MZ((u64)MA_MAX * V * 4);
    ma_cand = nvp_sys(((u64)MA_MAX * ma_nc * 8 + 4095) & ~4095ull); ma_cand_va = (u64)(uintptr_t)ma_cand;
    MA_PICK_MS = opt_env("BONSAI_AGENT_PICK_MS", 100);
    u64 shared = vb;
    u32 *infos = nvp_sys(4096); memset(infos, 0, 4096);
    u64 kvl = (u64)actx * KV * HD * 2;
    hst = calloc(1, sizeof(struct State) + 16);
    for (int a = 0; a < NA; a++) {
        agent_t *A = &AG[a];
        A->ctx = actx; A->ns = NS;
        A->st = MZ(sizeof(struct State)); A->pva = MZ(4ull * (actx + 16)); A->ova = MZ(4ull * (actx + 16));
        A->cslots = MZ(ma_conv_bytes()); A->sslots = MZ(ma_s_bytes()); A->nc = ma_cslots_n(); A->nsl = ma_sslots_n();
        for (u32 i = 0; i < L - NREC; i++) { A->kc[i] = MZ(kvl); A->vc[i] = MZ(kvl); }
        A->info = infos + 32 * a; A->info_va = (u64)(uintptr_t)A->info;
        A->toks = calloc(actx + 16, 4);
        A->cs = calloc((size_t)ma_nc * 2, 4);
        if (MA_RING == 1 && opt_env("BONSAI_AGENT_CKPT", 1)) { A->ck_cs = MZ(ma_conv_bytes()); A->ck_ss = MZ(ma_s_bytes()); }
    }
    u64 per_agent = (vb - shared) / NA;
    NPX = opt_env("BONSAI_PREFIX_SLOTS", 1); PX_CTX = opt_env("BONSAI_PREFIX_CTX", 4096);
    if (MA_RING != 1) NPX = 0;   // snapshots use the 1-slot state layout
    if (NPX < 0 || NPX > 8) DIE("BONSAI_PREFIX_SLOTS=%d: 0..8", NPX);
    if (PX_CTX > actx) PX_CTX = actx;
    PX_CTX &= ~7u;   // K/V bytes of n positions a multiple of 16
    u64 vb0 = vb;
    PX = calloc(NPX > 0 ? NPX : 1, sizeof(pfx_t));
    for (int i = 0; i < NPX; i++) {
        pfx_t *e = &PX[i];
        for (u32 j = 0; j < L - NREC; j++) { e->kc[j] = MZ((u64)PX_CTX * KV * HD * 2); e->vc[j] = MZ((u64)PX_CTX * KV * HD * 2); }
        e->cs = MZ(ma_conv_bytes()); e->ss = MZ(ma_s_bytes()); e->toks = calloc(PX_CTX + 16, 4);
    }
    {   // engine key: model identity (file size + FNV-1a of the GGUF metadata: architecture, tokenizer, ...) + numeric settings
        u64 h = 1469598103934665603ull; for (u64 i = 0; i < G_data; i++) { h ^= G[i]; h *= 1099511628211ull; }
        snprintf(MA_KEY, sizeof MA_KEY, "model %llu/%016llx kv16 1 ring %d pf %u wr %d g %d delta %d prep %d att %d svprep %d rope %g/%u hb %u",
                 (unsigned long long)G_size, (unsigned long long)h, MA_RING, PF, PC.wr, PC.prep_g, PC.delta_ver, PC.prep_ver, PC.att_ver, SV_PREP, theta, NROT, HB);
    }
    printf("[agents] prefix cache: %d slot%s of up to %u tokens, %.3f GB; key %s\n", NPX, NPX == 1 ? "" : "s", PX_CTX, (vb - vb0) / 1e9, MA_KEY);
    printf("[agents] %d agents, context %u each; shared buffers %.2f GB; per agent %.3f GB (DeltaNet/conv state %.3f in %s, KV fp16 %.3f, State %.3f); "
           "total on the GPU %.2f GB (weights %.2f)\n", NA, actx, shared / 1e9, per_agent / 1e9, (ma_conv_bytes() + ma_s_bytes()) / 1e9, MA_RING == 1 ? "1 slot" : "a 5-slot ring",
           kvl * 2.0 * (L - NREC) / 1e9, sizeof(struct State) / 1e9, (vb + BYTES) / 1e9, BYTES / 1e9);
    // ---- pushbuffer: per-agent prefill passes, then one lockstep pass per non-empty subset of agents ----
    PB.n = SEMR + 64; QP.used = 0;
    params_t p;
    if (PF) for (int a = 0; a < NA; a++) {
        agent_t *A = &AG[a];
        pf_ctx_t c = PC;
        if (A->nc != ma_cslots_n() || A->nsl != ma_sslots_n()) DIE("agent %d: state allocation does not match the prefill layout", a);
        c.st_va = A->st; c.conv0 = A->cslots; c.S0 = A->sslots; c.kcs = A->kc; c.vcs = A->vc;
        A->pf = seg_begin();
        pf_emit_pass(&c, PF);
        p = (params_t){0}; P_u64(&p, A->st); P_u64(&p, A->info_va); P_u32(&p, PF); P_u32(&p, PF); LA("k_sv_pf_adv", 1, 1, 32, 0, &p);
        seg_end(&A->pf);
    }
    for (u32 m = 1; m < (1u << NA); m++) { S_MB[m] = seg_begin(); ma_emit_pass(m); seg_end(&S_MB[m]); }
    for (int w = 1; w <= NA; w++) {   // after a pass of width w (the head's input columns are still prepared)
        S_HC[w] = seg_begin();
        gemvc("set", OUT, ma_logits, w);
        p = (params_t){0}; P_u64(&p, ma_logits); P_u32(&p, V); P_u32(&p, TOPK); P_u64(&p, ma_cand_va); LA("k_topk_partial", NB, w, 1024, 0, &p);
        seg_end(&S_HC[w]);
    }
    wmb();
    printf("[agents] pushbuffer %u dwords, QMD pool %u KiB of %u; %u lockstep passes, prefill %u\n", PB.n, QP.used >> 10, QP.cap >> 10, (1u << NA) - 1, PF);
    PB.n = 0;
    printf("READY %u %u %d %u\n", V, actx, NA, PF); fflush(stdout);
    int pick_fresh = 0;
    for (;;) {
        int any = 0, pw = 0; for (int a = 0; a < NA; a++) { if (AG[a].state == 2) any = 1; if (AG[a].state == 3) pw = 1; }
        // an agent that just got its candidates: give the host a moment (once per pass), so it does not miss
        // the next pass; a host that takes longer does not hold the other agents up again
        char *ln = line_get(!any ? -1 : pw && pick_fresh ? MA_PICK_MS : 0);
        if (!ln) pick_fresh = 0;
        if (ln) { ma_command(ln); continue; }   // drain all pending commands before the next pass
        for (int a = 0; a < NA; a++) if (ma_needs_pf(&AG[a])) ma_pf_pass(&AG[a], a);
        u32 mask = 0; int w = 0;
        for (int a = 0; a < NA; a++) if (AG[a].state == 2 && !ma_needs_pf(&AG[a])) { mask |= 1u << a; w++; }
        if (!mask) continue;
        double tp = now_s();
        int hc = 0; for (int a = 0; a < NA; a++) if (mask >> a & 1 && AG[a].pick) hc = 1;
        sub(S_MB[mask]); if (hc) sub(S_HC[w]);
        sem_submit_wait("lockstep pass");
        ma_passes_w[w]++; ma_ms_w[w] += (now_s() - tp) * 1e3;
        for (int a = 0, j = 0; a < NA; a++) {
            agent_t *A = &AG[a];
            if (!(mask >> a & 1)) continue;
            int col = j++;
            u32 pb = A->info[0], tok = A->info[4];
            if (pb != A->pos) DIE("agent %d: pass at pos %u, expected %u", a, pb, A->pos);
            A->pos = A->info[2];
            ma_reached(A);
            if (pb + 1 < A->np) continue;   // still inside the prompt
            A->passes++;
            if (!A->t_first) A->t_first = now_s();
            if (A->pick) {   // candidates of its column to the host; it sits out until APICK
                memcpy(A->cs, ma_cand + (u64)col * ma_nc * 2, (u64)ma_nc * 8);
                qsort(A->cs, ma_nc, 8, cand_cmp);
                A->state = 3; pick_fresh = 1;
                ma_send_cands(A, a, 64);
                continue;
            }
            printf("A %d T %u\n", a, tok);
            ma_took(A, a, tok);
        }
        fflush(stdout);
    }
    return 0;
}
