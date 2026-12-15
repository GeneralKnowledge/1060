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
// fit 2 agents with 1 draft. (Built and measured 2026-12-07, jwfxb5 5d6fbcb: one draft per agent through the shared GEMM
// trunk was exact but 1-4% slower than plain agents at 1-3 agents, acceptance 68-77%; removed.) Greedy agents take the GPU argmax; host-picked agents (AGEN ... S: sampling,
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
//                             More flags (used by BONSAI_AGENT_POLICY=1, ignored otherwise): B background, N not pausable,
//                             R<rank> (lower first), D<ms> deadline from now; e.g. "AGEN 3 256 - B R2"
//   APOLICY 0|1               the scheduling contract on / off -> "OK policy p" (see MA_POLICY)
//   AWIDTH [0|1 [g [s [h]]]]  adaptive concurrency on / off, gain %, soon ms, hold ms -> "OK width ..." (see MA_WIDTH)
//   ASPILL a ntok             host-RAM state tier probe on idle agent a (see ma_spill_probe) -> "OK spill ..."
//   ASTOP a                   finish agent a after the current pass (also while it waits for a pick)
//   AGEN errors:              "A a ERR message"
//   per pass, per agent that produced a token: "A a T id"
//   when an agent finishes:   "A a DONE n_gen reason n_prompt prompt_ms decode_ms passes"
//                             (prompt_ms = start .. first token, as the server's DONE)
//   ASTAT                     -> "STAT passes active_passes[1..N] pass_ms_sum[1..N]" (lockstep passes by width)
//   ASCHED                    -> "OK sched policy p itl ms wall ms busy ms idle ms gapmax ms dec_pass n dec_tok n dec_ms ms pf_pass n
//                             pf_tok n pf_ms ms pf_long n pf_short n kv_gb x dec_gbs x used n shared n prefix n free n total n bypass n":
//                             GPU busy (a pass running) / idle while work was ready, decode weight + K/V bytes per decode-GPU second,
//                             paged blocks in use / shared by several owners / held by prefix entries. ASCHED R resets;
//                             ASCHED P 0|1 [itl [cmin [cmax]]] scheduler; ASCHED A <ms> admission bypass; ASCHED S <short_tok> <long_pct>
//   ATEL                      -> "OK tel key value ...": scheduler telemetry (wall split, decode / fused passes by width, narrow
//                             passes, prefill stall, agent time by state; see tl_report); ATEL R resets; ATEL L 0|1 per-request
//                             "[tel] req ..." log lines (also BONSAI_AGENT_TEL=1)
//   AKVAUDIT [drop]           K/V block refcounts vs every agent table + prefix entry, free list consistency; drop first
//                             releases idle agents' blocks and all prefix entries (harness lifecycle check)
//   PPIN n [0|1]              pin / unpin the prefix entry of n tokens (0: all): a pinned shared context (a context
//                             generation) is never evicted for room; PLIST -> "OK prefix n:pinned:last_use ..."
//   QUIT
//   AGEMM n [p]               lockstep passes of n or more agents use the GEMM trunk (1: always) -> "OK ...";
//                             p: GEMM passes are at least p columns wide (padding columns compute nothing per
//                             agent); p > 8 = always the 16-column GEMM, so every pass uses the same kernels
//                             whatever the number of agents (ids then do not depend on who else is running)
// Env: BONSAI_AGENTS 1..16, BONSAI_AGENT_CTX (8192), BONSAI_PREFIX_SLOTS (1) / BONSAI_PREFIX_CTX (4096),
// BONSAI_AGENT_CKPT (1: a turn-boundary checkpoint slot per agent, ~50 MB each; 0 off), BONSAI_AGENT_PICK_MS (100),
// BONSAI_AGENT_GEMM_MIN (5: GEMM trunk from 5 agents; passes of more than 4 always use it),
// BONSAI_AGENT_FOLLOW (1; 0 = off; 1 = an agent whose prompt starts with a prefix another agent is computing and will save
// waits for it instead of computing it too; command AFOLLOW 0|1),
// BONSAI_AGENT_SPF (1 since 2026-12-13; 0 = off; 1 = shared prefill: the engine finds the longest token prefix a new prompt shares with an agent
// still prefilling, adds a save point there and the new agent follows it, no client K needed, nested prefixes included;
// BONSAI_AGENT_SPF_MIN (64) = least shared tokens worth waiting for; command ASPF [0|1 [min]] -> counters;
// extends FOLLOW: AFOLLOW 0 / BONSAI_AGENT_FOLLOW=0 turns it off too; experiments/uio/SHARED_PREFILL.md),
// BONSAI_AGENT_CHUNK_MS (150 since 2026-12-07: adaptive prefill budget per iteration while agents generate; 0 = fixed chunks),
// BONSAI_AGENT_CHUNK (16: prompt tokens per joining agent between lockstep passes, a multiple of 16) and
// BONSAI_AGENT_FIFO (1 since 2026-12-07; 0 = each; 1 = only the longest-waiting joiner gets a chunk per iteration), command ACHUNK n [each|fifo],
// BONSAI_AGENT_SRF (0; <tokens> = joiners with at most that many prompt tokens left go first, fewest first; the oldest joiner still
// gets one prefill pass per iteration),
// BONSAI_AGENT_FUSE (1, default since 2026-12-07; 0 = off; 1 = a joining agent's prompt shares the generating agents' passes: chunks of 16 - w
// prompt tokens in the same 16-column GEMM pass; command AFUSE [0|1] -> "OK fuse on passes tokens ms"),
// BONSAI_AGENT_PAGED (0; 1 = paged K/V: 32-position blocks from one pool, reserved per request, shared prefix blocks,
// requests wait when the pool is full; BONSAI_AGENT_KV_MB = pool size, default all free VRAM minus the margin;
// command AKV -> "OK kv free total waiting reclaimed"),
// BONSAI_AGENT_MARGIN_MB (200: VRAM that must stay free after the engine reserved everything; else exit 3,
// "ADMISSION REFUSED", with how many agents / what context would fit).
//
// Agent table (up to 16 agents): the pushbuffer holds one lockstep pass per WIDTH (S_MV[1..4] with the decode
// mat-vecs, S_GM[1..N] with the prefill GEMMs); before each pass the host writes which agent is column j into
// a small table in VRAM (MaTab, multi_kernels.cuh), and the per-agent kernels (conv + DeltaNet, rope + KV,
// attention, accept) run all columns in one launch. The trunk mat-vecs stop scaling at 3-4 columns (compute
// bound on Pascal), the GEMMs keep getting cheaper per column up to 16 (width sweep 2026-12-06).
// serve.py --agents N drives this protocol (throughput mode of the HTTP server).
// Commands are read between passes, so agents can join and leave while others are generating.

#define MA_MAX 16   // = MT_MAX of the agent table (multi_kernels.cuh)
typedef struct {
    u64 st, cslots, sslots, kv, kc[64], vc[64];   // kv: K/V of all attention layers in one block (kc[i] / vc[i] inside it)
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
    // paged K/V (BONSAI_AGENT_PAGED): block table (BAR-mapped VRAM, bt_va for the GPU; bth = host copy), blocks held,
    // target = blocks its current request reserved (state 4: waiting for that many), last use (reclaim order)
    u32 *bt, *bth, nb, target; u64 bt_va, lru;
    int follow;           // state 5 (BONSAI_AGENT_FOLLOW): waits for agent `follow` to save the prefix both prompts start with
    u32 fwait;            // state 5: the position of `follow` it waits for (its save point)
    int fspf;             // state 5: the point was added by shared prefill (BONSAI_AGENT_SPF), for the counters
    u32 sv[8], nsv; uint8_t sva[8];   // save points still ahead: ASEQ's K (sva 0) + shared-prefill points (sva 1); save_at = the next one
    u32 wend;             // fused passes (BONSAI_AGENT_FUSE): end of the prefill window it is in (0 = none)
    double tq[9], tl_pf;  // telemetry (ATEL): ms of its current request in each class (TL_*), ms of prefill passes it ran
    // scheduling contract (AGEN flags, used by BONSAI_AGENT_POLICY=1): background request, not pausable, rank (lower
    // first), absolute deadline (0 none), prompt tokens processed engine-wide when it started (HRRN aging)
    int bg, nopause; u32 rank; double deadline; u64 hr0;
    int tl_c;             // its class at the last telemetry sample
    int pz, sg; double t_run; // BONSAI_AGENT_POLICY: paused this iteration (ma_pause_update); sg: granted a pass (kept until it runs one); last time not paused
    int adm, held;        // BONSAI_AGENT_WIDTH: admitted (counts toward the decode width until it finishes) / held back
} agent_t;
static agent_t AG[MA_MAX]; static int NA;
// lockstep passes by width w (agent table, multi_kernels.cuh): S_MV[w] (w <= 4) runs the trunk with the k_q2c{w}
// mat-vecs, S_GM[w] (w <= 16) with the prefill GEMMs; a pass of k agents uses S_MV[k] if k < MA_GEMM_MIN (and
// k <= 4), else S_GM[k] (BONSAI_AGENT_GEMM_MIN, default 5; command AGEMM n changes it while running)
static seg_t S_MV[5], S_GM[MA_MAX + 1];
static int MA_GEMM_MIN = 5, MA_GEMM_PAD = 0;   // PAD p: GEMM passes run at least p columns wide (p > 8: always the 16-column GEMM)
static int ma_nwide(void);
static int ma_pad(int pd) { return pd < 0 ? 0 : pd > ma_nwide() ? ma_nwide() : pd; }   // p > 8 with <= 8 agents: 9 (S_GM[9])
typedef struct { u32 W, pad; u64 st[MA_MAX], cs[MA_MAX], ss[MA_MAX], kv[MA_MAX], info[MA_MAX], bt[MA_MAX];
                 u32 sk[MA_MAX], sc0, snc, sP, smin, sv16, sv32; } matab_t;   // = struct MaTab
static matab_t *TAB; static u64 TAB_VA, ma_tok, KVL;   // KVL: K/V bytes of one attention layer of one agent (K or V)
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
// paged K/V (BONSAI_AGENT_PAGED=1, opt-in): one pool of 32-position blocks (every attention layer's K and V of 32
// positions, ~1 MB for 9B) shared by all agents through per-agent block tables. A request reserves the blocks of
// its prompt + max_new at AGEN (no eviction later); a request that does not fit waits (state 4) while idle agents'
// cached conversations are reclaimed, oldest first. Prefix-cache entries share their blocks (no copy); a block
// shared by several owners is never written (copy on write at the one partial block an agent continues in).
static int MA_PAGED; static u64 POOL, BLK_BYTES; static u32 NBLK, BLK_ROWS, MAXB, *bfree, nfree; static uint16_t *bref;
static u64 PG_KC[64], PG_VC[64], pg_clock; static u64 pg_reclaimed;
// fused passes (BONSAI_AGENT_FUSE=1, command AFUSE 0|1; opt-in): while agents generate, a joining agent's prompt
// goes through the SAME pass as their tokens: w generating columns + T prompt columns (T = 16 - w, even, inside
// the reference prefill window of PF positions), one weight read for both, instead of a separate prefill pass
// that stalls every running agent. Each prompt token still runs the prefill kernels (16-column GEMM, k_conv_pf,
// k_delta_pf2, k_attn_fl64_h: per-column / per-position math, no dependence on T or the column offset) and each
// generated token the agent-table kernels, so ids equal the separate passes wherever the generating agents
// already use the 16-column GEMM (AGEMM 1 9+, or more than 8 agents). With the default policy (mat-vec up to 4,
// 8-column GEMM up to 8) their columns move to the 16-column GEMM during a join: near-tie splits possible, as
// that policy already has between agent counts. Built just before it runs (the combinations of width, chunk
// and agent are too many to prebuild), in the pushbuffer / QMD room after the static segments.
// prefill chunks (BONSAI_AGENT_CHUNK, command ACHUNK n [each|fifo]): prompt tokens a joining agent gets per
// main-loop iteration (a multiple of PF: n / PF prefill passes back to back), with one lockstep pass of the
// generating agents between chunks. each (default): every joining agent gets a chunk per iteration; fifo: only
// the one that waited longest (decode priority). 16 + each = the behaviour without this setting. Only the
// scheduling changes, not which positions a prefill pass covers, so ids are the same.
static u32 MA_CHUNK = 16; static int MA_FIFO;
// adaptive chunks (ACHUNK auto <ms> [each|fifo], BONSAI_AGENT_CHUNK_MS): while agents generate, the prefill
// passes between two lockstep passes are as many as fit <ms> by the running estimate of a prefill pass (at least
// one); with nobody generating, every joiner gets MA_CHUNK as usual. Scheduling only, same ids.
static double MA_CHUNK_MS, pf_ms_ema;
// short prompts first (BONSAI_AGENT_SRF=<tokens>, 0 = off, opt-in 2026-12-07): oldest-first lets one long prompt
// (a 26K-token join) hold every short joiner behind it for its whole prefill (pool_pressure.py S2: short TTFT
// ~130 s). With SRF, a joiner with <= <tokens> prompt tokens left goes first (fewest left first, then oldest); the
// oldest joiner still gets one prefill pass per iteration, so a long prompt keeps moving. Scheduling only.
static u32 MA_SRF;
// fused windows (BONSAI_AGENT_FUSE_WIN n, command AFUSEWIN n; 1 = default): a joiner riding in fused passes advances
// through windows of n x PF positions (clipped at its snapshot / checkpoint points and the prompt end) instead of PF, so
// its chunks of 16 - w tokens do not leave a short remainder pass at every 16-position boundary. Prefill math is per
// position (fused passes already cut windows into arbitrary even chunks), so ids are the same.
static u32 MA_FUSE_WIN = 1;
// BONSAI_AGENT_FUSE_MIN n (command AFUSEMIN n; 1 = default): a fused window starts only while at least n agents generate;
// below that joiners get the separate passes + budget (2026-12-07 modes run: FUSE=0 joins 35-40% faster at 2-4 agents).
// A window already started finishes fused. Scheduling only, same ids.
static int MA_FUSE_MIN = 1;
// (BONSAI_AGENT_FUSE_TOPUP, f078721, removed: full prefill passes from where a fused chunk ended move the prefill / lockstep
// boundary of the prompt, so its last tokens ran other kernels: near-tie splits, 5/8 exact in the 2026-12-07 run.)
static int MA_FUSE; static u32 DYN_PB, DYN_QP; static u64 fu_passes, fu_tok; static double fu_ms;
static int ma_nwide(void) { return NA > 8 ? NA : 9; }
// work-conserving scheduler (BONSAI_AGENT_SCHED=1 or command ASCHED P 1, opt-in; thread "Keep the GPU busy with mixed 64K
// agents", 2026-12-07). Scheduling only: which prefill pass runs when, never what a pass computes, so ids are unchanged.
//  - inter-token target (BONSAI_AGENT_ITL_MS, 250): while agents generate, the prefill passes between two lockstep passes
//    fill the target minus the running decode-pass time, clamped to BONSAI_AGENT_CHUNK_MIN..MAX tokens (16..128) per
//    iteration; with nobody generating, CHUNK_MAX back to back (the GPU never waits for a decode that is not there).
//  - two prefill classes: short (<= BONSAI_AGENT_SHORT_TOK prompt tokens left, 2048) go fewest-left first, long go oldest
//    first; when both wait, long prompts get at least BONSAI_AGENT_LONG_PCT (50) % of the prefill passes, so short tasks
//    jump ahead without starving a long one (SRF, which starved it, gave it one pass per iteration).
//  - fused passes are not used under this policy (the interactive picks run FUSE=0 anyway).
// admission bypass (BONSAI_AGENT_ADMIT_AGE_MS, command ASCHED A <ms>; 0 = strict oldest-first as before): a waiting request
// that fits may start ahead of an older one that does not, until the older one has waited <ms>; from then on nobody
// passes it, so the blocks that come free collect for it.
static int MA_SCHED; static double MA_ITL_MS = 250, dec_ms_ema, MA_ADMIT_AGE_MS; static u32 MA_CMIN = 16, MA_CMAX = 128, MA_SHORT_TOK = 2048, MA_LONG_PCT = 50;
static void ma_sched_report(void); static void ma_sched_reset(void);
static u64 sc_long, sc_short;   // prefill passes given to each class while both waited
// shared-tile attention (BONSAI_AGENT_SHATT=1, paged only, opt-in; thread "Build a novel idea into an informal paper",
// 2026-12-12): before each pass ma_table finds the run of consecutive columns whose block tables name the same pool
// blocks for the most full splits (ATT_S = 256 positions = 8 blocks) and k_attn_tps reads those splits' K / V once
// for the whole run (multi_kernels.cuh). Launches are data-driven (the recorded segments stay valid): sP = 0 when no
// two consecutive columns share a full split. ss_sh_pos: K / V positions per attention layer not re-read (ASCHED).
static int MA_SHATT_VW;   // BONSAI_AGENT_SHATT_VW (default 1 when STA is on, 0 reverts): narrowest shared tile that holds the run's columns (16 / 32 / 64 rows)
static int MA_SHATT, ma_tab_ag[MA_MAX]; static u64 ss_sh_pos;
// planner observability (ASCHED, user review 2026-12-12): tables planned, of which with a shared run, sums of run columns /
// shared splits, K/V positions read once for a run (shared) per attention layer
static u64 ss_sh_plans, ss_sh_hit, ss_sh_cols, ss_sh_splits, ss_sh_once;
// planner safety contract (paper §4.3b, user 2026-12-13): a plan is valid only for the block tables and positions it was
// built from. ma_shatt_plan records, per run column, the position and an FNV signature of the block ids of the shared
// range; ma_shatt_verify re-checks them immediately before the pass is submitted (and with BONSAI_AGENT_SHATT_VERIFY=2
// also the GPU-visible table through BAR, slow) and, on any mismatch, drops the plan for that pass (every column then
// reads its own splits through k_attn_tpx, which is the per-agent result). ASHINJ n simulates n concurrent changes
// (the signature of the run's first column is perturbed after planning) to test the check; ASCHED sh_verified /
// sh_invalid count checks / dropped plans.
static u64 ss_cow;   // copy-on-write copies of a shared partial block (pg_trunc)
static u64 sh_sig[MA_MAX]; static u32 sh_pos[MA_MAX]; static int MA_SH_VERIFY = 1, MA_SH_INJ; static u64 ss_sh_verified, ss_sh_invalid;
// counters (ASCHED): passes / tokens by kind, decode GPU time, K/V positions read by decode columns, prefill by class
static double ss_t0, ss_dec_ms, ss_pf_ms; static u64 ss_dec_pass, ss_dec_tok, ss_pf_pass, ss_pf_tok, ss_kv_pos, ss_pf_long, ss_pf_short, ss_bypass;
// scheduler telemetry (command ATEL, 2026-12-12 thread "Build a self-organising multi-agent scheduler"). Host clocks and
// counters only: no pass, kernel or order changes, so ids are unchanged. Always counted (a few now_s() per iteration).
//  - wall time of the main loop split into what the single host thread was doing, so the parts add up to the wall:
//    waiting with nothing to run (empty), waiting for host token picks (pick), commands, admission, separate prefill
//    passes, fused passes, decode passes, and the rest (host: building tables, printing, loop overhead);
//  - agent time by class (agent-ms; TL_*): what every agent slot was doing, sampled each iteration: idle, prompt set but
//    not started, prefill (queued or running), decode-ready, waiting for a pick, waiting for K/V blocks, following;
//  - decode passes and fused passes by width (count, ms), decode passes narrower than the agents with live requests
//    (the others were in prefill / pick / K/V wait / follow), and prefill time while decode-ready agents waited (stall);
//  - BONSAI_AGENT_TEL=1 (command ATEL L 0|1): a "[tel] req ..." log line per finished request with its own split.
// ATEL -> "OK tel key value ..." (lists: width:count:ms,...); ATEL R (and ASCHED R) resets.
enum { TL_IDLE, TL_PROMPT, TL_PF, TL_READY, TL_PICK, TL_KV, TL_FOLLOW, TL_PAUSED, TL_HELD, TL_NC };
static const char *tl_cn[TL_NC] = { "idle", "prompt", "prefill", "ready", "pick", "kvwait", "follow", "paused", "held" };
// scheduling contract (BONSAI_AGENT_POLICY=1 or command APOLICY 1; opt-in, 2026-12-12, thread "Build a self-organising
// multi-agent scheduler"; contract from the entity-activity-scheduling and Memory Steward threads). Scheduling only:
// which agents / prompt positions run in which pass, never what a pass computes.
//  - AGEN flags: B = background, N = not pausable, R <rank> (lower first), D <ms> = deadline from now.
//  - Background requests are paused (left out of every pass, state and K/V stay in place, resuming costs nothing) while
//    any interactive request is prefilling, generating, waiting for a pick or following; a background agent that an
//    interactive follower waits on is never paused (it computes the prefix both need).
//  - Prompt order (separate and fused prefill passes): interactive before background; then deadline at risk (left
//    prefill time x 2 > time left); then rank; then HRRN token aging, ratio = prompt tokens the engine processed since
//    the request started / prompt tokens it has left (SGLang's token-based HRRN): short prompts go first, and every
//    waiting prompt's ratio grows, so none starves (unlike SRF); ties: fewer tokens left, then older.
// Exactness: same as joins today. Pausing changes decode widths, so with the default kernel policy (mat-vec <= 4, GEMM
// above) near-tie splits are possible; with AGEMM 1 9 ids do not depend on scheduling.
static int MA_POLICY, ma_fg; static u64 pol_tok;   // ma_fg: an interactive request is active (set each iteration)
static u64 tl_cls_tok[2], tl_cls_pft[2]; static double tl_cls_ms[2];   // per class (0 interactive, 1 background): decoded, prompt tokens, GPU ms
static int MA_TEL; static double tl_t0, tl_last, tl_empty, tl_pickw, tl_cmd, tl_adm, tl_pf, tl_fu, tl_dec, tl_stall, tl_narrow_ms, tl_ag[TL_NC];
static u64 tl_dec_n[MA_MAX + 1], tl_fu_n[MA_MAX + 1], tl_gemm_n, tl_narrow_n, tl_req, tl_kvw, tl_fu_tok[MA_MAX + 1];
static double tl_dec_ms[MA_MAX + 1], tl_fu_ms[MA_MAX + 1];
// adaptive concurrency (BONSAI_AGENT_WIDTH=1 or command AWIDTH 1; opt-in, 2026-12-13, step 4 of the scheduler thread).
// S(w) = w / t(w) decoded tokens per second at decode width w; t(w) starts from a prior (9B laptop, ms: 1 17.5,
// 2 20.8, 3 26.6, 4 35.8, 8 45.1, 16 72.4, linear in between) and follows the measured decode passes (EMA, used after
// 3 passes at that width), so it adapts to the GPU, the model, context length and kernels (shared-tile attention).
// A new request (not yet admitted) is held back, before its prefill, when all of these hold:
//  - admitting the waiting requests raises S by less than BONSAI_AGENT_WIDTH_GAIN (3) % over the current width
//    (the decode width that maximises S within that margin is the smallest one: more agents for no more tokens/s only
//    slows every running request down);
//  - a running request is predicted to finish within BONSAI_AGENT_WIDTH_SOON_MS (5000; its token budget left x t(w)),
//    so the held request gets a slot soon;
//  - it has waited less than BONSAI_AGENT_WIDTH_HOLD_MS (5000);
//  - with BONSAI_AGENT_POLICY: it is background (interactive requests are never held).
// Running requests are never held or preempted; nobody waits to fill a batch. Scheduling only (which agents run),
// so exactness is as for joins (with AGEMM 1 9 ids do not depend on it). AWIDTH -> "OK width on gain soon hold t ...".
static int MA_WIDTH; static double MA_W_GAIN = 3, MA_W_SOON_MS = 5000, MA_W_HOLD_MS = 5000;
static double wt_ms[MA_MAX + 1]; static u32 wt_n[MA_MAX + 1]; static u64 tl_held_n;
static double ma_wt(int w) {   // predicted decode pass ms at width w
    static const double pw[] = { 0, 17.5, 20.8, 26.6, 35.8 };
    if (w < 1) return 0;
    if (wt_n[w] >= 3) return wt_ms[w];
    if (w <= 4) return pw[w];
    if (w <= 8) return 35.8 + (45.1 - 35.8) * (w - 4) / 4.0;
    return 45.1 + (72.4 - 45.1) * (w - 8) / 8.0;
}
static void ma_wt_note(int w, double ms) { if (w < 1 || w > MA_MAX) return; wt_ms[w] = wt_n[w] ? 0.8 * wt_ms[w] + 0.2 * ms : ms; wt_n[w]++; }
static int ma_needs_pf(const agent_t *A);
static double MA_FG_ITL_PCT, MA_BG_MAX_PAUSE_MS;   // see ma_pause_update
static int ma_pause_want(const agent_t *A) {   // BONSAI_AGENT_POLICY: a background request sits out while interactive work runs
    if (!MA_POLICY || !A->bg || A->nopause || !ma_fg || A->state != 2) return 0;
    int me = (int)(A - AG);
    for (int b = 0; b < NA; b++) if (AG[b].state == 5 && AG[b].follow == me && !AG[b].bg) return 0;   // it computes an interactive follower's prefix
    return 1;
}
static int ma_paused(const agent_t *A) {
    if (A->held && A->state == 2) return 1;   // BONSAI_AGENT_WIDTH: held back before its prefill
    return A->pz && ma_pause_want(A);
}
static void ma_fg_update(void) { ma_fg = 0; for (int a = 0; a < NA; a++) { int s = AG[a].state; if (!AG[a].bg && (s == 2 || s == 3 || s == 5)) ma_fg = 1; } }
static int ma_pol_before(const agent_t *A, const agent_t *B);
// which background agents sit out this iteration (BONSAI_AGENT_POLICY; once per main-loop iteration). Default: all of
// them while interactive work runs. Opt-in refinements (2026-12-13, after the first laptop run: S9 aggregate 43.4 -> 34.4,
// S5 background gaps p95 7-8 s):
//  - BONSAI_AGENT_FG_ITL_PCT p (0 = off): while no interactive request is prefilling or following, interactive decode may
//    slow to p % of its own pass time t(w_fg) (see MA_WIDTH), on average: decode-ready background agents join the decode
//    passes while t(w) stays within that, least recently run first, and the time left over is banked (ms of GPU time per
//    iteration under the limit, measured) to give one background prompt prefill passes when the bank holds one pass.
//    Interactive TTFT is untouched (no background work at all while an interactive prompt is prefilled).
//  - BONSAI_AGENT_BG_MAX_PAUSE_MS m (0 = off): a background agent paused for m ms gets one pass (one per iteration,
//    longest paused first; a prefill pass only while no interactive request is prefilling): bounded gaps, steady progress.
static double pz_bank, pz_busy0, pz_lim; static int pz_fgdec; static u64 pz_np, pz_np0;   // pz_np: decode + fused passes run
static void ma_pause_update(void) {
    double now = now_s(); int fgpf = 0, wfg = 0, c[MA_MAX], m = 0;
    double busy = tl_pf + tl_fu + tl_dec; if (busy < pz_busy0) pz_busy0 = busy;   // (ATEL R resets the totals)
    if (pz_fgdec) { pz_bank += pz_lim * (double)(pz_np - pz_np0) - (busy - pz_busy0); if (pz_bank < -500) pz_bank = -500; double cap = 2 * (pf_ms_ema > 0 ? pf_ms_ema : 60); if (pz_bank > cap) pz_bank = cap; }
    pz_busy0 = busy; pz_np0 = pz_np; pz_fgdec = 0;
    for (int a = 0; a < NA; a++) {
        agent_t *A = &AG[a]; A->pz = 0;
        if (!A->bg && ((A->state == 2 && (ma_needs_pf(A) || A->pos + 1 < A->np || !A->ngen)) || A->state == 5)) fgpf = 1;   // until its first token
        if (!A->bg && A->state == 2 && !ma_needs_pf(A)) wfg++;
        if (!ma_pause_want(A)) { A->t_run = now; A->sg = 0; continue; }
        if (A->sg) { A->t_run = now; continue; }   // granted a pass (bank or pause bound) that it has not run yet
        A->pz = 1;
        int j = m++; while (j > 0 && A->t_run < AG[c[j - 1]].t_run) { c[j] = c[j - 1]; j--; } c[j] = a;
    }
    if (!m || (MA_FG_ITL_PCT <= 0 && MA_BG_MAX_PAUSE_MS <= 0)) { pz_bank = 0; return; }
    int k = 0, kmax = 0, starve = 0, pfok = 0;
    if (MA_FG_ITL_PCT > 0 && !fgpf && wfg) {
        pz_lim = ma_wt(wfg) * MA_FG_ITL_PCT / 100; pz_fgdec = 1;
        while (wfg + kmax + 1 <= NA && ma_wt(wfg + kmax + 1) <= pz_lim) kmax++;
        pfok = pz_bank >= (pf_ms_ema > 0 ? pf_ms_ema : 60);
    } else pz_bank = 0;
    for (int i = 0; i < m; i++) {
        agent_t *A = &AG[c[i]]; int pf = ma_needs_pf(A);
        if (!pf && k < kmax) { A->pz = 0; k++; A->t_run = now; continue; }
        if (pf && pfok) { A->pz = 0; A->sg = 1; pfok = 0; A->t_run = now; continue; }
        if (!starve && MA_BG_MAX_PAUSE_MS > 0 && (now - A->t_run) * 1e3 >= MA_BG_MAX_PAUSE_MS && !(pf && fgpf)) { A->pz = 0; A->sg = 1; starve = 1; A->t_run = now; }
    }
}
static void ma_width_update(void) {   // BONSAI_AGENT_WIDTH: admit or hold back new requests (see MA_WIDTH)
    int R = 0, c[MA_MAX], m = 0; double soon = 1e30;
    for (int a = 0; a < NA; a++) {
        agent_t *A = &AG[a];
        if (!MA_WIDTH) { A->held = 0; if (A->state) A->adm = 1; continue; }
        if (A->adm && (A->state == 2 || A->state == 3)) {
            A->held = 0;
            if (!ma_paused(A)) { R++; double left = A->max_new > A->ngen ? A->max_new - A->ngen : 1; if (left < soon) soon = left; }
        } else if (A->state == 2 && !A->adm) {
            if (MA_POLICY && !A->bg) { A->adm = 1; A->held = 0; R++; continue; }   // interactive: never held
            int j = m++; while (j > 0 && (MA_POLICY ? ma_pol_before(A, &AG[c[j - 1]]) : A->t0 < AG[c[j - 1]].t0)) { c[j] = c[j - 1]; j--; } c[j] = a;
        } else if (A->state != 2) A->held = 0;
    }
    if (!MA_WIDTH || !m) return;
    // the smallest width k in [R, R + m] (at least 1) with S(k) within GAIN % of the best S over that range
    double best = 0; for (int k = R > 0 ? R : 1; k <= R + m; k++) { double v = k / ma_wt(k); if (v > best) best = v; }
    int kw = R > 0 ? R : 1; while (kw < R + m && kw / ma_wt(kw) < best * (1 - MA_W_GAIN / 100)) kw++;
    double now = now_s(), soon_ms = soon < 1e30 ? soon * ma_wt(R > 0 ? R : 1) : 1e30;
    for (int i = 0; i < m; i++) {
        agent_t *A = &AG[c[i]];
        int admit = R < kw || soon_ms > MA_W_SOON_MS || (now - A->t0) * 1e3 >= MA_W_HOLD_MS;
        if (admit) { A->adm = 1; if (A->held) A->held = 0; R++; }
        else if (!A->held) { A->held = 1; tl_held_n++; }
    }
}
static int tl_class(const agent_t *A) {
    switch (A->state) {
    case 0: return TL_IDLE; case 1: return TL_PROMPT; case 3: return TL_PICK; case 4: return TL_KV; case 5: return TL_FOLLOW;
    default: return A->held ? TL_HELD : ma_paused(A) ? TL_PAUSED : ma_needs_pf(A) ? TL_PF : TL_READY;
    }
}
static void tl_sample(void) {   // the time since the last sample goes to each agent's class at that sample
    double t = now_s(), dt = tl_last > 0 ? (t - tl_last) * 1e3 : 0;
    for (int a = 0; a < NA; a++) { agent_t *A = &AG[a]; tl_ag[A->tl_c] += dt; if (A->state) A->tq[A->tl_c] += dt; A->tl_c = tl_class(A); }
    tl_last = t;
}
static void tl_reset(void) {
    tl_t0 = tl_last = now_s(); tl_empty = tl_pickw = tl_cmd = tl_adm = tl_pf = tl_fu = tl_dec = tl_stall = tl_narrow_ms = 0;
    memset(tl_ag, 0, sizeof tl_ag); memset(tl_dec_n, 0, sizeof tl_dec_n); memset(tl_fu_n, 0, sizeof tl_fu_n); memset(tl_fu_tok, 0, sizeof tl_fu_tok);
    memset(tl_dec_ms, 0, sizeof tl_dec_ms); memset(tl_fu_ms, 0, sizeof tl_fu_ms);
    memset(tl_cls_tok, 0, sizeof tl_cls_tok); memset(tl_cls_pft, 0, sizeof tl_cls_pft); memset(tl_cls_ms, 0, sizeof tl_cls_ms);
    tl_gemm_n = tl_narrow_n = tl_req = tl_kvw = tl_held_n = 0;
    for (int a = 0; a < NA; a++) AG[a].tl_c = tl_class(&AG[a]);
}
static int tl_live(void) { int n = 0; for (int a = 0; a < NA; a++) n += AG[a].state >= 2; return n; }   // agents with a started request
static void tl_report(void) {
    tl_sample();
    double wall = (now_s() - tl_t0) * 1e3, host = wall - tl_empty - tl_pickw - tl_cmd - tl_adm - tl_pf - tl_fu - tl_dec;
    printf("OK tel wall_ms %.1f empty_ms %.1f pick_ms %.1f cmd_ms %.1f admit_ms %.1f pf_ms %.1f fused_ms %.1f dec_ms %.1f host_ms %.1f "
           "stall_ms %.1f narrow_n %llu narrow_ms %.1f gemm_n %llu req %llu kvwait_req %llu reclaimed %llu agents %d busy_ms %.1f idle_ready_ms %.1f",
           wall, tl_empty, tl_pickw, tl_cmd, tl_adm, tl_pf, tl_fu, tl_dec, host, tl_stall, (unsigned long long)tl_narrow_n, tl_narrow_ms,
           (unsigned long long)tl_gemm_n, (unsigned long long)tl_req, (unsigned long long)tl_kvw, (unsigned long long)pg_reclaimed, NA, SW_BUSY * 1e3, SW_IDLE * 1e3);
    for (int c = 0; c < TL_NC; c++) printf(" ag_%s_ms %.1f", tl_cn[c], tl_ag[c]);
    printf(" dec_w"); int k = 0;
    for (int w = 1; w <= NA; w++) if (tl_dec_n[w]) printf("%s%d:%llu:%.1f", k++ ? "," : " ", w, (unsigned long long)tl_dec_n[w], tl_dec_ms[w]);
    if (!k) printf(" -");
    printf(" fu_w"); k = 0;
    for (int w = 0; w <= NA; w++) if (tl_fu_n[w]) printf("%s%d:%llu:%.1f:%llu", k++ ? "," : " ", w, (unsigned long long)tl_fu_n[w], tl_fu_ms[w], (unsigned long long)tl_fu_tok[w]);
    if (!k) printf(" -");
    printf(" dec_tok %llu pf_tok %llu pf_pass %llu policy %d fg_tok %llu bg_tok %llu fg_pf_tok %llu bg_pf_tok %llu fg_gpu_ms %.1f bg_gpu_ms %.1f width %d held_n %llu\n",
           (unsigned long long)ss_dec_tok, (unsigned long long)ss_pf_tok, (unsigned long long)ss_pf_pass, MA_POLICY,
           (unsigned long long)tl_cls_tok[0], (unsigned long long)tl_cls_tok[1], (unsigned long long)tl_cls_pft[0], (unsigned long long)tl_cls_pft[1], tl_cls_ms[0], tl_cls_ms[1], MA_WIDTH, (unsigned long long)tl_held_n);
}
static void tl_req_done(agent_t *A, int a, const char *reason) {   // per finished request (BONSAI_AGENT_TEL=1)
    tl_sample(); tl_req++;
    if (A->tq[TL_KV] > 0) tl_kvw++;
    if (!MA_TEL) return;
    double pfq = A->tq[TL_PF] - A->tl_pf; if (pfq < 0) pfq = 0;
    printf("[tel] req %d np %u gen %u reason %s ms %.1f pf_queue %.1f pf_run %.1f ready %.1f pick %.1f kvwait %.1f follow %.1f paused %.1f held %.1f bg %d\n", a, A->np, A->ngen, reason,
           (now_s() - A->t0) * 1e3, pfq, A->tl_pf, A->tq[TL_READY], A->tq[TL_PICK], A->tq[TL_KV], A->tq[TL_FOLLOW], A->tq[TL_PAUSED], A->tq[TL_HELD], A->bg);
}
// profile (BONSAI_AGENT_PROFILE=1, command APROF n / APROF): the next n lockstep passes (mat-vec S_MV[w], GEMM
// S_GM[w]) and agent 0's prefill passes run from the same pushbuffer, split at every launch with a GPU timestamp
// in between (as the server's PROF): same kernels and arguments, so the same ids, only serialised. Per segment:
// passes, GPU us and wall ms per pass, us per pass by kernel name. Record ids: S_MV[w] = w, S_GM[w] = 4 + w,
// agent 0's prefill pass = 21.
#define MP_N 22
static int MA_PROF, mp_left; static int mp_j0[MP_N], mp_n[MP_N]; static volatile u64 *mp_ts; static u32 mp_ts0, mp_tslen;
static const char *mp_nm[MP_N][64]; static double mp_us[MP_N][64], mp_gpu[MP_N], mp_wall[MP_N]; static u32 mp_cnt[MP_N][64], mp_nk[MP_N]; static u64 mp_pass[MP_N];
static void mp_reset(void) { memset(mp_us, 0, sizeof mp_us); memset(mp_cnt, 0, sizeof mp_cnt); memset(mp_nk, 0, sizeof mp_nk); memset(mp_pass, 0, sizeof mp_pass); memset(mp_gpu, 0, sizeof mp_gpu); memset(mp_wall, 0, sizeof mp_wall); }
static void mp_run(int rid, seg_t s) {   // run segment s split at its launches; waits for the end
    int j0 = mp_j0[rid], n = mp_n[rid];
    if (n <= 0) DIE("agent profile: segment %d not recorded", rid);
    for (int j = 0; j <= n; j++) mp_ts[2 * j] = 0;
    wmb();
    double t0 = now_s();
    nvp_submit(&PB, mp_ts0, mp_ts0 + mp_tslen);
    for (int j = 0; j < n; j++) {
        u32 a = j ? sv_lb[j0 + j] : s.a, b = j + 1 < n ? sv_lb[j0 + j + 1] : s.b;
        nvp_submit(&PB, a, b); nvp_submit(&PB, mp_ts0 + (j + 1) * mp_tslen, mp_ts0 + (j + 2) * mp_tslen);
    }
    nvp_wait((volatile u32 *)&mp_ts[2 * n], 0x7000u + n, 60.0, "agent profile");
    mp_wall[rid] += (now_s() - t0) * 1e3; mp_pass[rid]++; mp_gpu[rid] += (mp_ts[2 * n + 1] - mp_ts[1]) / 1e3;
    for (int j = 0; j < n; j++) {
        const char *k = sv_nm[j0 + j]; u32 i = 0;
        while (i < mp_nk[rid] && strcmp(mp_nm[rid][i], k)) i++;
        if (i == mp_nk[rid]) { if (i == 64) continue; mp_nm[rid][i] = k; mp_nk[rid]++; }
        mp_cnt[rid][i]++; mp_us[rid][i] += (mp_ts[2 * j + 3] - mp_ts[2 * j + 1]) / 1e3;
    }
    if (mp_left > 0) mp_left--;
}
static void mp_report(void) {
    for (int r = 0; r < MP_N; r++) {
        if (!mp_pass[r]) continue;
        double P = mp_pass[r], g = mp_gpu[r] / P;
        printf("PROF %s %d: %llu passes, %.0f us GPU/pass, %.2f ms wall/pass, %d launches, weights %.3f GB\n",
               r == 21 ? "prefill" : r <= 4 ? "matvec" : "gemm", r == 21 ? (int)PF : r <= 4 ? r : r - 4, (unsigned long long)mp_pass[r], g, mp_wall[r] / P, mp_n[r], BYTES / 1e9);
        for (u32 i = 0; i < mp_nk[r]; i++)
            printf("PROF   %-22s x%5.1f %9.1f us %5.1f%%\n", mp_nm[r][i], mp_cnt[r][i] / P, mp_us[r][i] / P, 100 * mp_us[r][i] / P / g);
    }
}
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
typedef struct { u64 kc[64], vc[64], cs, ss; u32 n, *toks; u64 used; char key[192]; u32 *blocks; int pin; } pfx_t;   // blocks: paged K/V (shared); pin: PPIN (never evicted)
static pfx_t *PX; static int NPX; static u32 PX_CTX; static u64 px_clock; static char MA_KEY[192];
static void gpu_copy(u64 src, u64 dst, u64 n) {   // scratch launch (after the pushbuffer is built: PB.n = 0 first)
    if (n % 16) DIE("gpu_copy: %llu bytes", (unsigned long long)n);
    params_t p = {0}; P_u64(&p, src); P_u64(&p, dst); P_u64(&p, n / 16); scratch_launch("k_copy", 128, 256, &p);
}
static void px_xfer(pfx_t *e, agent_t *A, u32 n, int save) {   // positions [0, n) of K/V + the recurrent state
    PB.n = 0;
    u64 kvb = (u64)n * KV * HD * 2;
    for (u32 i = 0; i < L - NREC && !MA_PAGED; i++) {   // paged: the entry shares the agent's blocks instead (pg_*)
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
// ---- paged K/V blocks ----
static u32 pg_alloc(void) { if (!nfree) DIE("paged K/V: pool empty"); u32 b = bfree[--nfree]; bref[b] = 1; return b; }
static void pg_put(u32 b) { if (!bref[b]) DIE("paged K/V: block %u released twice", b); if (!--bref[b]) bfree[nfree++] = b; }
static void pg_set(agent_t *A, u32 k, u32 b) { A->bth[k] = b; A->bt[k] = b; }
// keep the blocks of positions [0, keep): release the rest; the block the agent will continue writing in
// (keep % 32 != 0) gets copied first if someone else shares it
static int pg_reclaim(u32 need, const agent_t *keep);
static int pg_trunc(agent_t *A, u32 keep) {   // 0: the copy found no free block (the caller drops the reuse)
    u32 nk = (keep + 31) / 32;
    while (A->nb > nk) pg_put(A->bth[--A->nb]);
    if (keep % 32 && A->nb == nk && nk && bref[A->bth[nk - 1]] > 1) {
        if (!nfree && !pg_reclaim(1, A)) return 0;
        u32 old = A->bth[nk - 1], b = pg_alloc(); ss_cow++;
        PB.n = 0; gpu_copy(POOL + (u64)old * BLK_BYTES, POOL + (u64)b * BLK_BYTES, BLK_BYTES);
        pg_put(old); pg_set(A, nk - 1, b);
    }
    return 1;
}
static void pg_px_take(pfx_t *e, agent_t *A, u32 n) {   // the entry shares the agent's blocks of [0, n) (n a multiple of 32)
    if (n % 32 || n / 32 > A->nb) DIE("paged prefix: %u positions, agent holds %u blocks", n, A->nb);
    if (e->blocks) for (u32 k = 0; k < e->n / 32; k++) pg_put(e->blocks[k]);
    else e->blocks = calloc(MAXB, 4);
    for (u32 k = 0; k < n / 32; k++) { e->blocks[k] = A->bth[k]; bref[A->bth[k]]++; }
}
// free blocks for `need` more: reclaim idle agents' cached conversations (oldest first), then prefix entries
static int pg_reclaim(u32 need, const agent_t *keep) {
    while (nfree < need) {
        agent_t *v = NULL;
        for (int a = 0; a < NA; a++) { agent_t *B = &AG[a]; if (B != keep && B->state == 0 && B->nb && (!v || B->lru < v->lru)) v = B; }
        if (v) { pg_trunc(v, 0); v->live = 0; v->ck_n = 0; pg_reclaimed++; continue; }
        pfx_t *e = NULL;
        for (int i = 0; i < NPX; i++) if (PX[i].used && PX[i].blocks && !PX[i].pin && (!e || PX[i].used < e->used)) e = &PX[i];
        if (!e) return 0;
        for (u32 k = 0; k < e->n / 32; k++) pg_put(e->blocks[k]);
        e->used = 0; e->n = 0;
    }
    return 1;
}
// reserve the blocks of positions [0, upto) for the agent's request: 1 = done, 0 = not now (wait)
static int pg_reserve(agent_t *A, u32 upto) {
    u32 t = (upto + 31) / 32; if (t > MAXB) t = MAXB;
    A->target = t;
    if (t <= A->nb) return 1;
    if (!pg_reclaim(t - A->nb, A)) return 0;
    while (A->nb < t) pg_set(A, A->nb++, pg_alloc());
    return 1;
}

static pfx_t *px_save(agent_t *A, u32 n) {
    if (!NPX || n == 0 || n > PX_CTX) return NULL;
    for (int i = 0; i < NPX; i++) if (PX[i].used && PX[i].n == n && !strcmp(PX[i].key, MA_KEY) && !memcmp(PX[i].toks, A->toks, 4ull * n)) { PX[i].used = ++px_clock; return &PX[i]; }
    int v = -1; for (int i = 0; i < NPX; i++) if (!PX[i].pin && (v < 0 || PX[i].used < PX[v].used)) v = i;
    if (v < 0) { printf("[agents] prefix of %u tokens not saved: every slot is pinned (PPIN)\n", n); return NULL; }
    pfx_t *e = &PX[v];
    e->used = 0;   // invalid while it is rewritten
    if (MA_PAGED) pg_px_take(e, A, n);
    px_xfer(e, A, n, 1);
    memcpy(e->toks, A->toks, 4ull * n); e->n = n; snprintf(e->key, sizeof e->key, "%s", MA_KEY); e->used = ++px_clock;
    printf("[agents] prefix of %u tokens saved (slot %d)\n", n, v);
    return e;
}

// turn-boundary checkpoint: the state at position pos. Valid while the agent's K/V [0, ck_n) are untouched,
// i.e. until an ASEQ continues from anything but this checkpoint or the agent's own live conversation.
static void ma_ck_save(agent_t *A) {
    PB.n = 0;
    gpu_copy(A->cslots, A->ck_cs, ma_conv_bytes()); gpu_copy(A->sslots, A->ck_ss, ma_s_bytes());
    A->ck_n = A->pos; A->ck_at = 0;
}
static void ma_follow_release(agent_t *B, pfx_t *e, u32 upto);
// save points (UIO shared prefill, experiments/uio/SHARED_PREFILL.md): an agent keeps a short list of positions
// to snapshot at; save_at is always the next one ahead of pos (0: none). Without BONSAI_AGENT_SPF the list only
// ever holds ASEQ's K point, so save_at behaves exactly as the single K point did before.
static void sv_next(agent_t *A) {
    u32 m = 0, k = 0;
    for (u32 i = 0; i < A->nsv; i++) if (A->sv[i] > A->pos) { A->sv[k] = A->sv[i]; A->sva[k] = A->sva[i]; k++; if (!m || A->sv[i] < m) m = A->sv[i]; }
    A->nsv = k; A->save_at = m;
}
static int sv_add(agent_t *A, u32 c, int aut) {   // 2: c added, 1: c already was a save point of A, 0: list full
    for (u32 i = 0; i < A->nsv; i++) if (A->sv[i] == c) return 1;
    if (A->nsv >= 8) return 0;
    A->sv[A->nsv] = c; A->sva[A->nsv] = aut; A->nsv++;
    sv_next(A);
    return 2;
}
static int sv_explicit(const agent_t *A, u32 c) { for (u32 i = 0; i < A->nsv; i++) if (A->sv[i] == c && !A->sva[i]) return 1; return 0; }
static int ma_waiters(const agent_t *B, u32 c);
static void ma_reached(agent_t *A) {   // between passes: KV [0, pos) and state at pos
    if (A->save_at && A->pos == A->save_at) {
        u32 p = A->pos;
        // an automatic (shared-prefill) point is saved only while someone still waits for it
        pfx_t *e = sv_explicit(A, p) || ma_waiters(A, p) ? px_save(A, p) : NULL;
        ma_follow_release(A, e, p);
        sv_next(A);
    }
    if (A->ck_at && A->pos == A->ck_at) ma_ck_save(A);
}

// per-agent parts of a pass, every column in one launch (agent table): conv + DeltaNet of recurrent layer ri
static void mt_rec(u32 w, u32 ri, const layer_t *y, u64 big, u64 hn, u64 out) {
    params_t p = {0}; P_u64(&p, TAB_VA); P_u32(&p, ri); P_u64(&p, 2ull * 3 * CC); P_u64(&p, (u64)NVH * 128 * 128);
    P_u64(&p, big); P_u32(&p, CC + DIN); P_u64(&p, y->conv_w); P_u32(&p, CC); P_u64(&p, hn);
    P_u64(&p, y->wb); P_u64(&p, y->wa); P_u64(&p, y->dt); P_u64(&p, y->a); P_u64(&p, y->nw); P_u64(&p, out);
    P_u32(&p, D); P_u32(&p, NKH); P_u32(&p, grouped); P_f32(&p, eps);
    LA("k_cdelta_ip_t", NVH, w, 512, 0, &p);
}
// q/k norm + rope, split attention, combine of attention layer ai
static void mt_att(u32 w, u32 ai, const layer_t *y, u64 big, u64 q, u64 out) {
    u64 kvh = KVL / 2;   // in halfs
    params_t p = {0};
    if (MA_PAGED) {   // K/V through each column's block table
        P_u64(&p, TAB_VA); P_u64(&p, PG_KC[ai]); P_u64(&p, PG_VC[ai]); P_u64(&p, BLK_ROWS); P_u64(&p, big); P_u32(&p, QR); P_u64(&p, y->qn); P_u64(&p, y->kn); P_u64(&p, q);
        P_u32(&p, H); P_u32(&p, KV); P_u32(&p, NROT); P_f32(&p, eps); P_f32(&p, theta);
        LA("k_qk_rope_tp", H + KV, w, 256, 0, &p);
        p = (params_t){0}; P_u64(&p, TAB_VA); P_u64(&p, PG_KC[ai]); P_u64(&p, PG_VC[ai]); P_u64(&p, BLK_ROWS); P_u64(&p, q); P_u64(&p, pml); P_u64(&p, pacc);
        P_u32(&p, H); P_u32(&p, KV); P_u32(&p, NS);
        if (MA_SHATT) {   // shared splits once for the run of columns, then each column's other splits
            if (MA_SHATT_VW) {   // variable-width tile: each returns unless the run's column count is in its class
                LA("k_attn_tps16", KV, NS, 256, 0, &p); LA("k_attn_tps32", KV, NS, 256, 0, &p); LA("k_attn_tps", KV, NS, 256, 0, &p);
            } else LA("k_attn_tps", KV, NS, 256, 0, &p);
            LA("k_attn_tpx", KV, NS * w, 256, 0, &p);
        } else LA("k_attn_tp", KV, NS * w, 256, 0, &p);
    } else {
    P_u64(&p, TAB_VA); P_u32(&p, ai); P_u64(&p, kvh); P_u64(&p, big); P_u32(&p, QR); P_u64(&p, y->qn); P_u64(&p, y->kn); P_u64(&p, q);
    P_u32(&p, H); P_u32(&p, KV); P_u32(&p, NROT); P_f32(&p, eps); P_f32(&p, theta);
    LA("k_qk_rope_t", H + KV, w, 256, 0, &p);
    p = (params_t){0}; P_u64(&p, TAB_VA); P_u32(&p, ai); P_u64(&p, kvh); P_u64(&p, q); P_u64(&p, pml); P_u64(&p, pacc); P_u32(&p, H); P_u32(&p, KV); P_u32(&p, NS);
    LA("k_attn_t", KV, NS * w, 256, 0, &p);
    }
    p = (params_t){0}; P_u64(&p, TAB_VA); P_u64(&p, pml); P_u64(&p, pacc); P_u64(&p, big); P_u32(&p, QR); P_u64(&p, out); P_u32(&p, H); P_u32(&p, NS);
    LA("k_attn_combine_t", H, w, 256, 0, &p);
}
static void mt_tokens(u32 w, u64 x) {   // each column's input token -> its embedding in column j of x
    params_t p = {0}; P_u64(&p, TAB_VA); P_u64(&p, ma_tok); LA("k_mt_tokens", 1, 1, 32, 0, &p);
    embed(ma_tok, x, w);   // Q2_0 k_embed_cols, PTQ1_0 k_embed_ptq1_cols (rows in host RAM)
}
static void mt_accept(int gemm) {
    params_t p = {0}; P_u64(&p, TAB_VA); P_u64(&p, bst_va); P_u64(&p, ma_cand_va); P_u32(&p, NB); P_u32(&p, TOPK); P_u32(&p, gemm);
    LA("k_mb_accept_t", 1, 1, 32, 0, &p);
}
// PTQ1_0 mat-vec of w <= 4 columns: the 1- and 2-column kernels are bit-identical per column (k_ptq1d / k_ptq1vc2); so an
// agent's ids do not depend on how many agents run, widths 3-4 use kernels with the same per-column arithmetic.
// BONSAI_AGENT_PTQ1_PAIRS=0 (default since 2026-12-08: the T <= 8 GEMM, ~96 vs 74 tok/s at 4 agents; wide_split_probe
// found the same split classes either way, widths 2-3 near-ties, one borderline zh split at width 4 in both); =1: one k_ptq1vc3 / vc4 launch where the staging fits 48 KiB (9B: all but ffn_down),
// else column pairs (2 + 1 / 2 + 2 launches of vc2 / d, weights read twice); 3 = k_ptq1vp3 / vp4 phased staging there
// (NOT exact on the laptop, kept for study); 2 = pairs everywhere; 0 = the T <= 8
// GEMM k_ptq1g8w4 (other float order: splits vs alone). BONSAI_AGENT_PTQ1_RS (below, default 1) is checked first.
static int MA_PTQ1_PAIRS = 0;
// BONSAI_AGENT_PTQ1_RS (ternary lab thread 2026-12-08): PTQ1_0 passes on the exact row-per-lane kernels k_ptq1ra3 / ra4 /
// ra8 (ptq1_kernels.cuh gemv_ptq1rs: activation chunk staged once in shared memory for all columns, each lane one row; per
// column bit-identical to k_ptq1d_r8 / k_ptq1d_add_r8 alone, no weight copy). K % 4096 != 0 keeps the old kernels.
// 1 (DEFAULT since 2026-12-08, user rule "if it wins end to end"): widths 3-4 (instead of the T <= 8 GEMM). Laptop A/B
// (agentsrs-20261208T201736Z, 9B): 4 agents 96.8 -> 99.7 tok/s, 3 agents 83.3 -> 85.8, mixed-width multi_bench splits vs
// alone 11 -> 7 of 22 (the rest come from outside the mat-vecs: 2-agent c2 passes split at the same token).
// 2 (EXPERIMENTAL): widths 5-8 use width-matched ra5/ra6/ra7/ra8 kernels. The old ra8 path
// padded widths 5-7 and was slower (w5 47.8 -> 53.4 ms); matching NC removes unused columns
// and reduces static shared-memory/register demand. Keep opt-in until laptop A/B and exactness gates pass.
// 3 (CANDIDATE, owner decision 2026-12-13): widths 3-7 only; 8 stays on k_ptq1g8w4. Paired laptop run
// (rapaired-20261213T025318Z, 6 rounds, 95% CI vs 1): w5 +2.75%, w6 +1.4%, w7 +1.5%; ra8 at w8 -1.9%. All 12 splits vs
// alone near-ties (rapaired-20261213T031948Z, gaps 0.019-0.069).
// 0: off; 1: widths 3-4 (default); 2: widths 3-8 (width-specialized); 3: widths 3-7.
static int MA_PTQ1_RS = 1;
static int ma_ptq1_rs(const mat_t *m, u64 xq, u64 xf, u64 y, u32 w, int add) {
    if (!MA_PTQ1_RS || m->type != PTQ1_TYPE || w < 3 || w > (MA_PTQ1_RS == 2 ? 8u : MA_PTQ1_RS == 3 ? 7u : 4u) || m->K % 4096) return 0;
    static const char *nm[2][6] = {
        {"k_ptq1ra3_set", "k_ptq1ra4_set", "k_ptq1ra5_set", "k_ptq1ra6_set", "k_ptq1ra7_set", "k_ptq1ra8_set"},
        {"k_ptq1ra3_add", "k_ptq1ra4_add", "k_ptq1ra5_add", "k_ptq1ra6_add", "k_ptq1ra7_add", "k_ptq1ra8_add"}
    };
    params_t p = {0}; P_u64(&p, m->qs); P_u64(&p, xq); P_u64(&p, xf); P_u64(&p, y); P_u32(&p, m->rows); P_u32(&p, m->K); P_u32(&p, w);
    LA(nm[add ? 1 : 0][w - 3], (m->rows + 31) / 32, 1, 256, 0, &p);
    return 1;
}
static void ma_gemvc(const char *kind, mat_t m, u64 y, u32 w) {
    if ((!strcmp(kind, "set") || !strcmp(kind, "add")) && ma_ptq1_rs(&m, xqT, xfT, y, w, !strcmp(kind, "add"))) return;
    if (m.type != PTQ1_TYPE || w <= 2 || !MA_PTQ1_PAIRS) { gemvc(kind, m, y, w); return; }
    int add = !strcmp(kind, "add");
    if (!add && strcmp(kind, "set")) DIE("PTQ1_0 column pairs: kind %s", kind);
    if ((MA_PTQ1_PAIRS == 1 || MA_PTQ1_PAIRS == 3) && 4ull * w * 44 * (m.K / 128) <= 49152) {   // one launch, 3-4 columns (k_ptq1vc3 / vc4), same per-column arithmetic
        params_t p = {0}; P_u64(&p, m.qs); P_u64(&p, xqT); P_u64(&p, xfT); P_u64(&p, y); P_u32(&p, m.rows); P_u32(&p, m.K);
        LA(w == 3 ? (add ? "k_ptq1vc3_add" : "k_ptq1vc3_set") : (add ? "k_ptq1vc4_add" : "k_ptq1vc4_set"), (m.rows + 31) / 32, 1, 256, 4 * w * 44 * (m.K / 128), &p);
        return;
    }
    if (MA_PTQ1_PAIRS == 3) {   // staging too large (9B ffn_down): phased staging k_ptq1vp3 / vp4 (opt-in: the 18:4xZ laptop run
        // split like the GEMM, 11/22 vs 15/22 with pairs, at the same speed; same block order, so likely FMA contraction)
        u32 nb = m.K / 128, mx = 49152 / (4 * w * 44), ph = (nb + mx - 1) / mx, nbp = (nb + ph - 1) / ph;   // = PTQ1VP_NBP
        params_t p = {0}; P_u64(&p, m.qs); P_u64(&p, xqT); P_u64(&p, xfT); P_u64(&p, y); P_u32(&p, m.rows); P_u32(&p, m.K);
        LA(w == 3 ? (add ? "k_ptq1vp3_add" : "k_ptq1vp3_set") : (add ? "k_ptq1vp4_add" : "k_ptq1vp4_set"), (m.rows + 31) / 32, 1, 256, 4 * w * 44 * nbp, &p);
        return;
    }
    u64 q0 = xqT, f0 = xfT;
    for (u32 c = 0; c < w; c += 2) {   // column c of the staged activations at xq + c K, xf + c (K / 32) float2; y column-major
        xqT = q0 + (u64)c * m.K; xfT = f0 + (u64)c * (m.K / 32) * 8;
        gemvc(kind, m, y + (u64)c * m.rows * 4, w - c < 2 ? w - c : 2);
    }
    xqT = q0; xfT = f0;
}
// a lockstep pass of width w <= 4 with the decode mat-vecs (k_q2c{w}): the shared trunk, the agents' parts per table
static void ma_emit_mv(u32 w) {
    mt_tokens(w, xT);
    u32 ri = 0, ai = 0;
    for (u32 l = 0; l < L; l++) {
        layer_t *y = &Ly[l];
        prepc(xT, D, y->an, D, 0, w);
        ma_gemvc("set", y->in, bigT, w);
        if (y->rec) { mt_rec(w, ri++, y, bigT, hnT, attT); prepc(attT, DIN, 0, DIN, 0, w); }
        else { mt_att(w, ai++, y, bigT, qT, attT); prepc(attT, H * HD, 0, H * HD, 0, w); }
        ma_gemvc("add", y->out, xT, w);
        prepc(xT, D, y->pn, D, 0, w);
        ma_gemvc("set", y->gu, bigT, w);
        prepc(bigT, 2 * F, 0, F, 1, w);
        ma_gemvc("add", y->down, xT, w);
    }
    prepc(xT, D, out_norm, D, 0, w);
    if (OUT.type == PTQ1_TYPE && w > 2) {   // PTQ1_0 head: argmax kernels for 1-2 columns only (as the server's MTP pass), wider = logits + candidates (as the GEMM pass)
        ma_gemvc("set", OUT, ma_logits, w);
        params_t p = {0}; P_u64(&p, ma_logits); P_u32(&p, V); P_u32(&p, TOPK); P_u64(&p, ma_cand_va); LA("k_topk_partial", NB, w, 1024, 0, &p);
        mt_accept(1);
        return;
    }
    gemvc("arg", OUT, bst_va, w);
    mt_accept(0);
}
// a lockstep pass of width w <= 16 with the prefill GEMMs (pf_prep / pf_gemm on the prefill buffers); the head
// writes the logits and k_topk_partial the candidates of every column (argmax = best of the chunk bests)
static int ma_pf_gemm(pf_ctx_t *c, u32 w, const mat_t *m, u64 y, int add) {
    if (ma_ptq1_rs(m, c->xq, c->xf, y, w, add)) return 1;
    return pf_gemm(c, w, m, y, add);
}
#define pf_gemm ma_pf_gemm   // (ma_emit_gemm only)
static void ma_emit_gemm(u32 w) {
    pf_ctx_t *c = &PC;
    mt_tokens(w, c->xT);
    u32 ri = 0, ai = 0;
    for (u32 l = 0; l < L; l++) {
        const layer_t *y = &Ly[l];
        pf_prep(c, w, c->xT, D, y->an, c->hn, D, 0);
        pf_gemm(c, w, &y->in, c->big, 0);
        if (y->rec) { mt_rec(w, ri++, y, c->big, c->hn, c->att); pf_prep(c, w, c->att, DIN, 0, 0, DIN, 0); }
        else { mt_att(w, ai++, y, c->big, c->q, c->att); pf_prep(c, w, c->att, H * HD, 0, 0, H * HD, 0); }
        pf_gemm(c, w, &y->out, c->xT, 1);
        pf_prep(c, w, c->xT, D, y->pn, c->hn, D, 0);
        pf_gemm(c, w, &y->gu, c->big, 0);
        pf_prep(c, w, c->big, 2 * F, 0, 0, F, 1);
        pf_gemm(c, w, &y->down, c->xT, 1);
    }
    pf_prep(c, w, c->xT, D, out_norm, c->hn, D, 0);
    pf_gemm(c, w, &OUT, ma_logits, 0);
    params_t p = {0}; P_u64(&p, ma_logits); P_u32(&p, V); P_u32(&p, TOPK); P_u64(&p, ma_cand_va); LA("k_topk_partial", NB, w, 1024, 0, &p);
    mt_accept(1);
}
#undef pf_gemm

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
    A->save_at = 0; A->ck_at = 0; A->nsv = 0;
    for (;;) {
        // snapshot / checkpoint points are rounded down to a prefill pass boundary (multiple of PF, so even): batched
        // prefill then stops exactly there and goes on after it, and the conv parity slot there is slot 0, where
        // the in-place prefill passes expect it
        while (*s == ' ') s++;
        if (*s != 'K' && *s != 'C') break;
        char w = *s; u32 v = strtoul(s + 1, &s, 10); if (v >= n) v = 0;
        v = PF ? v / PF * PF : v & ~1u;
        if (MA_PAGED && w == 'K') v &= ~31u;   // a shared prefix is whole blocks
        if (w == 'K') { A->nsv = 0; A->save_at = 0; if (v) { A->sv[0] = v; A->sva[0] = 0; A->nsv = 1; A->save_at = v; } }   // the last K counts, as before
        else if (A->ck_cs) A->ck_at = v;
    }
    A->np = n; A->pos = 0; A->wend = 0;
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
    if (MA_PAGED) {   // blocks: keep what the reuse point needs, share the prefix entry's, release the rest
        if (!strcmp(how, "prefix")) {
            pg_trunc(A, 0);
            for (u32 k = 0; k < e->n / 32; k++) { pg_set(A, k, e->blocks[k]); bref[e->blocks[k]]++; }
            A->nb = e->n / 32;
        } else if (!pg_trunc(A, A->pos)) {   // pool full: start this turn from scratch
            pg_trunc(A, 0); A->pos = 0; how = "none";
            PB.n = 0; zero_gpu(A->cslots, ma_conv_bytes()); zero_gpu(A->sslots, ma_s_bytes());
        }
        A->lru = ++pg_clock;
    }
    // the checkpoint survives only if this turn keeps the agent's K/V [0, ck_n) as they were
    if (strcmp(how, "live") && strcmp(how, "ckpt")) A->ck_n = 0;
    if (A->ck_at && A->ck_at == A->ck_n) A->ck_at = 0;   // already there
    if (A->ck_at && A->ck_at <= A->pos) A->ck_at = 0;    // behind the reuse point: keep the old one
    A->live = 0;   // valid again when this turn finishes
    ma_write_state(A);
    A->state = 1;
    printf("OK %d %u %.1f %s\n", a, A->pos, (now_s() - t0) * 1e3, how); fflush(stdout);   // reused tokens, ms, from where
}

// shared system prompt in flight (BONSAI_AGENT_FOLLOW, default 1 = on, command AFOLLOW 0|1): an agent whose prompt starts
// with the prefix another agent is still prefilling (and will save, ASEQ ... K) waits (state 5) instead of
// computing the same positions, then starts from the saved entry exactly as ASEQ would have ("prefix" reuse,
// exact vs computing it). Leader stops or cannot save: the followers compute it themselves.
static int MA_FOLLOW;
// shared prefill (BONSAI_AGENT_SPF, default on since 2026-12-13; command ASPF [0|1 [min]]; experiments/uio/SHARED_PREFILL.md): at AGEN the
// engine itself finds the longest token prefix the new prompt shares with an agent still prefilling (or waiting to
// follow), adds that position to the leader's save points and lets the new agent follow it, so no client hint (K)
// is needed and nested prefixes (system prompt -> shared document -> question) are each computed once.
static int MA_SPF; static u32 MA_SPF_MIN = 64;
static u64 spf_points, spf_follows, spf_took, spf_saved, spf_late, spf_fallback;
static int ma_waiters(const agent_t *B, u32 c) {
    for (int f = 0; f < NA; f++) if (AG[f].state == 5 && AG[f].follow == (int)(B - AG) && AG[f].fwait == c) return 1;
    return 0;
}
// B reached save point upto (e = the entry, or NULL) or stopped (upto = ~0u): release the followers waiting for a
// point <= upto (with one K point per agent, as before shared prefill: all of B's followers)
// The entry is pinned for the whole loop: a follower's pg_reserve can reclaim prefix entries, and before this fix
// (run_uio3 / run_recycle 2026-12-13/14, 16 agents x 6.8K over a 74K-token pool) it reclaimed this very entry
// mid-loop (n = 0, used = 0), so the next followers "took the 0-token prefix": px_xfer copied the entry's stale
// recurrent state (taken at position upto) into an agent at position 0 -> genuine divergence from solo.
static void ma_follow_release(agent_t *B, pfx_t *e, u32 upto) {
    int pin0 = e ? e->pin : 0; u32 n0 = e ? e->n : 0;
    if (e) e->pin = 1;
    for (int f = 0; f < NA; f++) {
        agent_t *F = &AG[f];
        if (F->state != 5 || F->follow != (int)(B - AG) || F->fwait > upto) continue;
        F->follow = -1; F->state = 2;
        int spf = F->fspf; F->fspf = 0;
        if (!e || !e->used || e->n == 0 || e->n != n0 || e->n > F->np - 1 || memcmp(e->toks, F->toks, 4ull * e->n)) {   // compute it after all
            if (spf) spf_fallback++;
            if (MA_PAGED) { u32 upto = F->np + F->max_new + 1; if (upto > F->ctx) upto = F->ctx; if (!pg_reserve(F, upto)) F->state = 4; }
            continue;
        }
        if (spf) { spf_took++; spf_saved += e->n - F->pos; }
        px_xfer(e, F, e->n, 0); e->used = ++px_clock; F->pos = e->n;
        if (MA_PAGED) {   // share the entry's blocks, then reserve the rest of the request again
            pg_trunc(F, 0);
            for (u32 k = 0; k < e->n / 32; k++) { pg_set(F, k, e->blocks[k]); bref[e->blocks[k]]++; }
            F->nb = e->n / 32; F->lru = ++pg_clock;
            u32 upto = F->np + F->max_new + 1; if (upto > F->ctx) upto = F->ctx;
            if (!pg_reserve(F, upto)) F->state = 4;
        }
        sv_next(F);   // drops save points at or behind the new position (as save_at = 0 did)
        if (F->ck_at && F->ck_at <= F->pos) F->ck_at = 0;
        ma_write_state(F);
        printf("[agents] agent %d took the %u-token prefix agent %d saved\n", f, e->n, (int)(B - AG));
    }
    if (e) e->pin = pin0;
}
// the legal fork point for follower A behind leader B: the longest common prompt prefix, rounded down to a prefill
// pass (and paged block) boundary, leaving A at least one token and inside B's prompt; 0: none
static u32 spf_point(const agent_t *A, const agent_t *B) {
    u32 m = A->np - 1 < B->np - 1 ? A->np - 1 : B->np - 1, c = 0;
    if (m > PX_CTX) m = PX_CTX;
    while (c < m && A->toks[c] == B->toks[c]) c++;
    c = PF ? c / PF * PF : c & ~1u;
    if (MA_PAGED) c &= ~31u;
    return c;
}
static void ma_follow_check(agent_t *A, int a) {   // AGEN: follow a leader that is about to save A's prefix
    if (!MA_FOLLOW || A->state != 2) return;   // AFOLLOW 0 turns shared prefill off too (benches' 'computed by each' baselines)
    int best = -1; u32 bn = 0;
    for (int b = 0; b < NA; b++) {   // a K point (the client named the shared prefix)
        agent_t *B = &AG[b];
        if (b == a || B->state != 2 || B->follow >= 0) continue;
        for (u32 i = 0; i < B->nsv; i++) {   // its K point (shared-prefill points are matched below)
            u32 k = B->sv[i];
            if (B->sva[i] || k <= B->pos || k <= A->pos) continue;
            if (k >= A->np || k > PX_CTX || memcmp(A->toks, B->toks, 4ull * k)) continue;
            if (k > bn) { bn = k; best = b; }
        }
    }
    int sb = -1; u32 sn = 0, late = 0;
    if (MA_SPF && NPX) for (int b = 0; b < NA; b++) {   // shared prefill: any common prefix, nested through followers
        agent_t *B = &AG[b];
        if (b == a || (B->state != 2 && B->state != 5)) continue;
        u32 c = spf_point(A, B);
        if (c < A->pos + MA_SPF_MIN) continue;
        u32 start = B->state == 5 ? B->fwait : B->pos;   // where B's own prefill goes on from
        if (c <= start) { late = 1; continue; }   // B is past it: its recurrent state at c is gone (hybrid model)
        if (c > sn || (c == sn && sb >= 0 && start > (AG[sb].state == 5 ? AG[sb].fwait : AG[sb].pos))) { sn = c; sb = b; }
    }
    if (sb >= 0 && sn > bn) {
        agent_t *B = &AG[sb];
        int r = sv_add(B, sn, 1);
        if (!r) sb = -1;
        else {
            if (B->wend && sn < B->wend && sn > B->pos) B->wend = sn;   // never a fused window across a save point
            best = sb; bn = sn; spf_points += r == 2;
        }
    } else sb = -1;
    if (best < 0) { if (late) spf_late++; return; }
    A->state = 5; A->follow = best; A->fwait = bn; A->fspf = sb >= 0;
    if (A->fspf) spf_follows++;
    printf("[agents] agent %d waits for agent %d's %u-token prefix%s\n", a, best, bn, A->fspf ? " (shared prefill)" : "");
}
// BONSAI_AGENT_HASH_AT_DONE=from (default off): the AHASH fingerprint of [from, pos) at the moment an agent finishes,
// before any of its blocks can be reclaimed for a waiting agent ("[agents] hash ..." line). Validation only (§5c).
static long MA_HASH_DONE = -1;
static void ma_hash_line(int a, u32 from, const char *pfx);
static void ma_finish(agent_t *A, int a, const char *reason) {
    tl_req_done(A, a, reason);
    double t1 = now_s(); if (!A->t_first) A->t_first = t1;
    printf("A %d DONE %u %s %u %.3f %.3f %u\n", a, A->ngen, reason, A->np, (A->t_first - A->t0) * 1e3, (t1 - A->t_first) * 1e3, A->passes);
    A->state = 0; A->follow = -1; A->adm = 0; A->held = 0;
    if (MA_HASH_DONE >= 0 && MA_PAGED) ma_hash_line(a, (u32)MA_HASH_DONE, "[agents] hash");
    ma_follow_release(A, NULL, ~0u);   // its followers compute the prefix themselves
    // keep the conversation for a next turn: positions [0, pos) are processed, toks[pos] is the last emitted
    // token (not yet processed). A turn stopped inside its prompt (ASTOP) has nothing to continue.
    A->live = A->pos >= A->np ? A->pos : 0;
    A->wend = 0;
    if (MA_PAGED) { if (!pg_trunc(A, A->live ? A->pos : A->ck_n)) { pg_trunc(A, 0); A->live = 0; A->ck_n = 0; } A->lru = ++pg_clock; A->target = 0; }   // unused reserved blocks back to the pool
}

static void ma_gen(char *args) {
    char *s = args; int a = strtol(s, &s, 10);
    if (a < 0 || a >= NA) { printf("ERR agent %d\n", a); fflush(stdout); return; }
    agent_t *A = &AG[a];
    if (A->state != 1) { printf("A %d ERR %s\n", a, A->state ? "already generating" : "no ASEQ yet"); fflush(stdout); return; }
    A->max_new = strtoul(s, &s, 10); A->nstop = parse_list(&s, A->stops, 64); if (A->nstop > 64) A->nstop = 64;
    A->pick = 0; A->bg = 0; A->nopause = 0; A->rank = 0; A->deadline = 0; A->adm = 0; A->held = 0; A->sg = 0; A->t_run = now_s();
    for (;;) {   // flags: S (host picks), B (background), N (not pausable), R <rank>, D <deadline ms from now>
        while (*s == ' ') s++;
        if (*s == 'S') { A->pick = 1; s++; } else if (*s == 'B') { A->bg = 1; s++; } else if (*s == 'N') { A->nopause = 1; s++; }
        else if (*s == 'R') { A->rank = strtoul(s + 1, &s, 10); } else if (*s == 'D') { double d = strtod(s + 1, &s); if (d > 0) A->deadline = now_s() + d / 1e3; }
        else break;
    }
    A->hr0 = pol_tok;
    A->ngen = 0; A->passes = 0; A->t0 = now_s(); A->t_first = 0;
    tl_sample(); memset(A->tq, 0, sizeof A->tq); A->tl_pf = 0;
    A->state = 2;   // its prompt goes through the main loop: one batched prefill pass per iteration, between lockstep passes
    if (A->max_new == 0) { ma_finish(A, a, "length"); fflush(stdout); return; }
    // a follower (state 5) reserves when the leader saved the prefix (ma_follow_release), sharing its blocks: reserving
    // the whole request now would count the shared prefix twice (a 64K shared context could never be followed)
    ma_follow_check(A, a);
    if (MA_PAGED && A->state == 2) {
        u32 upto = A->np + A->max_new + 1; if (upto > A->ctx) upto = A->ctx;
        if ((upto + 31) / 32 > NBLK) { A->state = 0; printf("A %d ERR the request needs %u K/V blocks, the pool has %u\n", a, (upto + 31) / 32, NBLK); }
        else if (!pg_reserve(A, upto)) { A->state = 4; printf("[agents] agent %d waits for K/V blocks (%u needed, %u free)\n", a, A->target - A->nb, nfree); }
    }
    A->tl_c = tl_class(A);
    fflush(stdout);
}

// chunked prefill: an agent with at least PF + 1 prompt tokens left (and no snapshot point inside the next
// PF) gets one batched pass per main-loop iteration and sits out the lockstep passes meanwhile, so agents
// that are already generating keep going while a new prompt is processed
static int ma_needs_pf(const agent_t *A) {
    if (A->held && A->state == 2) return 0;   // BONSAI_AGENT_WIDTH: held back (no prefill yet)
    if (A->wend) return A->state == 2;   // inside a prefill window (fused passes): finish it first
    return PF && A->state == 2 && A->pos + PF + 1 <= A->np && !(A->save_at > A->pos && A->save_at < A->pos + PF)
        && !(A->ck_at > A->pos && A->ck_at < A->pos + PF);
}
// the next joiner to read (prefill) among those not in a fused window, other than `skip`: the oldest, or with
// BONSAI_AGENT_SRF the one with the fewest prompt tokens left if that is <= MA_SRF. -1: none.
static int ma_pol_before(const agent_t *A, const agent_t *B) {   // BONSAI_AGENT_POLICY prompt order: A before B?
    if (A->bg != B->bg) return B->bg;
    double now = now_s(), pp = pf_ms_ema > 0 ? pf_ms_ema / 1e3 / (PF ? PF : 1) : 0.004;   // s per prompt token (separate passes)
    u32 la = A->np - A->pos, lb = B->np - B->pos;
    int ua = A->deadline > 0 && 2 * la * pp > A->deadline - now, ub = B->deadline > 0 && 2 * lb * pp > B->deadline - now;
    if (ua != ub) return ua;
    if (ua && A->deadline != B->deadline) return A->deadline < B->deadline;
    if (A->rank != B->rank) return A->rank < B->rank;
    double ra = (double)(pol_tok - A->hr0) / (la ? la : 1), rb = (double)(pol_tok - B->hr0) / (lb ? lb : 1);
    if (ra != rb) return ra > rb;
    if (la != lb) return la < lb;
    return A->t0 < B->t0;
}
static int ma_pol_joiner(const agent_t *skip) {
    int o = -1;
    for (int a = 0; a < NA; a++) {
        const agent_t *A = &AG[a];
        if (A == skip || !ma_needs_pf(A) || A->wend || ma_paused(A)) continue;
        if (o < 0 || ma_pol_before(A, &AG[o])) o = a;
    }
    return o;
}
static int ma_next_joiner(const agent_t *skip, int oldest_only) {
    if (MA_POLICY) return ma_pol_joiner(skip);
    int o = -1, s = -1;
    for (int a = 0; a < NA; a++) {
        const agent_t *A = &AG[a];
        if (A == skip || !ma_needs_pf(A) || A->wend) continue;
        if (o < 0 || A->t0 < AG[o].t0) o = a;
        u32 left = A->np - A->pos;
        if (MA_SRF && left <= MA_SRF && (s < 0 || left < AG[s].np - AG[s].pos || (left == AG[s].np - AG[s].pos && A->t0 < AG[s].t0))) s = a;
    }
    return oldest_only || s < 0 ? o : s;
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
    A->sg = 0;
    double tl0 = now_s();
    u32 pb = A->pos;
    int odd = MA_RING == 1 && (pb & 1);
    if (odd) ma_conv_par(A, 1);
    wmb();   // block-table writes (paged K/V) before the GPU reads them
    double tq = now_s();
    if (mp_left && A == &AG[0]) mp_run(21, A->pf); else { sub(A->pf); sem_submit_wait("agent prefill pass"); }
    if (A->info[0] != pb || A->info[2] != pb + PF) DIE("agent %d prefill: pos %u -> %u, expected %u -> %u", a, A->info[0], A->info[2], pb, pb + PF);
    A->pos = A->info[2];
    ss_pf_pass++; ss_pf_tok += PF; ss_pf_ms += (now_s() - tq) * 1e3;
    if (odd) ma_conv_par(A, 0);
    pol_tok += PF; tl_cls_pft[A->bg] += PF;
    { double d = (now_s() - tl0) * 1e3; tl_pf += d; A->tl_pf += d; tl_cls_ms[A->bg] += d; for (int b = 0; b < NA; b++) if (AG[b].state == 2 && !ma_needs_pf(&AG[b])) { tl_stall += d; break; } }
    ma_reached(A);
}

// w generating columns (agent table, [0, w)) + T prompt columns of agent P ([w, w + T)) in one pass
static void ma_emit_fused(u32 w, u32 T, agent_t *P) {
    pf_ctx_t c = PC; c.g16 = 1;   // 16-column GEMM for any width
    u32 n = w + T, R = CC + DIN;
    params_t p;
    if (w) mt_tokens(w, c.xT);
    p = (params_t){0}; P_u64(&p, P->st); P_u64(&p, c.tok); P_u32(&p, T); LA("k_pf_tokens", 1, 1, 64, 0, &p);
    embed(c.tok, c.xT + (u64)w * D * 4, T);
    u32 ri = 0, ai = 0;
    for (u32 l = 0; l < L; l++) {
        const layer_t *y = &Ly[l];
        pf_prep(&c, n, c.xT, D, y->an, c.hn, D, 0);
        pf_gemm(&c, n, &y->in, c.big, 0);
        if (y->rec) {
            if (y->in.rows != R) DIE("fused pass: in-proj rows %u, expected %u", y->in.rows, R);
            if (w) mt_rec(w, ri, y, c.big, c.hn, c.att);
            u64 bg = c.big + (u64)w * R * 4;
            p = (params_t){0}; P_u64(&p, 0); P_u64(&p, c.conv_slot_floats); P_u64(&p, bg); P_u32(&p, R);
            P_u64(&p, P->cslots + ri * c.conv_layer_stride); P_u64(&p, y->conv_w); P_u64(&p, c.cv); P_u32(&p, CC); P_u32(&p, T);
            LA("k_conv_pf", (CC + 255) / 256, 1, 256, 0, &p);
            p = (params_t){0}; P_u64(&p, 0); P_u64(&p, c.S_slot_floats); P_u64(&p, c.cv); P_u32(&p, CC); P_u64(&p, c.hn + (u64)w * D * 4);
            P_u64(&p, y->wb); P_u64(&p, y->wa); P_u64(&p, y->dt); P_u64(&p, y->a); P_u64(&p, P->sslots + ri * c.S_layer_stride);
            P_u64(&p, bg + (u64)CC * 4); P_u32(&p, R); P_u64(&p, y->nw); P_u64(&p, c.att + (u64)w * DIN * 4); P_u32(&p, D); P_u32(&p, NKH);
            P_u32(&p, grouped); P_f32(&p, eps); P_u32(&p, T);
            if (c.delta_ver != 2 && c.delta_ver != 4) DIE("fused pass: BONSAI_PF_DELTA must be 2 or 4");   // v4 is bit-identical to v2 (tune run 11): the pass keeps v2
            LA("k_delta_pf2", NVH, 1, 512, 0, &p);
            pf_prep(&c, n, c.att, DIN, 0, 0, DIN, 0);
            ri++;
        } else {
            if (y->in.rows != QR) DIE("fused pass: attention in-proj rows %u, expected %u", y->in.rows, QR);
            if (c.att_ver != 2 && c.att_ver != 3) DIE("fused pass: BONSAI_PF_ATT must be 2 or 3");
            if (w) mt_att(w, ai, y, c.big, c.q, c.att);
            u64 bg = c.big + (u64)w * QR * 4, qo = c.q + (u64)w * H * HD * 4;
            u64 kcl = MA_PAGED ? PG_KC[ai] : P->kc[ai], vcl = MA_PAGED ? PG_VC[ai] : P->vc[ai];
            u64 pm = pml + (u64)w * H * NS * 8, pa = pacc + (u64)w * H * NS * HD * 4;
            p = (params_t){0}; P_u64(&p, P->st); P_u64(&p, bg); P_u32(&p, QR); P_u64(&p, y->qn); P_u64(&p, y->kn); P_u64(&p, qo);
            P_u64(&p, kcl); P_u64(&p, vcl); P_u32(&p, H); P_u32(&p, KV); P_u32(&p, NROT); P_f32(&p, eps); P_f32(&p, theta);
            if (MA_PAGED) { P_u64(&p, P->bt_va); P_u64(&p, BLK_ROWS); }
            LA(MA_PAGED ? "k_qk_rope_cols_hp" : "k_qk_rope_cols_h", H + KV, T, 256, 0, &p);
            u32 G = H / KV, cpg2 = 64 / G, ng2 = (T + cpg2 - 1) / cpg2;
            p = (params_t){0}; P_u64(&p, P->st); P_u64(&p, qo); P_u64(&p, kcl); P_u64(&p, vcl); P_u64(&p, pm); P_u64(&p, pa);
            P_u32(&p, H); P_u32(&p, KV); P_u32(&p, T); P_u32(&p, NS);
            if (MA_PAGED) { P_u64(&p, P->bt_va); P_u64(&p, BLK_ROWS); }
            LA(MA_PAGED ? (c.att_ver == 3 ? "k_attn_fl64v_hp" : "k_attn_fl64_hp") : (c.att_ver == 3 ? "k_attn_fl64v_h" : "k_attn_fl64_h"), KV, NS * ng2, 256, 0, &p);
            p = (params_t){0}; P_u64(&p, P->st); P_u64(&p, pm); P_u64(&p, pa); P_u64(&p, bg); P_u32(&p, QR); P_u64(&p, c.att + (u64)w * H * HD * 4);
            P_u32(&p, H); P_u32(&p, NS); LA("k_attn_combine", H, T, 256, 0, &p);
            pf_prep(&c, n, c.att, H * HD, 0, 0, H * HD, 0);
            ai++;
        }
        pf_gemm(&c, n, &y->out, c.xT, 1);
        pf_prep(&c, n, c.xT, D, y->pn, c.hn, D, 0);
        pf_gemm(&c, n, &y->gu, c.big, 0);
        pf_prep(&c, n, c.big, 2 * F, 0, 0, F, 1);
        pf_gemm(&c, n, &y->down, c.xT, 1);
    }
    if (w) {   // head of the generating columns, as ma_emit_gemm
        pf_prep(&c, w, c.xT, D, out_norm, c.hn, D, 0);
        pf_gemm(&c, w, &OUT, ma_logits, 0);
        p = (params_t){0}; P_u64(&p, ma_logits); P_u32(&p, V); P_u32(&p, TOPK); P_u64(&p, ma_cand_va); LA("k_topk_partial", NB, w, 1024, 0, &p);
        mt_accept(1);
    }
    p = (params_t){0}; P_u64(&p, P->st); P_u64(&p, P->info_va); P_u32(&p, T); P_u32(&p, T); LA("k_sv_pf_adv", 1, 1, 32, 0, &p);
}
// shared-tile run for columns ag[0..w): maximise (columns - 1) x shared full splits over runs of consecutive columns.
// Split s of column j is full when (s + 1) * ATT_S <= pos (the pass reads positions [0, pos], so one spare position
// of margin); shared by columns c0..c1 when their block tables agree on its 8 blocks.
static u32 sh_P;   // the plan's shared splits (host copy; the GPU sees them in exactly one of sP / sv16 / sv32)
static void ma_sh_set(u32 P, u32 nc) {   // which shared kernel computes the run's splits: 64-row k_attn_tps, or with
    // BONSAI_AGENT_SHATT_VW the narrowest tile that holds nc columns; the other two see 0 splits
    TAB->sP = TAB->sv16 = TAB->sv32 = 0;
    if (!MA_SHATT_VW || nc > 8) TAB->sP = P; else if (nc <= 4) TAB->sv16 = P; else TAB->sv32 = P;
}
static void ma_shatt_plan(const int *ag, int w) {
    u32 bc0 = 0, bn = 0, bP = 0, bmin = 0; u64 best = 0;
    for (int c0 = 0; c0 + 1 < w; c0++) {
        const agent_t *A = &AG[ag[c0]];
        u32 P = A->pos / ATT_S_HOST, mn = c0, bpb = ATT_S_HOST / 32;
        if (P * bpb > A->nb) P = A->nb / bpb;
        for (int c1 = c0 + 1; c1 < w && P; c1++) {
            const agent_t *B = &AG[ag[c1]];
            u32 pb = B->pos / ATT_S_HOST; if (pb * bpb > B->nb) pb = B->nb / bpb;
            if (pb < P) P = pb;
            u32 k = 0; while (k < P * bpb && A->bth[k] == B->bth[k]) k++;
            if (k / bpb < P) P = k / bpb;
            if (B->pos < AG[ag[mn]].pos) mn = c1;
            u64 sc = (u64)(c1 - c0) * P;
            if (P && sc > best) { best = sc; bc0 = c0; bn = c1 - c0 + 1; bP = P; bmin = mn; }
        }
    }
    for (int j = 0; j < MA_MAX; j++) TAB->sk[j] = 0;
    TAB->sc0 = bc0; TAB->snc = bn; TAB->smin = bmin; sh_P = bP;
    ma_sh_set(bP, bn);
    for (u32 j = bc0; j < bc0 + bn && bP; j++) {   // what the plan depends on: positions + block ids of the shared range
        const agent_t *A = &AG[ag[j]]; u64 h = 0xcbf29ce484222325ull;
        for (u32 k = 0; k < bP * (ATT_S_HOST / 32); k++) { h ^= A->bth[k]; h *= 0x100000001b3ull; }
        sh_sig[j] = h; sh_pos[j] = A->pos;
    }
    for (u32 j = bc0; j < bc0 + bn; j++) TAB->sk[j] = bP;
    ss_sh_pos += best * ATT_S_HOST;
    ss_sh_plans++;
    if (bP) { ss_sh_hit++; ss_sh_cols += bn; ss_sh_splits += bP; ss_sh_once += (u64)bP * ATT_S_HOST; }
}
static void ma_shatt_verify(const int *ag) {
    if (!MA_SHATT || !MA_SH_VERIFY || !sh_P) return;
    u32 c0 = TAB->sc0, nc = TAB->snc, P = sh_P, nk = P * (ATT_S_HOST / 32); int bad = 0;
    if (MA_SH_INJ > 0) { sh_sig[c0] ^= 1; MA_SH_INJ--; }   // test hook: a simulated change after planning
    for (u32 j = c0; j < c0 + nc && !bad; j++) {
        const agent_t *A = &AG[ag[j]]; u64 h = 0xcbf29ce484222325ull;
        for (u32 k = 0; k < nk; k++) { h ^= A->bth[k]; h *= 0x100000001b3ull; }
        if (h != sh_sig[j] || A->pos != sh_pos[j] || A->pos < P * ATT_S_HOST || A->nb < nk) bad = 1;
        if (MA_SH_VERIFY >= 2) for (u32 k = 0; k < nk && !bad; k++) if (A->bt[k] != A->bth[k]) bad = 1;   // BAR read
        if (TAB->bt[j] != A->bt_va) bad = 1;
    }
    ss_sh_verified++;
    if (bad) {
        ss_sh_invalid++;
        sh_P = 0; ma_sh_set(0, 0); for (int j = 0; j < MA_MAX; j++) TAB->sk[j] = 0;
        wmb();
    }
}
static void ma_table(const int *ag, int w) {   // column j = agent ag[j]
    TAB->W = w;
    for (int j = 0; j < w; j++) {
        agent_t *A = &AG[ag[j]];
        TAB->st[j] = A->st; TAB->cs[j] = A->cslots; TAB->ss[j] = A->sslots; TAB->kv[j] = A->kv; TAB->info[j] = A->info_va; TAB->bt[j] = A->bt_va;
        ma_tab_ag[j] = ag[j];
    }
    if (MA_SHATT) ma_shatt_plan(ag, w);
}
// one fused pass: the generating agents ag[0..w) + the next chunk of P's current prefill window
static void ma_fused_pass(const int *ag, int w, agent_t *P, int pa) {
    P->sg = 0; for (int j = 0; j < w; j++) AG[ag[j]].sg = 0;
    if (!P->wend) {   // the window the separate passes would run (ma_needs_pf was true here), or n of them (MA_FUSE_WIN)
        u32 m = (P->np - 1 - P->pos) / PF; if (m > MA_FUSE_WIN) m = MA_FUSE_WIN;
        if (P->save_at > P->pos && (P->save_at - P->pos) / PF < m) m = (P->save_at - P->pos) / PF;
        if (P->ck_at > P->pos && (P->ck_at - P->pos) / PF < m) m = (P->ck_at - P->pos) / PF;
        if (m < 1) m = 1;
        P->wend = P->pos + m * PF;
        if (P->save_at > P->pos && P->save_at < P->wend) P->wend = P->save_at;   // never across a snapshot / checkpoint point
        if (P->ck_at > P->pos && P->ck_at < P->wend) P->wend = P->ck_at;
    }
    u32 T = P->wend - P->pos, pb = P->pos;
    { u32 tm = w ? (16 - w) & ~1u : 16; if (T > tm) T = tm; }
    int odd = MA_RING == 1 && (pb & 1);
    if (odd) ma_conv_par(P, 1);
    ma_table(ag, w);
    PB.n = DYN_PB; QP.used = DYN_QP;
    seg_t s = seg_begin(); ma_emit_fused(w, T, P); seg_end(&s);
    if (PB.n > PB.cap - 64) DIE("fused pass: pushbuffer full");
    wmb();
    double tp = now_s();
    ma_shatt_verify(ag);
    sub(s); sem_submit_wait("fused pass");
    PB.n = 0; QP.used = DYN_QP;
    fu_passes++; fu_tok += T; fu_ms += (now_s() - tp) * 1e3; ss_pf_tok += T; ss_pf_pass++;
    { double d = (now_s() - tp) * 1e3; tl_fu += d; pz_np++; tl_fu_n[w]++; tl_fu_ms[w] += d; tl_fu_tok[w] += T; P->tl_pf += d;
      pol_tok += T; tl_cls_pft[P->bg] += T; u32 n = w + T;
      tl_cls_ms[P->bg] += d * T / n; for (int j = 0; j < (int)w; j++) { tl_cls_ms[AG[ag[j]].bg] += d / n; tl_cls_tok[AG[ag[j]].bg]++; } }
    if (w) { ma_passes_w[w]++; ma_ms_w[w] += (now_s() - tp) * 1e3; }
    if (P->info[0] != pb || P->info[2] != pb + T) DIE("agent %d fused prefill: pos %u -> %u, expected %u -> %u", pa, P->info[0], P->info[2], pb, pb + T);
    P->pos = pb + T;
    if (P->pos == P->wend) P->wend = 0;
    if (odd) ma_conv_par(P, 0);
    if (!P->wend) ma_reached(P);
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

// AHASH a [from]: read-only state fingerprint (paper §5c step 2, user 2026-12-13): FNV-1a 64 over agent a's K/V of
// positions [from, pos) (paged: every attention layer, K then V, block by block, only the rows written), its conv
// slots and its DeltaNet state. Copies through the staging buffer with the existing k_copy; changes nothing.
// -> "OK hash a pos from kv <hex> conv <hex> ssm <hex>". Only for an idle agent (state 0) in paged mode.
static u64 ma_fnv(u64 h, const u8 *p, u64 n) { for (u64 i = 0; i < n; i++) { h ^= p[i]; h *= 0x100000001b3ull; } return h; }
static u64 ma_hash_dev(u64 h, u64 va, u64 n) {
    static u8 *buf; static u64 cap;
    if (n > cap) { free(buf); buf = malloc(n); cap = n; if (!buf) DIE("AHASH: no host memory for %llu bytes", (unsigned long long)n); }
    PB.n = 0; gpu_read(buf, va, n);
    return ma_fnv(h, buf, n);
}
static void ma_hash_cmd(char *args) {
    char *q = args; int a = strtol(q, &q, 10); u32 from = strtoul(q, &q, 10);
    if (a < 0 || a >= NA) { printf("ERR agent %d\n", a); return; }
    agent_t *A = &AG[a];
    if (A->state != 0 || !MA_PAGED) { printf("ERR AHASH: agent %d busy (state %d) or not paged\n", a, A->state); return; }
    ma_hash_line(a, from, "OK hash");
}
static void ma_hash_line(int a, u32 from, const char *pfx) {
    agent_t *A = &AG[a];
    u32 pos = A->pos; if (from > pos) from = pos;
    u64 hk = 0xcbf29ce484222325ull, rowb = (u64)KV * HD * 2, half = 32 * rowb;
    static u8 *blk; if (!blk) { blk = malloc(BLK_BYTES); if (!blk) DIE("AHASH: no host memory"); }
    for (u32 k = from / 32; k * 32 < pos && k < A->nb; k++) {
        u32 p0 = k * 32 > from ? k * 32 : from, p1 = k * 32 + 32 < pos ? k * 32 + 32 : pos;
        PB.n = 0; gpu_read(blk, POOL + (u64)A->bth[k] * BLK_BYTES, BLK_BYTES);
        for (u32 i = 0; i < L - NREC; i++) {
            const u8 *kb = blk + (u64)i * 2 * half;
            hk = ma_fnv(hk, kb + (p0 % 32) * rowb, (u64)(p1 - p0) * rowb);
            hk = ma_fnv(hk, kb + half + (p0 % 32) * rowb, (u64)(p1 - p0) * rowb);
        }
    }
    u64 hc = ma_hash_dev(0xcbf29ce484222325ull, A->cslots, ma_conv_bytes());
    u64 hs = ma_hash_dev(0xcbf29ce484222325ull, A->sslots, ma_s_bytes());
    printf("%s %d %u %u kv %016llx conv %016llx ssm %016llx\n", pfx, a, pos, from, (unsigned long long)hk, (unsigned long long)hc, (unsigned long long)hs);
}

// host-RAM state tier probe (command ASPILL, 2026-12-12; asked by the entity-activity-scheduling thread): what it costs to
// park an agent's recurrent state (conv + DeltaNet slots) and ntok positions of its K/V in pinned host memory and bring
// them back, instead of rebuilding them by prefill. Copies with k_copy (GPU reads / writes the host pages over PCIe),
// 3 rounds each way; the round trip is checked byte for byte (state copied out, back in, out again: same bytes).
// The agent's data ends up unchanged (it is written back with its own bytes).
// host-RAM pool for the probe: 32 MiB pinned chunks, allocated once and reused (grow only; RM refused single sysmem
// allocations above ~256 MiB on the laptop, status 0xffff, and nvp has no free). Capped at BONSAI_SPILL_MB (1024).
#define SP_CH (32ull << 20)
static u64 sp_ch[64]; static int sp_n;
static int sp_grow(u64 need) {
    u64 cap = (u64)opt_env("BONSAI_SPILL_MB", 1024) << 20;
    if (need > cap || need > 64 * SP_CH) return 0;
    while ((u64)sp_n * SP_CH < need) { u64 va = gpu_alloc(SP_CH, 1, 1, 0, 0, NULL); if (!va) return 0; sp_ch[sp_n++] = va; }
    return 1;
}
static void sp_copy(u64 gpu, u64 off, u64 n, int save) {   // n bytes between VRAM gpu and pool offset off (split at chunks)
    while (n) {
        u64 c = off / SP_CH, o = off % SP_CH, k = SP_CH - o < n ? SP_CH - o : n;
        if (save) gpu_copy(gpu, sp_ch[c] + o, k); else gpu_copy(sp_ch[c] + o, gpu, k);
        gpu += k; off += k; n -= k;
    }
}
static u64 sp_hash(u64 n) {   // FNV-style over the pool's first n bytes (8 at a time)
    u64 h = 1469598103934665603ull;
    for (u64 off = 0; off < n; off += SP_CH) {
        const u64 *p = (const u64 *)(uintptr_t)sp_ch[off / SP_CH]; u64 k = (n - off < SP_CH ? n - off : SP_CH) / 8;
        for (u64 i = 0; i < k; i++) h = (h ^ p[i]) * 1099511628211ull;
    }
    return h;
}
static void sp_xfer(agent_t *A, u64 sb, u64 kvb, int save, int state) {
    PB.n = 0;
    if (state) { sp_copy(A->cslots, 0, ma_conv_bytes(), save); sp_copy(A->sslots, ma_conv_bytes(), ma_s_bytes(), save); }
    else for (u32 i = 0; i < L - NREC; i++) { sp_copy(A->kc[i], sb + 2 * kvb * i, kvb, save); sp_copy(A->vc[i], sb + 2 * kvb * i + kvb, kvb, save); }
}
static void ma_spill_probe(agent_t *A, u32 nt) {
    u64 sb = ma_conv_bytes() + ma_s_bytes();
    if (nt > A->ctx) nt = A->ctx;
    u64 kvb = (u64)nt * KV * HD * 2;   // one layer's K (or V) for nt positions
    u64 kvt = kvb * 2 * (L - NREC);
    if (!sp_grow(sb + kvt)) {   // the engine keeps running: report how much pinned host memory there is
        printf("ERR spill: pinned host memory for %.1f MB refused (have %d x 32 MiB, BONSAI_SPILL_MB %d, status 0x%x)\n",
               (sb + kvt) / 1e6, sp_n, (int)opt_env("BONSAI_SPILL_MB", 1024), last_status);
        return;
    }
    double ts[4] = {0}, tr[4] = {0}, ks[4] = {0}, kr[4] = {0}; u64 h0 = 0;
    for (int r = 0; r < 4; r++) {   // round 0 is cold (first touch of the pinned pages): reported apart, median of 1-3
        double t = now_s(); sp_xfer(A, sb, kvb, 1, 1); ts[r] = (now_s() - t) * 1e3;
        if (kvb) { t = now_s(); sp_xfer(A, sb, kvb, 1, 0); ks[r] = (now_s() - t) * 1e3; }
        if (!r) h0 = sp_hash(sb + kvt);
        t = now_s(); sp_xfer(A, sb, kvb, 0, 1); tr[r] = (now_s() - t) * 1e3;
        if (kvb) { t = now_s(); sp_xfer(A, sb, kvb, 0, 0); kr[r] = (now_s() - t) * 1e3; }
    }
    sp_xfer(A, sb, kvb, 1, 1); if (kvb) sp_xfer(A, sb, kvb, 1, 0);   // saved again after 4 restores: must be the same bytes
    int same = sp_hash(sb + kvt) == h0;
    #define MED3(x) (x[1] < x[2] ? (x[2] < x[3] ? x[2] : x[1] < x[3] ? x[3] : x[1]) : (x[1] < x[3] ? x[1] : x[2] < x[3] ? x[3] : x[2]))
    double s_s = MED3(ts), s_r = MED3(tr), k_s = MED3(ks), k_r = MED3(kr);
    #undef MED3
    printf("OK spill state_mb %.1f save_ms %.2f restore_ms %.2f kv_tok %u kv_mb %.1f kv_save_ms %.2f kv_restore_ms %.2f save_gbs %.2f restore_gbs %.2f "
           "us_per_tok_restore %.2f roundtrip %s cold_save_ms %.2f pool_mb %d\n", sb / 1e6, s_s, s_r, nt, kvt / 1e6, k_s, k_r,
           (sb + kvt) / 1e6 / (s_s + k_s), (sb + kvt) / 1e6 / (s_r + k_r), nt ? k_r * 1e3 / nt : 0.0, same ? "ok" : "BAD", ts[0] + ks[0], sp_n * 32);
}
static void ma_command(char *ln) {
    if (!strncmp(ln, "APICK ", 6)) { ma_pick(ln + 6); fflush(stdout); }
    else if (!strncmp(ln, "AALL ", 5)) {
        int a = atoi(ln + 5);
        if (a >= 0 && a < NA && AG[a].state == 3) ma_send_cands(&AG[a], a, ma_nc); else printf("A %d ERR not waiting for a pick\n", a);
        fflush(stdout);
    }
    else if (!strncmp(ln, "ABLK ", 5)) {   // ABLK a k: agent a's K/V block k -> "OK blk a k id ref" (block identity / refcount checks)
        char *q = ln + 5; int a = strtol(q, &q, 10); u32 k = strtoul(q, &q, 10);
        if (!MA_PAGED || a < 0 || a >= NA || k >= AG[a].nb) printf("ERR ABLK %d %u\n", a, k);
        else printf("OK blk %d %u %u %u\n", a, k, AG[a].bth[k], (unsigned)bref[AG[a].bth[k]]);
        fflush(stdout);
    }
    else if (!strncmp(ln, "AKVAUDIT", 8)) {   // AKVAUDIT [drop]: block refcount audit; drop first releases every idle agent's
        // blocks and every prefix entry (pinned too) -> "OK kvaudit bad_ref bad_free nfree nblk held_agents held_entries"
        if (!MA_PAGED) printf("ERR AKVAUDIT needs paged K/V\n");
        else {
            if (strstr(ln + 8, "drop")) {
                for (int a = 0; a < NA; a++) if (AG[a].state == 0 && AG[a].nb) { pg_trunc(&AG[a], 0); AG[a].live = 0; AG[a].ck_n = 0; }
                for (int i = 0; i < NPX; i++) if (PX[i].blocks && PX[i].n) {
                    for (u32 k = 0; k < PX[i].n / 32; k++) pg_put(PX[i].blocks[k]);
                    PX[i].used = 0; PX[i].n = 0; PX[i].pin = 0;
                }
            }
            uint16_t *c = calloc(NBLK, 2); u32 ha = 0, he = 0, bad = 0, badf = 0, held = 0;
            for (int a = 0; a < NA; a++) for (u32 k = 0; k < AG[a].nb; k++) { c[AG[a].bth[k]]++; ha++; }
            for (int i = 0; i < NPX; i++) if (PX[i].blocks) for (u32 k = 0; k < PX[i].n / 32; k++) { c[PX[i].blocks[k]]++; he++; }
            for (u32 b = 0; b < NBLK; b++) { bad += c[b] != bref[b]; held += bref[b] > 0; }
            memset(c, 0, 2ull * NBLK);
            for (u32 i = 0; i < nfree; i++) { u32 b = bfree[i]; badf += b >= NBLK || bref[b] || c[b]++; }
            badf += nfree + held != NBLK;
            free(c);
            printf("OK kvaudit %u %u %u %u %u %u\n", bad, badf, nfree, NBLK, ha, he);
        }
        fflush(stdout);
    }
    else if (!strncmp(ln, "ASHINJ", 6)) { MA_SH_INJ = atoi(ln + 6); printf("OK shatt inject %d\n", MA_SH_INJ); fflush(stdout); }
    else if (!strncmp(ln, "AHASHDONE", 9)) { MA_HASH_DONE = ln[9] ? atol(ln + 9) : -1; printf("OK hash at done %ld\n", MA_HASH_DONE); fflush(stdout); }
    else if (!strncmp(ln, "AHASH ", 6)) { ma_hash_cmd(ln + 6); fflush(stdout); }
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
    } else if (!strncmp(ln, "AGEMM ", 6)) {   // GEMM decode from n agents on (1: always; 5: the default)
        char *q = ln + 6; int n = strtol(q, &q, 10), pd = strtol(q, &q, 10);
        MA_GEMM_MIN = n < 1 ? 1 : n; MA_GEMM_PAD = ma_pad(pd);
        printf("OK GEMM decode from %d agents, at least %d columns\n", MA_GEMM_MIN, MA_GEMM_PAD); fflush(stdout);
    } else if (!strncmp(ln, "APROF", 5)) {   // APROF n: profile the next n passes (needs BONSAI_AGENT_PROFILE=1); APROF: report
        if (!MA_PROF) printf("ERR profiling needs BONSAI_AGENT_PROFILE=1\n");
        else if (ln[5]) { mp_reset(); mp_left = atoi(ln + 5); printf("OK profiling %d passes\n", mp_left); }
        else { mp_report(); printf("OK prof\n"); }
        fflush(stdout);
    } else if (!strncmp(ln, "AFOLLOW", 7)) {   // AFOLLOW 0|1: wait for a shared prefix another agent is computing
        if (ln[7]) MA_FOLLOW = atoi(ln + 7) != 0;
        printf("OK follow %d\n", MA_FOLLOW); fflush(stdout);
    } else if (!strncmp(ln, "ASPF", 4)) {   // ASPF [0|1 [min]]: shared prefill off / on; counters
        char *q = ln + 4; while (*q == ' ') q++;
        if (*q) { MA_SPF = strtol(q, &q, 10) != 0; long m = strtol(q, &q, 10); if (m > 0) MA_SPF_MIN = m; }
        printf("OK spf %d min %u points %llu follows %llu took %llu saved_tok %llu late %llu fallback %llu\n", MA_SPF, MA_SPF_MIN,
               (unsigned long long)spf_points, (unsigned long long)spf_follows, (unsigned long long)spf_took, (unsigned long long)spf_saved,
               (unsigned long long)spf_late, (unsigned long long)spf_fallback);
        fflush(stdout);
    } else if (!strncmp(ln, "ACHUNK", 6)) {   // ACHUNK n|auto <ms> [each|fifo]: prompt tokens per joining agent per iteration
        char *q = ln + 6; while (*q == ' ') q++;
        if (!strncmp(q, "auto", 4)) { q += 4; MA_CHUNK_MS = strtod(q, &q); while (*q == ' ') q++; }
        else {
        long n = strtol(q, &q, 10); while (*q == ' ') q++;
        if (n > 0 && PF && n % PF == 0) { MA_CHUNK = n; MA_CHUNK_MS = 0; } else if (n) printf("ERR ACHUNK: a multiple of %u\n", PF);
        }
        if (!strncmp(q, "fifo", 4)) MA_FIFO = 1; else if (!strncmp(q, "each", 4)) MA_FIFO = 0;
        printf("OK chunk %u %s auto %.0f ms (prefill pass %.1f ms)\n", MA_CHUNK, MA_FIFO ? "fifo" : "each", MA_CHUNK_MS, pf_ms_ema); fflush(stdout);
    } else if (!strncmp(ln, "AFUSE", 5) && strncmp(ln, "AFUSEWIN", 8) && strncmp(ln, "AFUSEMIN", 8)) {   // AFUSE [0|1]: fused prefill + decode passes off / on; "OK fuse on passes tokens ms"
        int v = ln[5] ? atoi(ln + 5) : -1;
        if (v == 0 || v == 1) { if (v && !DYN_QP) printf("ERR fused passes unavailable\n"); else MA_FUSE = v; }
        if (v != 0 && v != 1 && ln[5]) printf("ERR AFUSE 0|1\n");
        printf("OK fuse %d %llu %llu %.1f\n", MA_FUSE, (unsigned long long)fu_passes, (unsigned long long)fu_tok, fu_ms);
        fflush(stdout);
    } else if (!strncmp(ln, "AFUSEMIN", 8)) {   // AFUSEMIN n: fused passes only with at least n generating agents
        if (ln[8]) { int v = atoi(ln + 8); if (v >= 1 && v <= MA_MAX + 1) MA_FUSE_MIN = v; else printf("ERR AFUSEMIN 1..%d\n", MA_MAX + 1); }
        printf("OK fusemin %d\n", MA_FUSE_MIN); fflush(stdout);
    } else if (!strncmp(ln, "AFUSEWIN", 8)) {   // AFUSEWIN n: fused windows of n prefill passes
        if (ln[8]) { int v = atoi(ln + 8); if (v >= 1 && v <= 4096) MA_FUSE_WIN = v; else printf("ERR AFUSEWIN 1..4096\n"); }
        printf("OK fusewin %u\n", MA_FUSE_WIN); fflush(stdout);
    } else if (!strncmp(ln, "AKV", 3)) {   // paged K/V: free blocks, pool, waiting requests, cached conversations reclaimed so far
        int wt = 0; for (int a = 0; a < NA; a++) wt += AG[a].state == 4;
        printf("OK kv %u %u %d %llu\n", MA_PAGED ? nfree : 0, MA_PAGED ? NBLK : 0, wt, (unsigned long long)pg_reclaimed); fflush(stdout);
    } else if (!strncmp(ln, "ASCHED", 6)) {   // ASCHED: counters; ASCHED R: reset; ASCHED P 0|1 [itl_ms [cmin [cmax]]]; ASCHED A <ms>; ASCHED S <short_tok> <long_pct>
        char *q = ln + 6; while (*q == ' ') q++;
        if (*q == 'R') { ma_sched_reset(); printf("OK sched reset\n"); }
        else if (*q == 'P') {
            q++; MA_SCHED = strtol(q, &q, 10) != 0; double v = strtod(q, &q); if (v > 0) MA_ITL_MS = v;
            long c0 = strtol(q, &q, 10), c1 = strtol(q, &q, 10);
            if (c0 > 0 && PF && c0 % PF == 0) MA_CMIN = c0;
            if (c1 > 0 && PF && c1 % PF == 0 && c1 >= (long)MA_CMIN) MA_CMAX = c1;
            printf("OK sched policy %d itl %.0f chunk %u..%u\n", MA_SCHED, MA_ITL_MS, MA_CMIN, MA_CMAX);
        } else if (*q == 'A') { MA_ADMIT_AGE_MS = strtod(q + 1, &q); printf("OK admit bypass %.0f ms\n", MA_ADMIT_AGE_MS); }
        else if (*q == 'S') { q++; long a1 = strtol(q, &q, 10), a2 = strtol(q, &q, 10); if (a1 > 0) MA_SHORT_TOK = a1; if (a2 >= 0 && a2 <= 100) MA_LONG_PCT = a2; printf("OK classes short %u long %u%%\n", MA_SHORT_TOK, MA_LONG_PCT); }
        else ma_sched_report();
        fflush(stdout);
    } else if (!strncmp(ln, "ASPILL", 6)) {   // ASPILL a ntok: host-RAM state tier probe (idle agent a, contiguous K/V)
        char *q = ln + 6; int a = strtol(q, &q, 10); u32 nt = strtoul(q, &q, 10);
        if (a < 0 || a >= NA || AG[a].state != 0 || MA_PAGED) printf("ERR ASPILL a ntok: an idle agent, contiguous K/V\n");
        else ma_spill_probe(&AG[a], nt);
        fflush(stdout);
    } else if (!strncmp(ln, "AWIDTH", 6)) {   // AWIDTH [0|1 [gain% [soon_ms [hold_ms]]]]: adaptive concurrency (MA_WIDTH)
        char *q = ln + 6;
        if (*q) { MA_WIDTH = strtol(q, &q, 10) != 0; double v = strtod(q, &q); if (v > 0) MA_W_GAIN = v; v = strtod(q, &q); if (v > 0) MA_W_SOON_MS = v; v = strtod(q, &q); if (v > 0) MA_W_HOLD_MS = v; }
        printf("OK width %d gain %.1f soon %.0f hold %.0f t", MA_WIDTH, MA_W_GAIN, MA_W_SOON_MS, MA_W_HOLD_MS);
        for (int w = 1; w <= NA; w++) printf("%s%d:%.1f:%u", w > 1 ? "," : " ", w, ma_wt(w), wt_n[w]);
        printf("\n"); fflush(stdout);
    } else if (!strncmp(ln, "APOLICY", 7)) {   // APOLICY 0|1: the scheduling contract (priority, rank, deadline, pausing, HRRN)
        char *q = ln + 7;   // APOLICY p [itl_pct [max_pause_ms]]
        if (*q) { MA_POLICY = strtol(q, &q, 10) != 0; double v = strtod(q, &q); MA_FG_ITL_PCT = v > 0 ? v : MA_FG_ITL_PCT; v = strtod(q, &q); if (v > 0) MA_BG_MAX_PAUSE_MS = v; }
        printf("OK policy %d fg_itl_pct %.0f bg_max_pause_ms %.0f\n", MA_POLICY, MA_FG_ITL_PCT, MA_BG_MAX_PAUSE_MS); fflush(stdout);
    } else if (!strncmp(ln, "ATEL", 4)) {   // ATEL: telemetry; ATEL R: reset; ATEL L 0|1: per-request "[tel] req" lines
        char *q = ln + 4; while (*q == ' ') q++;
        if (*q == 'R') { tl_reset(); printf("OK tel reset\n"); }
        else if (*q == 'L') { MA_TEL = atoi(q + 1) != 0; printf("OK tel log %d\n", MA_TEL); }
        else tl_report();
        fflush(stdout);
    } else if (!strncmp(ln, "PPIN", 4)) {   // PPIN n [0|1]: pin (1, default) / unpin prefix entries of n tokens (0: every stored entry)
        char *q = ln + 4; u32 n = strtoul(q, &q, 10); while (*q == ' ') q++;
        int pin = *q ? atoi(q) != 0 : 1;
        int k = 0; for (int i = 0; i < NPX; i++) if (PX[i].used && (!n || PX[i].n == n)) { PX[i].pin = pin; k++; }
        printf("OK pin %d %d\n", pin, k); fflush(stdout);
    } else if (!strncmp(ln, "PLIST", 5)) {   // prefix entries: n:pinned:last-use
        printf("OK prefix"); for (int i = 0; i < NPX; i++) if (PX[i].used) printf(" %u:%d:%llu", PX[i].n, PX[i].pin, (unsigned long long)PX[i].used);
        printf("\n"); fflush(stdout);
    } else if (!strncmp(ln, "PCLEAR", 6)) {
        for (int i = 0; i < NPX; i++) {
            if (MA_PAGED && PX[i].used && PX[i].blocks) for (u32 k = 0; k < PX[i].n / 32; k++) pg_put(PX[i].blocks[k]);
            PX[i].used = 0; PX[i].n = 0; PX[i].pin = 0;
        }
        printf("OK prefix cache cleared\n"); fflush(stdout);
    } else if (!strncmp(ln, "QUIT", 4)) exit(0);
    else if (ln[0]) { printf("ERR unknown command in agent mode\n"); fflush(stdout); }
}

// waiting requests (paged K/V, state 4), oldest first: reserve their blocks once others finish. When nothing is
// running (no blocks will come free), the oldest takes the other waiting agents' cached blocks (they restart from 0).
static void ma_admit(void) {
    int running = 0; for (int a = 0; a < NA; a++) if (AG[a].state == 2 || AG[a].state == 3) running = 1;
    for (;;) {
        agent_t *A = NULL; int ai = -1;
        for (int a = 0; a < NA; a++) if (AG[a].state == 4 && (!A || AG[a].t0 < A->t0)) { A = &AG[a]; ai = a; }
        if (!A) return;
        u32 upto = A->np + A->max_new + 1; if (upto > A->ctx) upto = A->ctx;
        if (!pg_reserve(A, upto) && !running) {
            for (int b = 0; b < NA; b++) {
                agent_t *B = &AG[b];
                if (B == A || B->state != 4 || !B->nb) continue;
                PB.n = 0; zero_gpu(B->cslots, ma_conv_bytes()); zero_gpu(B->sslots, ma_s_bytes());
                pg_trunc(B, 0); B->pos = 0; B->ck_n = 0; ma_write_state(B);
            }
            if (!pg_reserve(A, upto)) DIE("agent %d: %u K/V blocks needed, none can be freed (%u free)", ai, A->target - A->nb, nfree);
        }
        if (A->state == 4 && A->nb >= A->target) { A->state = 2; printf("[agents] agent %d got its K/V blocks (%u free)\n", ai, nfree); }
        else break;   // the oldest waits: keep the order
    }
    // bypass (MA_ADMIT_AGE_MS): younger waiting requests that fit start now, while the oldest has waited less than the limit
    if (MA_ADMIT_AGE_MS <= 0) return;
    agent_t *O = NULL; for (int a = 0; a < NA; a++) if (AG[a].state == 4 && (!O || AG[a].t0 < O->t0)) O = &AG[a];
    if (!O || (now_s() - O->t0) * 1e3 >= MA_ADMIT_AGE_MS) return;
    for (int a = 0; a < NA; a++) {
        agent_t *B = &AG[a];
        if (B == O || B->state != 4) continue;
        u32 upto = B->np + B->max_new + 1; if (upto > B->ctx) upto = B->ctx;
        u32 t = (upto + 31) / 32; if (t > MAXB) t = MAXB;
        if (t > B->nb && t - B->nb > nfree) continue;   // only free blocks: a bypass never reclaims cached conversations
        if (pg_reserve(B, upto)) { B->state = 2; ss_bypass++; printf("[agents] agent %d got its K/V blocks ahead of agent %d (%u free)\n", a, (int)(O - AG), nfree); }
    }
}
// work-conserving prefill (MA_SCHED): the joiner for the next prefill pass, by class share; -1 none
static int ma_wc_pick(void) {
    if (MA_POLICY) return ma_pol_joiner(NULL);
    int s = -1, l = -1;
    for (int a = 0; a < NA; a++) {
        const agent_t *A = &AG[a];
        if (!ma_needs_pf(A) || A->wend) continue;
        u32 left = A->np - A->pos;
        if (left <= MA_SHORT_TOK) { if (s < 0 || left < AG[s].np - AG[s].pos || (left == AG[s].np - AG[s].pos && A->t0 < AG[s].t0)) s = a; }
        else if (l < 0 || A->t0 < AG[l].t0) l = a;
    }
    if (s < 0 || l < 0) { sc_long = sc_short = 0; return s >= 0 ? s : l; }   // one class waits: it gets everything, no credit banked
    // long's share: sc_long / (sc_long + sc_short) >= LONG_PCT %
    if (sc_long * 100 < (u64)MA_LONG_PCT * (sc_long + sc_short + 1)) { sc_long++; return l; }
    sc_short++; return s;
}
static void ma_sched_report(void) {
    u64 used = 0, shared = 0, pfxb = 0;
    if (MA_PAGED) {
        for (u32 b = 0; b < NBLK; b++) { used += bref[b] > 0; shared += bref[b] > 1; }
        static uint8_t *mk; if (!mk) mk = malloc(NBLK); memset(mk, 0, NBLK);
        for (int i = 0; i < NPX; i++) if (PX[i].used && PX[i].blocks) for (u32 k = 0; k < PX[i].n / 32; k++) if (!mk[PX[i].blocks[k]]) { mk[PX[i].blocks[k]] = 1; pfxb++; }
    }
    double wall = (now_s() - ss_t0) * 1e3;
    // weights read once per lockstep pass; K/V: every decode column reads its whole context (pos x bytes per position)
    double kvpos_b = (double)(L - NREC) * 2 * KV * HD * 2;
    double gbs = ss_dec_ms > 0 ? ((double)ss_dec_pass * BYTES + ss_kv_pos * kvpos_b) / (ss_dec_ms * 1e6) : 0;
    printf("OK sched policy %d itl %.0f wall %.1f busy %.1f idle %.1f gapmax %.2f dec_pass %llu dec_tok %llu dec_ms %.1f pf_pass %llu pf_tok %llu "
           "pf_ms %.1f pf_long %llu pf_short %llu kv_gb %.2f dec_gbs %.1f used %llu shared %llu prefix %llu free %u total %u bypass %llu shatt_gb %.2f paged %d shatt %d sh_plans %llu sh_hit %llu sh_cols %llu sh_splits %llu sh_once_gb %.2f tps_launch %llu tpx_launch %llu tp_launch %llu sh_verified %llu sh_invalid %llu cow %llu\n",
           MA_SCHED, MA_ITL_MS, wall, SW_BUSY * 1e3, SW_IDLE * 1e3, SW_GAPMAX * 1e3, (unsigned long long)ss_dec_pass, (unsigned long long)ss_dec_tok, ss_dec_ms,
           (unsigned long long)ss_pf_pass, (unsigned long long)ss_pf_tok, ss_pf_ms, (unsigned long long)ss_pf_long, (unsigned long long)ss_pf_short,
           ss_kv_pos * kvpos_b / 1e9, gbs, (unsigned long long)used, (unsigned long long)shared, (unsigned long long)pfxb, MA_PAGED ? nfree : 0, MA_PAGED ? NBLK : 0,
           (unsigned long long)ss_bypass, ss_sh_pos * kvpos_b / 1e9,   // shatt_gb: K/V not re-read thanks to BONSAI_AGENT_SHATT
           MA_PAGED, MA_SHATT, (unsigned long long)ss_sh_plans, (unsigned long long)ss_sh_hit, (unsigned long long)ss_sh_cols,
           (unsigned long long)ss_sh_splits, ss_sh_once * kvpos_b / 1e9,   // sh_once_gb: shared K/V read once per pass for the run
           // launches per pass = attention layers (L - NREC): k_attn_tps + k_attn_tpx when SHATT, k_attn_tp otherwise
           (unsigned long long)(MA_SHATT ? ss_sh_plans * (L - NREC) : 0), (unsigned long long)(MA_SHATT ? ss_sh_plans * (L - NREC) : 0),
           (unsigned long long)(MA_PAGED && !MA_SHATT ? ss_dec_pass * (L - NREC) : 0), (unsigned long long)ss_sh_verified, (unsigned long long)ss_sh_invalid, (unsigned long long)ss_cow);
}
static void ma_sched_reset(void) {
    tl_reset();
    ss_t0 = now_s(); SW_BUSY = SW_IDLE = SW_GAPMAX = 0; SW_LAST = 0;
    ss_dec_ms = ss_pf_ms = 0; ss_dec_pass = ss_dec_tok = ss_pf_pass = ss_pf_tok = ss_kv_pos = ss_pf_long = ss_pf_short = ss_bypass = 0; ss_sh_pos = 0; ss_sh_plans = ss_sh_hit = ss_sh_cols = ss_sh_splits = ss_sh_once = 0; ss_sh_verified = ss_sh_invalid = 0;
}

// VRAM of the agent engine for na agents of actx context (everything it allocates after the weights); with
// plan = 1 nothing is allocated (admission: the plan must fit the free VRAM before anything is reserved)
static u64 ma_alloc(int plan, int na, u32 actx, u64 *shared_out, u64 *prefix_out) {
    u64 vb = 0;
    #define MZ(n) (vb += ((((u64)(n) + 15) & ~15ull) + 4095) & ~4095ull, plan ? 0 : zalloc(n))
    xT = MZ((u64)TMAX * D * 4); hnT = MZ((u64)TMAX * D * 4); xqT = MZ((u64)TMAX * BIG); xfT = MZ((u64)TMAX * (BIG / 32) * 8 + 16);
    bigT = MZ((u64)TMAX * BIG * 4); attT = MZ((u64)TMAX * (DIN > H * HD ? DIN : H * HD) * 4); qT = MZ((u64)TMAX * H * HD * 4);
    pml = MZ((u64)MA_MAX * H * NS * 8); pacc = MZ((u64)MA_MAX * H * NS * HD * 4);
    u64 sz[9]; pf_buffer_sizes(&PC, 16, sz);
    PC.xT = MZ(sz[0]); PC.hn = MZ(sz[1]); PC.xq = MZ(sz[2]); PC.xf = MZ(sz[3]); PC.big = MZ(sz[4]);
    PC.cv = MZ(sz[5]); PC.att = MZ(sz[6]); PC.q = MZ(sz[7]); PC.tok = MZ(sz[8]);
    PC.pml = pml; PC.pacc = pacc;
    bst_va = MZ(4096); ma_tok = MZ(256);
    ma_logits = MZ((u64)MA_MAX * V * 4);
    u64 shared = vb;
    KVL = (u64)actx * KV * HD * 2;
    for (int a = 0; a < na; a++) {
        agent_t *A = &AG[a];
        A->st = MZ(sizeof(struct State)); A->pva = MZ(4ull * (actx + 16)); A->ova = MZ(4ull * (actx + 16));
        A->cslots = MZ(ma_conv_bytes()); A->sslots = MZ(ma_s_bytes());
        if (!MA_PAGED) A->kv = MZ(KVL * 2 * (L - NREC));
        if (opt_env("BONSAI_AGENT_CKPT", 1)) { A->ck_cs = MZ(ma_conv_bytes()); A->ck_ss = MZ(ma_s_bytes()); }
    }
    u64 vb0 = vb;
    for (int i = 0; i < NPX; i++) {
        pfx_t *e = &PX[i];
        for (u32 j = 0; j < L - NREC && !MA_PAGED; j++) { e->kc[j] = MZ((u64)PX_CTX * KV * HD * 2); e->vc[j] = MZ((u64)PX_CTX * KV * HD * 2); }
        e->cs = MZ(ma_conv_bytes()); e->ss = MZ(ma_s_bytes());
    }
    if (MA_PAGED) POOL = MZ((u64)NBLK * BLK_BYTES);   // the shared K/V block pool (counted with the prefix cache)
    #undef MZ
    if (shared_out) *shared_out = shared;
    if (prefix_out) *prefix_out = vb - vb0;
    return vb;
}

static int ma_main(void) {
    NA = atoi(getenv("BONSAI_AGENTS"));
    if (NA < 1 || NA > MA_MAX) DIE("BONSAI_AGENTS=%d: 1..%d", NA, MA_MAX);
    if (getenv("BONSAI_MTP") && *getenv("BONSAI_MTP")) printf("[agents] BONSAI_MTP ignored: MTP is off with several agents\n");
    if (TW_NSKIP || TW_HEAD.rows != OUT.rows) DIE("BONSAI_SKIP_LAYERS / BONSAI_HEAD_VOCAB are not supported with BONSAI_AGENTS");
    if (opt_env("BONSAI_FUSE_DELTA", 1) != 1 || opt_env("BONSAI_SV_ATT", 2) != 2) DIE("agent mode uses the default decode kernels (fused DeltaNet, tiled attention)");
    { const char *kv = getenv("BONSAI_KV"); if (kv && *kv && atoi(kv) != 16) DIE("agent mode keeps K/V in fp16"); }
    if (opt_env("BONSAI_AGENT_RING", 1) != 1) DIE("BONSAI_AGENT_RING: only 1 (one DeltaNet slot in place) since the agent table; the 5-slot ring A/B was run 2026-12-06 (identical ids)");
    MA_RING = 1;
    MA_PTQ1_RS = opt_env("BONSAI_AGENT_PTQ1_RS", 1);   // default 1: exact 3-4 column kernels; 2 = also 5-8; 0 = GEMM (see ma_ptq1_rs)
    MA_PTQ1_PAIRS = opt_env("BONSAI_AGENT_PTQ1_PAIRS", 0);   // default 0 (user card 2026-12-08 18:49Z + split probe 18:52Z: the exact kernels split as often, so the faster GEMM)
    if (QP.cap < (24u << 20)) DIE("agent mode needs the 24 MiB QMD pool");
    KV16 = 1; SV_PREP = opt_env("BONSAI_SV_PREP", 3); MTP = 0; ND = 0; T = 1;
    u32 actx = getenv("BONSAI_AGENT_CTX") ? (u32)atoi(getenv("BONSAI_AGENT_CTX")) : 8192;
    if (actx < 256 || actx > 4095u * 256) DIE("BONSAI_AGENT_CTX=%u: 256 .. %u", actx, 4095u * 256);
    actx = (actx + 255) & ~255u;
    MAXCTX = actx; NS = actx / ATT_S_HOST;
    BIG = 2 * F; if (CC + DIN > BIG) BIG = CC + DIN; if (QR > BIG) BIG = QR;
    NREC = 0; for (u32 l = 0; l < L; l++) NREC += Ly[l].rec;
    if (L - NREC > 64) DIE("too many attention layers");
    PF = getenv("BONSAI_PREFILL") ? (u32)atoi(getenv("BONSAI_PREFILL")) : 16;
    if (PF > 16) DIE("BONSAI_PREFILL=%u: 0 (off) or up to 16", PF);
    if (PF <= TMAX) PF = 0;
    if (PF & 1) DIE("BONSAI_PREFILL=%u: agent mode needs an even prefill pass (conv slot parity)", PF);
    MA_GEMM_MIN = opt_env("BONSAI_AGENT_GEMM_MIN", 5);
    if (MA_GEMM_MIN < 1) MA_GEMM_MIN = 1;
    MA_GEMM_PAD = ma_pad(opt_env("BONSAI_AGENT_GEMM_PAD", 0));
    // the prefill context: batched prefill passes (per agent) and the GEMM decode passes share its buffers
    PC = (pf_ctx_t){ .L = L, .D = D, .F = F, .H = H, .KV = KV, .HD = HD, .NROT = NROT, .CC = CC, .DIN = DIN, .NVH = NVH, .NKH = NKH,
        .HB = HB, .grouped = grouped, .max_ctx = MAXCTX, .eps = eps, .theta = theta, .emb_inverse = emb_inverse, .Ly = Ly, .E = E,
        .conv_layer_stride = (u64)ma_cslots_n() * 3 * CC * 4, .S_layer_stride = (u64)ma_sslots_n() * NVH * 128 * 128 * 4,
        // in place: conv slot 0 (= even position: prefill passes start at even positions, PF even), DeltaNet slot 0
        .ring = 0, .conv_slot_floats = 3ull * CC, .S_slot_floats = (u64)NVH * 128 * 128,
        .kv16 = 1, .att_ns = NS, .skip = NULL, .out_norm = out_norm,
        .r4 = 0, .wr = opt_env("BONSAI_PF_WR", 4), .prep_g = opt_env("BONSAI_PF_PREP_G", 1),
        .delta_ver = opt_env("BONSAI_PF_DELTA", 4), .prep_ver = opt_env("BONSAI_PF_PREP", 3), .att_ver = opt_env("BONSAI_PF_ATT", 3), .ptq1_g = getenv("BONSAI_PF_PTQ1G"),
        .pf_scale = opt_env("BONSAI_PF_SCALE", 32) };   // per-32 (EXACT) default again by user decision 2026-12-15 (Workbench: daily = exact; per-64 = the fast profile, BONSAI_PF_SCALE=64). Per-64 was the agent-mode default for Q2_0 from 2026-12-13 (was 32 since 2026-12-07; bundle 3: cold prompts 0.90x, quality = per 32); 32 reverts   // server defaults (v4 / v3 bit-identical to v2 / v2; 2026-12-07 ppcompare: agent passes 60.5 vs 51.8 ms)
    for (int i = 0; i < 3; i++) { PC.sign[i] = SIGN[i]; PC.signw[i] = SIGNW[i]; }
    if (PC.pf_scale != 32 && PC.pf_scale != 64) DIE("BONSAI_PF_SCALE=%d in agent mode: 32 or (LOSSY) 64", PC.pf_scale);
    if (PC.pf_scale == 64) printf("[agents] LOSSY prompt / GEMM-decode activation scale per 64 (BONSAI_PF_SCALE=64)\n");
    NB = (V + 4095) / 4096; ma_nc = NB * TOPK;   // candidate buffers, as the server's sampled path
    if (ma_nc > 4096) DIE("vocab %u too large for the candidate buffers", V);
    NPX = opt_env("BONSAI_PREFIX_SLOTS", 1); PX_CTX = opt_env("BONSAI_PREFIX_CTX", 4096);
    if (NPX < 0 || NPX > 8) DIE("BONSAI_PREFIX_SLOTS=%d: 0..8", NPX);
    if (PX_CTX > actx) PX_CTX = actx;
    PX_CTX &= ~7u;   // K/V bytes of n positions a multiple of 16
    PX = calloc(NPX > 0 ? NPX : 1, sizeof(pfx_t));
    MA_FUSE_MIN = opt_env("BONSAI_AGENT_FUSE_MIN", 1); if (MA_FUSE_MIN < 1) MA_FUSE_MIN = 1;
    MA_FUSE_WIN = opt_env("BONSAI_AGENT_FUSE_WIN", 1); if (MA_FUSE_WIN < 1) MA_FUSE_WIN = 1;
    MA_FUSE = opt_env("BONSAI_AGENT_FUSE", 1);   // default since 2026-12-07 (user decision 08:19Z): fused + 150 ms budget
    MA_FOLLOW = opt_env("BONSAI_AGENT_FOLLOW", 1);   // default since the 2026-12-07 laptop run: 16/16 exact, group admission 49.6 -> 10.9 s
    MA_SPF = opt_env("BONSAI_AGENT_SPF", 1); MA_SPF_MIN = opt_env("BONSAI_AGENT_SPF_MIN", 64);   // UIO shared prefill: default since 2026-12-13 (user, after 256/256 exact on the laptop); 0 reverts
    MA_CHUNK_MS = opt_env("BONSAI_AGENT_CHUNK_MS", 150);   // 0 = fixed chunks (BONSAI_AGENT_CHUNK)
    MA_SRF = opt_env("BONSAI_AGENT_SRF", 0);
    MA_CHUNK = opt_env("BONSAI_AGENT_CHUNK", 16); MA_FIFO = opt_env("BONSAI_AGENT_FIFO", 1);   // fifo default with the fused + 150 ms default (the measured config)
    if (PF && (MA_CHUNK < PF || MA_CHUNK % PF)) DIE("BONSAI_AGENT_CHUNK=%u: a multiple of %u", MA_CHUNK, PF);
    if ((!(PC.delta_ver == 2 || PC.delta_ver == 4) || !(PC.att_ver == 2 || PC.att_ver == 3) || PC.wr != 4) && MA_FUSE) {
        if (getenv("BONSAI_AGENT_FUSE") && *getenv("BONSAI_AGENT_FUSE")) DIE("BONSAI_AGENT_FUSE needs BONSAI_PF_DELTA 2|4, BONSAI_PF_ATT 2|3, BONSAI_PF_WR 4");
        MA_FUSE = 0; printf("[agents] fused passes off: prefill kernels other than PF_DELTA 2|4 / PF_ATT 2|3 / PF_WR 4\n");
    }
    MA_TEL = opt_env("BONSAI_AGENT_TEL", 0);
    MA_POLICY = opt_env("BONSAI_AGENT_POLICY", 0);
    MA_WIDTH = opt_env("BONSAI_AGENT_WIDTH", 0);
    MA_FG_ITL_PCT = opt_env("BONSAI_AGENT_FG_ITL_PCT", 0); MA_BG_MAX_PAUSE_MS = opt_env("BONSAI_AGENT_BG_MAX_PAUSE_MS", 0);
    { const char *e = getenv("BONSAI_AGENT_WIDTH_GAIN"); if (e) MA_W_GAIN = atof(e); e = getenv("BONSAI_AGENT_WIDTH_SOON_MS"); if (e) MA_W_SOON_MS = atof(e);
      e = getenv("BONSAI_AGENT_WIDTH_HOLD_MS"); if (e) MA_W_HOLD_MS = atof(e); }
    MA_SCHED = opt_env("BONSAI_AGENT_SCHED", 0);
    MA_ITL_MS = opt_env("BONSAI_AGENT_ITL_MS", 250); MA_ADMIT_AGE_MS = opt_env("BONSAI_AGENT_ADMIT_AGE_MS", 0);
    MA_CMIN = opt_env("BONSAI_AGENT_CHUNK_MIN", 16); MA_CMAX = opt_env("BONSAI_AGENT_CHUNK_MAX", 128);
    MA_SHORT_TOK = opt_env("BONSAI_AGENT_SHORT_TOK", 2048); MA_LONG_PCT = opt_env("BONSAI_AGENT_LONG_PCT", 50);
    if (PF && (MA_CMIN < PF || MA_CMIN % PF || MA_CMAX < MA_CMIN || MA_CMAX % PF)) DIE("BONSAI_AGENT_CHUNK_MIN/MAX=%u/%u: multiples of %u, min <= max", MA_CMIN, MA_CMAX, PF);
    if (MA_LONG_PCT > 100) DIE("BONSAI_AGENT_LONG_PCT=%u: 0..100", MA_LONG_PCT);
    MA_PAGED = opt_env("BONSAI_AGENT_PAGED", 0);
    MA_SHATT = opt_env("BONSAI_AGENT_SHATT", 0);
    MA_SHATT_VW = opt_env("BONSAI_AGENT_SHATT_VW", 1);   // default with STA since 2026-12-15 (user card; bit-identical to the 64-row tile, vw-20261215T073227Z); 0 reverts
    if (MA_SHATT && !MA_PAGED) { printf("[agents] BONSAI_AGENT_SHATT needs paged K/V (BONSAI_AGENT_PAGED=1): off\n"); MA_SHATT = 0; }
    printf("[agents] config: BONSAI_AGENT_PAGED=%d BONSAI_AGENT_SHATT=%d (as seen by the engine)%s\n", MA_PAGED, MA_SHATT,
           MA_SHATT ? (MA_SHATT_VW ? ": shared-tile attention on (k_attn_tps16/32/64 by run columns + k_attn_tpx), BONSAI_AGENT_SHATT_VW=1"
                                   : ": shared-tile attention on (k_attn_tps + k_attn_tpx)") : "");
    if (MA_SPF) printf("[agents] config: BONSAI_AGENT_SPF=1 min %u: shared prefill on (automatic common-prefix fork points)\n", MA_SPF_MIN);
    if (MA_PAGED) {
        MAXB = actx / 32; BLK_ROWS = (L - NREC) * 2 * 32 * KV; BLK_BYTES = (u64)BLK_ROWS * HD * 2;
        PX_CTX = actx & ~31u;   // prefix entries hold no K/V of their own: any length
        u64 nonkv = (NBLK = 0, ma_alloc(1, NA, actx, 0, 0));
        double used = smi_used_mib(), tot = smi_total_mib();
        u64 margin = (u64)opt_env("BONSAI_AGENT_MARGIN_MB", 200) << 20;
        u64 pool = getenv("BONSAI_AGENT_KV_MB") ? (u64)opt_env("BONSAI_AGENT_KV_MB", 0) << 20
                 : used >= 0 && tot > 0 && (tot - used) * 1048576.0 > nonkv + margin ? (u64)((tot - used) * 1048576.0) - nonkv - margin : 0;
        NBLK = pool / BLK_BYTES;
        if (NBLK < MAXB) {
            printf("[agents] ADMISSION REFUSED: paged K/V pool of %u blocks (%.0f MiB) cannot hold one agent's %u-token context (%u blocks); "
                   "%.0f MiB free, %.0f MiB needed besides the pool\n", NBLK, pool / 1048576.0, actx, MAXB, used >= 0 ? tot - used : -1.0, nonkv / 1048576.0);
            fflush(stdout); exit(3);
        }
        printf("[agents] paged K/V: blocks of 32 positions (%.2f MB), pool %u blocks = %.2f GB = %u tokens shared by %d agents (up to %u each)\n",
               BLK_BYTES / 1e6, NBLK, (double)NBLK * BLK_BYTES / 1e9, NBLK * 32, NA, actx);
    }

    // ---- admission: the whole reservation must fit the free VRAM (after the weights) minus a margin ----
    u64 shared, prefix, need = ma_alloc(1, NA, actx, &shared, &prefix);
    u64 per_agent = (need - shared - prefix) / NA;
    {
        double used = smi_used_mib(), tot = smi_total_mib();
        u64 margin = (u64)opt_env("BONSAI_AGENT_MARGIN_MB", 200) << 20;
        printf("[agents] plan: %d agents x %u context: shared %.3f GB + %d x %.3f GB per agent + prefix cache %.3f GB = %.3f GB; margin %.2f GB\n",
               NA, actx, shared / 1e9, NA, per_agent / 1e9, prefix / 1e9, need / 1e9, margin / 1e9);
        if (used >= 0 && tot > 0) {
            double fr = (tot - used) * 1048576.0;
            printf("[agents] VRAM: %.0f MiB used (weights + engine), %.0f MiB free\n", used, tot - used);
            if (need + margin > fr) {
                int fit = 0; for (int n = 1; n <= MA_MAX; n++) if (ma_alloc(1, n, actx, 0, 0) + margin <= fr) fit = n;
                u32 cfit = 0; for (u32 c = 256; c <= actx; c += 256) { NS = c / ATT_S_HOST; if (ma_alloc(1, NA, c, 0, 0) + margin <= fr) cfit = c; }
                NS = actx / ATT_S_HOST;
                printf("[agents] ADMISSION REFUSED: %d agents x %u context need %.0f MiB + %.0f MiB margin, %.0f MiB free. "
                       "At this context %d agent%s fit; %d agents fit with a context of %u.\n", NA, actx, need / 1048576.0, margin / 1048576.0,
                       fr / 1048576.0, fit, fit == 1 ? "" : "s", NA, cfit);
                fflush(stdout);
                exit(3);
            }
        } else printf("[agents] VRAM: nvidia-smi unavailable, no admission check\n");
    }
    u64 vb = ma_alloc(0, NA, actx, &shared, &prefix);
    if (MA_PAGED) {
        bfree = malloc(4ull * NBLK); bref = calloc(NBLK, 2);
        for (u32 b = 0; b < NBLK; b++) bfree[b] = NBLK - 1 - b;
        nfree = NBLK;
        u32 *btm = nvp_vram_mapped(((u64)MA_MAX * MAXB * 4 + 4095) & ~4095ull);
        for (int a = 0; a < NA; a++) {
            agent_t *A = &AG[a];
            A->bt = btm + (u64)a * MAXB; A->bt_va = (u64)(uintptr_t)A->bt; A->bth = calloc(MAXB, 4); A->nb = 0;
            for (u32 k = 0; k < MAXB; k++) A->bt[k] = 0;
        }
        for (u32 i = 0; i < L - NREC; i++) { PG_KC[i] = POOL + (u64)i * 2 * 32 * KV * HD * 2; PG_VC[i] = PG_KC[i] + (u64)32 * KV * HD * 2; }
    }
    ma_cand = nvp_sys(((u64)MA_MAX * ma_nc * 8 + 4095) & ~4095ull); ma_cand_va = (u64)(uintptr_t)ma_cand;
    TAB = nvp_vram_mapped(4096); TAB_VA = (u64)(uintptr_t)TAB; memset(TAB, 0, sizeof *TAB);
    MA_PICK_MS = opt_env("BONSAI_AGENT_PICK_MS", 100);
    u32 *infos = nvp_sys(((u64)32 * 4 * MA_MAX + 4095) & ~4095ull); memset(infos, 0, 32 * 4 * MA_MAX);
    hst = calloc(1, sizeof(struct State) + 16);
    for (int a = 0; a < NA; a++) {
        agent_t *A = &AG[a];
        A->ctx = actx; A->ns = NS; A->nc = ma_cslots_n(); A->nsl = ma_sslots_n();
        for (u32 i = 0; i < L - NREC && !MA_PAGED; i++) { A->kc[i] = A->kv + 2 * KVL * i; A->vc[i] = A->kc[i] + KVL; }
        A->info = infos + 32 * a; A->info_va = (u64)(uintptr_t)A->info;
        A->toks = calloc(actx + 16, 4); A->follow = -1;
        A->cs = calloc((size_t)ma_nc * 2, 4);
    }
    for (int i = 0; i < NPX; i++) PX[i].toks = calloc(PX_CTX + 16, 4);
    {   // engine key: model identity (file size + FNV-1a of the GGUF metadata: architecture, tokenizer, ...) + numeric settings
        u64 h = 1469598103934665603ull; for (u64 i = 0; i < G_data; i++) { h ^= G[i]; h *= 1099511628211ull; }
        snprintf(MA_KEY, sizeof MA_KEY, "model %llu/%016llx kv16 1 ring %d pf %u wr %d g %d delta %d prep %d att %d svprep %d rope %g/%u hb %u",
                 (unsigned long long)G_size, (unsigned long long)h, MA_RING, PF, PC.wr, PC.prep_g, PC.delta_ver, PC.prep_ver, PC.att_ver, SV_PREP, theta, NROT, HB);
    }
    printf("[agents] prefix cache: %d slot%s of up to %u tokens, %.3f GB; key %s\n", NPX, NPX == 1 ? "" : "s", PX_CTX, prefix / 1e9, MA_KEY);
    printf("[agents] %d agents, context %u each; shared buffers %.2f GB; per agent %.3f GB (DeltaNet/conv state %.3f, checkpoint %.3f, KV fp16 %.3f); "
           "total on the GPU %.2f GB (weights %.2f)\n", NA, actx, shared / 1e9, per_agent / 1e9, (ma_conv_bytes() + ma_s_bytes()) / 1e9,
           AG[0].ck_cs ? (ma_conv_bytes() + ma_s_bytes()) / 1e9 : 0.0, KVL * 2.0 * (L - NREC) / 1e9, (vb + BYTES) / 1e9, BYTES / 1e9);
    // ---- pushbuffer: per-agent prefill passes, then the lockstep passes by width ----
    PB.n = SEMR + 64; QP.used = 0;
    params_t p;
    MA_PROF = opt_env("BONSAI_AGENT_PROFILE", 0);
    MA_HASH_DONE = opt_env("BONSAI_AGENT_HASH_AT_DONE", -1);
    MA_SH_VERIFY = opt_env("BONSAI_AGENT_SHATT_VERIFY", 1);
    if (MA_PROF) { sv_n = 0; pf_launch_hook = sv_rec; }
    if (PF) for (int a = 0; a < NA; a++) {
        int keep = sv_n; if (a && MA_PROF) sv_n = -1; else if (!a && MA_PROF) mp_j0[21] = sv_n;
        agent_t *A = &AG[a];
        pf_ctx_t c = PC;
        if (A->nc != ma_cslots_n() || A->nsl != ma_sslots_n()) DIE("agent %d: state allocation does not match the prefill layout", a);
        c.st_va = A->st; c.conv0 = A->cslots; c.S0 = A->sslots; c.kcs = A->kc; c.vcs = A->vc;
        if (MA_PAGED) { c.kcs = PG_KC; c.vcs = PG_VC; c.kv_bt = A->bt_va; c.kv_blk = BLK_ROWS; }
        A->pf = seg_begin();
        pf_emit_pass(&c, PF);
        p = (params_t){0}; P_u64(&p, A->st); P_u64(&p, A->info_va); P_u32(&p, PF); P_u32(&p, PF); LA("k_sv_pf_adv", 1, 1, 32, 0, &p);
        seg_end(&A->pf);
        if (MA_PROF) { if (a) sv_n = keep; else mp_n[21] = sv_n - mp_j0[21]; }
    }
    u32 q0 = QP.used;
    for (int w = 1; w <= NA && w <= 4; w++) { mp_j0[w] = sv_n; S_MV[w] = seg_begin(); ma_emit_mv(w); seg_end(&S_MV[w]); mp_n[w] = sv_n - mp_j0[w]; }
    for (int w = 1; w <= 4 && w <= NA; w++) {   // host-picked candidates after a mat-vec pass (the head's input columns are still prepared)
        S_HC[w] = seg_begin();
        ma_gemvc("set", OUT, ma_logits, w);
        p = (params_t){0}; P_u64(&p, ma_logits); P_u32(&p, V); P_u32(&p, TOPK); P_u64(&p, ma_cand_va); LA("k_topk_partial", NB, w, 1024, 0, &p);
        seg_end(&S_HC[w]);
    }
    u32 q1 = QP.used;
    for (int w = 1; w <= ma_nwide(); w++) { mp_j0[4 + w] = sv_n; S_GM[w] = seg_begin(); ma_emit_gemm(w); seg_end(&S_GM[w]); mp_n[4 + w] = sv_n - mp_j0[4 + w]; }
    if (MA_PROF) {   // timestamp releases: one per launch of the largest recorded segment, + 1 (16 bytes: payload + GPU ns timer)
        if (sv_n >= SV_REC_MAX) DIE("agent profile: %d launches recorded, room for %d", sv_n, SV_REC_MAX);
        int mx = 0; for (int r = 0; r < MP_N; r++) if (mp_n[r] > mx) mx = mp_n[r];
        mp_ts = nvp_sys(((u64)(mx + 2) * 16 + 4095) & ~4095ull);
        mp_ts0 = PB.n;
        for (int j = 0; j <= mx; j++) {
            u64 va = (u64)(uintptr_t)mp_ts + 16ull * j;
            pb_mthd(&PB, 0, C06F_SEMAPHOREA, 4); pb_push(&PB, (u32)(va >> 32)); pb_push(&PB, (u32)va); pb_push(&PB, 0x7000u + j); pb_push(&PB, 0x2u);
        }
        mp_tslen = (PB.n - mp_ts0) / (mx + 1);
        sv_n = -1; pf_launch_hook = 0;   // fused passes built later are not recorded
        for (int r = 0; r < MP_N; r++) if (mp_n[r] < 0) mp_n[r] = 0;
    }
    // fused passes are built just before they run, in the room left after the static segments (needs about one
    // GEMM pass + one prefill pass of QMDs)
    DYN_PB = PB.n; DYN_QP = QP.used;
    if (QP.cap - QP.used < 3 * (QP.used - q1) / ma_nwide() + (2u << 20)) MA_FUSE = 0, DYN_QP = 0, printf("[agents] fused passes off: QMD pool full\n");
    if (PB.cap - PB.n < 65536) MA_FUSE = 0, DYN_QP = 0, printf("[agents] fused passes off: pushbuffer full\n");
    wmb();
    printf("[agents] pushbuffer %u dwords, QMD pool %u KiB of %u (mat-vec passes %u KiB, GEMM passes %u KiB); prefill %u; GEMM decode from %d agents\n",
           PB.n, QP.used >> 10, QP.cap >> 10, (q1 - q0) >> 10, (QP.used - q1) >> 10, PF, MA_GEMM_MIN);
    PB.n = 0;
    ma_sched_reset();
    printf("READY %u %u %d %u\n", V, actx, NA, PF); fflush(stdout);
    int pick_fresh = 0;
    for (;;) {
        ma_fg_update(); ma_pause_update(); ma_width_update();   // paused background agents (BONSAI_AGENT_POLICY) are no work to run: block for commands instead of spinning
        int any = 0, pw = 0; for (int a = 0; a < NA; a++) { if ((AG[a].state == 2 && !ma_paused(&AG[a])) || AG[a].state == 4 || AG[a].state == 5) any = 1; if (AG[a].state == 3) pw = 1; }
        // an agent that just got its candidates: give the host a moment (once per pass), so it does not miss
        // the next pass; a host that takes longer does not hold the other agents up again
        tl_sample();
        double tw = now_s();
        char *ln = line_get(!any ? -1 : pw && pick_fresh ? MA_PICK_MS : 0);
        { double d = (now_s() - tw) * 1e3; if (!any) tl_empty += d; else if (pw && pick_fresh) tl_pickw += d; }
        if (!ln) pick_fresh = 0;
        if (ln) { double tc = now_s(); ma_command(ln); tl_cmd += (now_s() - tc) * 1e3; continue; }   // drain all pending commands before the next pass
        if (MA_PAGED) { double ta = now_s(); ma_admit(); tl_adm += (now_s() - ta) * 1e3; }
        { int r = 0; for (int a = 0; a < NA; a++) r |= AG[a].state == 2; SW_PENDING = r; if (!r) SW_LAST = 0; }   // GPU idle counts only while work is ready
        ma_fg_update(); ma_pause_update(); ma_width_update();
        int ag[MA_MAX], w = 0;
        for (int a = 0; a < NA; a++) if (AG[a].state == 2 && !ma_needs_pf(&AG[a]) && !ma_paused(&AG[a])) ag[w++] = a;
        int fused = 0;
        {   // fused passes (MA_FUSE); an agent inside a fused window (wend) always finishes it with fused passes
            agent_t *P = NULL; int pa = -1;   // the prompt that waited longest (SRF: a short one first); a window in progress wins
            for (int a = 0; a < NA; a++) if (ma_needs_pf(&AG[a]) && (AG[a].wend || MA_FUSE) && (!P || AG[a].t0 < P->t0)) { P = &AG[a]; pa = a; }
            if (MA_SRF && MA_FUSE && P && !P->wend) {
                int wa = -1; for (int a = 0; a < NA; a++) if (AG[a].wend && ma_needs_pf(&AG[a])) wa = a;
                if (wa < 0) { int s = ma_next_joiner(NULL, 0); if (s >= 0) { P = &AG[s]; pa = s; } }
            }
            if (MA_POLICY) {   // a window in progress (not paused) wins, else the contract's order
                P = NULL; pa = -1;
                for (int a = 0; a < NA && !P; a++) if (AG[a].wend && ma_needs_pf(&AG[a]) && !ma_paused(&AG[a])) { P = &AG[a]; pa = a; }
                if (!P && MA_FUSE) { int s = ma_pol_joiner(NULL); if (s >= 0) { P = &AG[s]; pa = s; } }
            }
            if (MA_SCHED && P && !P->wend) P = NULL;   // work-conserving policy: separate passes (a started window finishes)
            if (P && (P->wend || (w >= 1 && w >= MA_FUSE_MIN && w <= 14))) {
                int f = w <= 14 ? w : 0;   // too wide to share a pass: finish the window on its own
                ma_fused_pass(ag, f, P, pa);
                fused = f;
            }
            // fused + a budget (AFUSE 1 with ACHUNK auto <ms>): the other joiners, oldest first, also get separate
            // prefill passes worth <ms> per iteration, so a queue of joiners does not wait for one at a time
            if (fused && MA_CHUNK_MS > 0) {
                u32 budget = pf_ms_ema > 0 ? (u32)(MA_CHUNK_MS / pf_ms_ema) : 1; if (!budget) budget = 1;
                if (MA_SRF) {   // the oldest other joiner keeps moving: one pass, then the short ones
                    int o = ma_next_joiner(P, 1);
                    if (o >= 0 && o != ma_next_joiner(P, 0)) {
                        double t = now_s(); ma_pf_pass(&AG[o], o); t = (now_s() - t) * 1e3;
                        pf_ms_ema = pf_ms_ema > 0 ? 0.8 * pf_ms_ema + 0.2 * t : t; budget = budget > 1 ? budget - 1 : 1;
                    }
                }
                while (budget) {
                    int o = ma_next_joiner(P, 0);
                    if (o < 0) break;
                    while (budget && ma_needs_pf(&AG[o]) && !AG[o].wend) {
                        double t = now_s(); ma_pf_pass(&AG[o], o); t = (now_s() - t) * 1e3;
                        pf_ms_ema = pf_ms_ema > 0 ? 0.8 * pf_ms_ema + 0.2 * t : t; budget--;
                    }
                }
            }
        }
        if (!fused && MA_SCHED) {   // work-conserving: prefill passes to fill the inter-token target, by class share
            u32 n = MA_CMAX / (PF ? PF : 1);
            if (w) {
                double room = MA_ITL_MS - dec_ms_ema;
                u32 k = pf_ms_ema > 0 && room > 0 ? (u32)(room / pf_ms_ema) : 0;
                u32 lo = MA_CMIN / (PF ? PF : 1); n = k < lo ? lo : k > n ? n : k;
            }
            for (u32 k = 0; k < n; k++) {
                int a = ma_wc_pick(); if (a < 0) break;
                int lng = AG[a].np - AG[a].pos > MA_SHORT_TOK;
                double t = now_s(); ma_pf_pass(&AG[a], a); t = (now_s() - t) * 1e3;
                pf_ms_ema = pf_ms_ema > 0 ? 0.8 * pf_ms_ema + 0.2 * t : t;
                if (lng) ss_pf_long++; else ss_pf_short++;
            }
            w = 0; for (int a = 0; a < NA; a++) if (AG[a].state == 2 && !ma_needs_pf(&AG[a]) && !ma_paused(&AG[a])) ag[w++] = a;
        } else if (!fused) {   // the separate passes, as without fused passes: prefill passes, then everyone ready
            int pf1 = -1;   // fifo: the prompt that waited longest (SRF: a short one first, the oldest gets one pass too)
            if (MA_FIFO) pf1 = ma_next_joiner(NULL, 0);
            if (MA_FIFO && MA_SRF) {
                int o = ma_next_joiner(NULL, 1);
                if (o >= 0 && o != pf1) { double t = now_s(); ma_pf_pass(&AG[o], o); t = (now_s() - t) * 1e3; pf_ms_ema = pf_ms_ema > 0 ? 0.8 * pf_ms_ema + 0.2 * t : t; }
            }
            u32 per = MA_CHUNK / (PF ? PF : 1), budget = 0;   // budget: adaptive, prefill passes left this iteration
            if (MA_CHUNK_MS > 0 && w) { budget = pf_ms_ema > 0 ? (u32)(MA_CHUNK_MS / pf_ms_ema) : 1; if (!budget) budget = 1; per = budget; }
            for (int a = 0; a < NA; a++) {
                if (MA_FIFO && a != pf1) continue;
                if (ma_paused(&AG[a])) continue;
                for (u32 k = 0; k < per && ma_needs_pf(&AG[a]) && !AG[a].wend; k++) {
                    double t = now_s(); ma_pf_pass(&AG[a], a); t = (now_s() - t) * 1e3;
                    pf_ms_ema = pf_ms_ema > 0 ? 0.8 * pf_ms_ema + 0.2 * t : t;
                    if (budget && !--budget) break;
                }
                if (MA_CHUNK_MS > 0 && w && !budget) break;   // the iteration's prefill time is used up
            }
            w = 0; for (int a = 0; a < NA; a++) if (AG[a].state == 2 && !ma_needs_pf(&AG[a]) && !ma_paused(&AG[a])) ag[w++] = a;
        }
        if (!w) continue;
        double tp = now_s();
        if (!fused) {
        int gemm = w >= MA_GEMM_MIN || w > 4;
        ma_table(ag, w);
        wmb();
        ma_shatt_verify(ag);
        int hc = 0; for (int j = 0; j < w; j++) if (AG[ag[j]].pick) hc = 1;
        int wg = w > MA_GEMM_PAD ? w : MA_GEMM_PAD;
        if (mp_left && gemm) mp_run(4 + wg, S_GM[wg]);
        else if (mp_left && !hc) mp_run(w, S_MV[w]);
        else {
        if (gemm) sub(S_GM[wg]); else { sub(S_MV[w]); if (hc) sub(S_HC[w]); }
        sem_submit_wait("lockstep pass");
        }
        double dm = (now_s() - tp) * 1e3;
        ma_passes_w[w]++; ma_ms_w[w] += dm;
        if (!hc) ma_wt_note(w, dm);
        ss_dec_pass++; ss_dec_ms += dm; dec_ms_ema = dec_ms_ema > 0 ? 0.7 * dec_ms_ema + 0.3 * dm : dm;
        tl_dec += dm; pz_np++; tl_dec_n[w]++; tl_dec_ms[w] += dm; tl_gemm_n += gemm;
        for (int j = 0; j < w; j++) { tl_cls_ms[AG[ag[j]].bg] += dm / w; tl_cls_tok[AG[ag[j]].bg]++; }
        if (w < tl_live()) { tl_narrow_n++; tl_narrow_ms += dm; }
        }
        for (int col = 0; col < w; col++) {
            int a = ag[col];
            agent_t *A = &AG[a];
            A->sg = 0;
            u32 pb = A->info[0], tok = A->info[4];
            if (pb != A->pos) DIE("agent %d: pass at pos %u, expected %u", a, pb, A->pos);
            A->pos = A->info[2];
            ma_reached(A);
            ss_kv_pos += pb + 1;
            if (pb + 1 < A->np) { pol_tok++; continue; }   // still inside the prompt
            ss_dec_tok++;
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
