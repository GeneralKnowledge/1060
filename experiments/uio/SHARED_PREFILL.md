# UIO priority 1: shared prefill across agents

*2026-12-13, design v0.1 + toggle `BONSAI_AGENT_SPF` (default ON since 2026-12-13 16:04Z, user decision after bundle 1: 256/256 exact; `BONSAI_AGENT_SPF=0` reverts) (branch claude/project-thread-4wmynb, from the frozen STA branch ic3som 9af7e09). Host-side only: no kernel, no cubin change. This is CCI roadmap Phase 1, item 1.*

## What exists, and what is missing

| Mechanism | What it shares | Who decides the fork point | Limitation |
|---|---|---|---|
| Prefix cache (`ASEQ … K k`, `PPIN`) | An agent saves K/V [0, k) + recurrent state at k. Later agents start from it | The **client** names k | Sequential only: the entry must already exist when the next agent starts |
| FOLLOW (default since 12-07) | An agent waits for another agent that is *about to save* its prefix | The **client** names k, and only one k per request | The server only names the end of the system prompt. Nested sharing (system prompt → shared document → private question) and prefixes the client did not anticipate are computed once per agent |
| STA (opt-in) | Attention reads of shared *physical* K/V blocks during decode | Block identity | Agents that prefilled the same prefix themselves hold different blocks, so STA does not see them as shared |

**The gap is automatic, exact detection.** When several requests overlap, the engine should find the longest token prefix they share and prefill it once. Then fork every agent at the boundary, and compute only the private suffixes. The engine should not depend on the client knowing where the shared part ends.

## Definitions and safety contract

Sharing is only allowed for **identical tokens at identical positions** (CCI safety contract). Near-identical text, the same chunk at another position, or a common *suffix* can never be shared exactly: RoPE positions and the causal state differ. So "overlapping prompts" means a common *token prefix* here, and nothing else.

A **fork point** c for agents A (follower) and B (leader) satisfies:
1. `A.toks[0, c) == B.toks[0, c)`, compared on token ids over the whole range.
2. c is a prefill pass boundary (a multiple of PF = 16), and a whole K/V block (a multiple of 32) when paged. These are the same rules as `ASEQ … K`. Prefill windows then start at c in the follower exactly as they would have in a solo run.
3. c < A.np and c < B.np: the follower still has at least one prompt token to process, and the point lies inside the leader's prompt.
4. B has not yet passed c: c > B.pos, or c > B's own fork point if B is itself waiting. **This is the hybrid-model restriction.** A K/V prefix could be shared after the fact, but Bonsai's DeltaNet state at c only exists at the moment B is there. A pure transformer would not need condition 4 (see "Late join" below).
5. c ≥ A.pos + `BONSAI_AGENT_SPF_MIN` (default 64 tokens). Waiting for a 16-token overlap costs more latency than it saves.

**Exactness argument.** The follower continues from a snapshot that holds K/V [0, c) and the state at c. That is exactly what the existing prefix path (`how = prefix`) does, and that path is already exact vs computing (FOLLOW 16/16 exact on 12-07, prefix reuse exact since 12-06). The prefill kernels are per-position invariant (checked for k_delta_pf2, conv, attn_fl, combine and the per-column GEMM, multi-agent-scale notes). Their output does not depend on where a pass starts, so the follower's [c, np) equals its solo [c, np). Nothing new is computed in a new way; only *who* computes [0, c) changes. **Expected result: ids identical to solo, i.e. exact. Near-ties allowed in advance: none.**

## Algorithm (built)

At `AGEN a` (`ma_follow_check`), with `BONSAI_AGENT_SPF=1`:

1. For every other agent B that is prefilling (state 2, pos < np) or waiting to follow (state 5), compute the longest common prefix of A's and B's prompts and round it down to a legal fork point c (rules 2, 3 and the prefix-slot length limit).
2. Keep B as a candidate if c > B's start (rule 4) and c ≥ A.pos + MIN (rule 5). The candidate with the largest c wins. On ties, the explicit `K` save point of FOLLOW wins (it is the existing path). After that, the leader furthest ahead wins.
3. Add c to B's list of **save points** (up to 8 per agent; `K` from ASEQ is one of them). If B is inside a fused prefill window that would run past c, the window is cut at c. This is the same cut the window builder makes for a `K` point.
4. A waits (state 5) for B's point c. When B reaches c (`ma_reached`), B saves a prefix entry. Every follower waiting for exactly that point takes it (copy of the state, shared K/V blocks when paged). If nobody waits for an automatic point any more (every follower stopped), B skips the save, so automatic points never evict a cache entry for nothing.
5. B stops or cannot save: its followers compute the prefix themselves. This is FOLLOW's fallback; the result is still exact.

Because a follower can itself be a leader (step 1 accepts state-5 agents), **nested sharing** falls out. Take 16 agents: one system prompt S, four groups each with their own document D_g, and private questions Q_i. S is computed once, each D_g once, and each Q_i once:

```
agent 0: S D0 Q0          (leader: save points |S|, |S D0|)
agents 1-3: follow 0 at |S D0|
agent 4: follow 0 at |S|, then leader of group 1 at |S D1|
agents 5-7: follow 4 at |S D1|        ... and so on
```

Prefill tokens computed: |S| + 4·|D| + Σ|Q_i|, against 16·(|S|+|D|) + Σ|Q_i| for independent prefill, and |S| + 16·|D| + Σ|Q_i| for today's FOLLOW with the server's system-prompt hint.

**Physical sharing feeds STA.** Followers in paged mode reference the leader's K/V blocks, so shared prefixes found by SPF are also seen by shared-tile attention during decode. Without SPF, two agents with an identical prefix that no client named hold separate blocks, and STA has nothing to share.

**Off is unchanged.** With `BONSAI_AGENT_SPF=0` (the default), an agent's save-point list only ever holds the one `K` point from ASEQ. The code then takes exactly the old path: same save, same release, same window cuts.

Controls: env `BONSAI_AGENT_SPF` (0), `BONSAI_AGENT_SPF_MIN` (64), and the command `ASPF [0|1 [min]]`, which replies `OK spf on min points follows took saved_tok late fallback`:
- points: automatic save points added
- follows: agents that waited on one
- took: followers that started from the shared snapshot
- saved_tok: prefill tokens not computed
- late: arrivals that shared ≥ MIN tokens with an agent that had already passed the point (the hybrid restriction, measured)
- fallback: followers that had to compute after all

`late` measures how much a pure transformer, or periodic state checkpoints, would add.

## Saved entries: what is stored, lifetime, invalidation (user review 2026-12-13 18:31Z)

Shared prefill hands a prefix over in one of two ways. A **live follow** happens when the follower waits and takes the leader's state the moment the leader reaches c. An **entry** is a saved copy that later arrivals use; W3, W5 and W6 rely on entries, and all of this is the existing prefix cache in `multi_agent.h` (`px_save` / `px_find` / `px_xfer`).

- **What an entry holds.** It is a snapshot of one agent after exactly n prompt tokens:
  - The K/V of positions [0, n) of every attention layer. With paged K/V these are references to the leader's 32-position blocks, with each block's refcount raised (`pg_px_take`). Without paging they are copies.
  - The recurrent state at n, copied: the DeltaNet slot and both conv parity slots.
  - The n tokens themselves, and the engine key. The key is the model file size, a hash of the GGUF metadata (which includes the tokenizer), and every setting that changes the numbers: KV precision, prefill width, kernel versions, state layout and rope.
- **When it is written.** When the leader reaches a save point c in `ma_reached`. This happens only if c is an explicit K point or some agent is waiting for c. Fork points are multiples of 32 when K/V is paged, so an entry never ends inside a partly written block.
- **Immutability.** Nobody reads an entry in place.
  - A consumer copies the recurrent state into its own slots. Paged K/V blocks are shared read-only, and the consumer writes positions ≥ n into its own new blocks.
  - A block that would be written while shared is copied first (`pg_trunc` copy-on-write; there is a counter for it).
  - A slot being rewritten is marked invalid (`used = 0`) until the copy is complete.
- **Lookup.** At ASEQ, `px_find` picks the longest entry whose key matches and whose n tokens equal the request's first n tokens, and which leaves at least one token to compute. An exact token match plus an exact key match is the whole identity test, so an entry cannot be applied to a different model, a different setting or a different text.
- **Lifetime.** Entries live in `BONSAI_PREFIX_SLOTS` slots; the benchmark uses 4 and the maximum is 8.
  - LRU on save: a new entry replaces the least recently used slot that isn't pinned. `PPIN` pins an entry so it is never evicted.
  - Pool pressure (paged): `pg_reclaim` frees idle agents' cached conversations first, then the least recently used unpinned entries.
  - `PCLEAR` drops all entries, and a process restart drops everything.
- **Invalidation.** Entries are never mutated, so there is nothing to invalidate in place. A change of model or settings changes the key, so old entries stop matching. Eviction removes an entry, and the next arrival either computes the prefix itself or follows a live leader.
  - Not handled, and not needed today: weights changing under a running process (not possible in the engine).
- **The hybrid limit.** A late arrival can use a prefix that a leader has already passed only if an entry was saved at that point. Without one, the DeltaNet state at c is gone and the arrival is counted as `late`. On a pure transformer (Qwen3), K/V alone is the whole state, so this restriction disappears.
- **Tests.**
  - `spf_selftest` (CPU) checks the planner: follows, `late` counting, leader and follower stops, and no orphan entries.
  - `spf_bench.py` checks exactness against solo runs on the GPU. W3 is half the agents arriving late. W5 has arrivals spread over the whole run, so one entry serves many arrivals over time. W6 has 4 documents with interleaved arrivals, so entries compete for the slots.

## What this does not do (and why)

- **Late join.** This would mean sharing a prefix that a running agent has *already* computed. For attention-only models it is cheap and exact: K/V [0, c) are immutable, so the follower takes the leader's blocks and continues. For Bonsai it needs the DeltaNet + conv state at c, which no longer exists. The options are periodic state checkpoints during long prefills (50 MB per checkpoint on the 9B) or recomputation. This belongs on the Qwen3-1.7B control model (priority 2 and the full-precision benchmark), where it should be the first new mechanism tested.
- **Private-suffix prefill over a shared context.** This is CCI Phase 1 item 2: STA-style tiles for several agents' private prefill chunks. It needs a prefill attention kernel with its own exactness proof (MR = 64 rows are already full with 16 tokens × 4 heads). The STA kernel is frozen, so this is design only.
- **Batching different agents' suffix prefill into one pass.** That is weight sharing across joiners (fused passes do it for decode columns today). It is a scheduling item for priority 3 (adaptive execution).

## Benchmark (`spf_bench.py`, part of `run_uio1.sh`)

Bonsai-9B Q2_0, paged K/V, 16 agents, uniform kernels (`AGEMM 1 16`) so that ids do not depend on who else runs. Each workload is run with FOLLOW hints as the server sends them (end of the system prompt) and:

| Arm | Settings |
|---|---|
| A, solo | Each prompt alone, prefix cache cleared: the reference ids |
| B, independent | All at once, `AFOLLOW 0`, `ASPF 0`, no hints |
| C, today's default | All at once, `AFOLLOW 1`, server hints |
| D, shared prefill | All at once, `AFOLLOW 1`, `ASPF 1`, server hints |
| D + STA | D with `BONSAI_AGENT_SHATT=1` (same engine run as a second pass) |

Workloads:
- **W1 flat:** shared system prompt + a shared ~2K document in the user message + a private question. The server hint only covers the system prompt.
- **W2 nested:** 4 groups × 4 agents, the structure above.
- **W3 staggered:** like W1, but agents arrive every few passes, so some join while the leader is mid-prefill and some after it has passed the point (this exercises `late`).
- **W4 no overlap:** private prompts only, to measure the overhead of the LCP checks (expect none).

Reported per arm: ids vs solo, classified **exact / near-tie / genuine** (top-2 gap, `compare_shatt_ids.py`-style), prefill tokens computed (ASCHED pf_tok), prefill GPU ms, TTFT min/median/p95/max, wall, aggregate tok/s and the ASPF counters. Evidence level: laptop measurement, one session, interleaved arms.

**Exit condition (roadmap Phase 1):** a measured end-to-end TTFT and GPU-time benefit on W1/W2 with every agent exact vs solo, and no slowdown on W4.
