# Integration results (PR #28, branch claude/project-thread-gkdu7e)

Sections 1-7 describe the code on this branch, measured up to 2026-12-07 16:04Z (final live modes profile, 2fce64c),
and stay as that history. Section 8 is the PTQ1_0 repack (PR #32), merged into this line in merge wave 1. Section 9
summarises newer laptop results from open draft PRs that are **not merged here** (#33, #34); each row names its PR.

GTX 1060 Max-Q 6 GB laptop, driver 550, Bonsai-2-9B Q2_0 (trunk) + PQ2_0-MTP (MTP layer) unless stated. Every number
below was measured on the laptop (run directory and commit given). Nothing is estimated unless marked **projected**.
This file replaces the earlier per-bundle log. Superseded figures were removed: the 170/207 tok/s engine-level agent
numbers, the 14-20 s joins and the 08:22Z "8 x 8704 interactive" figures (old joins and decode metric) all predate the
agent table, fused joins and paged K/V. The current 8 x 8704 interactive pick is in section 3.

## 1. Defaults on this branch

| Area | Default | Revert | Evidence |
|---|---|---|---|
| MTP layer | 4-bit (Q4_0 requant of the Q8 layer) | `BONSAI_MTP_Q4=0` | TUNE_RESULTS run 7: decode 1.077x short, 1.111x after 8K, 13/13 exact |
| MTP drafts per pass | adaptive 1 or 2 (`BONSAI_ND_ADAPT`, acceptance EMA + measured pass times; not on the 27B one-slot path) | `BONSAI_ND_ADAPT=0` (fixed `BONSAI_ND`) | 078i97 A/B vs fixed ND1, 3 rounds: short 1.010x, after 8K 1.106x, after 16K 1.111x, 18/18 texts identical (MTP_FORK_COMPARE.md) |
| Prefill attention | V staged in shared memory (`BONSAI_PF_ATT=3`) | `=2` | bit-identical; 30K TTFT 1.046x |
| Prefill DeltaNet | v4 (`BONSAI_PF_DELTA=4`) | `=2` | bit-identical; TTFT 2K 1.043x, 16K 1.037x |
| Prefill activation scales | **per 64 (lossy, user decision 10:23Z)** for Q2_0; per 32 for PTQ1_0 (merge wave 1; PR 32's 9B per-64 is opt-in, `BONSAI_PF_SCALE=64`) | `BONSAI_PF_SCALE=32` | TUNE_RESULTS run 12 (quality checked); section 5 below |
| PTQ1_0 (PR 32, merged in wave 1) | decode `k_ptq1d_r8` with `mul3`; prompt GEMM full-block `k_ptq1g16w4` (wave 1: exact vs this branch before the merge; PR 32's half-block `k_ptq1h16r2w4` is opt-in); 3-4 agents `k_ptq1ra3/ra4` (exact per column); 9B with MTP: slot ring + adaptive drafts, `k_ptq1c2` verify, `k_ptq1ra3` 2-draft pass | `BONSAI_AGENT_PTQ1_RS=0`, `BONSAI_PTQ1_RS=0`, `BONSAI_PTQ1_VEC2=1`, `BONSAI_SV_RING=1`; opt in to PR 32's prompt path with `BONSAI_PF_PTQ1G=k_ptq1h16r2w4 BONSAI_PF_SCALE=64` | section 8 below |
| Agent mode | fused joins + 150 ms prefill budget, FIFO; shared-prefix follow; PF_DELTA 4 / PF_ATT 3 (jwfxb5 5dd2010, exact, +2-3%); scales 32 | `BONSAI_AGENT_FUSE=0` etc. | user decision 08:19Z |
| Opt-in only | paged K/V (`BONSAI_AGENT_PAGED=1`), short-joiners-first (`BONSAI_AGENT_SRF`), fused windows (`BONSAI_AGENT_FUSE_WIN`), 27B MTP | | sections 3-4 |

## 2. One conversation: fork vs ours (run_table.sh, ad574a3, `table_runs/20261206T2357Z`, PASS)

The same client-side measurement for both servers (`table_bench.py`): 4 chat prompts, greedy, thinking off, 256
tokens, 3 interleaved rounds, median of round medians. Fork = PrismML llama-server `prism-d7b289683`, `-ngl 99 -fa 1`.

| Row | tok/s |
|---|---:|
| Fork plain / + MTP 1 draft / + MTP 2 drafts (daily setup) | 31.5 / 57.9 / 67.7 |
| Ours plain / MTP 1 draft / MTP 2 drafts | 56.3 / **77.9** / 76.5 |

| Time to first token | Fork | Ours |
|---|---:|---:|
| ~232 tokens | 0.88 s | 0.87 s |
| ~30K tokens (one sample each) | **131.6 s** | 148.5 s at ad574a3 |

Since that run, three prefill defaults were added: PF_ATT=3 (30K 1.046x), PF_DELTA=4 (~1.04x) and per-64 scales.
The 30K TTFT has **not been re-measured** with all three together. Ours MTP equals ours plain on 12/12 texts.
Where 30K time goes (prefill_profile.py): TTFT(N) = 3.381 ms·N + 51.36 ns·N²; attention is ~49% of a pass at 30K
depth. Grouping 64-256 prompt tokens per attention launch was **not built**, because the K/V re-read is only ~6.5 of
~103 ms per pass.

## 3. Several conversations (agent engine): throughput potential vs interactive suitability

Live laptop profile, `autotune.py --modes-only` (run_night part "modeslive", 3358e83, `night_runs/20261207T1227Z`,
job 21, PASS, 0 Xid). Decode tok/s is the steady state while all agents generate.

Where each row comes from:
- **Contiguous rows:** agent counts 1, 2, 3, 4, 8, 16, each at the context that fits in VRAM. Each agent owns its
  whole context from the start.
- **Paged rows:** `--paged-configs` (16:16384, 16:8192, 8:32768). The agents share one pool of 32-token blocks.
  "Pool" is the total; "pool / agents" is each agent's share when every conversation is long at once.

| agents x ctx | K/V layout (source) | pool (pool / agents) | total decode tok/s | per agent | ids vs one agent | join TTFT, 4K prompt | capacity rule (>= 8K each) |
|---|---|---|---:|---:|---|---:|---|
| 1 x 90880 | contiguous (fit) | - | 57.0 | 57.0 | exact | - | yes |
| 2 x 44032 | contiguous (fit) | - | 96.2 | 48.1 | near-tie (accepted) | 6.72 s | yes |
| 3 x 28160 | contiguous (fit) | - | 112.7 | 37.6 | near-tie (accepted) | 7.13 s | yes |
| 4 x 20480 | contiguous (fit) | - | 111.6 | 27.9 | near-tie (accepted) | 7.49 s | yes |
| 8 x 8704 | contiguous (fit) | - | 177.2 | 22.1 | near-tie (accepted) | 8.9 s | yes |
| 16 x 2816 | contiguous (fit) | - | 221.2 | ~13.8 | near-tie (accepted) | | **no** (2816 < 8192) |
| 16 x 16384 | paged (--paged-configs) | 52320 (3270) | 220.4 | ~13.8 | near-tie (accepted) | 6.85 s | **no** (3270 < 8192) |
| 16 x 8192 | paged (--paged-configs) | 52608 (3288) | 221.3 | ~13.8 | near-tie (accepted) | | **no** |
| 8 x 32768 | paged (--paged-configs) | 78688 (9836) | 176.7 | ~22 | near-tie (accepted) | ~8.9 s | yes |

Longest pause of a running conversation during a join: 0.06-0.18 s in every row. A 300 ms join budget changed
nothing (within 0.3%): a single joiner rides in the fused passes, which carry 16 - w prompt tokens each, and the
budget only affects the other joiners.

Join variant `BONSAI_AGENT_FUSE=0` (separate 16-token prompt passes under the 150 ms budget). Measured in job 24
(41a4c50, `night_runs/20261207T1355Z`, 0 Xid), capacity-eligible rows only:

| agents x ctx | K/V | total tok/s | ids vs one agent | join TTFT (4K) | running agents before -> during join | longest pause |
|---|---|---:|---|---:|---|---:|
| 2 x 44032 | contiguous | 96.1 | **exact** | 4.3 s | 58.5 -> 11.2 | 0.13 s |
| 3 x 28160 | contiguous | 112.3 | **exact** | 4.51 s | 49.3 -> 10.7 | |
| 4 x 20480 | contiguous | 111.5 | **exact** | 4.85 s | 38.2 -> 10.0 | |
| 8 x 8704 | contiguous | 176.9 | near-tie (GEMM trunk) | 5.5 s | 23.4 -> 8.8 | 0.15 s |
| 8 x 32768 | paged | 176.2 | near-tie (GEMM trunk) | 5.51 s | 23.2 -> 8.8 | |

Job 27 (42846ac) repeated this: FUSE=0 joins 4.12 / 4.33 / 4.69 s at 2 / 3 / 4 agents (exact) and 5.34 / 5.35 s at
8 x 8704 / 8 x 32K paged. The opt-in `BONSAI_AGENT_FUSE_TOPUP=1` joined 5-10% faster, but it failed the multi-agent
thread's exactness check (5/8), so it is not a join variant until fixed. Since job 27 the agent engine's prefill
passes use PF_DELTA 4 / PF_ATT 3 (jwfxb5 5dd2010): ids exact vs 2/2, aggregate +2-3%, join TTFT ~1 s lower.

Same totals, exact output at 2-4 agents, joins 35-40% faster. The cost: running conversations slow further while
someone joins (9-11 tok/s instead of 16-21).

**Throughput potential:** 220 tok/s total with 16 agents. That is a capacity figure for batch work. It does not by
itself make 16 agents suitable for interactive use (section 4).

**Picks (live profile, 2fce64c, run 20261207T1551Z):**
- single = one conversation, ctx 65536.
- throughput = 16 x 16384 paged, 221.1 tok/s total (most total decode).
- **interactive = 8 x 8704 contiguous with `BONSAI_AGENT_FUSE=0` joins: 177.8 tok/s total, 22.2 per agent, join TTFT
  5.27 s for a 4096-token prompt, running agents 23.75 -> 9.0 tok/s during the join, longest pause 0.19 s.**
  Rule: per-agent steady decode >= 12 tok/s, join TTFT <= 8 s, longest pause <= 3 s, contiguous K/V
  (`--interactive-kv contiguous`, user decision 15:50Z: each agent owns its memory, so a short request waits at most
  ~31 s behind a long prompt and never on a shared pool, section 4). Paged K/V stays for the throughput mode.
  History: job 21 (fused joins only) picked 3 x 28160 because both 8-agent rows joined in 8.9 s; job 24 (any layout)
  picked 8 x 32768 paged, which section 4 shows can hold short newcomers ~2 min behind a 26K-token prompt.
  Other rows of the final run matched job 24 within ~0.5%; 16-agent longest pauses 0.22 s.

**What the 8K rule guarantees:** it is an admission/capacity bound, not a promise that each conversation always has
8K of resident K/V without waiting. With paged K/V a request reserves prompt + max_tokens blocks when it starts.
A running generation never loses its blocks. A new request waits (oldest first) while the pool is short, and idle
agents' cached conversations are freed to make room; their next turn re-reads its history.

## 4. Shared pool under correlated demand (pool_pressure.py)

**S1:** all agents run turns back to back (1024 new tokens + 128 generated per turn), so every conversation grows at
once. **S2:** two agents send prompts of 80% of their context while the others run short turns (256 + 64).
Run 08122c9 (job 15, `night_runs/20261207T0856Z`), SRF A/B 48802fc (job 18, `night_runs/20261207T1014Z`).

| config | S1 first token p50 / p95 / max | S1 decode | S1 waits | S2 short turns, p95 during the hogs |
|---|---|---:|---|---:|
| 16 x 16384 paged | 52 / **204** / 262 s | 15.8 tok/s each | 15 turns waited, pool down to 0 free | |
| 16 x 8192 paged | about the same | | | |
| 8 x 32768 paged | 15 / 37 / 49 s | 23.6 | none | **135 s** |
| 8 x 8704 contiguous | 14 / 37 / 49 s | 23.7 | none | 31 s |

- 16 agents look fine with ordinary joins but fail under correlated growth. Past ~3.3K tokens each, turns wait for
  blocks, and reclaimed conversations re-read their whole history. This is why the capacity rule exists.
- Longest pause of a generating turn: ~0.24 s everywhere (job 18, measured within a turn). Job 15's "262 s" was the
  wait for the next turn, which is first-token time.
- S2 on 8 x 32K is a scheduling effect, not a pool shortage (723 blocks free, no waits). With oldest-first joins and
  no agent decoding, only the oldest joiner (the 26K hog) gets prefill, so short turns wait for its whole prompt.
  The hog on 8 x 8704 is only 7K, hence 31 s.
- **Short joiners first (`BONSAI_AGENT_SRF=2048`, opt-in), job 18:** short-turn p95 during the hogs fell from 135 to
  9.9 s (paged) and from 31 to 9.9 s (contiguous). But the hogs starved (first token up to 332 s), one short turn
  took 334 s (most likely a reclaimed history, too long to count as short), and S1 p95 rose from 37 to 43 s.
  **Stays off.** A fair version would need aging and is not built.

## 5. Correctness

- **Kernels:** after every merge the cubin was rebuilt with NVRTC 12.6, which reproduces each branch's committed
  cubin bit for bit. All existing kernels are byte-identical except where a branch deliberately changed one
  (recorded in the merge commits). No kernel spills.
- **Single-conversation engine checks with per-64 scales** (run_serve.sh ENGINE_ONLY, 3358e83, job 21; `serve_check`):
  - greedy = bonsai_pascal 64/64; prompt reuse and checkpoints PASS; 4-column prompt passes PASS; fp32 K/V PASS;
    context limits PASS.
  - CORRECTNESS **23 exact / 4 near-tie / 0 genuine**.
  - Monitor-only French/Chinese 3 / 0 / 1: the genuine one is the fp32-K/V French prompt.
  - The fp32 arbiter (CPU, 5-10 min per split) exceeded the 45 min part limit. It is informational and now off by
    default in run_night.
- **Agents vs one agent alone.** Near-tie rule: both top-2 gaps < 0.1 nats, logits within 0.1, picks in each other's
  top 2.
  - 8 and 16 agents (GEMM trunk): 8 agents 2 exact / 4 near-tie / 2 just past the line (logit diff 0.101 / 0.111,
    top-2 swap); 16 agents 8 exact / 8 near-tie. **Accepted by the user 08:15Z.**
  - 2-4 agents: while a newcomer's prompt is read, the running agents are decoded by the 16-column GEMM in fused
    passes. Over 256 tokens: en@68 (gaps 0.013 / 0.027, diff 0.073) and fr@59 (0.067 / 0.074, 0.086) are near-ties;
    zh@92 at 4 agents is a top-2 swap at gap 0.004 / 0.014 with diff 0.107, just past the line.
  - The `BONSAI_AGENT_FUSE=0` control is **exact** at 2, 3 and 4 agents, so fused joins are the only cause.
    **Accepted by the user 11:05Z** (`--agent-split-ok 2,3,4,8,16`).
- **HTTP-level agent difference** (one prompt, char 51): the plain server's checkpoint pass boundary, near-tie
  (gaps 0.039 / 0.016, diff 0.075). Closed.
- **Autotune 65K context:** validated end to end (requested = selected = 65536, 65472 tokens filled, profile used by
  the next `serve.py --profile auto`).

## 6. Decided and closed

- Interactive layout: 8 x 8704 contiguous (user decision 15:50Z, live profile 2fce64c).
- Not built or removed: larger attention groups (section 2), prep chain (0.75-1.005x), prefill GEMM variants
  (bit-identical but slower), multi-agent MTP (0.96-0.99x), 27B gk16 GEMM (20-32% slower).
- 27B: MTP stays opt-in (context first). `BONSAI_PTQ1_DYN` R8 +6.2% and the 2-column VEC2 kernel are defaults.
  Warm start 2-3 s.

## 7. Open

- Summarisation test (8 agents x 3.7K prompts at once: fork 94 s vs ours 124 s). Measured in job 24 (run_ppcompare.sh):

  | | prompt rate at ~4K depth |
  |---|---:|
  | Fork llama-bench pp512 (512-token batches): depth 0 / depth 4096 | 330.4 / 292.7 tok/s |
  | Ours, one conversation (defaults): 16-token pass at ~4K = 51.83 ms (GEMM 39.48, attention 7.27, DeltaNet+conv 3.04, prep 2.01) | 309 tok/s (TTFT 4059 tokens 12.35 s) |
  | Ours, agent engine's prefill kernels (PF_SCALE 32, PF_ATT 2, PF_DELTA 2): pass 60.45 ms (GEMM 44.09, attention 8.67, DeltaNet 5.75, prep 1.90) | 265 tok/s (TTFT 14.50 s) |

  Our single-conversation prefill already matches or beats the fork's 512-token batches at this depth. The agent
  engine still runs the older prefill kernels (its fused passes need PF_DELTA 2 / PF_ATT 2, and it keeps per-32
  scales), which cost 17% per pass. 29.6K prompt tokens at 265 tok/s is ~112 s of the 124 s; at 309 tok/s it would be
  ~96 s, close to the fork's 94 s. So the gap is mostly the agent mode's kernel set, not GEMM speed. Next step
  (multi-agent thread): fused passes with PF_DELTA 4 / PF_ATT 3 / per-64 scales. PF_DELTA 4 / PF_ATT 3 landed
  (jwfxb5 5dd2010: exact, +2-3%, ~1 s lower join TTFT); per-64 scales in agent mode and a rerun of this test are open.
- 30K TTFT with all current prefill defaults.

## 8. PTQ1_0 lossless ternary repack (PR #32, branch claude/project-thread-0fny9m 142c1db), merged in wave 1

Measured 2026-12-08/09 on the laptop by the PTQ1_0 thread (run directories below and in
`experiments/littlebit/RESULTS.md`). Merging adds the repack, the PTQ1_0 kernels and their toggles; Q2_0 files take
the same paths as before. **Prompt defaults differ from PR 32 (merge wave 1, 9b30964, pending user decision):** PTQ1_0
prompts use the full-block `k_ptq1g16w4` GEMM and per-32 scales, so served PTQ1_0 output is identical to this branch
before the merge (attribution run w1-20261213T124609Z: 9B 9/9, 27B 5/5). PR 32's half-block GEMM and 9B per-64 scales,
which the prompt-time figures below were measured with, are opt-in (`BONSAI_PF_PTQ1G=k_ptq1h16r2w4`,
`BONSAI_PF_SCALE=64`); with them off, the 9B PTQ1_0 prompt gap is the larger pre-PR-32 one.

Repacks the Bonsai ternary weights into PrismML's PTQ1_0 layout (1.75 vs 2.25 bits per weight). In short: a
memory-capacity optimisation with a prompt-time (prefill) penalty, not an across-the-board speed-up; exact weights do
not guarantee identical generated text (see the splits below). Weight level: every
ternary tensor exact (4B 201/201, 9B 202/202, 27B 402/402), checked by an independent `--verify`; the 27B repack equals
PrismML's own PTQ1_0 file value for value. Served path (ad348cf, 0 failed checks):

| | Decode tok/s, Q2_0 -> PTQ1_0 | max_ctx auto, Q2_0 -> PTQ1_0 | VRAM (engine A/B) | Greedy ids vs Q2_0 |
|---|---|---|---|---|
| 4B | 79.7 -> 90.2 | 132,608 -> 156,672 (+18%) | 1434 -> 1067 MiB | 3 exact, 1 near-tie |
| 9B | 57.9 -> 59.6 | 94,720 -> 131,840 (+39%) | 2639 -> 1861 MiB | 1 exact, 2 near-tie, 1 genuine |
| 27B (PrismML file -> our repack) | 20.29 = 20.29 | 5,632 both | - | 4/4 identical |

- Weight-level exactness is not whole-model output equivalence: the 9B genuine split (token 102) is one where an fp32
  reference prefers the PTQ1_0 token by 0.75 nats, i.e. Q2_0's kernel path is the one that drifts.
- 9B prompt time is ~20% slower than Q2_0 with PR 32's opt-in prompt path (1024 tokens 3.63 vs 3.02 s; 4.18 s with the
  wave 1 defaults, measured before PR 32's GEMM change; base-3 unpacking). 9B MTP 83.9 vs Q2_0 86.7.
- Agent mode runs PTQ1_0 (3-4 agents on exact column-reuse kernels; 16 agents on a shared 64K pool get 97K vs 72K
  pool tokens). Details and kernel toggles: PR #32 and `experiments/littlebit/RESULTS.md`.

Details from the PTQ1_0 thread (9B unless stated; PTQ1_0 = our lossless repack of the Q2_0 file, identical weights, 1.75 vs 2.25 bits per weight):

| | Q2_0 | PTQ1_0 | Run |
|---|---:|---:|---|
| One conversation, decode tok/s (4B / 9B) | 79.7 / 57.9 | 90.2 / 59.6 | family2-20261208T181526Z |
| Context that fits (max_ctx auto, 4B / 9B) | 132,608 / 94,720 | 156,672 / 131,840 | same |
| 1024-token prompt, 9B (PTQ1_0 with PR 32's opt-in prompt path) | 3.02 s | 3.63 s | same |
| MTP, adaptive drafts | 86.7 | 83.9 | mtp-20261208T210510Z |
| 4 agents (private state, 8K each) | 93.6 | 99.7 | agentsrs-20261208T201736Z |
| 16 agents on one shared 64K context: pool tokens / tok/s | 72,288 / 20.3 | 97,184 / 20.1 | agents-20261208T162934Z |

- 27B: PrismML's PTQ1_0 file and our repack decode at the same 20.29 tok/s with identical ids (4/4).
- Fidelity, 9B greedy ids vs Q2_0 (3 prompts): 1 exact, near-ties, and one genuine split at token 102, where an fp32
  reference prefers the PTQ1_0 token by 0.75 nats.
- Agents vs alone (mixed widths, multi_bench): 15 of 22 runs exact with `k_ptq1ra3/ra4` (11 with `k_ptq1g8w4`); the rest
  split outside these mat-vecs. Uniform-kernel runs (8 agents): 8/8 exact.
- Those splits classified (final-20261209T012128Z, wide_split_probe on multi_bench's 4 prompts, widths 2-4, 256 tokens,
  engine logits at each split): all numeric. No state problems: alone on another agent slot = alone, every width run
  twice gave identical ids. PTQ1_0: one three-way near-tie at prompt 0 token 110 at every width (top-2 gaps 0.040 /
  0.019, logits within 0.078; the agents' pick is the third candidate, so the strict two-way rule calls it genuine),
  plus near-ties at width 3 (token 202) and 4 (token 25). Q2_0 control: all near-ties.
- Prompt GEMM with 32-token tiles (each block decoded once for 32 tokens; ptq1_bench, test cubin): 0.87-0.97x of the
  best 16-token kernel per role (2 rows per lane: 0.39-0.47x, register-bound). Not used. Per token, activation loads
  and dp4a cost more than the base-3 decode, so a larger tile does not close the 9B prompt gap.
- 8-bit KV cache: separate draft PR #33 (lossy, opt-in). Not done: the remaining 9B prompt-time gap is the base-3 unpacking.

## 9. Newer results in open PRs (not merged into this branch), as of 2026-12-12

Measured on the same laptop by the owning threads; figures are copied from each PR's description or results file,
which hold the run directories. Nothing here changes a default on this branch.

### 9a. Quantised K/V cache (PR #33, draft, LOSSY and opt-in, base = PR #32 branch, head 0olwcf bb3f8be)

`BONSAI_KV=8` (rotated 8-bit) etc.; **fp16 stays the default**, and the PR says not to merge until the quality gates
pass and the user agrees. 9B PTQ1_0, long run 9eeed9c + 7568681 (`kvq_runs/long-20261208T2241Z`):

| Config | Context | PPL change vs fp16 | Top-1 agreement | Decode tok/s (fp16) | Cold prefill s (fp16) | Max context |
|---|---|---|---|---|---|---|
| 8-bit rot | 32K (run 1) | +0.22% | 99.8% | 26.5 (27.0) | | 246,272 (fp16 128,768) |
| 8-bit rot | 64K | +0.13% | 99.4% | 17.36 (17.6) | 413 (409) | |
| 8-bit rot | 120K | +0.03% (CI -0.04..+0.17) | 99.3% (100% where fp16 gap >= 0.1) | 10.8 (11.0) | 1091 (1081) | |
| K8/V4 Lloyd-Max | 120K | +0.15% | 97.7% | 9.07 | 1736 | 300,800 |

- 8-bit shows no PPL growth with context (+0.53% at 8K down to +0.03% at 120K, all within block CIs); its greedy
  divergences occur only at fp16 top-2 gaps <= 0.003; QA answers identical to fp16 (64K 5/7, 120K 7/7, same misses).
- 246K is the 8-bit configuration's **capacity** (max_ctx auto), not an evaluated context: quality was measured to 120K.
- 4-bit V keeps quality but its attention kernels cost 30-60% prefill time (speed gate failed); 3-bit fails the quality
  gate (+6.5% PPL at 32K). Commits of 2026-12-12 (K8/V4 attention speed-up bb3f8be, per-layer sensitivity script)
  have no laptop result in the PR yet.

### 9b. Multimodal assistant (PR #34, draft, base = this branch, head dhob72 67463e9)

Whisper base.en (CPU) -> SmolVLM-500M per picture (GPU through a one-job-at-a-time gate, CPU fallback) -> Bonsai-9B on
this branch's serve.py (ctx 8K) -> Kokoro-82M (CPU), plus JSON long-term memory and a browser page.

- Laptop, 2026-12-12 (a1028c8, real Bonsai-9B, scripted 4-turn test): **PASS overall.** 9B up in 29.9 s at 3430 MiB;
  peaks VRAM 3654 MiB, RAM 2472 of 7782 MiB, swap 150 MiB.
  - CPU vision: plumbing PASS, 9B checks 3/4 (turn 3 missed "42" because the CPU description never mentioned the sign).
    Warm turns: first spoken sentence 2.3-3.0 s after the question; the cold first turn took 57.7 s (Whisper first
    download/load 37.3 s, vision model read off the HDD 18.4 s).
  - GPU vision beside the resident 9B: PASS, 1.7-2.3 s per picture (CPU 6.0 s warm), VRAM peak 4448 MiB; the 9B was
    unaffected (70.2 tok/s median before and after, identical greedy text, VRAM back to 3430 MiB).
- Not tested: a real microphone, camera or speakers (the test feeds Kokoro-synthesised speech and a stored picture), and the streamed
  playback / `start_assistant.sh` commits made after the run (cloud-tested only).
