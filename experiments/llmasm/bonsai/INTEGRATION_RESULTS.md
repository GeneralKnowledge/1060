# Integration results, 2026-12-06/07 (PR #28, branch claude/project-thread-gkdu7e)

GTX 1060 Max-Q 6 GB laptop, driver 550, Bonsai-2-9B Q2_0 (trunk) + PQ2_0-MTP (MTP layer), unless stated.
Full logs stay on the laptop; the run directories are given for each table. These numbers were relayed from the laptop
runs; the tables below copy them, nothing here is estimated unless marked **projected**.

## 1. The 9B table: fork vs ours (run_table.sh at ad574a3, `table_runs/20261206T2357Z`, 20 min, RESULT PASS, 0 Xid)

Same client-side measurement for both servers (`table_bench.py`): 4 chat prompts, greedy, thinking off, 256 tokens,
3 interleaved rounds (order rotated), median of round medians. Fork = PrismML fork llama-server build
`prism-d7b289683`, `-ngl 99 -fa 1`. Ours = `serve.py --profile off`, ctx 8192 for decode rows.

| Row | Total tok/s | Per conversation tok/s | Measured where |
|---|---|---|---|
| Prism fork (llama.cpp), plain | 31.5 | 31.5 | HTTP |
| Fork + MTP, 1 draft | 57.9 | 57.9 | HTTP |
| Fork + MTP, 2 drafts (daily setup) | 67.7 | 67.7 | HTTP |
| Fork, 4 parallel slots, 3 / 4 conversations | 63.1 / 64.9 | 21.3 / 16.3 | HTTP |
| Our engine, plain decode | 56.3 | 56.3 | HTTP |
| Our server, MTP 1 draft (4-bit MTP layer) | **77.9** | 77.9 | HTTP |
| Our server, MTP 2 drafts | 76.5 | 76.5 | HTTP |
| Throughput mode, 2 / 3 / 4 agents (stage 1, before the agent table) | 87.8 / 98.7 / 98.4 | 46.6 / 35.4 / 25.9 | HTTP |

| Time to first token (fresh prompt, max_tokens 1) | Fork | Ours (MTP 1 draft) |
|---|---|---|
| ~232 tokens (median of 9) | 0.88 s (fork + MTP: 0.95 s) | 0.87 s (plain: 0.82 s) |
| ~30K tokens (one sample each, ctx 32768) | **131.6 s** | 148.5 s |

Output identity (greedy): ours MTP 1 and 2 drafts = ours plain 12/12 texts. Fork MTP = fork plain only 3/12.
Throughput-mode agents vs ours plain: 2 of the 4 prompts differ, at the same characters (51, 618) at every
concurrency including 1 agent, so deterministic, not a concurrency effect. **Open: not yet classified as near-tie or
genuine.** `agent_split_probe.py` (top-64 logits of both engines at the first split, serve_check near-tie rule) is in
the next laptop bundle; until its result is recorded here, this item stays open. Rule: exact is the goal, a near-tie
(both top-2 gaps < 0.1 nats, logits within 0.1, picks in each other's top 2) is accepted, a genuine split is a failure.

30K note: our 148.5 s matches the earlier 147.8 s. The earlier llama-server 204 s (run_serve.sh) was a different
binary and flag set (no `-fa`); with the fork build and flash attention the fork is 13% faster than us at 30K.
Work on it: `prefill_profile.py` (next bundle) measures where the 30K prompt's time goes.

## 2. 8 and 16 agents (run_night.sh at bbde8c8, `night_runs/20261207T0018Z`, part "scale", RESULT PASS, 0 Xid)

Agent table (one launch per pass for the per-agent kernels) + GEMM trunk above 4 agents (jwfxb5 6c428c1).
Measured by `scale_bench.py` against the engine (not through the HTTP server, unlike the table above).

| Agents | Decode tok/s total | Per conversation | Notes |
|---|---|---|---|
| 1 (default policy) | 55 | 55 | |
| 8 (default policy) | **170** | ~21 | was **projected** 130-140 |
| 8 (uniform 16-column GEMM reference) | 146 | ~18 | same kernels for every pass width |
| 16 x 4K context | **207** | ~13 | 77 ms per lockstep pass; was **projected** ~170 |
| 16, staggered joins with long prompts | 46 (incl. prompt processing) | | joiners' TTFT 14-20 s; running agents slow while a joiner prefills |

Takeaway: decode scales to 207 tok/s on one 1060, but heavy joining traffic is limited by prompt processing that
stalls the lockstep passes (chunked prefill alongside decode is the next lever).

## 3. Other parts of the night bundle (same run)

- **4-bit MTP layer (tune run 8, PHASES=Q, M_LONG=8000):** decode 1.077x short prompts, 1.111x after 8K, TTFT 1.016x
  vs the Q8 layer. Stays default.
- **Multi-agent server, stage 1 (serve.py --agents 4 vs the default server):** PASS; 4 together = each alone;
  93 tok/s wall; answers vs default server 14 exact / 2 differ (prompt B1 at char 51, the same split as section 1).
- **27B (PTQ1_0) server (run_serve27.sh, STAGES ref serve serve2):** A/B identical, decode 16.7 tok/s, prompt-reuse
  TTFT 635 ms, peak VRAM 5895 / 6144 MiB.
- **Autotune (QUICK):** throughput stage picks 3 agents x 28416 context = 115.2 tok/s, ids exact; BONSAI_ND=1 +11.9%.
  **Bug:** the profile's ctx came out 32768 instead of 65280/65536. Cause: the engine-cap probe (`999999`) was
  below the new 4095*256 cap, so it was accepted, the cap read failed and the fit fell back to 32768. Fixed in
  73ede13 (probe 99999999). **Not validated yet:** the next bundle's autotune part runs with `--max-ctx 65536 --fill
  65536` and `autotune_verify.py` checks selected = 65536, full-context fill, saved profile = this run, and a fresh
  `serve.py --profile auto` starting its engine at that ctx and answering.

## 4. Follow-up bundle (run_night.sh at 5fa104c, `night_runs/20261207T0132Z`, 44 min, all 6 parts PASS, 0 Xid)

| Item | Result | Status |
|---|---|---|
| Agent-vs-default splits (agent_split_probe.py) | 4/4 prompts exact at the engine level: the agent engine's greedy ids equal the default engine's | engine **closed**; the table's HTTP-level text differences (serve.py --agents 4 vs plain serve.py, chars 51/618 on 2 prompts) are therefore in the serving path (prompt reuse, prefix cache, checkpoints or width), not the kernels: **still open**, `http_split_check.py` (second bundle, part "httpsplit") isolates which |
| Autotune 65K context (autotune_verify.py) | requested 65536, selected 65536, filled 65472 tokens in 442.5 s, profile persisted, the next `serve.py --profile auto` start used it; ND=1 +11.7% (65.3 -> 72.9 tok/s), ids identical; throughput mode 3 x 28416 = 115.2 tok/s | **closed**: the 73ede13 fix is validated |
| Where 30K prompt time goes (prefill_profile.py) | TTFT(N) = 3.381 ms·N + 51.36 ns·N²; 29 963 tokens: 147.4 s; attention = 49% of a prefill pass at that depth | measured (see below) |
| BONSAI_PREP_CHAIN=1 | 13/13 exact but **0.75x** (slower) | stays off |
| Paged K/V for agents (BONSAI_AGENT_PAGED=1) | PASS | opt-in |
| 27B MTP (one DeltaNet slot) | PASS, 21.6 tok/s | opt-in |

Fork build used in the table: prism-d7b289683, 0.7.0-dev build 12128, GNU 13.3.0.

**30K prompt: what is recoverable.** At 30K depth a 16-token pass takes about (3.381 ms + 2 x 51.36 ns x 30 000) x 16
= 103 ms, of which attention is ~50 ms. The K/V the 8 attention layers read per pass is ~1 GB (30K positions x
4 KV heads x 256 x 2 (K, V) x 2 B x 8 layers), about 6.5 ms at the laptop's bandwidth. So attention is limited by
arithmetic and stalls, not by re-reading the cache. Grouping 64-256 prompt tokens per attention launch (item 2 of the
experiment plan) would remove at most ~3/4 of those 6.5 ms per pass: ~5% at depth, ~4 s of 147 s, and it needs the
16-token pass structure (DeltaNet state, GEMM cadence) rebuilt. **Not built.** The attention kernel runs at ~37% of
the GPU's FP32 peak; its stalls are the lever: `BONSAI_PF_ATT=3` (V through shared memory, bit-identical, in the
second bundle) removes the per-position dependent V load; if that pays, the next step is the same for the Q/K slices.
The linear part (3.381 ms/token: GEMM + DeltaNet) is ~101 s of the 147 s and is the larger target.

## 5. Second overnight bundle (queued 2026-12-07, `PARTS="httpsplit join prof prefix fuse paged prepchain modes attv matvec27" ./run_night.sh`)

- **attv**: `BONSAI_PF_ATT=3` prefill attention (`k_attn_fl64v*`). The tiled kernel's P·V loop loaded every V row
  from global memory in each of the 8 warps, one dependent load per position. The new kernel stages V in shared
  memory in 8-row chunks (coalesced, all loads of a chunk in flight). Same values, same order: bit-identical to
  `PF_ATT=2` by construction (127 registers, no spills, 2 CTAs/SM, all other kernels byte-identical). (Was opt-in until the
  TTFT A/B is in. Expected gain is bounded: attention is ~46 s of the 148.5 s 30K TTFT (fit 3.44 ms·N + 5.15e-8·N² s),
  so even a 1.5x faster attention saves ~15 s; the linear part (GEMM, DeltaNet) is the larger lever.
- **matvec27**: 27B thread's `run_matvec27.sh` (k_ptq1d_*, `BONSAI_PTQ1_DYN=1`, bit-identical; merged fa6a320).
- **modes**: autotune agents stage only (1, 2, 3, 4, 8, 16 agents + a join test) -> single / throughput / interactive
  modes in the profile; `serve.py --mode`. See AUTOTUNE.md "Workload modes".
- **paged** (jwfxb5 757225a, fixed small-pool wait test) and **prepchain** (p14psn e2ab4aa: activations back
  through L1, `BONSAI_PREP_CHAIN=2` = no L2 weight prefetch; ids + A/B of 1 and 2, MTP-tail thread).
- **httpsplit**: `http_split_check.py`: plain vs --agents 4 vs --agents 4 without checkpoints/prefix cache vs
  --agents 1, each prompt fresh and repeated, texts vs plain fresh (~8 min).
- **join, prof, prefix, fuse**: multi-agent thread (chunked/adaptive prefill with decode priority, per-pass profile,
  shared system prompt in flight, fused passes), all opt-in, merged from jwfxb5 up to 0dc6911.

## 6. Second bundle results (488a83a, `night_runs/20261207T0318Z`, 98 min, all 10 parts PASS, 0 Xid)

- **attv:** 13/13 ids exact; kernel bit-identical (tune_test); TTFT 2K 1.006x, 16K 1.028x, 30K **1.046x** (148.26 -> 141.70 s),
  decode unchanged. Identical output and faster, so **`BONSAI_PF_ATT=3` is now the default** in single-conversation
  serving (2 and 1 revert); agent mode keeps 2 (its fused passes need it).
- **modes (autotune agents stage, chunked joins = engine default):** VRAM 2677 MiB shared + 103 MiB per agent + 34.9 MiB
  per 1K tokens per agent.

  | agents x ctx | total decode | incl. prompts | per agent | ids = alone | join TTFT (4K prompt) | running agents before -> during join | longest freeze |
  |---|---:|---:|---:|---|---:|---|---:|
  | 1 x 90880 | 58.3 | 46.5 | 58.3 | yes | - | - | - |
  | 2 x 44032 | 98.3 | 66.1 | 49.8 | yes | 4.83 s | 58.5 -> 16.4 | 0.08 s |
  | 3 x 28160 | 114.8 | 78.0 | 38.4 | yes | 5.14 s | 49.4 -> 15.4 | 0.08 s |
  | 4 x 20480 | 113.4 | 80.5 | 28.7 | yes | 5.64 s | 38.4 -> 14.1 | 0.09 s |
  | 8 x 8704 | 181.4 | 115.7 | 22.8 | NO | 6.77 s | 24.3 -> 11.8 | 0.10 s |
  | 16 x 2816 | 227.2 | 135.5 | 14.3 | NO | 8.90 s | 14.8 -> 8.9 | 0.13 s |

  Picked: single = one conversation (ctx 32768); throughput = interactive = 3 x 28160. Chunked joins keep running
  conversations moving (longest pause 0.08-0.13 s) but at about a third of their speed while a 4K prompt joins.
  8 and 16 agents are excluded only by the exact-ids gate: above 4 agents the trunk switches to the GEMM, whose
  splits have not been classified (near-tie vs genuine) at that width. Until they are, the tuner will not pick them.
- **httpsplit:** plain serve.py 8/8 consistent; serve.py --agents 4 / --agents 4 without checkpoints or prefix cache /
  --agents 1 all differ from plain on one prompt only (p1, char 51: 'from typing' vs 'from datetime'), fresh and
  repeated. Width, checkpoints and prefix cache are therefore not the cause. Since the agent engine equals a
  default engine fed a plain SEQ (probe 4/4), the remaining difference is the plain server's own checkpoint
  positions in SEQ (second and last `<|im_start|>`): its prompt passes break there instead of every 16 tokens.
  `ck_split_probe.py` (third bundle) tests exactly that and classifies the split (near-tie rule).
  **Result (3be131e, job 5, PASS):** prompts 0, 2, 3 exact over 128 tokens; prompt 1 (49 tokens, checkpoint at 42)
  splits at generated token 9: without the checkpoint 'from datetime' (id 8606, gap 0.039 to 18904), with serve.py's
  checkpoint 'from typing' (18904, gap 0.016); largest logit difference over 16 shared top-16 candidates 0.075:
  **near-tie** under the agreed rule. SPLIT SUMMARY 3 exact, 1 near-tie, 0 genuine. The HTTP-level agent difference
  is explained and closed: it is the plain server's checkpoint pass boundary, not the agent engine.
- 27B `BONSAI_PTQ1_DYN` R=8: +3.9%, exact -> default on o1hwaf 5e9566b (merged). Prep chain: best variant 1.005x
  (noise) -> removed on p14psn dcdea28 (merged; remaining kernels byte-identical).

## 7. 8 and 16 agents vs alone: split classification (wide_split_probe.py, cf58ce7, job 8, 0 Xid)

Host-picked runs (candidates from the real decoded states), first differing pick per agent, agreed near-tie rule
(both top-2 gaps < 0.1, logits within 0.1, picks in each other's top 2). (Job 6 used rebuilt states: void.)

| width | exact | near-tie | over the line | splits |
|---|---:|---:|---:|---|
| 8 | 2 | 4 | 2 | en@38 x2 (gaps 0.064 / 0.013, diff 0.082), zh@92 (0.004 / 0.013, 0.067), zh@63 (0.067 / 0.002, 0.093); **fr@59 x2: alone 185334 gap 0.067 to 343, 8 agents 343 (gap 0.051 / 0.022), logit diff 0.101 / 0.111** |
| 16 | 8 | 8 | 0 | en@68 x4 (0.013 / 0.046, 0.099), zh@92 x4 (0.004 / 0.016, 0.058) |

The two "genuine" splits are swaps of the same two top candidates with small gaps on both sides; only the
largest logit difference (0.101, 0.111) is past 0.1, the same kind as the 8 tune splits recorded outside the rule
on 2026-12-06. They come from the GEMM trunk above 4 agents (rounding order), not a wrong result. Whether 8/16
agents may be picked by autotune (`--agent-split-ok 8,16`) was the user's call: **accepted 2026-12-07 08:15Z**, now
the autotune default. `autotune.py --modes-only` (run_night part "modeslive") refreshes the live profile's modes.

## 8. Live profile modes with 8/16 agents accepted (b3c5ec6, `night_runs/20261207T0817Z`, 4 min, PASS, 0 Xid)

| agents x ctx | total decode | incl. prompts | per agent | ids vs alone | join TTFT (4K prompt) | longest freeze |
|---|---:|---:|---:|---|---:|---:|
| 1 x 90880 | 58.2 | 46.5 | 58.2 | exact | - | - |
| 2 x 44032 | 99.0 | 66.5 | 50.1 | exact | 4.80 s | 0.07 s |
| 3 x 28160 | 115.7 | 78.6 | 38.6 | exact | 5.11 s | |
| 4 x 20480 | 113.6 | 80.8 | 28.8 | exact | 5.62 s | |
| 8 x 8704 | 182.3 | 116.3 | 22.9 | near-tie (accepted) | 6.73 s | 0.10 s |
| 16 x 2816 | 227.8 | 136.1 | 14.3 | near-tie (accepted) | 8.83 s | 0.12 s |

Live laptop profile now: **single** = one conversation, ctx 65536; **throughput** = **interactive** = **8 agents x 8704**
(182 tok/s total, 22.9 each). 16 agents are excluded by the 8192-token minimum per agent (and their 8.8 s join is over
the 8 s interactive limit). Measured before jwfxb5 11f50d3 made fused + 150 ms the default join scheduler.
