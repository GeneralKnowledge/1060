# Upstream llm.asm study: results (Stages 1 and 2, 2026-12-13 to 12-14)

This is the evidence record for PR #45. Each ticket stands on its own; there is no combined speed figure. The study assessment is in the project files (`upstream-study/assessment-2026-12-13.md`).

## Evidence boundary

| Kind | What it covers | What it does not cover |
|---|---|---|
| **GPU runs on the laptop** (GTX 1060, `run_stage1.sh`) | Real kernels and the real engine: identity, speed, start checks. This is the evidence for every conclusion below. | — |
| **CPU self-tests** (`serve_selftest/identity_selftest.sh`, about 10 s, 6/6 pass at the commit that adds it; uses the fake engine `serve_selftest/identity_fake.py`) | The identity and layout harness logic: split classes (exact / near-tie / genuine), layout classes, narrow-pass bookkeeping | Real CUDA kernels. A passing self-test says nothing about kernel arithmetic. |
| **CI** | None. The 1060 repo has no GitHub workflows, so PR #45 reports zero checks. That means "not checked automatically", not "checks passed". | — |

### Laptop runs

Raw logs stay on the laptop under `~/stage1-runs/<utc>/`, each with a `SUMMARY.md`. They are not in git; the numbers below are copied from those summaries.

| Run | Commit | Parts | Result |
|---|---|---|---|
| 20261213T1608Z | eac64ab | x1 m1 guard p1 | M1 9B exact; c4 not exact at 27B K 5120; X1 numbers; P1 not layout-invariant |
| 20261213T1847Z | 325edf5 | x1 m1b guard p1r p1n | unit identity all OK; narrow passes checkpoint-exact |
| 20261213T1944Z | 325edf5+ | p1p | PTQ1_0 narrow check; 27B MTP 14/14 |
| 20261213T2052Z | 325edf5+ | p1c | p9 split = near-tie |
| 20261213T2211Z | f50010f | dflt | all configs start (before the 2 MiB margin) |
| 20261214T0142Z | 7df43bc | s2 | B1/K2 identity 20/20; p9 code split found |
| 20261214T1104Z | 83304e0 | fix1 | plain vs MTP all exact after 4-wide PTQ1_0 cuts |
| 20261214T1818Z | 122ac48 | dflt | 2 MiB margin: 11/11 start, p9 auto ctx 131840 on = off |

To reproduce a run: on the laptop, check out the commit, then run `PARTS="<parts>" ./run_stage1.sh` in this directory. It writes a new run directory with its own `SUMMARY.md`.

---


## M1: MTP verify identity guard

| Check | Result |
|---|---|
| 9B Q2_0 plain vs MTP (adaptive, ND1, ND2, fp32 KV) | 20 / 14 / 14 / 14 exact, 0 splits |
| 9B PTQ1_0 plain vs MTP: default / RS=0 (guard) / C34 | 20 / 20 / 14 exact |
| 9B PTQ1_0 plain: one-slot vs ring state | 14 exact |
| 27B default MTP vs plain | not run: out of VRAM at ctx 4096 (27B MTP fits ctx 1536); rerun queued |
| 27B ring + MTP (3-column verify) | cannot start: the attention split handles at most 16 query heads x columns per KV head. So the 27B never reaches a 3-column verify today |
| Guard side effect, 27B default prompts | 5/5 identical ids, prompt 4706 -> 4740 ms (1.007x) |
| Guard side effect, 9B PTQ1 RS=0 + MTP (opt-in) | 5/5 identical ids, prompt 1.19x slower -> fixed in 179018d (c3/c4 used inside the guard where exact) |

**Kernel unit test (per column vs the 1-column kernel):**
- 9B: c2, vc2, tc2, c3, c4, ra3 and ra4 are exact where they fit.
- 27B (K 5120): c2, vc2, tc2 and c3 are exact, but **c4 is not exact on every tensor** (about 30% of values, max rel 6.6e-3). c4 was only reachable with the opt-in BONSAI_PTQ1_C34=1 on the 27B. It is now restricted to K % 4096 == 0.
- The old fallback GEMM g8w4 is not exact (rel 1e-3 to 2e-2), as expected; the guard replaces it.

No default output changed: on the 9B the defaults take ra3/ra4, and the 27B's verify is 2-column (vc2, exact).

## P1: execution-layout invariance

| Config | Exact | Numeric (same ids) | Near-tie | Flagged genuine |
|---|---|---|---|---|
| 9B PTQ1_0 | 6 | 12 | 9 | 0 |
| 9B Q2_0 default (per-64 prompt scales) | 4 | 23 | 12 | 1 (start15) |
| 9B Q2_0 PF_SCALE=32 | 3 | 11 | 10 | 3 (rem17, start1, ckcuts) |

- The output is **not layout-invariant**: the same prompt gives different K/V, state and logits depending on how it is cut into passes. This is true even on PTQ1_0, where both paths use per-32 scales, so scale granularity is not the only cause: the 16-column GEMM and the 1-4 column kernels sum in a different order.
- Every split is at a top-2 gap of 0.001-0.039. That makes them near-ties under the accepted rule (gap < 0.1).
  - The "genuine" flags came from the stricter checker conditions: shared top-16 logits differed by 0.11-0.15, and in one case each side's pick fell outside the other's top 2.
  - One flag, table1 rem17, was a classifier bug. Run 1 classified splits by re-prefilling the history, so both sides picked the same token there.
  - Splits are now classified from the actual trajectories (efb4e32), and the Q2 part reruns in run 2.

## X1: zero-copy weights (27B PTQ1_0)

- System memory reads at 5.6-6.5 GB/s, vs 74-144 GB/s from VRAM.
- Each 27B layer moved off the GPU adds about 12.9 ms per token. A staged copy costs the same (13.4 ms), so streaming doesn't help either.

| Layers moved | VRAM recovered | = fp16 K/V positions | Decode 17.8 tok/s becomes |
|---|---|---|---|
| 1 | 79.8 MiB | 1278 | 14.47 (-18.7%) |
| 2 | 159.7 MiB | 2555 | 12.19 (-31.5%) |
| 3 | 239.5 MiB | 3832 | 10.53 (-40.8%) |

- On the 9B, the cost is +7.3 ms per layer: 45.5 MiB recovered for -30% decode.
- Sysmem output is bit-identical to VRAM.
- The probe's "SOME CHECKS FAILED" line was the c4 unit result above, not X1.
- Conclusion: zero-copy weights are a poor trade on this PCIe x8 Gen3 laptop. Each MiB recovered costs far more decode speed than paged or 8-bit K/V would.

## Run 2 (18:47-19:13Z, 325edf5): M1 follow-up and the P1 fix

**M1**
- Kernel identity: the 9B and the 27B are ALL OK. k_ptq1c4 is still not exact at K 5120, but the server no longer picks it there.
- 9B PTQ1 RS=0 and C34 vs plain: 20/0/0 and 14/0/0 exact.
- Guard cost with RS=0 (opt-in) is now 1.07x on prompts (was 1.19x), with 5/5 identical ids.
- The 27B default MTP vs plain still does not start: it runs out of VRAM by 3 MiB at ctx 1536. Its 2-column verify kernel (vc2) is exact per column in the unit test, so no engine run has checked it end to end yet.

**P1 with BONSAI_PF_NARROW=1** (prompt pieces under 16 tokens on the 16-column prompt kernels)

| Config | Exact | Numeric | Near-tie | Strict-checker "genuine" (all gaps < 0.1) |
|---|---|---|---|---|
| Q2_0 default (reclassified) | 4 | 20 | 9 | 3 (rem1, rem15, rem16) |
| Q2_0 narrow | 8 | 18 | 8 | 2 (start15) |
| Q2_0 PF_SCALE=32 | 3 | 11 | 11 | 2 |
| PTQ1_0 9B narrow | 4 | 14 | 8 | 1 (rem15) |

- With the narrow passes, checkpoint restore and checkpoint cuts became exact: 4/4 on Q2_0, and ckrestore 3/3 on PTQ1_0.
- Reuse cases (rem/start) still differ, as expected. Position cut-1 of a reused prompt was the earlier request's decode pass, so making those exact would mean decoding the last prompt token on prompt arithmetic, which is out of scope here.
- Every split is a near-tie under the accepted rule (top-2 gap < 0.1). The "genuine" label comes from the stricter checker's condition that shared logits differ by less than 0.1; here they differ by 0.10-0.15.

**Narrow-pass speed vs default** (same binary, 3 rounds, 5 prompts)

| Config | Ids vs default | Prompt ms | Decode |
|---|---|---|---|
| Q2_0 | 5/5 identical | 993 -> 921 (0.928x) | unchanged |
| Q2_0 + MTP | 5/5 identical | 1045 -> 974 (0.932x) | unchanged |

PTQ1_0 speed was not measured.

## Default switch (user decision 19:26Z, after the PTQ1_0 check)

**PTQ1_0 check (narrow vs default):**

| Config | Prompt time | Ids |
|---|---|---|
| 27B | 0.845x | 5/5 identical |
| 9B PTQ1_0 | 0.847x | 4/5 identical; the split is a near-tie (top-2 gaps 0.055 / 0.005) |
| 9B PTQ1_0 + MTP | 0.972x | same split |

27B MTP vs plain at ctx 1024: 14/14 exact.

**Change:** f50010f makes BONSAI_PF_NARROW=1 the default for single-stream serving; =0 reverts.

**Start check (T2211Z):** all 10 serving configs start with the option on and off.
- The narrow passes use 3.6-4.3 MiB of QMD pool.
- The +12 MiB margin cost the 9B 256 auto-context positions, so a24d0bd lowers the margin to 2 MiB. That change has not been rechecked on the laptop; the pools still have room.

## Stage 2 (B1, K2) and the PTQ1_0 prompt-cut fix (2026-12-14)

User decision 08:14Z: Stage 2 is closed and both B1 and K2 stay opt-in. K1 (host-RAM state checkpoints) is parked (07:53Z): measured shared-prefill late joins are only 0-1 per 16-agent run.

**B1, depth-0 arm in adaptive MTP (`BONSAI_ND_DEPTH0=1`, 3a06b06).** This adds a no-draft arm, with hysteresis: at least 32 samples, a 5% margin, a probe every 8 passes, and the probe cost counted.
- Run: s2, `stage1-runs/20261214T0142Z`, 7df43bc.
- Forcing it on: 20/20 exact against plain on Q2_0 and PTQ1_0 9B.
- It never entered on any prompt. MTP acceptance stays high even on hex, digits and renames, so drafting always wins. For example, Q2_0 hex runs at 91.5 tok/s with adaptive MTP vs 56.5 plain.

**K2, prompt-lookup drafts (`BONSAI_K2=1`, 7df43bc).** When the last ≥4 tokens repeat earlier context, 2 lookup tokens replace the MTP drafts for that pass.
- Forcing it on: 20/20 exact.
- Speed vs adaptive MTP:
  - Word-repeat prompts: +4.5-6%.
  - Code, digits and rename prompts: -3-6%.
  - JSON: -12%, because the lookup displaces good MTP drafts.

**Fix (83304e0).** The s2 run found the 9B PTQ1_0 "code" prompt split at token 54 between plain and every MTP config.
- Cause: with narrow passes on by default, plain (one-slot state) cut prompts into even widths plus a 1-column remainder, while MTP (ring state) used any width.
- Change: PTQ1_0 and one-slot narrow widths are now multiples of 4, so both engines cut prompts into the same passes.
- Recheck fix1 (`stage1-runs/20261214T1104Z`, 83304e0): PASS.
  - Plain vs MTP: 27B MTP 14/14 exact, 9B PTQ1_0 MTP 20/20, Q2_0 adaptive 14/14.
  - 9B PTQ1_0 adaptive ids match plain on all prompts, including the code prompt that split before.
  - tok/s plain / adaptive: prose 58.2 / 62.3, code 58.1 / 81.0, rename 57.6 / 84.1, json 58.3 / 84.6.

## Conclusions (user review 2026-12-14 18:17Z)

These are three independent conclusions. There is no combined upstream-optimisation headline.

| Area | Decision |
|---|---|
| M1 MTP identity guard | Retain. The 27B c3/c4 kernels are used only where K % 4096 == 0. |
| P1 narrow prompt passes | Default. A start check with the 2 MiB QMD margin is a mandatory deployment check (queued at 122ac48). |
| B1 depth-0 arm | Opt-in. No further work until a workload triggers it. |
| K2 prompt lookup | Opt-in. Candidate for a future workload-aware or selective trigger (JSON -12%). |
| X1 zero-copy weights | Closed as a performance strategy on this laptop. At most an emergency capacity mechanism. |

**M1.** The tested 9B and 27B verify kernels pass per-column identity, and 27B MTP end-to-end passes at ctx 1024. This covers the known failure modes; it is not a proof for every context and workload.

**P1.** Identity comes at three levels, each stricter than the last. Passing one does not establish the next.
- Arithmetic invariance: the same operation and reduction order for a given token. The narrow passes give this to prompt passes of every width.
- Layout invariance: the same result however the tokens are divided into passes. Prompt cuts are now layout-invariant; checkpoint restores and cuts are exact.
- Trajectory invariance: the same later tokens and states after a different execution history. Reused prefixes are still not trajectory-invariant, because the last cached token came from a decode pass, not a prompt pass. The splits stay near-ties.

**Follow-up for Qwen3 query-tiled attention (sent to the UIO thread).** Compare intermediate K/V and attention outputs against the existing kernel under identical prompt boundaries, not only final token ids. Otherwise an existing layout difference could be mistaken for a new kernel regression.

**2 MiB margin deployment check: PASS** (`stage1-runs/20261214T1818Z`, 122ac48)
- All 11 configs started first time, with no Xid errors.
- The 9B PTQ1_0 auto context is 131840 with narrow passes on and off, so the narrow default no longer costs any positions.
- Other contexts: 9B PTQ1_0 + MTP auto 108032, 27B auto 5632, Q2_0 and Q2_0 + MTP 65536, 27B MTP 1024.
- QMD pool in use with narrow on (KiB used of pool): q2 5420 of 10240, q2mtp 6064 of 14336, p9 1535 of 10240, p9mtp 2646 of 14336, b27 3047 of 10240, b27mtp 3149 of 14336.
