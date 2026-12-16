# Lossy speedups (thread "Find quality-preserving non-exact speedups", 2026-12-12/13)

Plan: /mnt/project-files/lossy-speedups/plan.md (project files). Tool: lossy_eval.py; runs: run_lossy1/2/3.sh.

**Defaults changed (user decision 2026-12-13 12:48Z):** agent mode, Q2_0 models: BONSAI_SV_SCALE=64 and BONSAI_PF_SCALE=64 (32 reverts each). Single-stream defaults unchanged; BONSAI_SV_SCALE=64 there stays opt-in. Agent-path quality was checked with 4 agents (mat-vec passes); 8+ agent GEMM-decode passes use the same per-64 rounding (bundle 2: same speed, ids differ).

## Lossy speedups, bundle 1: results (laptop, edc71bf, 2026-12-12 22:57–23:42Z)

Run dir on the laptop: ~/1060-lossy/experiments/llmasm/bonsai/lossy_runs/20261212T2257Z/ (fid/SUMMARY.md, GATE.md).
All configs = exact defaults + the named lossy toggle(s). 9B Q2_0.

## Tier 1 (teacher-forced vs base, prose@8192 + code@4096, W 768)
| config | gate | note |
|---|---|---|
| sv64 (per-64 decode/verify scales) | PASS | worst PPL +0.26%, KL 0.0012 |
| q8rot (8-bit KV) | PASS | PPL +0.38%, KL 0.0010 |
| pf32 (previous prompt default, the "accepted difference" null) | FAIL | code +0.59% |
| pf4k (per-4096 prompt scales) | FAIL | +0.71% |
| stack sv64 + q8rot | FAIL (marginal) | code +0.51%, CI +0.09..+0.91, i.e. the same size as the null |
| upskip 0.02 / 0.05 / 0.1 | FAIL | KL 0.0071; top-1 96.6%; 89.1% |

Gate lesson: the null (pf32, a difference already accepted) fails the +0.5% PPL rule on code, so the rule sits inside
measurement noise at these window sizes. Gate next time relative to the null (<= null + margin) or with longer windows.

## Tier 2 (GSM8K 30 + code 10, greedy, MTP on)
- base 26/30, 10/10. stack (sv64 + q8rot) 26/30, 10/10, 28/40 identical text, 0 flips.
- Lenient acceptance: delta 0.3 -> modelled 1.005x; delta 1.0 -> 1.020x but 2 maths flips (1 each way); stack at 0.3: 25/30.
  -> no worthwhile gain: Bonsai's MTP rejections are rarely near-ties.

## Tier 3 (decode tok/s, adaptive MTP, short / after 8K; prompt 8K)
| config | short | after 8K | 8K prompt |
|---|---|---|---|
| base | 84.8 | 54.3 | ~26.2 s |
| sv64 | 83.6 (0.986x) | 56.8 (1.046x) | same |
| sv64 + q8rot | 83.8 (0.988x) | 58.2 (1.072x) | same |

Per-64 decode scales did not deliver the estimated +6–9% on short prompts (the verify passes are not as ALU-bound as
modelled, or the c64 kernels at 165 regs gain nothing); the long-context gain is mostly 8-bit KV halving attention reads.

## 27B: no data
kv8_eval's 2 default checkpoints left the 27B fp16 only 1024 positions, so prose@2048 was skipped. Fixed in 87acfc2
(BONSAI_NCK=0 for that part; rerun with PARTS=27b, ~10 min).

## Verdict
On single-stream 9B decode, the lossy ideas tested give ~+7% at long context and nothing at short context. The engine
is already lean and bandwidth-bound, so there is less on the table here than hoped. Upskip and lenient acceptance are
closed. The remaining candidates are where the bytes are shared or capacity limits: 8-bit KV for long context and 27B
context, plus agent mode (GEMM from 4 agents +9% measured earlier; per-64 agent prompt scales).

## Lossy speedups, bundle 2: agent mode (laptop, 9b3e229, 2026-12-13 03:24–03:38Z)

Run dir: ~/1060-lossy/experiments/llmasm/bonsai/lossy_runs/b2-20261213T0324Z/. 9B Q2_0, 8 agent slots (ctx 3072),
2 interleaved rounds, medians. Agent defaults unchanged; every row is opt-in.

| config | 4 agents decoding tok/s | 8 decoding tok/s | 8 cold ~2K prompts, TTFT p50 / max s | ids vs base (4 / 8 / cold 8) |
|---|---|---|---|---|
| base | 112.2 | 178.2 | 37.3 / 59.2 | — |
| pf64 (per-64 prompt + GEMM-decode scales) | 112.1 (0.999x) | 177.7 | 35.7 / 53.4 (max 0.902x) | 1/4, 3/8, 3/8 exact |
| gm4 (GEMM trunk from 4 agents) | 122.2 (1.089x) | 178.0 | 37.3 / 59.2 | 2/4, 5/8, 8/8 |
| sv64 (per-64 scales in 1-4 agent mat-vecs) | **125.9 (1.122x)** | 177.9 | 37.3 / 59.2 | 1/4, 5/8, 7/8 |
| all (pf64 + gm4 + sv64) | 122.0 (1.088x) | 177.7 | 35.7 / 53.4 | 2/4, 3/8, 2/8 |

Reading:
- Per-64 scales pay off where the mat-vecs are ALU-bound: 4 agents +12.2% (single-stream 1-3 columns: ~0).
- gm4 and sv64 don't add: with gm4 the 4-agent pass becomes a GEMM, so sv64's mat-vec gain is gone. The best pair is
  sv64 + pf64 (expected ~1.12x at 4 agents and ~10% faster cold prefill), not yet measured together.
- 8 agents: nothing changes (GEMM trunk is not ALU-bound the same way; pf64 changes its rounding but not its speed).
- ids differ as expected for lossy changes (split positions 4-91). Quality class: sv64/pf64 are the same per-64
  rounding that passed Tier 1 single-stream (sv64 PPL +0.26%, KL 0.0012) and the accepted prompt default; the agent
  path itself has had no task-level check yet.

27B 8-bit KV part: no data. The 27B engine never started: its pinned 265 MiB embedding allocation failed after the 9B runs had filled the page cache, and the stage line wrongly said 0. Fixed in 2b: one retry, a correct exit code, and the 27B part runs first in the next bundle.

## Lossy speedups, bundle 3: per-64 scales in agent mode + quality (laptop, ffa004c, 2026-12-13 12:27–12:45Z)

Run dir: ~/1060-lossy/experiments/llmasm/bonsai/lossy_runs/b3-20261213T1227Z/. sp = BONSAI_SV_SCALE=64 + BONSAI_PF_SCALE=64.

## Speed (8 slots, 2 interleaved rounds)
| config | 4 agents decoding | 8 decoding | 8 cold ~2K prompts TTFT p50 / max |
|---|---|---|---|
| base | 111.9 tok/s (35.8 ms/pass) | 178.9 | 37.1 / 59.0 s |
| sp | **126.3 (31.7 ms) = 1.129x** | 178.3 (0.996x) | 35.6 / 53.2 s (max 0.902x) |
Confirms bundle 2 (1.122x).

## Quality on the agent path (GSM8K first 50 + 10 code, 4 lockstep agents, greedy)
| config | maths | code | same text as base | right→wrong | wrong→right |
|---|---|---|---|---|---|
| base | 41/50 | 10/10 | — | — | — |
| gm4 (accepted kernel-class change, noise reference) | 43/50 | 10/10 | 47/60 | 0 | 2 |
| sp | 41/50 | 10/10 | 44/60 | 1 (test-19) | 1 (test-7) |
sp's flips are within the noise reference's (gm4: 2 flips). Single-stream Tier 1 for the same rounding: PPL +0.26%, KL 0.0012.

## 27B 8-bit KV: blocked by a kernel limit
fp16: max_ctx auto 5632 positions (65.5 KiB/pos, KV 352 MiB), fidelity baseline recorded. q8rot refused: 8-bit KV needs the
tiled decode attention, which needs 16 % (query heads per KV head) == 0; the 27B has 6. Getting 8-bit KV on the 27B means
an 8-bit variant of the split attention kernels (new kernel work, ~2x context: ~5.6K -> ~11K).

