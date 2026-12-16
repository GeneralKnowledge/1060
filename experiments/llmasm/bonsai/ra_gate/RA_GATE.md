# PR 36 gate: width-specialised exact PTQ1_0 activation reuse

Stage A and Stage B were run in the cloud on 2026-12-12, compiling for sm_61 with NVRTC 12.6 (pip `nvidia-cuda-nvrtc-cu12==12.6.*`), `--use_fast_math -default-device -std=c++17 --ptxas-options=-v`. Every kernel in a table comes from one compile of that table's source.

The raw ptxas output for the ra kernels is kept in `ptxas_*.txt`. Table columns are parsed from that output and from the cubin. SASS instruction counts are non-NOP instruction words in `.text`; LDL/STL counts use the same opcode test nvp.h uses. CTAs/SM is the GP106 limit set by registers (256-register warp granules), 96 KB of shared memory and 8 CTAs of 256 threads.

## Stage A finding: PR 36 as submitted fails the gate

`k_ptq1ra5_set` with the plain `__launch_bounds__(256)` gets 80 registers, an 8-byte stack and **16 bytes of spill stores/loads (4 LDL/STL)**. ptxas aims at 3 CTAs/SM, which its 30 KB of shared memory would allow. nvp.h refuses any kernel with LDL/STL at launch ("faults on this driver path"), so `BONSAI_AGENT_PTQ1_RS=2` would have died at the first 5-agent PTQ1_0 pass. See `ptxas_pr36_as_submitted.txt`.

**Fix (this commit):** ra5/ra6/ra7 now use min-blocks 1, like ra3/ra4. The result is ra5 at 112–114 registers with no spills and 2 CTAs/SM. ra6 and ra7 compile identically with either bound.

## Engine cubin after the fix (`ptxas_engine_fixed.txt`)

| kernel | launch bounds | regs | static smem B | stack B | spill st/ld B | SASS instr | LDL/STL instr | CTAs/SM | warps/SM |
|---|---|---|---|---|---|---|---|---|---|
| k_ptq1ra3_add | (256, 1) | 95 | 18432 | 0 | 0/0 | 1722 | 0/0 | 2 | 16 |
| k_ptq1ra3_set | (256, 1) | 96 | 18432 | 0 | 0/0 | 1722 | 0/0 | 2 | 16 |
| k_ptq1ra4_add | (256, 1) | 104 | 24576 | 0 | 0/0 | 1968 | 0/0 | 2 | 16 |
| k_ptq1ra4_set | (256, 1) | 104 | 24576 | 0 | 0/0 | 1956 | 0/0 | 2 | 16 |
| k_ptq1ra5_add | (256, 1) | 112 | 30720 | 0 | 0/0 | 2214 | 0/0 | 2 | 16 |
| k_ptq1ra5_set | (256, 1) | 114 | 30720 | 0 | 0/0 | 2208 | 0/0 | 2 | 16 |
| k_ptq1ra6_add | (256, 1) | 115 | 36864 | 0 | 0/0 | 2484 | 0/0 | 2 | 16 |
| k_ptq1ra6_set | (256, 1) | 115 | 36864 | 0 | 0/0 | 2472 | 0/0 | 2 | 16 |
| k_ptq1ra7_add | (256, 1) | 118 | 43008 | 0 | 0/0 | 2736 | 0/0 | 2 | 16 |
| k_ptq1ra7_set | (256, 1) | 118 | 43008 | 0 | 0/0 | 2724 | 0/0 | 2 | 16 |
| k_ptq1ra8_add | (256) | 128 | 49152 | 0 | 0/0 | 3000 | 0/0 | 2 | 16 |
| k_ptq1ra8_set | (256) | 128 | 49152 | 0 | 0/0 | 2976 | 0/0 | 2 | 16 |

There are no spills in any ra kernel. The only spilling kernel in the cubin is the old `k_q2c3_r2`, which was already known.

**Existing kernels vs the committed cubin:** 259 of 262 `.text` sections are byte-identical. The 3 that differ (`k_ptq1ra3_set`, `k_ptq1ra4_add`, `k_ptq1ra8_add`) belong to the gemv_ptq1rs family, which NVRTC 12.6 builds non-deterministically: four back-to-back rebuilds of the unchanged source differed from each other in 1–3 of these kernels. Stage C checks them bit-for-bit against the solo kernels on the GPU.

The committed cubin on the base branch was also stale. The source already had the `k_ptq1h32*` kernels, which this build now includes.

## Stage B: launch bounds (`ra_stageB.cu` / `ra_stageB.cubin`, `ptxas_stageB.txt`)

The `_m1`, `_m2` and `_m3` variants are `__launch_bounds__(256, 1/2/3)`. Unsuffixed kernels are the engine definitions, from the same compile.

| kernel | launch bounds | regs | static smem B | stack B | spill st/ld B | SASS instr | LDL/STL instr | CTAs/SM | warps/SM |
|---|---|---|---|---|---|---|---|---|---|
| k_ptq1ra3_add | (256, 1) | 95 | 18432 | 0 | 0/0 | 1722 | 0/0 | 2 | 16 |
| k_ptq1ra3_add_m1 | (256, 1) | 95 | 18432 | 0 | 0/0 | 1722 | 0/0 | 2 | 16 |
| k_ptq1ra3_add_m2 | (256, 2) | 95 | 18432 | 0 | 0/0 | 1722 | 0/0 | 2 | 16 |
| k_ptq1ra3_add_m3 | (256, 3) | 80 | 18432 | 0 | 0/0 | 1710 | 0/0 | 3 | 24 |
| k_ptq1ra3_set | (256, 1) | 95 | 18432 | 0 | 0/0 | 1722 | 0/0 | 2 | 16 |
| k_ptq1ra3_set_m1 | (256, 1) | 95 | 18432 | 0 | 0/0 | 1722 | 0/0 | 2 | 16 |
| k_ptq1ra3_set_m2 | (256, 2) | 95 | 18432 | 0 | 0/0 | 1722 | 0/0 | 2 | 16 |
| k_ptq1ra3_set_m3 | (256, 3) | 80 | 18432 | 0 | 0/0 | 1704 | 0/0 | 3 | 24 |
| k_ptq1ra4_add | (256, 1) | 104 | 24576 | 0 | 0/0 | 1968 | 0/0 | 2 | 16 |
| k_ptq1ra4_add_m1 | (256, 1) | 104 | 24576 | 0 | 0/0 | 1968 | 0/0 | 2 | 16 |
| k_ptq1ra4_add_m2 | (256, 2) | 104 | 24576 | 0 | 0/0 | 1968 | 0/0 | 2 | 16 |
| k_ptq1ra4_add_m3 | (256, 3) | 80 | 24576 | 32 | 56/56 | 1974 | 14/14 | 3 | 24 |
| k_ptq1ra4_set | (256, 1) | 103 | 24576 | 0 | 0/0 | 1962 | 0/0 | 2 | 16 |
| k_ptq1ra4_set_m1 | (256, 1) | 104 | 24576 | 0 | 0/0 | 1956 | 0/0 | 2 | 16 |
| k_ptq1ra4_set_m2 | (256, 2) | 104 | 24576 | 0 | 0/0 | 1956 | 0/0 | 2 | 16 |
| k_ptq1ra4_set_m3 | (256, 3) | 80 | 24576 | 32 | 56/56 | 1968 | 14/14 | 3 | 24 |
| k_ptq1ra5_add | (256, 1) | 114 | 30720 | 0 | 0/0 | 2214 | 0/0 | 2 | 16 |
| k_ptq1ra5_add_m1 | (256, 1) | 114 | 30720 | 0 | 0/0 | 2214 | 0/0 | 2 | 16 |
| k_ptq1ra5_add_m2 | (256, 2) | 114 | 30720 | 0 | 0/0 | 2214 | 0/0 | 2 | 16 |
| k_ptq1ra5_add_m3 | (256, 3) | 80 | 30720 | 32 | 64/64 | 2238 | 16/16 | 3 | 24 |
| k_ptq1ra5_set | (256, 1) | 114 | 30720 | 0 | 0/0 | 2208 | 0/0 | 2 | 16 |
| k_ptq1ra5_set_m1 | (256, 1) | 114 | 30720 | 0 | 0/0 | 2208 | 0/0 | 2 | 16 |
| k_ptq1ra5_set_m2 | (256, 2) | 114 | 30720 | 0 | 0/0 | 2208 | 0/0 | 2 | 16 |
| k_ptq1ra5_set_m3 | (256, 3) | 80 | 30720 | 32 | 64/64 | 2226 | 16/16 | 3 | 24 |
| k_ptq1ra6_add | (256, 1) | 115 | 36864 | 0 | 0/0 | 2484 | 0/0 | 2 | 16 |
| k_ptq1ra6_add_m1 | (256, 1) | 115 | 36864 | 0 | 0/0 | 2484 | 0/0 | 2 | 16 |
| k_ptq1ra6_add_m2 | (256, 2) | 115 | 36864 | 0 | 0/0 | 2484 | 0/0 | 2 | 16 |
| k_ptq1ra6_add_m3 | (256, 3) | 80 | 36864 | 96 | 184/184 | 2544 | 46/46 | 2 | 16 |
| k_ptq1ra6_set | (256, 1) | 115 | 36864 | 0 | 0/0 | 2472 | 0/0 | 2 | 16 |
| k_ptq1ra6_set_m1 | (256, 1) | 115 | 36864 | 0 | 0/0 | 2472 | 0/0 | 2 | 16 |
| k_ptq1ra6_set_m2 | (256, 2) | 115 | 36864 | 0 | 0/0 | 2472 | 0/0 | 2 | 16 |
| k_ptq1ra6_set_m3 | (256, 3) | 80 | 36864 | 96 | 184/184 | 2532 | 46/46 | 2 | 16 |
| k_ptq1ra7_add | (256, 1) | 118 | 43008 | 0 | 0/0 | 2736 | 0/0 | 2 | 16 |
| k_ptq1ra7_add_m1 | (256, 1) | 118 | 43008 | 0 | 0/0 | 2742 | 0/0 | 2 | 16 |
| k_ptq1ra7_add_m2 | (256, 2) | 118 | 43008 | 0 | 0/0 | 2736 | 0/0 | 2 | 16 |
| k_ptq1ra7_add_m3 | (256, 3) | 80 | 43008 | 48 | 88/88 | 2760 | 22/22 | 2 | 16 |
| k_ptq1ra7_set | (256, 1) | 116 | 43008 | 0 | 0/0 | 2724 | 0/0 | 2 | 16 |
| k_ptq1ra7_set_m1 | (256, 1) | 118 | 43008 | 0 | 0/0 | 2724 | 0/0 | 2 | 16 |
| k_ptq1ra7_set_m2 | (256, 2) | 119 | 43008 | 0 | 0/0 | 2724 | 0/0 | 2 | 16 |
| k_ptq1ra7_set_m3 | (256, 3) | 80 | 43008 | 48 | 88/88 | 2748 | 22/22 | 2 | 16 |
| k_ptq1ra8_add | (256) | 128 | 49152 | 0 | 0/0 | 2994 | 0/0 | 2 | 16 |
| k_ptq1ra8_add_m1 | (256, 1) | 139 | 49152 | 0 | 0/0 | 2994 | 0/0 | 1 | 8 |
| k_ptq1ra8_add_m2 | (256, 2) | 128 | 49152 | 0 | 0/0 | 2994 | 0/0 | 2 | 16 |
| k_ptq1ra8_add_m3 | (256, 3) | 80 | 49152 | 128 | 260/256 | 3126 | 64/65 | 2 | 16 |
| k_ptq1ra8_set | (256) | 128 | 49152 | 0 | 0/0 | 2976 | 0/0 | 2 | 16 |
| k_ptq1ra8_set_m1 | (256, 1) | 139 | 49152 | 0 | 0/0 | 2976 | 0/0 | 1 | 8 |
| k_ptq1ra8_set_m2 | (256, 2) | 128 | 49152 | 0 | 0/0 | 2976 | 0/0 | 2 | 16 |
| k_ptq1ra8_set_m3 | (256, 3) | 80 | 49152 | 128 | 260/256 | 3114 | 64/65 | 2 | 16 |

What this shows:
- **The smaller shared memory of the 5–7 column kernels does not buy occupancy.** Every width from 4 to 8 holds at 2 CTAs/SM (16 warps) without spills. Getting to 3 CTAs/SM needs 80 registers, and that spills in every width from 4 to 8 (16–65 LDL/STL). For ra6 and ra7, shared memory caps them at 2 CTAs anyway. So the expected gain of ra5/6/7 over the old ra8-with-padding path comes only from **not computing the padding columns** (fewer FMAs and less staging), not from occupancy.
- **ra8 with min-blocks 1 gets worse:** 139 registers drops it to 1 CTA/SM. The plain bound (128 registers, 2 CTAs) stays.
- **New lead:** `k_ptq1ra3_*_m3` fits in 80 registers with **no spills**, so it runs at 3 CTAs/SM (24 warps) where the default has 2. ra_bench times it next to the default. It is bit-identical by construction, since it is the same template, but the laptop run checks that.

## Stage C and E (laptop, `run_ra_gate.sh`)

- **Stage C** is `ra_bench.c`. For each tensor it checks every ra kernel (engine and Stage B cubin, set and add, ncol = width, plus ra8 at ncol 5–7 for the old path) against `k_ptq1d_r8` / `k_ptq1d_add_r8` run on each column alone. Each tensor gets 8 columns with 4 activation patterns: random, 50x spikes, an all-zero column and a constant column. The test also checks that padding columns stay untouched. Tensors are the 9B's blk.0 ffn_gate/up/down, attn_qkv and ssm_out, plus blk.3 attn_q and attn_output. Pass means bit-identical. ra_bench also reports GPU µs per launch (median of interleaved rounds), the ratio to w × solo, and the GEMM `k_ptq1g8w4` (RS=0 path, different float order) for reference.
- **K alignment:** every 9B PTQ1_0 matrix has K = 4096 or 12288, so the `K % 4096` fallback cannot occur on the 9B. ra_bench skips and reports such tensors. In the engine the fallback is the unchanged host check in `ma_ptq1_rs`.
- **Stage E** runs only if C passes. It is `ra_ab.py`, with RS=0/1/2 interleaved by engine restart (order 0 1 2, then 2 1 0), widths 3–8 and 2 rounds. It records aggregate and per-agent tok/s, ms per pass, inter-token p50/p95, exact vs alone, and VRAM.
- **Reporting rule (user):** a kernel-level gain is never reported as an inference gain.

## Results (laptop, GTX 1060 Max-Q, af8fe16, 2026-12-13 00:05–00:18Z, run ragate-20261213T000509Z, FAILS=0)

**Stage C passes.** Every ra kernel is bit-identical per column to the solo kernels on both cubins: set 126/126, add 126/126. The Stage B `_m3` variants were skipped because they spill. (The 22:56Z add failures were the test bug fixed in af8fe16.)

**Stage E.** Width-1 ids are identical across modes, and RS=1 vs RS=2 ids are identical where both use the same ra kernels. Aggregate tok/s, mean of 2 interleaved rounds:

| Width | RS=0 | RS=1 (default) | RS=2 | RS=2 vs RS=1 |
|---|---|---|---|---|
| 3 | 103.2 | 103.1 | 103.1 | 0 |
| 4 | 121.9 | 121.75 | 121.15 | −0.5% |
| 5 | 132.05 | 131.85 | 135.65 | **+2.9%** |
| 6 | 141.7 | 141.3 | 143.15 | +1.3% |
| 7 | 150.5 | 150.85 | 152.2 | +0.9% |
| 8 | 155.7 | 155.6 | 151.8 | **−2.4%** |

- **Noise floor.** At widths 5–8, RS=0 and RS=1 run the same kernels, and they agree within ±0.3%. So the RS=2 changes at widths 5–7 are real but small. The w8 loss is also real: ra8 is slower than the GEMM `k_ptq1g8w4` it replaces, which matches the kernel-level timing.
- **RS=1 (ra3/ra4 at 3–4 agents) gains nothing end to end** against the exact mat-vec kernels: 103.1 vs 103.2 and 121.75 vs 121.9.
- **Exact vs alone.** Agent 0 diverges from its solo run at token 62 in every mode, so that split comes from something other than the ra kernels. RS=2 removes agent 1's split at token 25 at widths 6–7 (exact vs alone 4/6 → 5/6 and 5/7 → 6/7). That fits ra being bit-identical per column where g8w4 uses another float order. At w8, RS=2 adds a split for agent 6 at token 92. That is unexplained: ra8 is exact per column against `k_ptq1d_r8`, so either the solo run uses a different kernel for some tensor, or the split happens in a non-PTQ1 kernel whose input changed. These splits still need classifying as near-tie or genuine (top-2 gap at the split token) before any default change.

**Reading (kernel gain ≠ inference gain).** Width-specialised exact reuse is correct, gives +0.9–2.9% end to end at 5–7 agents, and loses 2.4% at 8. A width-limited RS=2 (ra5–7, with w8 staying on g8w4) would keep the gains and drop the loss. That is a decision for the PR owner and is not made here. Nothing changes the default.

## Decision (PR owner, 2026-12-13 00:21Z)

| Area | Decision |
|---|---|
| Kernel implementation | Retain |
| Default at 3–4 agents | Leave unchanged |
| Specialised path at 5–7 agents | Candidate, not default yet |
| Specialised path at 8 agents | Rejected (slower than the GEMM it replaces) |
| Paper claims | Weight reuse is a small measured effect, kept separate from shared-tile attention |
| Divergence classification | Required before any default change |

The default stays as it is until the §5c shared-tile validation and the 8-agent split classification are done.

**Follow-up run (`run_ra_paired.sh`, about 20–25 min).**
- RS=1 vs RS=2 at 5, 6, 7 and 8 agents, 6 interleaved rounds. Reports the paired per-round ratio with mean, SD and a 95% t-interval, plus median throughput, per-agent tok/s and ITL.
- Every split is classified from the solo top-2 logit gap at the split token, in pick mode.
- A whole-pass profile (APROF) by width in both modes separates kernel time from the rest of the pass.

A narrowly scoped 5–7 path is proposed only if the interval excludes 1 at those widths and no split is genuine.

## Paired follow-up results (laptop, 146ce95, 2026-12-13 02:53–03:13Z, run rapaired-20261213T025318Z, FAILS=0)

Paired RS=2/RS=1 aggregate throughput ratio, 6 interleaved rounds, 95% t-interval:

| Width | Mean | 95% CI | Aggregate tok/s, RS=1 → RS=2 |
|---|---|---|---|
| 5 | 1.0275 | 1.0258–1.0293 | 132.05 → 135.65 |
| 6 | 1.0140 | 1.0116–1.0164 | 141.45 → 143.5 |
| 7 | 1.0150 | 1.0122–1.0177 | 150.25 → 152.65 |
| 8 | 0.9811 | 0.9769–0.9854 | 155.55 → 152.7 |

- **Throughput.** The intervals exclude 1 at every width. The 5–7 path gains a small but resolved +1.4% to +2.8%, and the 8-agent path loses 1.9%.
- **Profile, ms per pass at RS=1 vs RS=2.**
  - 5 agents: 37.97 vs 36.94. The ra5 set kernel takes 18.94 ms against g8w4's 19.46.
  - 8 agents: 51.60 vs 52.60. ra8 takes 26.09 against g8w4's 25.24.
  - So the end-to-end differences come from the PTQ1_0 mat-vec time itself.
- **Exact vs alone.** RS=1 → RS=2: w6 4/6 → 5/6, w7 5/7 → 6/7, w8 6/8 both. RS=2 removes agent 1's split at token 25 at widths 6–8. At w8 it adds agent 6's split at token 92. Agent 0's split at token 62 appears in every mode and width.
- **Classification: not done.** The classifier had a bug. In pick mode the engine prints no `A a T` lines, so no ids were collected and all 12 splits came back "unclassified". This was fixed in da454ce. The classification-only rerun (`ROUNDS=1 NOPROF=1 ./run_ra_paired.sh`, a few minutes) is still required before any default change.

## Split classification (laptop, 9cf6330, 2026-12-13 03:19–03:24Z, run rapaired-20261213T031948Z, FAILS=0)

All 12 splits are **near-ties**. In every case the solo prefix matches up to the split, the grouped token is the solo runner-up, and the solo top-2 gap is below 0.1. None are genuine.
- Agent 0 at token 62, gap 0.0190: every width, both modes.
- Agent 1 at token 25, gap 0.0580: RS=1 at widths 6–8.
- Agent 6 at token 92, gap 0.0690: RS=2 at width 8.

Both conditions for proposing the narrow path now hold: the paired intervals exclude 1 at 5–7 agents, and no split is genuine. **`BONSAI_AGENT_PTQ1_RS=3`** (opt-in) adds that path: width-specialised ra3–ra7, with 8 agents kept on `k_ptq1g8w4`. The default stays 1 until the owner decides.

**Owner decision (2026-12-13 07:05Z):** RS=3 stays opt-in. The default remains 1 (reuse at 3–4 agents only).
