# Tune thread results (Bonsai-2-9B, no-CUDA engine)

Review artifact for PR #24 (merged into `claude/project-thread-09vybx`). The raw logs live on the laptop in
`~/1060-tune/experiments/llmasm/bonsai/tune_runs/` (ignored by git); this page records what they showed.

## Runs

| run | commit | stages | notes |
|---|---|---|---|
| 1 | 6ee0b01 (2026-12-06 19:01Z) | build PASS, sass PASS, tune_test PASS, q2_bench FAIL, tune_check reported PASS but faulted | GPU fault, see "Spill fault" |
| 2 | 518a557 (19:29Z), `SKIP_TEST=1` | build, sass, q2_bench, tune_check all PASS | no Xid in the kernel log |
| 3 | 5f509f4 (20:27Z), `SKIP_BENCH=1 PHASES=B` | build, sass, tune_test, tune_check all PASS | attention checks to 60K, interleaved A/B |
| 4 | 864b02e, q2_bench `NO_GEMM=1` | ALL OK | restructured decode mat-vec probe |
| 5 | 640776d, `PHASES=AH A_ONLY=hb` | build, sass, tune_check PASS | hb toggle end to end |
| 6 | 9237a59, `PHASES=AM A_ONLY=pick` | build, sass, tune_check PASS, no faults | MTP draft head on the picked column |
| 7 | 7ccb409, `PHASES=AQM A_ONLY='Q8\|Q4' M_LONG=8000` | tune_check PASS, no faults; q8_bench FAIL (bench bug, see below) | MTP layer mat-vecs, pick at 8K |
| 8 | 5fa104c (night bundle), `PHASES=AP` | tune_check PASS | prep chain, activations via ld.global.cg |
| 9 | 488a83a, `PHASES=AP` | tune_check PASS | prep chain fixed (L1 loads), with / without L2 prefetch |
| 10 | 07105fe, `GEMM_ID=1 PHASES=AG` | tune_check PASS; q2_bench FAIL (old GEMV tolerance, see below) | prefill GEMM variants |

- **Hardware and model:** GTX 1060 Max-Q 6 GB (sm_61), driver 550.163.01, laptop on the 130 W charger.
- **Model:** Ternary-Bonsai-2-9B Q2_0, with MTP from the PQ2_0-MTP-Q8_0 GGUF (ND 2). ctx 32768, fp16 KV.
- **Cubin:** the committed `bonsai_kernels.cubin` at each commit, built with NVRTC 12.6 and reproducible (a rebuild matches byte for byte).
- **Kernels after the `_s` removal:** every kernel still in the cubin is byte-identical to the 518a557 build.

## What these checks cover

Two different claims are kept apart on this page:

- **Path against path (this page).** `tune_check` compares a new engine path with the path it replaces, inside the same server
  (phase A: exact / near-tie / genuine; phases B, H, M: speed). A clean result means the change is neutral relative to the engine
  as it was. It says nothing new about whether the engine itself is right.
- **Server against an independent reference (not on this page).** That is `serve_check.py` / `run_serve.sh`: server ids against
  `bonsai_pascal`, llama-server and the fp32 arbiter. The last full serving validation predates PR #24, so the tuned defaults
  (tiled attention, cols3 prep, fused DeltaNet, picked-column draft head, Q4 MTP layer) have not yet been through it. It is due in the next
  bundled server run.

## Kernel checks (`tune_test`, run 1, random 9B-shaped data)

| check | result |
|---|---|
| Fused conv + DeltaNet (`k_cdelta_cols`) vs `k_conv_cols` + `k_delta_cols`, T 1-4, grouped 0/1 | outputs, conv slots and state slots bit-identical; time about the same (809 vs 827 us, ..., 2170 vs 2169 us) |
| Decode prep `k_prep_cols3` vs `k_prep_cols` (rmsnorm 4096, 4096, swiglu 12288) | 2.39x / 2.64x / 2.48x faster; 0 int8 codes off on this data |
| Tiled vs split attention, fp16 KV, T 16 | 1.33x at pos 0, 2.69x at 1K, 2.34x at 4K, 2.57x at 16K, 2.59x at 30K (16557 -> 6390 us) |
| Tiled vs split attention, T 3 (decode) | 1.0x to 1.5x; fp32 KV similar |
| Worst difference, all attention cases | 4e-7 of max \|out\| |

Run 3 extended this to 45K and 60K positions (the autotuned server uses ctx 65280). All cases pass, with worst difference at most 4.1e-7.

| case | 45K | 60K |
|---|---|---|
| fp32 KV, T 16 | 25156 -> 9725 us (2.59x) | 33486 -> 12752 us (2.63x) |
| fp32 KV, T 3 | 1.44x | 1.43x |
| fp16 KV, T 16 | 24880 -> 9508 us (2.62x) | 32664 -> 12374 us (2.64x) |
| fp16 KV, T 3 | 1.50x | 1.50x |

At other fp16 positions, T 16 was 1.30x at pos 250 and 2.37-2.75x from 1K up. T 3 was 1.22-1.49x.

## Correctness of the server paths (`tune_check` phase A, run 2)

Each new toggle was run alone on the old path, and all of them together, over 13 prompts × 48 greedy tokens. Each was compared with the old path.
Every split was classified with `serve_check.tie_report`. A split counts as a near-tie when both top-2 gaps are under 0.1, the
logits are within 0.1, and each path's pick is in the other's top 2.

| configuration | exact | near-tie | outside the 0.1 rule |
|---|---|---|---|
| all new (defaults) | 8 | 2 (prose, length 16) | 3 (story, code, French) |
| decode prep cols3 alone | 10 | 1 (French) | 2 (story, prose) |
| fused conv + DeltaNet alone | 13 | 0 | 0 |
| tiled decode attention alone | 11 | 1 (prose) | 1 (French) |
| tiled prefill attention alone | 10 | 1 (prose) | 2 (story, code) |
| **total** | **52** | **5** | **8** |

The 8 splits outside the rule, as logged (pick, gap to the runner-up, largest logit difference over the shared top 16):

| configuration, prompt | new path | old path | logit diff | why it is outside the rule |
|---|---|---|---|---|
| all new, story | 6213 (0.015 to 5888) | 5888 (0.009 to 4593) | 0.067 | three-way tie: 6213 is not in the old top 2 |
| all new, code | 466 (0.005 to 26126) | 466 (0.111 to 26126) | 0.085 | old gap 0.111 |
| all new, French | 629 (0.041 to 25763) | 25763 (0.023 to 629) | 0.109 | logit diff 0.109 |
| cols3, story | 6213 (0.010 to 5888) | 5888 (0.009 to 4593) | 0.070 | three-way tie |
| cols3, prose | 13437 (0.061 to 33439) | 13437 (0.107 to 33439) | 0.087 | old gap 0.107 (same pick at the probe) |
| tiled decode attention, French | 629 (0.002 to 25763) | 25763 (0.023 to 629) | 0.111 | logit diff 0.111 |
| tiled prefill attention, story | 6213 (0.035 to 5888) | 5888 (0.009 to 4593) | 0.061 | three-way tie |
| tiled prefill attention, code | 26126 (0.020 to 466) | 466 (0.111 to 26126) | 0.093 | old gap 0.111 |

These remain **outside the 0.1 threshold**, which has not been revised. The largest logit difference anywhere is
0.111 nats. The user made the new paths default on 2026-12-06 19:52Z, accepting near-tie splits as for batched prefill.
That decision was based on the analysis above; the threshold itself was not changed. An fp32-arbiter check
(`split_arbiter.py`) of these 8 prefixes has not been run.

## Speed: interleaved A/B (`tune_check` phase B, run 3)

Old and new alternate within each round, with a fresh engine per configuration and cold prompts. The figures are paired medians, with the
min-max of the per-round ratios in brackets. Spreads stay within about 0.5%.

| | rounds | old | new | speed-up |
|---|---|---|---|---|
| Decode, short prompt (tok/s) | 5 | 58.20 | 59.94 | 1.029x (1.027-1.033) |
| Time to first token, 2048 tokens (s) | 5 | 7.74 | 7.36 | 1.050x |
| Decode after 2048 tokens (tok/s) | 5 | 67.43 | 72.15 | 1.070x |
| Time to first token, 16000 tokens (s) | 5 | 90.37 | 68.17 | 1.324x (1.321-1.327) |
| Decode after 16000 tokens (tok/s) | 5 | 46.22 | 54.24 | 1.172x |
| Time to first token, 30000 tokens (s) | 3 | 227.63 | 149.39 | 1.522x (1.519-1.524) |
| Decode after 30000 tokens (tok/s) | 3 | 36.02 | 42.86 | 1.190x |

## MTP tail: draft head on the picked column (`BONSAI_MTP_PICK`, run 6)

- **Profile (decode after 2K tokens, ND 2):** trunk 24.8 ms, main head 2.6 ms, MTP tail 8.1 ms per step. The two draft-head
  launches (`k_q2c3_argm` 2.6 ms, `k_q2c1_argm` 1.7 ms) were 53% of the tail and already at the bandwidth ceiling (~171 GB/s); the Q8_0 MTP
  layer mat-vecs were about 40%.
- **Change:** the accept count is known before the tail, so `k_pick_q` copies the accepted column's activations into column 0 and the draft
  head runs on one column instead of T. Only that column's draft is ever used, so the output and the drafts are the same by construction.
- **Correctness (path against path, not against a reference):** the picked-column path matched the all-columns path on 13/13 prompts
  (0 near-tie, 0 genuine), with drafts accepted 342/560 on both. This shows the change is neutral relative to the engine as it was; it
  does not re-validate the server against `bonsai_pascal`, llama.cpp or an fp32 reference (see "What these checks cover").
- **Context length (run 7):** after an 8000-token prompt the gain holds: ND 2 decode 55.72 -> 57.11 tok/s (1.025x), ND 1 62.52 -> 63.06
  (1.007x); TTFT 8K 30.80 s, 1.000x. ND 2 short 1.032x and after 2K 1.028x again.
- **Speed (5 interleaved rounds, paired medians):**

  | | all columns | picked column | speed-up |
  |---|---|---|---|
  | ND 2, decode short prompt (tok/s) | 59.91 | 61.79 | 1.031x |
  | ND 2, decode after 2048 tokens (tok/s) | 71.99 | 74.30 | 1.031x |
  | ND 2, time to first token 2048 | | | 1.000x |
  | ND 1, decode short prompt (tok/s) | 73.00 | 73.79 | 1.011x |
  | ND 1, decode after 2048 tokens (tok/s) | 74.51 | 75.30 | 1.010x |
  | ND 1, time to first token 2048 | | | 1.001x |

- **Default since this run:** `BONSAI_MTP_PICK=1` (identical output). `BONSAI_MTP_PICK=0` restores the all-columns head.

## MTP layer mat-vecs (run 7)

The MTP layer (Q8_0, ~258 MB at the 9B shapes) is read twice per decode step at ND 2; its mat-vecs ran at ~153-165 GB/s.

- **Q8_0 with 4 / 8 rows per warp** (`k_q8c*_r4/_r8`, bit-identical): 13/13 exact each, acceptance identical. Kernel level (q8_bench):
  1 column R4 0.983x, R8 0.902x; 3 columns R4 1.052x. End to end: R4 decode 1.002x short, 1.003x after 2K; R8 0.999x / 0.998x.
  **No gain, removed** (kernels, `BONSAI_Q8_R`, bench variants).
- **Q4_0 MTP layer** (`BONSAI_MTP_Q4`, load-time requantization of the Q8_0 weights, llama.cpp's Q4_0 rule):
  - Output: 13/13 exact (path against path), as it must be: every draft is verified by the trunk.
  - Acceptance: 344/554 vs Q8 342/560 overall. Per prompt (Q4 vs Q8, accepted/drafted): 2K 32/34 vs 32/32, story 22/50 vs 21/52, code
    28/40 vs 27/42, French 24/46 vs 22/50, Chinese 16/62 vs 17/60, JSON 30/36 both, prose 21/52 vs 20/54, 4K mixed 27/42 vs 28/42,
    8K 29/38 both. No language loses more than one accepted draft.
  - Kernel level: MTP layer 1.91x faster at 1 column (819 vs 1563 us), 1.73x at 3 columns (961 vs 1657 us).
  - End to end (ND 2, 5 rounds, paired medians): decode short 61.57 -> 66.33 tok/s (**1.077x**), TTFT 2K 1.017x, decode after 2K
    74.11 -> 73.86 (0.997x; on that prompt Q4 needed one extra pass in 64 tokens).
  - q8_bench marked every Q4 check BAD (relative error 0.33-0.66). Cause: the bench's own fp16 decoder dropped the sign, and Q4_0
    scales are negative whenever a block's largest value is positive. The engine's decoder is signed (and acceptance shows the
    drafts are right); the bench is fixed and re-run in run 8.
  - **Default since run 7** (keep-only-gains rule): `BONSAI_MTP_Q4=1`; `BONSAI_MTP_Q4=0` restores Q8_0. Run 8 confirms with the fixed
    unit check and an 8K A/B.

## Decode prep chained into the mat-vec (runs 8-9, removed)

Asked for as "fold the norm into the mat-vec". The decode prep (RMSNorm / swiglu, signs, 4096-point Hadamard, int8) needs the
whole vector for every output, so a literal fusion would redo the transform in every 16-row mat-vec CTA. Tried instead:
`BONSAI_PREP_CHAIN` launched the prep (`k_prep_cols3_sig`) and the mat-vec (`k_q2c*_w`) back to back without a WAIT_FOR_IDLE,
synchronised by per-CTA epoch flags, the waiting CTAs prefetching their weights into L2. Arithmetic unchanged.

| run | variant | correctness | decode short | after 2K | after 8K |
|---|---|---|---|---|---|
| 8 | activations via ld.global.cg | 13/13 exact | 0.749x | 0.754x | 0.783x |
| 9 | L1 loads + L2 weight prefetch | 13/13 exact | 0.943x | 0.944x | 0.952x |
| 9 | L1 loads, no prefetch | 13/13 exact | 1.006x | 1.005x | 1.004x |

TTFT 1.000x throughout; drafts 344/554 on every path. Lessons: the mat-vecs depend on L1 hits for the activation vector (every
CTA re-reads it per row group), and an L2 prefetch of the weights costs more than it hides. The best variant gains 0.5%, within
noise, against a spin-wait on the GPU, so the toggle, its kernels and `nvp_no_wfi_next` were removed (keep-only-gains rule).
The prep's share of decode is therefore not recoverable this way; a smaller Hadamard or a prep spread over more SMs would be
the next things to try.

## Prefill GEMM, bit-identical variants (run 10, removed)

The linear part of prefill (3.381 ms per prompt token; ~101 s of a 30K prompt's 147 s) is ~85% `k_q2g16w4` GEMM. Identical
output fixes each output's float operations and their order (K split in 2 warps, 128-weight steps in order, the per-32-block
`fmaf(dw, fmaf(f.x, fs, -f.y), acc)`), so only scheduling, occupancy and the integer part could change. Variants, all checked
bit-identical on every output (q2_bench `GEMM_ID`, 4 tensors) and 13/13 exact end to end:

| variant | kernel speed (qkv / gate / down / attn_q) | TTFT 2K | TTFT 8K |
|---|---|---|---|
| split dp4a chain (2 chains of 4 + IADD) | 1.000 / 0.993 / 0.986 / 0.994x | 0.990x | 0.991x |
| 1 row per lane (63 regs, 4 CTAs/SM instead of 2) | 0.94 / 0.89 / 0.90 / 0.94x | 0.891x | 0.895x |
| both | 0.89 / 0.85 / 0.87 / 0.88x | 0.861x | 0.867x |

Base `k_q2g16w4_set` at 16 columns: 296 / 332 / 362 / 238 µs (453-607 G dp4a/s). Doubling occupancy loses and one extra
integer add per 8 dp4a loses: the loop is bound by instruction issue, not latency. Per 8 dp4a it also issues 1 FADD, 2 FFMA and
~1.5 shared loads for the per-32 activation scales; those are fixed by the identical-output rule. All three variants were
removed. What is left for this GEMM is lossy: coarser activation scales (parked by the user until a GSM8K/code quality check).

The q2_bench FAIL in this run was the old GEMV check: fp32 outputs near zero after cancellation (e.g. 2.4e-5 with an error of
1.1e-7) measured against a 1e-3 floor came out at 1.0-1.1e-4. The check now measures the error against the sum of |block terms|.

## Prefill DeltaNet v4 (run 11, default)

`k_delta_pf2` (the old default) holds 92 registers x 512 threads per head, so one CTA fits per SM and the 9B's 32 heads run in
4 waves (27B: 48 heads, 5), each repeating the state-free per-token work (beta / decay dots over D, q / k norms) before its
serial token loop. v4 (`BONSAI_PF_DELTA=4`): `k_delta_pre4` does the state-free work for every head and token at once (a warp
per head and 4 tokens, each weight loaded once for the 4), then `k_delta_pf4` runs one 256-thread CTA per head with 2 value
columns per thread (113 registers, 2 CTAs per SM, 2 waves) and the gated RMSNorm after the loop. Every column keeps v2's float
operations in v2's order, so it is bit-identical by construction.

| check | result |
|---|---|
| tune_test test 4: outputs and state vs v2, 9B and 27B shapes, T 1 / 5 / 16, grouped 0 / 1 | 0 differ everywhere |
| kernel time at T 16, 27B shape (48 heads), v2 / v3 / v4 | 410-421 / 444 / 206 µs (2.0x) |
| kernel time at T 16, 9B shape, v2 / v4 | 1.81-1.88x (absolute times inflated: measured first, GPU clocks still ramping) |
| prompt suite vs v2 (tune_check A) | 13 / 13 exact, MTP drafts 344 / 554 both |
| TTFT 2K / 16K (tune_check D, interleaved, paired medians) | 7.20 -> 6.91 s (1.043x) / 65.40 -> 63.05 s (1.037x) |
| decode short / after 2K / after 16K | 1.002x / 1.000x / 1.002x |

Now the default in `bonsai_serve` and `bonsai_pascal` (`BONSAI_PF_DELTA=2` reverts). Agent mode keeps v2: its fused
prefill + decode pass requires it.

## Prefill activation scales per 64 (run 12, LOSSY, default for the 9B by user decision)

The prefill GEMM is issue-bound (run 10): per 32 weights it does 8 dp4a plus one scale step (FADD, 2 FFMA, scale loads).
`BONSAI_PF_SCALE=64` quantizes the prompt activations with one int8 scale per 64 values (`k_prep_cols3c64`; the per-32 `xf`
layout is kept, the pair shares d), so a 64-weight block (one weight scale) needs one scale step after 16 dp4a
(`k_q2g16w4c`, 123 registers, 2 CTAs/SM). Decode keeps per-32 scales; only prompt processing changes. `run_pfscale.sh`,
laptop 2026-12-07 09:47Z (cd077df), 27 min, all stages pass:

| check | per 32 (old default) | per 64 |
|---|---|---|
| GEMM per matrix (q2_bench, 4 tensors) | 1 | 1.11-1.17x |
| GEMM output RMS error vs fp32 activations | 1 | 1.17-1.20x |
| TTFT 2K / 16K (3 interleaved rounds, paired medians) | 6.92 / 63.10 s | 6.28 / 58.11 s (1.102x / 1.086x) |
| decode after the 2K / 16K prompts | | 1.001x |
| prompt suite, greedy 48 tokens | | 9 / 13 exact, 4 near-tie (story, code, French, prose; gaps 0.005-0.041, logit diffs <= 0.071), 0 genuine |
| MTP drafts accepted over the suite | 344 / 554 | 341 / 564 |
| next-token KL vs the one-token path (yardstick), max over 16 prompts | 1.32e-3 | 1.17e-3; top-1 same 16 / 16 |
| GSM8K first 50 / 10 code tasks (greedy) | 46 / 50, 10 / 10 | 46 / 50, 10 / 10; right/wrong changed on 0 items |

"Decode short" read 0.908x: the story prompt splits at generated token 3 (a 0.005-0.015 near-tie), so that measurement
decodes a different text with different MTP acceptance; decode after the long prompts is unchanged. User decision
(2026-12-07 10:23Z): per 64 is the default for Q2_0 models in `bonsai_serve` and `bonsai_pascal`; `BONSAI_PF_SCALE=32` reverts.
PTQ1_0 (27B) stays per 32 (its GEMM and quality were not evaluated); agent mode keeps per 32 (its own prefill set-up). The
independent server-vs-reference validation (serve_check) has not been rerun with this default; both engines change together.

## Speed: single measurement (`tune_check` phase B, run 2, superseded by the table above)

This was one cold measurement per configuration, run old then new; decode was the median of 3. It agrees with the interleaved run to within 0.5%.

| | old | new | ratio |
|---|---|---|---|
| Time to first token, 2048-token prompt | 7.73 s | 7.38 s | 1.05x |
| Time to first token, 16K | 90.36 s | 68.30 s | 1.32x |
| Time to first token, 30K | 227.59 s | 149.68 s | 1.52x (llama-server 205 s, earlier run) |
| Decode, short prompt | 58.19 tok/s | 59.74 | 1.03x |
| Decode after 2K | 67.43 | 71.97 | 1.07x |
| Decode after 16K | 46.20 | 54.27 | 1.17x |
| Decode after 30K | 36.02 | 42.86 | 1.19x |

**Per-pass GPU profile** (PROF, median of 3, µs: prefill pass / decode trunk / decode head / decode tail).
The coordinator relayed these four rows without labels. From the prefill pass times they appear to be new after 2K, new after
8K, old after 2K, then old after 8K. That would put the 8K prefill pass at 69.3 ms (new) against 90.9 ms (old).

- 58442 / 24813 / 2614 / 8129
- 69295 / 29305 / 2622 / 9187
- 64990 / 27336 / 2616 / 8408
- 90936 / 32788 / 2634 / 9424

## Audit findings

- **Decode mat-vecs:** the 3-column `k_q2c3_*` kernels use 166-168 registers, so 3 CTAs fit per SM (19% occupancy).
  - `__launch_bounds__` caps (128 / 80 / 64 registers) made the compiler spill 16-275 LDL/STL per kernel, and those kernels faulted.
  - So a register cap is not usable here. The next step is restructuring the kernel to keep fewer accumulators, activations and scales live at once.
- **Decode mat-vec restructure probe** (run 4, q2_bench, µs per call):
  - The variants process half a block per lane per step. `k_q2c3_set_hb` (R 4) uses 96 registers, `_hb2` (R 2) uses 56, and `k_q2c3_set` uses 166.

  | tensor | 1-col `c1_r4` | `c3_set` | `set_hb` | `set_hb2` |
  |---|---|---|---|---|
  | attn_qkv | 94.9 | 166.7 | **151.3** | 181.1 |
  | attn_gate | 53.2 | 88.5 | **82.7** | 95.3 |
  | ssm_out | 52.3 | 88.6 | **82.2** | 95.3 |
  | ffn_gate | 135.1 | 246.9 | **218.6** | 262.8 |
  | ffn_down | 132.9 | 239.4 | **213.9** | 253.4 |
  | attn_q | 90.9 | 160.4 | **145.5** | 175.4 |
  | output head | 1701 | 2469 | 2538 | 2923 |

  - `set_hb` is 6-11% faster on every trunk matrix and 1-3% slower on the head. `_hb2` is slower everywhere.
  - Its per-lane partial sums group the halves differently, so it is **not bit-identical**.
  - End to end (run 5, 640776d, `BONSAI_SV_GEMV=hb` against the defaults, 5 interleaved rounds):
    - Decode short 60.03 -> 59.89 tok/s (0.997x, range 0.995-1.000).
    - Time to first token at 2K: 1.003x. Decode after 2K: 0.995x.
    - Correctness: 10 of 13 exact and 3 near-tie (logit diff <= 0.078); none outside the rule.
  - The per-matrix gain does not show up in the engine, so the toggle stays **off**. Fewer live registers are not
    the decode bottleneck in practice, and further register work on these kernels is not planned unless a profile shows otherwise.
- **Prefill GEMM tile sweep** (q2_bench, µs per column-token on qkv / gate / ssm_out / ffn_gate / ffn_down / attn_q):

  | shape | qkv | gate | ssm_out | ffn_gate | ffn_down | attn_q |
  |---|---|---|---|---|---|---|
  | `k_q2g16w4` (baseline: 16 columns, 4 warps) | 17.6 | 8.0 | 8.0 | 20.7 | 22.5 | 14.7 |
  | `k_q2g32w8r1` (32 columns, 8 warps) | 23.3 | 11.1 | 11.1 | 32.1 | 32.0 | 21.7 |
  | `k_q2g32w4` | 43-91 per column-token | | | | | |

  The 16×4 shape stays the baseline. GGML's direction of larger token tiles (J up to 64) is slower for our register-resident weights.
- **vs GGML Q2_0 MMQ:**
  - GGML expands the codes to int8 in shared memory with `__byte_perm`, then pays one I2F per dp4a group, which is quarter rate on Pascal.
  - Our GEMM keeps the decoded weights in registers and uses a magic-number FADD instead of I2F.
  - The pascallama `#pragma unroll` idea is contradicted by the sm61-optimizations measurements (spills, −28% pp512).
- **Ternary offset:** the 0/1/2 code offset is folded into an existing FFMA, so a signed repack saves no instructions there.
- **Spill fault:** a spilling kernel's frame size is not in `.nv.info.<kernel>`, so `k->local` read 0, the local-memory guard missed it, and the launch faulted (Xid 13 + Xid 31 at 0x0).
  - Affected: `k_q2c3_r2` (q2_bench) and the capped mat-vecs.
  - `nvp.h` now counts LDL/STL at load and refuses spilling kernels (PORTING_NOTES pain point 15). No kernel the server uses spills.
- **Removed:**
  - The register-capped families and `BONSAI_SV_GEMV`.
  - The scale-deduplicated `_s` mat-vec/GEMM variants. They were never wired to a packing path, and several of them spilled.
