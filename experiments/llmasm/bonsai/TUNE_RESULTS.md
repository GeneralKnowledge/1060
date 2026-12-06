# Tune thread results (Bonsai-2-9B, no-CUDA engine)

Review artifact for PR #24 (merged into `claude/project-thread-09vybx`). The raw logs live on the laptop in
`~/1060-tune/experiments/llmasm/bonsai/tune_runs/` (ignored by git); this page records what they showed.

## Runs

| run | commit | stages | notes |
|---|---|---|---|
| 1 | 6ee0b01 (2026-12-06 19:01Z) | build PASS, sass PASS, tune_test PASS, q2_bench FAIL, tune_check reported PASS but faulted | GPU fault, see "Spill fault" |
| 2 | 518a557 (19:29Z), `SKIP_TEST=1` | build, sass, q2_bench, tune_check all PASS | no Xid in the kernel log |

- **Hardware and model:** GTX 1060 Max-Q 6 GB (sm_61), driver 550.163.01, laptop on the 130 W charger.
- **Model:** Ternary-Bonsai-2-9B Q2_0, with MTP from the PQ2_0-MTP-Q8_0 GGUF (ND 2). ctx 32768, fp16 KV.
- **Cubin:** the committed `bonsai_kernels.cubin` at each commit, built with NVRTC 12.6 and reproducible (a rebuild matches byte for byte).
- **Kernels after the `_s` removal:** every kernel still in the cubin is byte-identical to the 518a557 build.

## Kernel checks (`tune_test`, run 1, random 9B-shaped data)

| check | result |
|---|---|
| Fused conv + DeltaNet (`k_cdelta_cols`) vs `k_conv_cols` + `k_delta_cols`, T 1-4, grouped 0/1 | outputs, conv slots and state slots bit-identical; time about the same (809 vs 827 us, ..., 2170 vs 2169 us) |
| Decode prep `k_prep_cols3` vs `k_prep_cols` (rmsnorm 4096, 4096, swiglu 12288) | 2.39x / 2.64x / 2.48x faster; 0 int8 codes off on this data |
| Tiled vs split attention, fp16 KV, T 16 | 1.33x at pos 0, 2.69x at 1K, 2.34x at 4K, 2.57x at 16K, 2.59x at 30K (16557 -> 6390 us) |
| Tiled vs split attention, T 3 (decode) | 1.0x to 1.5x; fp32 KV similar |
| Worst difference, all attention cases | 4e-7 of max \|out\| |

**Not yet run:** positions 45K and 60K (added in 3e69a2e). The server profile from the autotune thread uses
ctx 65280, so these are needed before the tiled attention counts as validated across the whole context range.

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

## Speed (`tune_check` phase B, run 2)

This was one cold measurement per configuration, run old then new; decode was the median of 3. It is **not** an interleaved A/B, so treat it as
indicative. From the next run, phase B uses 5 interleaved rounds (3 for prompts of 24K tokens or more) with paired medians.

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
