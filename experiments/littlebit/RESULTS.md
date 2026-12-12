# PTQ1_0 repack and compatibility suite: results

Copied from the project write-up (/mnt/project-files/bonsai-lossless/). Raw laptop output: ~/littlebit-runs/ on the lab laptop.

## Results (GTX 1060 laptop, 2026-12-08 09:55Z, commit 2a8e29b, 0 failed checks)

Weight level: every Q2_0 tensor converted, whole-file verify passed (metadata identical, other tensors byte-identical).
Inference level: our no-CUDA engine, greedy, no MTP, same per-32 prefill scales for both formats.

| model | tensors exact | file | peak VRAM | max context (server auto) | decode tok/s | greedy ids |
|---|---|---|---|---|---|---|
| Bonsai-4B | 201/201 | -21.7% | 1434 -> 1067 MiB | 132,608 -> 156,416 | 85.07 -> 81.39 (-4.3%) | identical 132/132 |
| Bonsai-9B | 202/202 | -21.9% | 2639 -> 1861 MiB (-778) | 94,720 -> 131,840 (+39%) | 60.69 -> 54.21 (-10.7%) | first split at position 106 (to classify) |
| Bonsai-27B | 402/402 | Q2_0 7.6 GB does not fit; repack = PrismML's published PTQ1_0 value for value | - | - | 17.42 vs 17.43 (repack vs PrismML file) | identical |

Notes: the VRAM saving includes the token embedding moving to host RAM (the engine's PTQ1_0 path does that, as for the 27B);
the decode cost comes from the PTQ1_0 mat-vec reading memory more slowly than the tuned Q2_0 one. Multi-agent mode and MTP
do not accept PTQ1_0 yet, so concurrency is not measured.

## Related work (no priority claimed)

Lossless compression of model weights, including already-quantised ones, is an established area: ZipNN (byte grouping +
entropy coding), DFloat11 and NeuZip (lossless float compression), and "Approaching Shannon Bound" (ISCA 2026, tile-level
ANS decompression fused with GPU matmul, 1.5B-405B models). PTQ1_0 itself is PrismML's format, and PrismML already publishes
Bonsai in it. What this experiment adds is narrower: a checked format-level repack that relies on a property of the trained
weights (ternary values, one scale per 128), executed directly from packed storage by our own Pascal engine without CUDA,
and measured as GPU capacity.

## BitNet b1.58 2B4T (microsoft/bitnet-b1.58-2B-4T, MIT, 1.18 GB safetensors, sha256 8143ae11...)

Surveyed in the cloud session (download took 15 s; nothing on the laptop).

| class | tensors | share of weights | bytes now -> as PTQ1_0 |
|---|---|---|---|
| exact | 2 | 1.0% | 0.006 -> 0.005 GB |
| transform | 208 | 85.4% | 0.515 -> 0.451 GB |
| lossy (embedding, BF16) | 1 | 13.6% | 0.657 GB (ternary would be rel. err 0.53) |
| keep (norms etc.) | 121 | ~0% | 0.001 GB |

- Every linear layer is ternary with ONE scale per tensor (W = codes / weight_scale). PTQ1_0 holds the codes exactly,
  but 1/weight_scale is fp16-exact for only 2 of 210 tensors (worst fp16 rounding 4.4e-4 relative), hence "transform".
- Lossless route: PTQ1_0 codes with d = 1.0 (exact) plus one fp32 multiplier per tensor applied to the output.
  That needs a per-tensor output scale in the engine (small change), not a new format.
- Saving is small here: BitNet already packs 2 bits/weight with no per-group scales; PTQ1_0 gives 0.515 -> 0.451 GB
  (-12.5%). Pure 5-trits-per-byte packing (1.6 bpw, no group scale) would give 0.412 GB (-20%).
- The BF16 embedding (tied head) is 56% of the file and is not ternary: it is the real size lever for this model.
- Other differences our engine would need for BitNet: Llama-style architecture (not Qwen3.5 DeltaNet), squared-ReLU
  FFN, sub-norms, 8-bit per-token activation quantisation in training.

## Qwen4-35B-A3B allocation (headers only, nothing downloaded)

Repo unsloth/Qwen4-35B-A3B-GGUF exists as described: every quant is 2 files, file 2 = the per-layer table
(`per_layer_token_embd`, 20.48 G values, IQ4_NL 11.52 GB in all quants up to Q4_K_XL; Q5_1/Q8_0/BF16 versions in engram/).
No standard IQ2_XXS exists in bartowski/ or ggml-org/; bartowski IQ2_XS is the closest standard recipe.

| group | Unsloth UD-IQ2_XXS | Unsloth UD-IQ2_XS | bartowski IQ2_XS |
|---|---|---|---|
| routed experts (33.0 G w) | 9.76 GB, 2.37 bpw | 10.64 GB, 2.58 bpw | 9.76 GB, 2.37 bpw |
| expert types by depth | L0-23 IQ2_XXS (down IQ2_XS), L24-31 IQ2_XS (down IQ2_S), L32-39 IQ2_S (down IQ3_XXS), L40 Q4_K | L0-23 IQ2_XS/IQ2_S, L24-39 IQ2_S/IQ3_XXS, L40 Q4_K | L0-39 IQ2_XS, L40 Q4_0 |
| DeltaNet/SSM (1.0 G) | 5.06 bpw (Q4_K/Q6_K) | 5.80 | 4.40 (IQ4_XS) |
| attention (0.47 G) | 6.41 bpw | 6.77 | 4.85 |
| shared expert (0.13 G) | 8.42 bpw (Q8_0) | 8.42 | 6.40 |
| token embedding / output | IQ4_NL / Q5_K | IQ4_NL / Q6_K | Q8_0 / Q8_0 |
| per-layer table (20.5 G) | IQ4_NL 11.52 GB | IQ4_NL 11.52 GB | Q4_0 11.52 GB |
| file 1 total | 11.87 GB (2.64 bpw) | 12.94 GB | 23.58 GB incl. table |

Observation: Unsloth's UD-IQ2_XXS spends exactly the same bytes on the routed experts as bartowski's uniform IQ2_XS
(9.76 GB), but grades them by depth (cheaper early, richer late) and moves bytes to the backbone (DeltaNet, attention,
shared expert). That pair is a ready-made, equal-budget A/B of "uniform" vs "depth-graded" allocation.

Fit: ~23.4 GB for the smallest useful setup (experts + backbone + table) cannot run on the 1060 laptop (6 GB VRAM,
8 GB RAM, HDD). Quality tests would need Kaggle (2x T4, ~30 GB RAM) or similar.

## Four-way comparison plan (user's, 2026-12-08)

1. Unsloth's allocation (UD-IQ2_XXS) - reference, measured above.
2. Uniform PTQ1_0 where exact - Qwen4 is not trained ternary, so nothing is exact: PTQ1_0 here = lossy ternarisation
   (expected to collapse without QAT; E2 showed Qwen IQ2_XXS already collapses at 2.06 bpw on a 4B).
3. Our sensitivity-based mix (PR 29 method applied to Qwen4).
4. Hybrid: aggressive experts, higher-precision backbone and control tensors (Unsloth's recipe is already a version of this).

Cheap first step (cloud, range reads, no full download): weight error vs BF16 for sampled expert rows at several depths,
for IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / ternary (absmean) - checks whether Unsloth's depth grading follows error and what
ternary would cost per byte. Quality (PPL/KLD/tasks) needs running the model: Kaggle.

## Qwen4 expert weight error by depth (range reads, 11 layers x gate/down x 4 experts = 88 slices)

`expert_err.py` (commit on the branch), raw rows in `qwen4-expert-err.jsonl`. Relative weight error ||W_q - W|| / ||W|| vs
the BF16 original; median of 4 experts. Weight error ignores which inputs matter, so it ranks storage, not model quality.

| layer | UD-IQ2_XXS (gate / down) | bartowski IQ2_XS (gate / down) | ternary 1.75 bpw (gate / down) |
|---|---|---|---|
| 0 | IQ2_XXS 0.390 / IQ2_XS 0.314 | 0.327 / 0.317 | 0.543 / 0.522 |
| 16 | IQ2_XXS 0.368 / IQ2_XS 0.304 | 0.308 / 0.304 | 0.525 / 0.516 |
| 28 | IQ2_XS 0.316 / IQ2_S 0.253 | 0.304 / 0.306 | 0.514 / 0.513 |
| 36 | IQ2_S 0.266 / IQ3_XXS 0.193 | 0.307 / 0.315 | 0.520 / 0.530 |
| 39 | IQ2_S 0.308 / IQ3_XXS 0.196 | 0.339 / 0.327 | 0.576 / 0.522 |
| 40 | Q4_K 0.075 / 0.073 | Q4_0 0.356 / 0.333 (?) | 0.537 / 0.524 |

Means over layers 0-39: UD-IQ1_S 0.411, UD-IQ2_XXS 0.298, bartowski IQ2_XS 0.311, UD-IQ2_XS 0.261, UD-Q4_K_XL 0.041,
ternary (best of absmean/absmax per 128) 0.524.

Findings:
- For a given type the error is flat with depth (IQ2_XS ~0.30-0.34 at every layer). So Unsloth's depth grading is not
  explained by weight error: it must come from output sensitivity (later layers matter more). Checking that needs the
  model running (KLD/PPL per allocation): Kaggle, not this laptop.
- At the same expert budget (9.76 GB) Unsloth's graded allocation has slightly lower mean weight error than uniform IQ2_XS
  (0.298 vs 0.311), most of the gain in layers 32-39.
- Plain ternary (PTQ1_0-style, 1.75 bpw) on a model not trained ternary is the worst option per byte: 0.52 error vs
  IQ1_M 0.48-0.49 at the same 1.75 bpw, IQ2_XXS 0.35-0.39 at 2.06. PTQ1_0's value is for natively ternary weights (exact)
  or after ternary-aware training, not as a post-training quantiser for ordinary models.
- Anomaly: bartowski's layer 40 experts (Q4_0, 4.5 bpw) show 0.33-0.36 error vs Q4_K 0.07; unexplained (possibly a
  different source revision for that layer, or a decode issue). Not used in the conclusions.
