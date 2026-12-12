# Results: how much of TinyStories-33M's stored information is necessary?

Status 2026-12-08 (33M and 8M complete). Everything below is measured on cloud CPU with the numpy engine (`tsmodel.py`). Final
numbers are on held-out TinyStories validation text: 32 x 512 = 16,352 tokens, plus 20 greedy stories of
48 tokens. Allocations were chosen on a separate calibration split of 4 x 512 tokens.

**Scope of the evidence.** This is an exploratory evaluation: one narrow domain (children's stories), 16K
tokens and 20 stories. It is enough to rank representations and see large effects. Small differences
(for example PPL 3.80 vs 3.81) are within what a bigger or different evaluation could reverse. It does not
support general model-quality claims. Full tables are in
`results/tinystories-33m/REPORT.md` and `results/tinystories-8m/REPORT.md`.

Reference: the fp32 checkpoint, PPL 3.566. The "33M" label counts the non-vocabulary parameters (29.9M). The
tied vocabulary matrix adds 38.6M more, so the model holds 68.5M weights, and **56% of them are the
embedding**.

## 1. Lossless: very little

| finding | measured |
|---|---|
| One lossless coder: byte-shuffle + zstd level 12 (round trip verified) | 32 -> **27.15 bits/weight** (15% smaller) |
| Weights exactly representable in fp16 / bf16 | **0%** for every tensor |
| Exact low rank | none: every matrix has full numerical rank at fp32 tolerance (q/k: 767 of 768) |
| Low-rank predictor + exact residual | **worse** than coding W alone at every rank tried (r=48: 29-30 bits vs 27.2) |
| Duplicated or derivable data in the file | 16.8 MB of attention-mask buffers, regenerated bit-exactly from the config |
| Attention gauge symmetry (exactly equivalent rewrite) | 0.43% of the weights need not be stored; compact file reloads **bit-exact**, logits bit-exact, direct execution (identity part as a gather) KL 1e-6, 20/20 stories identical |
| MLP neuron order (permutation symmetry) | 15 KiB in total: negligible |

Conclusion: the low mantissa bits of trained fp32 weights behave like noise to this coder. 27.15 bits is
what one general-purpose pipeline achieved, **not a proven lower bound**: a coder built for float weights
(context modelling across exponent and mantissa, or neighbouring weights as context) could do somewhat
better. The order-0 field entropies in the report (exponent ~2.6 bits) point the same way. Nothing measured
here suggests bit-exact storage can get near half precision, though. The real redundancy is in *precision the function does
not need*, which only a lossy method can remove.

## 2. Structure: only low-rank, and only weakly

Energy captured at 1/16 of the dense parameter count, real matrix vs the same values shuffled (`structure.py`):

| matrix | low-rank | Kronecker | block dictionary | Toeplitz | block-circulant 32 | tensor train r16 |
|---|---|---|---|---|---|---|
| embedding wte | **0.28** / 0.08 | **0.22** / 0.11 | **0.17** / 0.06 | 0.00 / 0.00 | 0.03 / 0.03 | - |
| positions wpe | **0.57** / 0.11 | **0.44** / 0.11 | **0.45** / 0.08 | 0.00 / 0.00 | 0.03 / 0.03 | **0.46** / 0.04 |
| attention k_proj (typical) | 0.23-0.26 / 0.11 | 0.12-0.13 / 0.11 | 0.10 / 0.09 | 0.00 | 0.03 / 0.03 | 0.07 / 0.05 |
| attention q/v/out | 0.11-0.20 / 0.11 | ~chance | ~chance | 0.00 | chance | ~chance |
| MLP c_fc / c_proj | 0.19-0.24 / 0.10, 0.12-0.16 / 0.10 | ~chance | ~chance | 0.00 | chance | ~chance |
| Bonsai-9B (7 matrices, DeltaNet + attention) | 0.14-0.23 / 0.10-0.11 | chance | chance | 0.00 | chance | - |

- Toeplitz and circulant structure is absent everywhere. That includes TinyStories, which has no Hadamard
  rotation, so the absence is not just an artefact of Bonsai's rotations.
- The transformer blocks hold almost nothing beyond weak low-rank structure (keys most, value/out least).
- The embedding and especially the position table are genuinely structured: low-rank, Kronecker and
  block-dictionary fits all clearly beat the shuffled control.
- So "structured + residual" can only build on low-rank in the blocks. Post-training, a LittleBit-0.55 +
  ternary-residual hybrid at 2.3 bpw (PPL 84) beats plain 2.5-bpw RTN (PPL 120) and ternary at 1.75 (PPL 666).
  The structured part helps the residual, but every one of these is unusable without training.

## 3. Lossy, controlled

Uniform formats, whole model (embedding included):

| format | MB | PPL | KL | top-1 agree | stories identical |
|---|---:|---:|---:|---:|---:|
| fp32 file | 291 (274 weights) | 3.566 | 0 | 1 | 20/20 |
| fp16 | 137 | 3.566 | 0.0000 | 1.000 | 20/20 |
| int8 per row | 68.8 | 3.569 | 0.0009 | 0.986 | 12/20 |
| Q4_0 (4.5 bpw) | 38.7 | 3.814 | 0.087 | 0.873 | 0/20 |
| 3-bit (3.5 bpw) | 30.1 | 5.77 | 0.52 | 0.708 | 0/20 |
| 2-bit (2.5 bpw) | 21.5 | 435 | 4.9 | 0.148 | 0/20 |
| ternary PTQ1_0 layout (1.75 bpw) | 15.1 | 895 | 5.6 | 0.095 | 0/20 |
| LittleBit 0.55 (post-training) | 4.7 | 2288 | 6.7 | 0.042 | 0/20 |

Post-training ternary and LittleBit destroy the model, as expected. Bonsai is ternary only because it was
*trained* ternary, and LittleBit needs quantisation-aware training. These rows are the "no training" floor.

**The embedding tolerates far more than the blocks** (KL when only that part is compressed):

| format | embedding only | blocks only |
|---|---:|---:|
| Q4_0 | 0.013 | 0.071 |
| 3-bit | 0.066 | 0.41 |
| 2-bit | 0.41 | 3.6 |
| ternary | 0.60 | 5.3 |

**Vocabulary:** only 18,313 of the 50,257 tokens occur in 100 MB of training text. The reference model puts
1.2e-4 of its probability on all the others combined, and 1 of 16,352 eval tokens falls outside. Dropping
those rows removes 64% of the embedding (25M weights, 36% of the model). Dropped tokens read as a zero
vector and get a floor logit, so nothing is silently renormalised. The cost is almost nothing:

| | full vocab | trimmed vocab |
|---|---|---|
| fp32 | 274 MB, PPL 3.566 | **176 MB, PPL 3.558, 20/20 stories identical** |
| int8 | 68.8 MB, PPL 3.569 | **44.2 MB, PPL 3.560** |
| Q4_0 | 38.7 MB, PPL 3.814 | **24.9 MB, PPL 3.805** |
| 3-bit | 30.1 MB, PPL 5.77 | 19.4 MB, PPL 5.77 |

The trimmed model is slightly *better* than the original (PPL 3.558): the probability it no longer wastes on
never-seen tokens goes to real ones. This is the single largest "free" saving found, **but it is free only
because TinyStories is a narrow domain**. The kept token set comes from the training text of one domain.
A model used for anything else, especially a multilingual one like Bonsai, would lose real tokens. For
Bonsai this is a deployment choice that needs the intended use's token set and its own evaluation, not
something to assume.

## 4. Sensitivity-guided mixed precision

Per-matrix map (each matrix compressed alone, 8 formats, calibration split), then a budgeted allocation
(Lagrangian + greedy fill). Each allocation was validated as a complete model on held-out text:

| budget (bpw) | mixed PPL | uniform PPL | mixed KL | uniform KL |
|---:|---:|---:|---:|---:|
| 2.5 | **8.38** | 435 | **1.00** | 4.90 |
| 3.0 | 6.09 | - | 0.68 | - |
| 3.5 | **5.32** | 5.77 | **0.46** | 0.52 |
| 4.0 | 3.92 | - | 0.12 | - |
| 4.5 | 3.80 | 3.81 | **0.076** | 0.087 |
| 5.5 | 3.63 | **3.61** | **0.016** | 0.022 |

- The win is large where uniform compression collapses (2.5 bpw: PPL 8 vs 435) and small at 4.5+ bpw.
- Every allocation squeezes the embedding hardest (ternary or 2-3 bit) and spends the saved bits on attention
  (q5/q6/int8). The MLP stays at the budget's middle format.
- The sum of single-matrix KLs predicts the full-model KL well at small errors (0.072 vs 0.076) and
  underestimates it at large errors (0.88 vs 1.00). Interactions matter most when compression is aggressive,
  which is the regime where validating the complete model is essential.
- At 5.5 bpw the mixed model has the better KL but a slightly worse PPL than uniform: the calibration proxy
  (KL) is not the same as the target.

## 5. TinyStories-8M: same pattern, less slack

8M = hidden 256, 8 layers; 6.8M non-vocabulary weights + 12.9M vocabulary (**65% embedding**). Reference PPL 4.145.

- Lossless: 27.0 bits/weight; gauge symmetry 0.33%, compact file reloads bit-exact, logits bit-exact.
- Uniform Q4_0: KL 0.27 vs 0.087 for 33M. **The smaller model is ~3x more fragile per bit**, so there is less
  spare precision per weight in a narrower network.
- Mixed vs uniform on held-out text: 2.5 bpw PPL **35 vs 7,794**; 3.5 bpw **13.9 vs 19.8**; 4.5 bpw **5.28 vs 5.36**;
  5.5 bpw 4.38 vs 4.36 (uniform slightly better again).
- Vocab trim: trim + int8 = 11.7 MB at PPL 4.154 (vs 39 MB fp16 at 4.144). Trim + Q4_0 = 6.6 MB at the quality of
  full-vocab Q4_0 (11.2 MB).
- Structure: the narrower model has *more* low-rank structure in attention (q/k at 1/16 params: 0.29-0.42 vs
  0.11 shuffled) and in the embedding/positions (0.38 / 0.67). MLPs are still near chance.

## 6. Bonsai-9B sensitivity map (exploratory)

`bonsai_sens.py` runs Bonsai-9B (Q2_0, Qwen3.5 hybrid: 24 DeltaNet + 8 attention layers) in numpy, checked
against the engine's reference to <= 6e-5 per layer. It perturbs a matrix (or group) with Gaussian noise of
relative size 0.5, runs the model from that layer on cached inputs, and measures KL and top-1 agreement to the
unperturbed model. Noise is a stand-in for "push this matrix below ternary", not a real format, and the text
is small (2 x 96 tokens, a story and some code), so treat this as a map of where to look, not a measured
allocation. Full tables: [results/bonsai-9b/SENSITIVITY.md](results/bonsai-9b/SENSITIVITY.md).

- **Depth: U-shape.** Layer 0 is by far the most sensitive (whole-layer KL 0.40), layers 1-7 0.03-0.09, the
  middle and late layers ~0.015-0.02, layer 31 rises again (0.05).
- **Attention vs DeltaNet:** attention layers are more sensitive (median whole-layer KL 0.028 vs 0.018).
  Per weight, attention's v/out/k projections cost 3-8x more KL than the FFN and DeltaNet projections
  (~6-8e-5 KL per million weights), which are the cheap bulk of the model.
- **Roles:** ffn_down is the most sensitive role per layer; attn_k the least. Hot spots: layer 3 attn_v,
  layer 31 ffn_up/ffn_down, layer 0 attn_gate and ssm_out, layer 2 ffn_down.
- **Interactions:** in layer 0, perturbing the whole layer costs 11.3x the sum of its matrices one at a time;
  layers 1-3 1.5-1.8x; middle and late layers are close to additive (1.0-1.1x).
- **Combined allocation, validated as complete models** (cheapest-per-weight matrices first):

  | share of block weights | weights (B) | summed single KL | measured KL | ratio | top-1 |
  |---:|---:|---:|---:|---:|---:|
  | 25% | 1.73 | 0.086 | 0.097 | 1.12 | 0.854 |
  | 50% | 3.47 | 0.199 | 0.292 | 1.47 | 0.755 |
  | 75% | 5.22 | 0.347 | 0.595 | 1.72 | 0.599 |
  | 90% | 6.24 | 0.469 | 1.115 | 2.38 | 0.505 |

  As in TinyStories, the summed single-matrix KL is a good guide for small changes and underestimates more
  as more of the model changes. A quarter of the block weights can take this much damage for ~0.1 KL; past
  half, the errors compound.

What it means for a mixed Bonsai: protect layer 0 (and the first few layers), the last layer and the
attention v/out/k projections; the FFN and DeltaNet projections of the middle layers are where a
below-ternary format would go first. Whether that pays off depends on a real format (LittleBit or a trained
sub-ternary) and on a kernel that runs it fast on the 1060, which is the next step.

A caution from the first real format: post-training LittleBit-2 on a middle 9B FFN matrix (blk.16.ffn_gate)
has weight error 0.79 at 0.55 bpw and 0.75 at 0.7 bpw (no fitting), well above the 0.5 noise used for this
map. So without training, LittleBit on Bonsai would do more damage than the table above, and the lossless size
with its factors as side information (2.07 bpw) is worse than the codes' own entropy (1.83 bpw).

GPU timing on the GTX 1060, same 12288 x 4096 matrix (`run_gpu_lb9b.sh`, median us):


| kernel | bytes | 1 column | 4 columns | 8 columns |
|---|---:|---:|---:|---:|
| our engine, Q2_0 (2.25 bpw) | 14.16 MB | 97.2 | 346 | 256 (GEMM) |
| LittleBit 0.55 bpw, dp4a | 3.48 MB | 90.4 | 197 | 369 |
| LittleBit 0.70 bpw, dp4a | 4.46 MB | 114.1 | 262 | 514 |
| cuBLAS, folded fp32 at rank 1664 | | 684 | 714 | 843 |

With 4x fewer bytes, LittleBit at 0.55 bpw is only 7% faster than our Q2_0 kernel for one token: it reads at
~38 GB/s against Q2_0's ~146 GB/s, so it is compute-bound on the 1060, not memory-bound. At 0.7 bpw, and at
8 columns, it is slower. So a below-ternary format here would buy VRAM, not speed. With the quality cost
above, it is only worth pursuing for fitting a bigger model, and only with training.

## What this says about the question

For this model, almost nothing can be removed losslessly. That holds even for "exact" structure: no exact low
rank, no exact half precision, and only tiny symmetries. Nearly all of the removable information is
**precision the function doesn't use**, and it is spread very unevenly: the vocabulary matrix (unused tokens,
low-rank and dictionary structure) can lose far more than the blocks, and attention needs more than the MLP.
Going below ~3 bits per weight without training is not possible with any structure found here. That regime
belongs to trained formats (Bonsai's ternary, LittleBit QAT).

## Next

Per Reuben's review (2026-12-08): no new compression algorithms for now.

1. ~~Bonsai-9B sensitivity map across the whole network~~ done, section 6. Wider text (more tokens,
   more domains) would firm it up and is cheap to rerun.
2. Test the best mixed allocation on the GTX 1060: storage savings count only if the representation
   executes efficiently in our Pascal kernels.
