# Direct compression of Qwen4 without training (C0–C7)

Status 2026-12-15. A separate track beside the distillation plan in `../PLAN.md`. **Nothing here
authorises training or paid GPU time.** Everything below ran on a cloud CPU from range reads of the
public BF16 checkpoint; the activation parts ride on the G0 Kaggle run that is already queued.

Naming rule (user, 2026-12-15): a model made by structural conversion is a **compressed derivative**
of Qwen4, never a "distilled" model. Distilled = trained against the teacher.

Files: `expert_weights.py` (C1a weight-only measurement, one layer ≈ 2 min, ~1.6 GB streamed, nothing
written to disk), `report.py`, `out/weights.json` + `out/WEIGHTS.md` (8 layers).

## 1. What the literature actually shows (checked against the papers)

| method | what it does | evidence on a Qwen MoE | training |
|---|---|---|---|
| **REAP** (Cerebras, ICLR 2026, arXiv 2510.13999) | prune experts by mean of gate × ‖expert output‖ over the tokens that route to them | Qwen3-30B-A3B (128 experts of 768, same family) at **50% experts removed**: code 0.541 vs 0.558, maths 0.857 vs 0.887, WildBench 0.718 vs 0.811, but multiple-choice 0.503 vs 0.721. At 25%: near lossless except MC. Merging methods (HC-SMoE, M-SMoE) worse on generative tasks; the paper proves merging leaves an irreducible error when the router's choice varies, and measures "functional subspace collapse" in fine-grained MoEs like Qwen3 | none; 32–few hundred calibration sequences; domain of calibration data matters |
| **REAM** (arXiv 2604.04356) | merge groups instead of deleting, router-weighted, neuron-aligned | Qwen3-30B-A3B at 25%: 69.8 vs REAP 68.6 (original 70.9); Qwen3-Next-80B 71.5 vs 69.6 (72.9) | none; 3072 × 512-token calibration, mix (maths/code vs C4) changes results a lot |
| **DERN** (EMNLP 2025 Findings, arXiv 2509.10377) | prune experts by router weight, split pruned experts into neuron segments, give each segment to the retained expert it is most similar to (cosine above a threshold), then k-means inside each expert | Qwen2-57B-A14B (64 experts) 32/64 kept: 83.6 vs 86.1 original (NAEE 70.7). Mixtral 4/8: 70.8 vs 80.9. **Not tested on Qwen3-style 128–256 small experts** | none; 128 × 2048 C4 |
| MoBE / SLBF (arXiv 2508.05257, 2610.09342) | shared low-rank basis per layer + small per-expert factors | SLBF Qwen3-30B-A3B: 24% fewer params 84.3 vs 84.9; 36% 82.4. Qwen3.5-122B 34%: no loss | none (SLBF data-free) |
| MoE→dense (KRAFTON, arXiv 2605.28207, code krafton-ai/moe-to-dense) | score experts (best: diversity-aware D-optimal selection), group, concatenate into one dense FFN | Qwen3-30B-A3B → 3B dense. **Every reported number is after 0.3–4B tokens of distillation**; no zero-shot numbers are reported. Scoring choice moved accuracy 5.7 points, grouping ~1 | yes (KD) |

Reading: training-free methods are proven at **25–50% expert removal**, with generative tasks (code,
maths) holding better than multiple-choice knowledge. Nothing training-free reaches the ~93% expert
removal a dense 4B-class model needs (A-lite keeps 16 of 256 + shared).

## 2. C1a result: where Qwen4's redundancy is *not* (weights only, 8 layers)

Run: `python3 expert_weights.py --layers 0,2,3,10,19,20,30,39` (all 256 experts per layer; 2048 sampled
neurons; 256 random probe inputs; 16 experts for per-expert SVD). Random-matrix controls computed the same way.

| layer | type | neuron best match in another expert, median / p99 (random 0.058) | neurons ≥ 0.5 | expert output cos on probes, best partner | router rows best partner (centred), median / max | per-expert r90 gate/up/down (of 512; random 390) | shared basis r=1024 energy gate/up/down (random 0.50; costs 51% params) |
|---|---|---|---|---|---|---|---|
| 0 | DeltaNet | 0.148 / 0.378 | 0.05% | 0.077 | 0.34 / 0.84 | 368/370/380 | 0.64/0.64/0.65 |
| 2 (PLE) | DeltaNet | 0.124 / 0.337 | 0% | 0.034 | 0.31 / 0.77 | 369/372/375 | 0.67/0.66/0.64 |
| 3 | attention | 0.102 / 0.288 | 0% | 0.026 | 0.31 / 0.73 | 373/376/377 | 0.64/0.63/0.63 |
| 10 | DeltaNet | 0.111 / 0.237 | 0.05% | 0.062 | 0.34 / 0.70 | 370/376/367 | 0.64/0.64/0.68 |
| 19 | attention | 0.103 / 0.237 | 0% | 0.030 | 0.49 / 0.84 | 366/370/368 | 0.65/0.64/0.64 |
| 20 | DeltaNet | 0.131 / 0.275 | 0% | 0.037 | 0.43 / 0.83 | 364/370/357 | 0.62/0.60/0.67 |
| 30 | DeltaNet | 0.087 / 0.313 | 0.05% | 0.006 | 0.34 / 0.73 | 376/380/381 | 0.58/0.58/0.59 |
| 39 | attention | 0.133 / 0.672 | **5.1%** | 0.016 | 0.43 / **0.98** | 351/363/366 | 0.62/0.61/0.64 |

Attention/DeltaNet projections, r90 vs random: q_proj 1160–1213 vs 1559, k_proj 252–290 of 512 vs 390,
in_proj_qkv 1211–1396 vs 1559, in_proj_z 1039–1107 vs 1360, out/o_proj 1111–1355 vs 1360.

What it says:

1. **Experts do not share neurons.** A neuron's closest match in any of the other 255 experts has
   cosine ~0.1 (random 0.06); fewer than 0.1% reach 0.5, except the last layer (5%). DERN's step 2
   (move pruned neurons into a similar retained expert) has almost nothing to attach to in 39 of
   40 layers, so on Qwen4 DERN would mostly reduce to plain pruning plus within-expert clustering.
2. **Experts are near-orthogonal functions** on isotropic probes (best partner output cosine
   0.006–0.08). Averaging or merging experts would destroy most of what each one does, which matches
   REAP's argument against merging in fine-grained MoEs.
3. **No low-rank structure in experts** in the weight-energy sense: per-expert spectra are as flat
   as random (r90 ≈ 365 vs 390); a shared basis at half the parameters keeps only ~60–67% of the
   energy (random 50%). Attention Q/K and DeltaNet z have real but moderate structure (20–35% fewer
   dimensions than random for 90% energy).
4. Some **router directions are near-duplicates** (centred cosine up to 0.84, and 0.98 in layer 39),
   so a few experts compete for the same tokens: candidates for pruning first.
5. The last layer is different: real duplication. Worth its own treatment.

Limits: this is weight space with isotropic inputs. Real layer inputs are anisotropic, and
activation-weighted measures (REAP's score, activation-aware SVD) can find redundancy that weight
cosines miss. Point 1–3 lower the priority of DERN and plain low-rank; they do not rule out
activation-aware versions. C1b/C1c below measure that.

## 3. Sizes: what a training-free result would be

From the real Unsloth UD-IQ2_XXS header: routed experts 9.76 GB, everything else 2.1 GB (plus the
11.5 GB n-gram shard, which C1-noPLE removes). Our PTQ1_0 (1.75 bpw): experts 7.05 GB, rest ≈ 1.2 GB
(hyper-connections kept fp16).

| experts kept per layer (of 256) | IQ2 mix (stock llama.cpp) | PTQ1_0 (our format; needs engine MoE + hyper-connections) | evidence it holds without training |
|---|---|---|---|
| 256 (C1-noPLE only) | 11.9 GB | 8.3 GB | being measured in G0 |
| 192 (25% pruned) | 9.4 GB | 6.5 GB | strong (REAP/REAM on Qwen3-30B) |
| 128 (50%) | 7.0 GB | 4.7 GB | good for code/maths, weaker on knowledge MC |
| 64 (75%) | **4.5 GB, fits the 1060** | 3.0 GB | none published at this ratio |
| 16 + shared, dense (A-lite) | – | 1.7 GB | none; needs KD (PR 48) |

Active parameters stay ~2.8B per token in all MoE rows (still top-8), so speed stays 3B-class while
the file shrinks. **The realistic training-free destination is a pruned MoE ("Qwen4-Lite"), not a
dense Bonsai-shaped 4B.** At 64 experts it would run entirely on the 1060 in stock llama.cpp at IQ2
with no engine work; in our engine it needs MoE and hyper-connection support.

## 4. The study, C0–C7

| step | what | where / cost | status |
|---|---|---|---|
| C0 baselines | Bonsai-2-4B (K0), Qwen4 IQ2 (T-iq2), frozen core | G0 Kaggle bundle (queued) | queued |
| C1a weight redundancy | section 2 | cloud CPU, done | **done** |
| C1b routing statistics | per-layer, per-domain routed-token counts + mean input energy per expert (llama-imatrix), effective experts, k50–k99, cross-domain top-32 overlap | G0 (distillation thread's `g0/`, dev items only) | queued |
| C1c activation statistics | per expert: gate values and output norms (REAP score), output similarity on real inputs (DERN/diversity selection), per-layer input/output cosine (layer drop), FFN input covariance (activation-aware SVD) | cloud CPU: CPU llama.cpp build + eval-callback dump of Qwen4 IQ2 on ~32 dev prompts × 2K tokens (~1 h, free). Or the next Kaggle bundle | proposed, needs nothing paid |
| C1-noPLE | full core with the n-gram table zeroed (exact removal) | G0 | queued |
| C2 expert pruning | frequency vs REAP vs diversity (D-optimal) vs DERN, at 192/128/64 kept, per-domain calibration | pruning = slicing expert tensors + router rows of the IQ2 GGUF (no requantisation), cloud CPU; eval = one Kaggle bundle (~3 configs x core) | after C1c |
| C3 low-rank | activation-aware SVD on attention Q/K and DeltaNet z first (they have structure); experts only if C1c's covariance shows it | cloud CPU reconstruction error first; eval only if error is small | low priority (section 2) |
| C4 layers / width | drop the layers with the highest input/output cosine, 1–4 layers; no hidden-width cuts (every tensor and the 4 streams depend on 2048) | C1c + one eval | after C1c |
| C5 dense reconstruction | concatenation of diversity-selected experts, training-free, measured once as the anchor for PR 48's A-lite | Kaggle eval | expected to fail without KD; kept to measure the gap |
| C6 ternary | best C2–C4 candidate, PTQ1_0 grid with MSE-optimal group scales, dequantised back into a GGUF ("fake quant") so llama.cpp measures the ternary loss without engine work | cloud CPU + Kaggle eval | after C2 |
| C7 recovery | calibration-only vs LoRA vs QAT-KD, to price how much training the best candidate needs | rented GPU | **needs the user's go** |

Every step reports the loss it adds on its own (PLE removal, pruning, merging, ternary), on the
frozen core, paired against the step before, exact/near-tie/genuine as usual.

## 5. Changes to the priorities proposed on 2026-12-15

- **REAP-style pruning first, DERN second.** DERN's recombination needs similar neuron segments
  across experts, and Qwen4 has almost none (section 2). REAP is validated on the closest relative
  (Qwen3-30B-A3B) at 25–50%.
- **Low-rank last for experts.** Weight spectra are random-like; only an activation-aware check
  could change that. Attention Q/K is the better low-rank target, but it is ~0.3B parameters of 35B.
- **Dense conversion stays a distillation start, not a training-free result.** The one paper that
  does it reports only post-KD numbers.
- Calibration mix matters (REAP, REAM): use the G0 dev groups (maths/code/stem/knowledge) and
  report per domain, so pruning can't quietly trade knowledge for code.

## Sources

- REAP: arxiv.org/abs/2510.13999, github.com/CerebrasResearch/reap
- REAM: arxiv.org/abs/2604.04356
- DERN: aclanthology.org/2025.findings-emnlp.820, arxiv.org/abs/2509.10377
- MoBE: arxiv.org/abs/2508.05257; SLBF: arxiv.org/abs/2610.09342
- MoE→dense: arxiv.org/abs/2605.28207, github.com/krafton-ai/moe-to-dense
- Qwen4-35B-A3B BF16 safetensors + config: huggingface.co/Qwen/Qwen4-35B-A3B
- Unsloth GGUF headers: huggingface.co/unsloth/Qwen4-35B-A3B-GGUF
