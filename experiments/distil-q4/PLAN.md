# Qwen4 → Bonsai: distillation and ternary conversion (research track)

Status 2026-12-15: R1/R2 groundwork done in the cloud (no GPU, no training, no downloads beyond
headers and tokenizer files). Nothing here has run on the laptop or on Kaggle yet.
Every training or Kaggle step below needs the user's go; Kaggle runs go in one combined bundle and
any training must checkpoint and resume.

Files: `budget.py` (R1 parameter and payload budgets), `tok_check.py` (token-space check),
`fetch_shapes.py` + `shapes/` (tensor shapes from the real safetensors headers, range reads only).

## 1. What we verified, and what changes in the plan

| claim | checked | result |
|---|---|---|
| Qwen4-35B-A3B: 40 layers, hidden 2048, 256 experts, 20.5B n-gram table | config + safetensors headers | True. 30 DeltaNet + 10 gated-attention layers (2 KV heads), 8 of 256 experts + 1 shared, n-gram table 128 shards x 1.25M x 128 = 20.48B at **one** layer. Untied embedding/head (0.51B each). 4 hyper-connection streams (0.34B). |
| ~3.8B active | headers | Body active per token is **2.8B** (DeltaNet 1.01, attention 0.27, 8/256 experts 1.01, shared expert 0.13, hyper-connections 0.34) plus embedding/head. |
| Qwen4 and our student can share logits | `tok_check.py` | **Yes, exactly.** Qwen4 "uses the same BPE vocabulary as the Qwen3.5 series": 248,044 BPE tokens and merges byte-identical; Qwen4 only adds 7 audio/TTS specials (ids 248070-76) that Qwen3.5 leaves unused; both pad to 248,320. Full-distribution KD into a Qwen3.5/Bonsai-shaped student needs no token alignment. |
| CAT-Q: ternary PTQ, 512 samples, 1.7B-8B | paper (ICML 2026, arXiv 2606.26650) | True: 512 C4 samples x 2048 tokens, group 128 with one scale, sliding-layer reconstruction, 60 epochs, ~1-8 h on 8x A100 for small models. **But on reasoning it collapses**: Qwen3-4B GSM8K 14.5 (FP 96.8). CAT-Q+ (new calibration) 61.6. Commonsense average 68.3 → 57.1. |
| ScaleQ-1.58 / AYOT, Qwen3-4B +8.97 | paper (arXiv 2608.01078) | True, but the +8.97 is **vs BitNet b1.58 2B4T** (a different, smaller model), averaged over MATH-500/GSM8K/HumanEval+/MBPP+. Against its own FP16 Qwen3-4B it still loses a lot: MATH-500 96.8 → 58.4, GSM8K 88.1 → 61.6, HumanEval+ 85.4 → 54.0, MBPP+ 61.9 → 39.2. Calibration: 1024 MetaMathQA + 1024 OpenCodeInstruct prompts, the model's own traces, 4M tokens, ~8 h on 8x A100 for 4B. |
| BitTern ships Qwen3 4B/8B ternary checkpoints | HF search, GitHub | **Not verified.** The repo (IntelChina-AI/BitTern) is outside this session's GitHub access; no BitTern/CAT-Q checkpoints found on Hugging Face; ScaleQ says code "will be available". Inspect later from a session that can read it. |
| PTQ1_0 vs CAT-Q format | papers + our PTQ1 work | Same family: group 128, one scale per group, codes {-1,0,+1}, no zero point. PTQ1_0 is 28 B per 128 weights (1.75 bpw incl. fp16 scale). CAT-Q/ScaleQ checkpoints should convert to PTQ1_0 **losslessly if their scale fits fp16** (the BitNet check in `bonsai-lossless/ptq1-suite-findings.md` found that is not always so; then d=1 codes + an fp32 per-tensor output scale). |

**The finding that changes the plan.** PrismML's Ternary-Bonsai-2-4B is already a ternary Qwen3.5-4B, in
exactly our engine's format (0.95 GB PTQ1_0), and it scored 44/50 on our GSM8K-50 against 46/50 for
Qwen3.5-4B at Q4_K_M (E2). The best published PTQ ternarisation of a comparable 4B loses 27 points
on GSM8K and 38 on MATH-500. So:

1. **The bar is the existing Bonsai-2-4B, not FP Qwen3.5-4B.** A Qwen4 student ternarised with
   CAT-Q/ScaleQ alone would very likely land *below* the Bonsai we already run.
2. **R5 (recovery) is not optional; it is the main step.** Ternary quality at this size comes from
   quantisation-aware training with distillation (BitDistill needed ~10B tokens of continued training
   from FP; PrismML's recipe is unpublished). PTQ methods are useful as an *initialisation* for QAT,
   and AYOT's idea (calibrate on the teacher's own reasoning traces) carries over directly to the KD data.
3. **There is a much cheaper first experiment than the two-stage route:** distil Qwen4 straight into
   the existing ternary Bonsai (ternary-native KD), because the student is already ternary and
   already in our format. The user's two-stage route stays as a full arm, so the loss from student
   compression and the loss from ternarisation are still measured separately.

Direct structural compression of Qwen4 without training (C-series: expert pruning, DERN, low-rank, MoE-to-dense) is a
separate track: `direct/DIRECT.md` (draft PR 49). A model made that way is a compressed derivative, not a distilled one.

## 2. R1: student architecture (budgets from `budget.py`)

| design | body params | embed+head | body @PTQ1_0 | engine work |
|---|---|---|---|---|
| Qwen3.5-2B shape (= Bonsai-2-2B) | 1.37B | 0.51B tied | 0.30 GB | 2B shape untested in our engine (2 KV heads, 16 value heads) |
| **Qwen3.5-4B shape (= Bonsai-2-4B)** | 3.57B | 0.64B tied | 0.78 GB (file 0.95 GB) | **none** |
| Qwen3.5-9B shape (= Bonsai-2-9B) | 6.92B | 2.03B untied | 1.51 GB (file 2.0 GB) | none (our everyday model) |
| Qwen4 expert-merged dense ("A-lite") | 3.42B + 0.34B hyper-conn | 1.02B untied | 0.75 GB + hyper-conn | hyper-connection streams (4 x 2048 residual, read gates, write weights); n-gram table dropped; indexer inactive below 2K tokens |

Formulas reproduce the real Qwen3.5-4B and 9B bodies exactly (2B within 0.09%).

Decisions and reasons:

- **Path B first, student = Bonsai-2-4B's exact shape.** Same tokenizer as the teacher, runs on our
  engine with zero kernel work, and has a ready ternary starting point. The user's "8B" target is our
  9B shape (2.0 GB), which is already our everyday model, so it is the natural second target.
- **No from-scratch students.** Any new width/depth needs pretraining-scale tokens (BitDistill's
  "cheap" route was still 10B). Every arm starts from existing weights.
- **Drop the n-gram table and experts** in path B as proposed. The modernisation thread found the table
  sits at one layer and that Qwen4's generation gains come mostly from training, which is exactly
  what distillation transfers.
- **Path A as "A-lite", on paper until B has a result.** Keep Qwen4's own DeltaNet/attention weights
  (they are the same head layout as Qwen3.5) and replace the 256 experts with one dense SwiGLU of
  17 x 512 = 8704, initialised by concatenating each layer's 16 most-used experts plus the shared expert
  (expert usage measured on the KD data). It lands at the same ~3.4B body as Bonsai-4B. Its one real
  engine cost is the 4 hyper-connection streams; a variant that collapses them to one stream at init
  (approximation, then healed by KD) needs no engine work and should be tested first.
- **Qwen3-lineage control**, as asked: the same KD with a dense Qwen3.5/3.8-27B teacher (same
  tokenizer). If Qwen4 as teacher is not better than a 27B Qwen3.x teacher, the Qwen4 framing adds nothing.

## 3. R2: distillation design

Arms (all on the 4B shape, same data, same token budget, same eval):

| arm | start | teacher | ternary when | measures |
|---|---|---|---|---|
| K0 | Bonsai-2-4B as is | - | - | the bar |
| F0 | Qwen3.5-4B FP as is | - | - | FP reference |
| **D1 ternary-native KD** | Bonsai-2-4B, PTQ1_0 dequantised to latent weights (lossless) | Qwen4 | throughout (STE, PTQ1_0 grid and group layout fixed) | Qwen4 gain at zero format risk |
| D2 two-stage (user's route) | Qwen3.5-4B FP | Qwen4 | after KD: PTQ1_0 round-to-nearest → AYOT-style calibration → QAT-KD recovery | FP gain (stage 1) and ternary loss (stage 2) separately |
| D3 teacher control | as D1 | Qwen3.5/3.8-27B dense | throughout | is Qwen4 the teacher that matters? |
| D4 data control | as D1 | none: same prompts, teacher's sampled answers as plain SFT targets | throughout | value of logits over answer-only SFT |

Signals and objective (from MiniLLM/DistiLLM and the papers above):

- Offline teacher data: prompts → Qwen4 reasoning traces + answers (AYOT's lesson: the teacher's own
  traces), store **top-32 log-probs per token** (~200 B/token; 50M tokens ≈ 10 GB).
  The teacher scores in its own chat format; the student is trained in Bonsai's format on the same
  response tokens (shared vocab makes the positions line up).
- Loss: skew KL (DistiLLM) on top-32 + renormalised tail, plus a small CE on verified answers.
  Second phase (only if phase 1 helps): on-policy, the student samples, the teacher scores
  (MiniLLM/DistiLLM adaptive off-policy). Correctness filter for maths/code: keep traces whose final
  answer or tests pass (code verifier, not an LM judge, as in the capability study).
- Data mix (prompts only from training splits, de-duplicated by hash against `frozen_v1.json` eval
  ids and the dev split): maths (MetaMathQA / GSM8K-train / MATH-train), code (OpenCodeInstruct /
  MBPP-train), general instruction + multi-turn, tool-use transcripts, thinking on and off.
- Token budgets: pilot 50M, full 300-500M. These are fine-tuning budgets because every arm starts
  from a trained model.

Evaluation: the frozen capability benchmark (PR 47, `frozen_v1.json`, core 1030 first), greedy,
thinking off and on, run in **our engine** for every ternary model (FP models through llama.cpp/HF).
Report exact absolute accuracy per suite, paired bootstrap CI vs K0, and exactness/speed/VRAM on the
1060. Success gate for D1: core average > K0 with the 95% CI excluding 0, and no suite more than 2
points below K0 (knowledge and IFEval included).

## 4. Compute and where it runs

| step | where | estimate |
|---|---|---|
| G0 teacher headroom: Qwen4 IQ2_XXS (and Q4_K_XL top-32 fidelity check) on frozen core | Kaggle 2x T4, stock llama.cpp (already proven: 39 tok/s, GSM8K 48/50) | ~3-5 h, one bundle |
| K0/F0 baselines on frozen core | laptop (K0 already planned by the capability study) | existing queue |
| teacher data, 50M tokens | rented GPU (Qwen4 BF16 body is 72 GB + 41 GB table that can stay in host RAM: 2x H100 or 1x H100 FP8) | a few hours; Kaggle IQ2 at ~40-300 tok/s cannot reach this volume inside its weekly quota |
| D1-D4 QAT-KD, 4B shape, 50M tokens each | rented 1x H100 80GB (full fine-tune: 8-bit Adam + checkpointing ≈ 45-60 GB) | ~1-2 GPU-h per arm (6·N·D ≈ 1.2e18 FLOP at ~35% MFU) |
| full run, 300-500M tokens, best arm | same | ~6-10 GPU-h |

At published on-demand H100 prices (~$3-4.3/GPU-h, Dec 2026) the whole pilot (teacher data + 4 arms)
is roughly **$40-80** and a full 4B run another **$30-50**. All of these are estimates to be
checked on a 1M-token dry run first. Kaggle T4s have no bf16 and 16 GB each, so they cannot full-fine-tune
a 4B; they stay for teacher evaluation and small checks. The laptop only runs the finished models.

## 5. Order and gates

1. **Done (this PR):** claims checked, token space verified, R1 budgets, R2 design.
2. **G0 (Kaggle; user chose it 2026-12-15, built in `g0/`, joins the next combined bundle):** Qwen4 vs Bonsai-2-4B/9B on frozen core.
   If Qwen4's lead over Bonsai-2-4B on core is small (under ~5 points), the track's upside is small and
   we stop or switch the student to the 9B shape.
3. **Dry run (rented GPU, needs go and a provider):** 1M-token teacher data + 1M-token D1 to measure
   real throughput, memory and the cost table above.
4. **Pilot:** D1-D4 at 50M tokens, evaluate on core in our engine.
5. **Full run** of the winning arm on 4B, then 9B shape if the gain holds.
6. **A-lite** only after 4-5, and only if D1/D2 show Qwen4 as teacher matters (D1 > D3).

Risks: IQ2 teacher noise in logits (checked in G0 against Q4_K_XL); Bonsai-2-4B's unknown QAT
recipe (our continued QAT may drift its scales; keep the grid fixed and compare to K0 every 10M
tokens); Qwen4 support in fast batch servers (vLLM/SGLang) unverified, llama.cpp works;
licences (Qwen4 Apache-2.0, Bonsai Apache-2.0, datasets to check per source before use).

## Sources

- Qwen4-35B-A3B config, safetensors headers, README-tokenizer: huggingface.co/Qwen/Qwen4-35B-A3B
- CAT-Q: proceedings.mlr.press/v306/wang26dr.html, arXiv 2606.26650
- ScaleQ-1.58 / AYOT: arXiv 2608.01078
- Post-training ternarisation of Qwen3-4B (deployment report, no speedup): arXiv 2609.01962
- BitNet Distillation: arXiv 2510.13998
- PrismML Ternary-Bonsai-2-4B/9B GGUF file list: huggingface.co/prism-ml
- H100 prices: spheron.network/blog/h100-price-per-hour-2026 (updated 2026-12-12)
