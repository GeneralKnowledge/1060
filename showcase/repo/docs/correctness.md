# Correctness: how output is checked

A fast engine is only interesting if it computes the same model. Three kinds of checks were used, and results
always report three counts instead of one pass/fail.

## The three counts

When two paths are compared (this engine vs llama.cpp, a new kernel vs the old one, agents vs one conversation),
greedy token ids are compared position by position. At the first position where they differ, both paths' logits
there are inspected:

- **exact:** no difference over the whole generation.
- **near-tie:** both paths' top-2 gaps are below 0.1 nats, their logits for the two tokens are within 0.1 of each
  other, and each path's pick is in the other's top 2. Any int8 or fp16 arithmetic can flip such a position, and the
  texts diverge after it.
- **genuine:** anything else. These are investigated.

Implementation: `engine/bonsai/serve_check.py` (`tie_report`), `compare_ids.py`, `wide_split_probe.py`.
Lesson learned: classify a split with logits from the real trajectories, not from re-computed states, or both
sides can agree by construction.

## Against a float reference

- `engine/bonsai/ref_qwen35.py`: a NumPy fp32 implementation of Qwen3.5 / Bonsai (DeltaNet, attention, MTP,
  prism.hadamard). It was first checked against llama.cpp: 6/6 greedy ids on Bonsai-4B, top-2 gaps within 0.03.
- Per-layer check (`CHECK=1 run_bonsai.sh`, `check_layers.py`): the hidden state after each of the 9B's 32 layers is
  within 0.3% of fp32 at token 0. The 27B Q2_0 on a T4 passed the same check (worst layer 0.78%).
- Per-kernel check for the first engine (`engine/pascal/check_ref.py`): every buffer after every launch of the first
  token is recomputed in NumPy from the GPU's own inputs. The first bad line names the kernel.
- Teacher-forced against fp32 NumPy (`engine/pascal`): 19/20 argmaxes agree for Qwen3-0.6B; the 20th is a 0.013-logit
  tie. For the 9B, `ref_seq.py` is a batched fp32 reference over a whole sequence.

## Against llama.cpp

- Bonsai-9B, 128 greedy tokens: the first 102 ids are identical. At 102 we pick llama.cpp's runner-up (its gap 0.37
  nats). Investigation (`drift_check.sh`): our hidden state stays within 1-3.5% of fp32 at positions 24-95, but at
  106 a CPU reference that only adds our int8 activation rounding drifts as much as the GPU does (79-85% mid-network
  vs fp32). The model is hypersensitive there; any int8 scheme can flip it, and llama.cpp's happened not to.
  Recorded as genuine, cause understood, not a kernel bug.
- Bonsai-2-27B on the 1060: 8/8 texts identical to the fork. On the T4 (Q2_0): 128/128 ids identical to llama.cpp.

## New path vs old path (every optimisation)

Each optimisation is an environment toggle until it has passed `tune_check.py` (a prompt suite in English, code, French and
Chinese plus long prompts, interleaved A/B, near-tie classification). Bit-identical-by-construction kernels are additionally
compared with `memcmp` on every model tensor (`q2_bench`, `ptq1_bench`). The committed cubin is rebuilt with NVRTC
after every merge and must match byte for byte (`make check-cubin`).

Server engine checks with the current defaults (`run_serve.sh`, `serve_check.py`, lab commit 3358e83):
greedy = the one-shot engine on 64/64 tokens; prompt reuse, checkpoints, 4-column prompt passes, fp32 K/V and
context limits pass; **23 exact / 4 near-tie / 0 genuine**. French and Chinese prompts are monitored separately
(3 exact / 0 near-tie / 1 genuine, the genuine one with fp32 K/V).

## Multi-agent output

Agents decoded together should produce what each would alone:

- 2-4 agents with separate prompt passes: **exact.**
- 2-4 agents with fused joins (running agents decoded by the 16-column GEMM while a newcomer's prompt is read): near-ties
  at two positions, one split just past the line (top-2 gap 0.004 / 0.014, logit difference 0.107).
- 8 and 16 agents (GEMM trunk): 8 agents 2 exact / 4 near-tie / 2 just past the line (0.101 / 0.111); 16 agents 8 exact /
  8 near-tie.

These were accepted as the cost of batching. The interactive profile uses separate prompt passes.

## Lossy by choice

One default is not identical: prompt activations for the 9B are quantised with one scale per 64 values instead of
per 32 (~9% faster prompts). On a 29K-token story, a 20-question reading test gave the same 18/20 answers with
per-64, per-32 and the fork. `BONSAI_PF_SCALE=32` reverts. Everything else that is default is identical or splits
only at near-ties.
