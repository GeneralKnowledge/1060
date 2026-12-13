# Expedition: LittleBit factorised layers on the GTX 1060

> **In the 1060 repo (2026-12-08):** copied from ixOS PR #543 (commit 3421106) at Reuben's request, and extended:
> - `lbprep.py` also reads **Q2_0** (Bonsai 4B/9B), so the 9B gets the same test.
> - **Lossless bounds:** `lbprep.py entropy` gives the entropy-coded size of the model's own ternary codes (the
>   floor for any lossless repack), and `prepare` reports, for each LittleBit variant, the size of a lossless
>   format = factors + the exact residual coded with the factors as context (`lossless_bpw`). If that is below the
>   entropy floor, the layers have low-rank structure worth exploiting; if not, they don't.
> - The speed baseline is **our no-CUDA engine** (`../llmasm/bonsai/ptq1_bench`, `q2_bench`) on the same tensor;
>   the PrismML fork's `ggml_mul_mat` stays as an optional reference.
> - One combined laptop run: `run_bundle.sh` (27B + 9B, CPU then GPU, about 30-40 min). `run.sh` (ixOS `forge queue`
>   version) is kept for reference.
> - **Lossless repack (`ternary_repack.py` --survey / repack / --verify, `run_ptq1_family.sh` for 4B, 9B, 27B):** Bonsai uses one scale per 128 weights and only
>   -1/0/+1, so its Q2_0 file (2.25 bpw) converts exactly to PTQ1_0 (1.75 bpw, ~2.0 GB instead of 2.56), which our
>   engine already runs for the 27B. The converter refuses unless every tensor is exact and re-decodes every slice
>   bit for bit. `run_ptq1_family.sh` runs both formats in the engine: tok/s, peak VRAM, context capacity, greedy ids (weight-level vs inference-level equivalence reported separately).
> - Entropy-coded weights are a size bound, not a kernel: decoding them inside a mat-vec is much slower than
>   PTQ1_0's fixed-rate decode. They would mainly cut disk/load size unless a fast decoder is designed.

Status: **plan and tools ready; nothing has run on the laptop yet** (2026-12-08).
AI Lab track. Asked for by Reuben on 2026-12-08.

## The question

LittleBit (Lee et al., NeurIPS 2025, [arXiv 2506.13771](https://arxiv.org/abs/2506.13771);
LittleBit-2, ICML 2026, [arXiv 2603.00042](https://arxiv.org/abs/2603.00042);
reference code [SamsungLabs/LittleBit](https://github.com/SamsungLabs/LittleBit))
doesn't store a weight matrix. It stores two binary factors and three scale vectors:

    W ~= diag(h) U_sign diag(l) V_sign^T diag(g)
    y  = h * (U_sign @ (l * (V_sign^T @ (g * x))))

So a layer runs as two binary matrix multiplications, and W is never built.

**Before converting any model, this expedition measures one representative layer of the 27B
model.** The comparison is against our existing PTQ1_0 packed-ternary kernel on the laptop's
GTX 1060 (Pascal, sm_61, 6 GB), with LittleBit at about 0.3, 0.55 and 0.7 bits per weight
(BPW). Three measurements:

1. **Speed**: decode (batch 1, 4, 8) and prefill (batch 512).
2. **VRAM**: what the layer's weights take on the GPU.
3. **Numerical error**: two kinds, kept apart.
   - *Representation error*: how far LittleBit's W is from the model's own weights.
   - *Kernel error*: how far each GPU kernel's output is from an fp64 product of the
     same weights.

The paper reports research results on its own hardware and training setup. They predict
nothing about ours.

## What this is compared against, and caveats that shape the reading

- **PTQ1_0 has a fixed size: 1.75 BPW.** Each block of 128 weights takes 28 bytes: base-3
  trits plus one fp16 scale. That is Prism's group-128 ternary packing, run by the
  llama.cpp build used for Ternary-Bonsai-2-27B (PrismML's fork, or
  [buun-llama-cpp](https://github.com/spiritbuun/buun-llama-cpp)'s port of it). So the
  comparison is LittleBit at 0.3 / 0.55 / 0.7 BPW against PTQ1_0 at 1.75 BPW.
- **Bonsai is already ternary.** PTQ1_0 stores Bonsai's trained weights exactly, so its
  representation error on its own model is zero. LittleBit approximates those ternary
  weights, and the stored weights have Bonsai's Hadamard rotations folded in. The layer is
  compared in that rotated basis, which is the basis its kernel actually uses.
- **No training here.** LittleBit's paper results come after quantisation-aware training
  with distillation; the reference trains with DeepSpeed across several GPUs. A one-layer
  test can only measure:
  - the initialisation (truncated SVD, then sign, then rank-one scales; LittleBit-2 adds an
    ITQ rotation first);
  - optionally, a layer-wise fit (Adam on the latent factors and scales against
    ‖Ŵ − W‖, with LittleBit's SmoothSign gradient).

  Expect large errors at these ranks. They measure how much work training would have to do,
  not the quality of a trained model. The table also shows the error of a plain rank-s SVD
  without binarisation, so the loss from low rank can be told apart from the loss from
  signs.
- **Random activations.** Output error is measured on Gaussian inputs, so it follows weight
  error closely. Real activations are anisotropic, and low-rank methods usually do better on
  them. Capturing real activations from llama.cpp is a later step if the speed results
  justify it.
- **The reference code has no fast kernel.** At inference, SamsungLabs' code either runs
  ±1 values through ordinary fp16 matmuls, or folds the scales into two dense matrices.
  Neither saves VRAM, and Pascal consumer GPUs run fp16 maths at about 1/64 of their fp32
  rate. So this expedition has its own kernels, which read the packed bits directly:
  - `littlebit-bits-f32`: each bit flips the sign of an fp32 activation held in shared
    memory. This is exact apart from fp32 rounding.
  - `littlebit-bits-dp4a`: activations are quantised to int8 per 32 values, as ggml's Q8_1
    does, and the sum is Σq − 2·dp4a(bits, q). Pascal runs dp4a at four times its int8
    rate, and PTQ1_0's own kernel uses the same instruction.

  The two scaling steps are fused into the kernels. Each layer is two launches per factor
  pair, plus the quantisation step for dp4a. The reference's folded path
  (`folded-fp32-cublas`) and a full dense fp32 matrix (`dense-fp32-cublas`) run as reference
  points.
- **Licence.** SamsungLabs/LittleBit is CC BY-NC 4.0 (non-commercial). Nothing here copies
  its code. The maths is reimplemented from the papers, and checked against how the
  reference behaves (rank formula, bit accounting, initialisation order).

## Files

| File | What |
|---|---|
| `lbprep.py` | CPU work, numpy only. It reads GGUF and decodes PTQ1_0 (a port of the fork's codec). It then builds LittleBit factors (SVD, ITQ, rank-one scales, optional fit), measures error, and writes `.lbf` factor files. `list` gives the whole model's size at each BPW. `report` builds the results table |
| `test_lbprep.py` | Codec against a line-by-line port of the C dequantiser, bit packing, rank and bit accounting, fit gradients against finite differences, and the GGUF reader |
| `littlebit_bench.cu` | The packed-bit kernels, plus cuBLAS reference points. Every run checks each kernel against an fp64 CPU reference and fails if the f32 kernel disagrees |
| `ptq1_0_bench.cpp` | Runs one real PTQ1_0 tensor from the GGUF through the fork's own `ggml_mul_mat` on the GPU (MMVQ for decode, MMQ for prefill). Checks against an fp64 product of the dequantised weights |
| `run.sh` | `cpu`, `gpu` and `report` stages for the laptop |

Bit accounting follows the paper: 1 bit per factor entry and 16 bits per scale entry. A
layer with `in = a`, `out = b` and rank `s` costs `s·(a+b+16) + 16·(a+b)` bits, and
`2·s·(a+b+16) + 32·(a+b)` with a residual pair. Rank is rounded down to a multiple of 8.

## Running it on the laptop

Each step needs Reuben's go-ahead in this thread. Never touch his running GPU/Python job.

1. **Get the fork and model paths.** These are the llama.cpp fork that runs PTQ1_0 (with a
   CUDA build in `$LLAMA/build`) and the Ternary-Bonsai-2-27B PTQ1_0 GGUF.
2. **CPU stage.** No GPU. It is niced, uses 2 threads by default, and goes through the
   build queue:

       forge queue run --note "LittleBit thread" -- \
         docs/research/expeditions/littlebit/run.sh cpu /path/Ternary-Bonsai-2-27B-PTQ1_0.gguf

   This prints the model's PTQ1_0 tensor shapes and its projected size at each BPW. It
   picks a middle layer's largest matrix (`--tensor` overrides). It writes
   `~/littlebit-runs/<date>/prepare.jsonl` and the `.lbf` factor files. Set
   `LB_FIT_STEPS=100` for the layer-wise fit. On a large FFN matrix each step takes several
   seconds of CPU.
3. **GPU stage, only when the GPU is free.** `run.sh gpu` runs `nvidia-smi`. It refuses to
   start if any compute process is on the GPU, and checks again before each factor file:

       LLAMA=/path/to/fork forge queue run --note "LittleBit thread" -- \
         docs/research/expeditions/littlebit/run.sh gpu /path/Ternary-Bonsai-2-27B-PTQ1_0.gguf

   This step needs the CUDA toolkit (`nvcc`). The whole stage is a few minutes of GPU time.
4. `run.sh report` writes `results.md`. Its table goes into this README under Results,
   with the run's date, the fork's commit and the GPU driver.

## How to read the results

- **Speed:** compare `littlebit-bits-*` at batch 1 with `ptq1_0-CUDA0` at batch 1 for the
  same tensor. Decode is memory-bound on PTQ1_0. LittleBit at 0.55 BPW moves about a third
  of the bytes, but does more arithmetic per byte, so either side can win. Only the
  measurement decides.
- **VRAM:** the `weight_bytes` columns. The model-wide projection from `lbprep.py list`
  shows what the whole 27B would take, before KV cache, recurrent state and activations.
- **Error:** representation error shows what training has to close. Kernel error shows the
  cost of int8 activations, for dp4a and for PTQ1_0's Q8_1 path alike.

What would justify the next step, a full model conversion and training: LittleBit's kernels
at least match PTQ1_0 at batch 1, and the VRAM saving changes what fits on the 1060. Even
then, training a 27B model is not possible on a 1060. The realistic path would be QAT on a
small model first, or rented GPUs. That is a decision for Reuben once the numbers are in.

## Later options (noted, not built)

- **Hybrid:** binary low-rank factors plus a small ternary (or higher-precision) residual.
  This keeps information that the low rank throws away, without storing a full correction
  matrix. LittleBit's own residual mode, a second binary pair, is already supported here
  (`--residual yes|both`), and a ternary residual would be the next variant to measure.
- **Training directly in this form,** instead of converting an existing model.
- Real activations from llama.cpp, a bit-GEMM kernel for prefill (prefill here uses cuBLAS
  only), and kernels fused across the two stages.

## What has and hasn't been checked

Checked in the cloud session on 2026-12-08:

- `test_lbprep.py` passes.
- The CPU stage ran end to end on a synthetic 3-tensor GGUF (768 × 2048 PTQ1_0 matrices).
- `littlebit_bench.cu` parses for host and sm_61 device with clang, and its kernels
  assemble with NVIDIA's `ptxas` for sm_61 with no register spills.
- `ptq1_0_bench.cpp` parses against buun-llama-cpp's ggml headers.

**Not checked:** nothing has been compiled with nvcc, built against the fork, or run on a
GPU. The first laptop run is the first real test. Both benchmarks check their own output
against fp64 references, so a wrong kernel shows up as an error, not as a fast number.

## Results

None yet.
