# UIO full-weight benchmark: Qwen3-1.7B (BF16, unmodified)

*2026-12-13, v0.1. User's choice (12:59Z): Qwen3-1.7B instruct, unquantised, unmodified, as the control model. FP16-R (lossless offline repacking, 13:04Z) is part of this track. Status: stage 0 script ready; nothing has run on the laptop yet.*

## The model, checked against the files (cloud, `verify_weights.py`)

| | |
|---|---|
| Checkpoint | `Qwen/Qwen3-1.7B`, BF16 safetensors, shard sha256 `169ad53e…`, `912becff…` (the immutable original) |
| Shape | 28 layers, hidden 2048, FFN 6144, 16 query heads, 8 KV heads (GQA 2), head dim 128, vocab 151,936, RoPE θ 1e6, q/k RMSNorm |
| Weights | 2.032 B values stored, but `lm_head` = `embed_tokens` byte for byte: **1.721 B unique = 3.20 GiB** at 16 bits |
| GGUF used | `unsloth/Qwen3-1.7B-GGUF` `Qwen3-1.7B-BF16.gguf` (sha256 `3412cc86…`): **310/310 tensors bit-identical** to the official weights (norms stored as F32 = BF16 widened, exact) |
| F16 | **Not lossless**: converting BF16 to F16 changes 226,844 weights (1.3e-4), all from values below F16's normal range. None overflow (max \|w\| 153, a norm weight). F16 is therefore a labelled lossy variant. BF16 is the reference. |
| K/V | 28 × 8 × 128 × 2 × 2 bytes = **112 KiB per position** (fp16 K/V) |
| Fit on 6 GB | 3.20 GiB weights + ~0.3 GiB engine buffers leaves ~2.2 GiB, about **20K positions in total** across all agents. 4 × 2K easily, 8 × 2K fine, 8 × 8K only with shared prefixes |

**Pascal facts that shape the engine.** GP106 runs FP16 arithmetic at 1/64 rate and has no BF16 or tensor cores. So weights are loaded as 16-bit and widened to fp32 in registers. For BF16 that is a 16-bit shift, so it is exact and costs almost nothing. All arithmetic is fp32 FMA. Decode reads ~3.44 GB per token (layers + LM head), which is a **ceiling of ~56 tok/s** at 192 GB/s. At the ~75–90% of bandwidth our Bonsai kernels reach, expect 42–50 tok/s. Prefill costs ~3.4 GFLOP per token against ~3.3–4.4 TFLOP/s fp32, so a few hundred tok/s are realistic.

## Stages (the user's structure: isolate where each gain comes from)

| Stage | What | Exit |
|---|---|---|
| **0 Reference** | Stock llama.cpp, BF16 (F16 only if BF16 does not run): pp512/tg128, fa on/off, 1/4/8 sequences private vs shared prompt (`-pps`), pp up to 8K, greedy text, VRAM. `run_stage0.sh` | Numbers recorded |
| **1 Our engine, plain** | Dense Qwen3 path in the no-CUDA engine: BF16 mat-vec + prefill GEMM, head-dim-128 attention, fp16 K/V. Single agent | Greedy ids vs a CPU fp32 reference, classified exact / near-tie / genuine. tok/s vs stage 0 |
| **FP16-R 1–5** | Lossless repacking, one step at a time (below) | Bit-identical ids **and logits** vs stage 1. Step 5: an end-to-end gain |
| **2 Memory** | Paged K/V, prefix cache, FOLLOW + shared prefill, STA (head dim 128 build) | Exact vs solo, max sustainable context, VRAM |
| **3 Concurrency** | Lockstep multi-agent decode (4/8), chunked and fused prefill, scheduler | Aggregate tok/s, TTFT p50/p95, useful tokens per GPU-hour |
| **4 Combined** | Every compatible toggle on | Same metrics, same prompts and seeds as stage 0 |

**Route for stage 1 (recommended): a dense path inside the multi-agent engine (`bonsai_serve` + `multi_agent.h`), not the small `qwen3_pascal.c`.** Stages 2–3 then reuse paged K/V, FOLLOW, SPF, STA and the scheduler as they are, without porting them twice. The work is new kernels: BF16 mat-vec (1–4 columns), BF16 GEMM, and head-dim-128 attention, including STA's tile kernels compiled for HD=128. Every existing kernel stays byte-identical (the cubin audit we already run).

Dense-specific mechanisms this model makes testable for the first time:
- **Late join** for shared prefill. With no recurrent state, K/V [0, c) alone is the whole state at c, so an agent can share a prefix that another agent has *already* computed (SHARED_PREFILL.md, rule 4 drops).
- **Context capacity** is set by K/V, not weights (~20K positions). Shared prefixes and 8-bit K/V decide what fits.

## FP16-R: lossless weight repacking (user, 13:04Z)

Principle: same 16-bit values, different physical arrangement, produced offline by a reproducible step from the immutable checkpoint (`prepare` keyed by checkpoint sha256 + layout version, like the PTQ1_0 repack).

**Exactness rule (decided before building).** "Identical output" only holds if every layout keeps **the same fp32 reduction order** for each output: the same split of K into chunks, and the same order of combining partial sums. A layout change that also changes which thread sums which products changes the rounding, and output identity fails for a benign reason. So stage 1 defines one canonical reduction order per kernel shape, and every FP16-R layout must produce exactly that order. FP16-R steps are then tested for **bit-identical logits**, not just ids.

| Step | Change | Where a gain can come from on the 1060 | Expectation |
|---|---|---|---|
| 1 | Pre-transposed / row-major-per-CTA layout | No runtime transposes; contiguous rows per warp | Mostly already true for mat-vec (GGUF rows are K-contiguous). Small |
| 2 | Kernel-native tiles (128-bit aligned, padded, interleaved so one `ld.global.v4` feeds a warp lane's exact work) | Fewer, wider transactions, so bandwidth efficiency rises toward ~90% | The main decode lever: the gap between ~75% and ~90% of 192 GB/s |
| 3 | Projection fusion: QKV as one 4096-row matrix, gate+up as one 12,288-row matrix | One launch and one activation read instead of 3 or 2. Bytes read stay the same | Launch overhead plus activation re-reads: a few % on decode, more with many columns |
| 4 | Prefetch-friendly order (next tile's address known; layer-major streaming) | Fewer stalls at kernel tails and starts | Small on its own. Combine with step 3 |
| 5 | Combined | | Exit: a demonstrable end-to-end gain at bit-identical logits |

**Honest bound.** For single-agent decode, every layout still reads all 3.44 GB once per token. FP16-R can only move efficiency toward the bandwidth ceiling, not past it. The larger wins should show up where weights are reused: multi-column decode (agents, MTP verify) and prefill GEMM tiles. That is why FP16-R is measured at 1, 4 and 8 columns and in prefill, not only at tg128.

**Algebraic folding (D)** needs care here. Folding an RMSNorm gain γ into the next projection (W·diag(γ)) gives products that are not representable in 16 bits (the values change), or need fp32 storage (twice the bytes). Even in fp32 the rounding order changes, so it is *not* bit-identical. It goes into the lossy, opt-in class with a quality gate. Qwen3's q/k norms come after the projection and are nonlinear, so they cannot be folded. **Invertible transforms (XA)(A⁻¹W)** are research only, as the user said.

**Common Weight Preparation Pipeline (later).** analyser (architecture, shapes, formats) → offline optimiser (repack, permute, fuse, align, precompute) → hardware-specific prepared form, cached by (checkpoint hash, layout version, GPU). Our PTQ1_0 repack (`ptq1_repack.h`) and Q2_0 upload paths become two backends of it. Build it only once FP16-R step 2 has shown that a prepared layout pays.

**Priority change (user, 2026-12-13 18:31Z).** Batched BF16 prefill comes first, because prefill is the largest measured gap: about 38 tok/s token by token, against llama.cpp's 862 at pp512. FP16-R (Track C) waits until then, and its step 2 run is held. Stage 1 and bundle 1 are frozen as baselines.

**Batched prefill (built).** `QWEN3_PF=CH` runs prompt tokens 0 .. n-2 in passes of up to CH tokens. The last prompt token goes through the per-token path, which also produces the first output.
- GEMM: `k_gemm_bf16`. Each block covers 16 rows × 16 tokens, and K is staged in shared memory in 256-wide slices. Each lane takes chunk s × 32 + l, so every (row, token) value uses dot_bf16's exact reduction order.
- The other kernels in the pass (`k_embed_b`, `k_rmsnorm_b`, `k_qk_rope_b`, `k_attn_b`, `k_swiglu_b`) are the per-token kernels with the token index moved to a grid dimension. Their PTX float-op sequences equal the originals.
- `k_advance` moves the state on after each pass.
- The requirement is bit-identical logits against token by token. `run_prefill.sh` checks this at 23, 512 and 2000 tokens.
- Known cost: causal attention in a pass reads K/V once per query. This is the same total as token by token, and it grows quadratically with prompt length. A tiled prefill attention is the next lever if 2000-token speed shows it.

**Step 2 build (2026-12-13).** `QWEN3_PACK=R` (1, 2, 4) re-lays every 2-D weight on upload into R-row tiles: chunk c of the R rows sits in one contiguous R x 16-byte run. One warp per tile; each lane still sums chunks l, l+32, ... per row in the canonical order, so logits must be bit-identical. `QWEN3_UNROLL=4` issues four chunks of loads before the FMAs (bytes in flight, same arithmetic). The tied embedding is packed too (`k_embed_pk`). An FNV hash of the packed bytes checks that packing is reproducible. All stage 1 kernels keep byte-identical `.text`; the new tile kernels use 31-116 registers with no spills. `run_stage2.sh` (~25-30 min) compares base / r1u1 / r1u4 / r2u1 / r2u4 / r4u1 / r4u4. For now packing happens at load from the immutable GGUF. Writing the prepared form to disk, keyed by checkpoint sha256 + layout version, comes once a layout pays.

## Measurements (every configuration)

Single-agent decode tok/s, 4- and 8-agent aggregate where memory allows, TTFT p50/p95, maximum sustainable context, VRAM, greedy agreement (exact / near-tie / genuine vs the fp32 CPU reference and vs stock llama.cpp, kept separate), and useful tokens per GPU-hour. Use the same prompts, seeds and weights throughout. Evidence levels stay separate: cloud (weights, CPU reference), laptop measurement, projection.
