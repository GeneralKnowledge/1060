# Techniques: how we got to the current setup

> **Draft.** Several items are still being measured (marked *in flight*). This page is updated when the engine
> settles, before the repo is published.

None of the ideas below is new on its own. What this repo shows is systems engineering: known techniques put
together for one old GPU, one model family and one rule. Every default must give the same output as the path it
replaced, or differ only at a near-tie, unless a lossy change passed a quality check and was accepted on purpose.
The "Prior art" column names the closest existing work we know of. If you know of earlier work, please open an issue.

How to read the tables:
- **Effect:** measured on the GTX 1060 Max-Q laptop unless it says T4. Sources are in [results.md](results.md) and
  the lab notebooks.
- **Output:** *exact* = bit-identical or token-identical to the path it replaced; *near-tie* = differs only where
  the top two candidates are within 0.1 nats ([correctness.md](correctness.md)); *lossy* = changes numbers beyond
  that, accepted after a quality check.
- **Newer GPUs:** *carries* = helps every later generation; *partly* = the idea carries, but the numbers need
  re-tuning; *Pascal-only*. Tags follow [porting-notes.md](porting-notes.md).

## 1. Driving the GPU

| Technique | Effect | Output | Newer GPUs | Prior art |
|---|---|---|---|---|
| Direct driver ioctls instead of libcuda: own channel, memory, cubin loader and launch descriptors (QMDs) | no CUDA runtime or toolkit; launch round trip 24 us | exact | partly: one table per generation ([gpu-generations.md](gpu-generations.md)), Turing port done | llm.asm (Ampere/Ada, assembly), tinygrad's NV backend, nouveau/envytools class docs |
| One token = one prebuilt pushbuffer; token id and position live in a VRAM `State` | Qwen3-0.6B 183 vs 112 tok/s (1.64x, together with the kernels); no CPU between launches | exact | carries (launch overhead matters more on faster cards) | CUDA Graphs |
| Weight upload through a BAR1-mapped staging window | 0.6B load 0.8 s (was 22 s) | exact | carries (resizable BAR) | standard driver practice |
| Loader reads register, shared-memory, parameter and spill info from the cubin and refuses kernels with local frames or spills | turned silent GPU faults into load-time errors | - | carries | - |
| Sleep-poll on the completion semaphore (`NVP_WAIT_US=50`) | host CPU cost ~0, no speed loss | exact | carries | - |
| Kernels built with NVRTC 12.6 from pip, cubins committed and reproducible byte for byte | no CUDA toolkit needed to build | exact | carries | - |

## 2. Decode kernels for ternary weights

| Technique | Effect | Output | Newer GPUs | Prior art |
|---|---|---|---|---|
| int8 activations per 32 values + `dp4a` | 4 multiply-adds per instruction | exact vs fp32 reference within int8 rounding | partly (`dp4a` exists on every later generation) | llama.cpp MMVQ (q8_1 activations) |
| Q2_0 codes kept as 0..3; activations permuted so one shift + mask feeds `dp4a`; offset removed with `d_x * sum(q_x)` | no byte shuffles in the inner loop | exact | carries | ggml / PrismML Q2_0 kernels, llama-cpp-pascal (GTX 1070) |
| Weights repacked at load into aligned per-row arrays (one 16-byte load per 64 weights) | needed for full-width loads | exact | carries | common |
| Several rows per warp, activation kept in registers | Q2_0 mat-vec 132-170 vs 76-80 GB/s (~1.9x, the biggest single lever) | exact | partly (re-sweep rows per warp) | common GEMV tiling |
| RMSNorm + Hadamard sign flip + 4096-point FWHT + int8 quantise fused into one prep kernel per matmul input; `k_prep2` spreads it over 8 CTAs | prep 2.06 -> 1.36 ms per token; 9B 58.5 -> 61.4 tok/s (best-of-runs) | exact | carries | QuaRot / SpinQuant style rotations; prism.hadamard is PrismML's |
| Argmax folded into the output head (64-bit `atomicMax` key) | no logits round trip for greedy | exact | carries | - |
| Fused convolution + DeltaNet update, gate and up projections fused | fewer launches and state reads | exact | carries | - |
| PTQ1_0 (base-3, 1.75 bpw) mat-vec with dynamic shared staging sized to K, 8 rows per CTA | 27B 16.78 -> 17.82 tok/s (+6.2%) | exact | partly | PrismML fork, llama-cpp-pascal (same base-3 decode) |
| `x*3` as shift + add (`ISCADD`) instead of a multiply in the base-3 decode | 9B PTQ1_0 54.7 -> 59.8 tok/s (now 1.03x Q2_0); 27B 18.3 -> 20.3 tok/s | exact | Pascal-only (Volta and later have a full-rate 32-bit integer multiply) | - |
| 2-column PTQ1_0 kernel with 16-byte shared loads for MTP verify passes | 27B MTP 21.5 -> 22.3 tok/s | exact | partly | - |

## 3. Speculative decoding

| Technique | Effect | Output | Newer GPUs | Prior art |
|---|---|---|---|---|
| The model's own MTP layer drafts, the trunk verifies 2-3 columns per weight read | 9B 58.4 -> 79.7 (1 draft) / 82.2 (2 drafts) tok/s | exact (128/128 ids) | carries | DeepSeek-V3 MTP, Medusa/EAGLE; PrismML fork runs the same MTP layer |
| Ring of DeltaNet/conv state slots indexed by position, so rejected drafts are dropped without copying state | makes MTP possible on a recurrent model with no state copies | exact | carries | state checkpointing in llama.cpp's recurrent models; FlashStates (2026) is related work to compare |
| MTP layer requantised from 8-bit to 4-bit at load | 1.08x short, 1.11x after 8K | exact (13/13), acceptance unchanged | carries | ggml Q4_0 rule |
| Draft head only on the picked column; adaptive 1 or 2 drafts from acceptance and pass times | +3.1%; adaptive 1.01x short, 1.11x at 8-16K | exact (18/18) | carries | dynamic draft length (e.g. SpecDec++) |
| 27B: deferred DeltaNet update for the draft column (replayed next pass) instead of a second state slot | 27B 16.85 -> 21.6 tok/s; opt-in, because context drops to ~1.5K | exact | carries | - |

## 4. Prompts

| Technique | Effect | Output | Newer GPUs | Prior art |
|---|---|---|---|---|
| 16-token prompt passes: Q2_0 GEMM on `dp4a`, prep over 16 columns | 256-token TTFT 4.20 -> 0.86 s (llama.cpp 1.58) | exact | carries | llama.cpp ubatch / MMQ |
| Tiled prompt attention; V staged in shared memory | 30K TTFT 228 -> ~150 s, then 1.046x | exact | partly | FlashAttention |
| DeltaNet prompt kernel v4 | TTFT 1.04x | exact | carries | chunked linear-attention kernels (fla) |
| Prompt activations scaled per 64 values instead of 32 (9B) | ~9% faster prompts | **lossy**: same 18/20 on a 29K-token reading test | carries | - |
| int8 tensor-core prompt GEMM (`mma.m8n8k16`), built to give the same bits as `dp4a` | T4: 30K TTFT 113.8 -> 93.9 s (1.21x) | exact | Turing and later | llama.cpp MMQ on tensor cores |
| PTQ1_0 half-block prompt GEMM (2 rows per thread within 128 registers) | 9B 1024-token prompt 4.18 -> 3.63 s; 27B 512 tokens 7.19 -> 6.74 s | not bit-identical (different float order); outputs re-checked in the 4B/9B/27B rerun | partly | - |

## 5. Server and memory

| Technique | Effect | Output | Newer GPUs | Prior art |
|---|---|---|---|---|
| fp16 K/V | K/V 1.21 -> 0.60 GB at 32K; 9B single context 65K validated | exact (22/22) | carries | standard |
| Longest-prefix reuse + recurrent-state checkpoints at turn boundaries | a chat's next turn processes only the new tokens | exact | carries | llama.cpp prompt cache, SGLang RadixAttention |
| 27B fully in 6 GB: embedding in host RAM, arenas sized to the exact weight plan (no 2 MiB rounding), one in-place DeltaNet slot, K/V allocated last from what's free | 27B 8.9 (fork, 2 layers on CPU) -> 17.8 tok/s, now 20.3 | exact (8/8 texts = fork) | carries | embedding offload is common |
| GPU-side PTQ1_0 repack + pipelined upload | 27B warm start 2-3 s (fork's server 8.4 s) | exact | carries | - |
| Lossless repack of Bonsai Q2_0 into PTQ1_0 (refuses any tensor it can't convert exactly) | 9B file -21.9%, VRAM 2639 -> 1861 MiB, context 94.7K -> 131.8K at the same budget; 4B +18% context | exact (every tensor round-trips); decode 1.03x Q2_0 after the shift-add fix | carries | PrismML ships PTQ1_0 files already; conversion is ours, format is theirs |

## 6. Many conversations

| Technique | Effect | Output | Newer GPUs | Prior art |
|---|---|---|---|---|
| Agents decoded together: their tokens become columns of each mat-vec (up to 4), above that a 16-column GEMM trunk | 4 agents 111.6, 8 agents 177.8, 16 agents 221.1 tok/s total (one agent 57) | exact at 2-4 with separate joins; near-tie with GEMM / fused joins (accepted) | carries | continuous batching (Orca, vLLM) |
| Newcomers' prompts in 16-token passes under a 150 ms budget, optionally fused into decode passes | running agents pause <= 0.2 s; 4K join 5.3 s | exact (separate passes) / near-tie (fused) | carries | chunked prefill (Sarathi-Serve) |
| Paged K/V pool of 32-token blocks, reserve prompt + max tokens at start, free idle conversations least recently used first | 16 x 16K fits; used for batch mode only after the pool-pressure test | exact | carries | vLLM PagedAttention |
| Shared-prefix snapshots; one shared 64K context for up to 16 agents | K/V for 16 agents 2136 blocks instead of 32856 (saves ~30 GB); 4/4 exact | exact | carries | SGLang RadixAttention, prefix caching |
| Interactive vs throughput mode chosen by measured rules (per-agent tok/s, join time, pauses, 8K per agent under load) | interactive 8 x 8.7K, batch 16 x 16K | - | carries | - |
| PTQ1_0 agents with column-reuse kernels (lane = row, shared activation staging, exact reduction order) | 4 columns 0.63x the time of the old exact kernels in the lab; end-to-end *in flight* | exact | partly | register/shared tiling in GEMM libraries |

## 7. Tuning and checking

| Technique | Effect | Output | Newer GPUs | Prior art |
|---|---|---|---|---|
| Autotuner per GPU + driver + model: context fit from measured VRAM, one knob at a time in interleaved A/B rounds, output gate, agent modes | e.g. 1 draft instead of 2 on this laptop: server 59 -> 68 tok/s; 65K context validated | gated: exact or near-tie | carries (that's its purpose) | ATLAS, TVM-style empirical tuning |
| Exact / near-tie / genuine classification of every difference, using the logits of both real trajectories | made lossy-looking splits decidable; found real bugs early | - | carries | - |
| Interleaved A/B with rotated order, median of round medians; thermal and power logging | removed clock and thermal drift from comparisons | - | carries | - |
| fp32 NumPy reference of the whole model, per-layer and per-kernel dumps | located every wrong-number bug to one kernel | - | carries | - |

## Tried and rejected

| Idea | What happened | Why |
|---|---|---|
| Bit-plane weights ({pos, neg} masks) | bit-identical, 9-19% slower at one column | decode is bandwidth-bound; +21% bytes |
| 4-weight subset lookup tables (activation-dependent, per CTA or per token) | bit-identical, 1.8-2.3x slower | a lookup costs more than `dp4a` on a GPU; tables cut occupancy to 25% |
| 2-bit codes pre-shaped for `dp4a` (E/F) | 45% fewer instructions, but 3-9% slower at 1 column, 3-8% faster at 2-4 | not worth a second format with 21% more VRAM |
| Four-Russians bucketing (RSR) | not built | per-32 activation scales cap the reuse at k <= 4-5 inputs, where `dp4a` already costs ~1 instruction per 4 weights |
| Telescoping base-3 decode (two `dp4a` per step) | 0.86x | more instructions after all |
| LittleBit (binary low-rank, ~0.55 bpw) for the 27B | CPU preparation took 20-60 min per config; a 9B layer kernel not worth it | needs quantisation-aware training to keep quality |
| 27B on the CPU as a planner for 9B GPU workers | wrote a CPU PTQ1_0 GEMM for llama.cpp (2.4x prompt speed, identical text); the system scored 5/13 on the hidden tests | 27B reads prompts at ~2 tok/s on this CPU beside the GPU agents; paused |
| MTP inside multi-agent mode | 0.96-0.99x | verify columns compete with agent columns |
| Draft vocabulary limited to 32K ids | +12% on English, French and Chinese acceptance collapse | opt-in only |
| Decode prep chained into the mat-vec without a wait | 0.75x, best 1.006x | the mat-vec needs L1 hits on the activation |
| Bit-identical prompt GEMM variants; 27B trit-chain GEMM | 0.86-0.99x; 20-32% slower | instruction-issue bound |
| Pinned host memory upload | slower than staged copies here | - |
| Short-joiners-first scheduling | short p95 135 -> 9.9 s but long prompts starved | needs aging |
| 16 agents for interactive use | first-token p95 204 s when all conversations grow | batch mode only |

More detail: [negatives.md](negatives.md).

## In flight (not in the numbers yet)

- **Column-reuse kernels for PTQ1_0 agents** (exact): lab result 0.63x at 4 columns; end-to-end agent run pending.
- **Compressed K/V** (8-bit first, then 3-bit; lossy, opt-in until quality gates pass): aiming at a ~256K context for
  the 9B and a longer one for the 27B (now ~5.6K). Prior art: llama-cpp-pascal's Turbo3 (FWHT-rotated 3-bit K/V),
  KIVI.
- **Shared-prefix attention** that reads a shared context once per pass for all agents (16 agents on one 64K context
  are attention-bound at ~20 tok/s total).
- **Head-to-head with llama-cpp-pascal** on the same laptop (controlled comparison, not a port).
- PTQ1_0 MTP: 80.5 tok/s against 88.3 for Q2_0; the gap is the 3-column verify pass.
