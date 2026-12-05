# The 1060 as a fed GPU: a GPU-first, CPU-assisted inference pipeline

Research programme in GeneralKnowledge/1060 (started 2026-12-05). Target machine: Dell G3 3779
(i7-8750H, GTX 1060 Max-Q 6 GB, 7.6 GiB RAM, 1 TB drive). GPU backend: the no-CUDA Pascal engine of
PR #21 (`experiments/llmasm/`), with llama.cpp CUDA kept as the control.

## The rule

The GTX 1060 does the model's arithmetic. The CPU, RAM and NVMe exist to keep it busy: prepare and
stage weights, predict what is needed next, sample, schedule, and never make the GPU wait. CPU-side
model arithmetic is allowed only where a measurement shows it raises end-to-end throughput or lowers
time to first token (for example a few layers that cannot fit in VRAM, see below). We do not build a
CPU inference engine.

Success = higher sustained GPU decode tok/s, lower time to first token, and a faster/more reliable
27B, each with a correctness check beside it (token agreement with a reference or a task score).

## Stages

| Stage | Work | Deliverable | Status |
|---|---|---|---|
| 0 | Hardware profile: RAM bandwidth and channels, PCIe pinned/pageable, NVMe, clocks, power, thermals | `m0/profile.py` -> `hardware_profile.json` | done 2026-12-05: PCIe 3.0 x8 6.5 GB/s, HDD 86 MB/s (no NVMe), RAM dual channel 32 GB/s, AVX2 int8 1090 GOPS; CPU package hits 99 °C in 60 s all-core load (see GPU_AUDIT.md) |
| 1 | GPU profiling: where the 1060 waits, per kernel, per token | `stage1/run_profile.sh`, `run_ab.sh` (interleaved A/B, medians) | audit done ([GPU_AUDIT.md](GPU_AUDIT.md)); k_prep2 + no constant invalidate are the defaults, interleaved re-measurement pending |
| 2 | Async CPU/GPU pipeline: overlap preparation, transfers and execution; no host round trips in the token loop | | |
| 3 | Weight residency and prefetch: what lives in VRAM / RAM / NVMe, double-buffered staging | | |
| 4 | Pascal kernel work, in this order (review 2026-12-05): prefill dp4a GEMM, `k_q2_add`, fused prep + GEMV, then the 27B GPU-resident path | (with the llm.asm and low-bit threads) | 27B PTQ1_0 mat-vec written and unit-tested (90-105 GB/s), parked behind the first three |
| 5 | Adaptive scheduling: choose the strategy per workload (decode, prefill, verify) from measurements | | |
| 6 | KV cache and attention for long contexts | | |
| 7 | Speculative decoding / MTP (llm.asm thread is adding MTP to the engine) | | |

### Stage 1: what to separate

For every run we want to know which of these limits the token:

| Limit | How it shows in the profile |
|---|---|
| VRAM bandwidth (weights) | mat-vec launches near 150-180 GB/s; then only fewer bytes (better packing, MTP) helps |
| Kernel inefficiency | mat-vec well below that, or small kernels (prep, DeltaNet, attention) taking real time |
| Launch / drain overhead | per-launch floor x launches is a big share; fix = fusion, fewer launches, persistent kernels |
| Host submission / sync | plain token time > GPU timeline; fix = deeper GPFIFO queue, no per-token waits |
| PCIe transfers | only where weights or KV move per token (27B partial offload, layer streaming) |
| CPU-side layers | the 27B's layers that do not fit (llama.cpp: about 9 ms each) |
| Decompression | PTQ1_0 decode-bound kernels (low-bit thread: 50-71 GB/s in the fork vs 115-122 for PQ2_0) |

The PR 21 engine already submits all tokens up front (argmax and next-token selection run on the
GPU), so for the 9B its token loop has no host round trip; the open questions there are kernel time
vs launch overhead. The 27B is where the other rows matter.

### The 27B, GPU-first

Today (llama.cpp PrismML fork, PTQ1_0 5.95 GB): 62 of 65 layers on the GPU, 3 on the CPU, 8.3-8.8
tok/s; about 88 ms GPU + 27 ms CPU per token. Better PTQ1_0 kernels (low-bit thread) cut the GPU part
to about 60 ms, which makes the CPU layers a third of the token. Options, in order:

1. **Fit all 65 layers on the GPU** (projected by `stage1/vram_budget.py`, not yet allocated on the card). The no-CUDA engine has no CUDA context, cuBLAS workspace or
   compute-graph buffers. If the token embedding table (only one row is read per token) stays in host
   RAM and the CPU sends that row, the freed VRAM may be enough for everything else. To check: the
   27B's tensor sizes (`experiments/llmasm/bonsai/inspect_gguf.py`), DeltaNet state and KV size at the
   context we want. This is the CPU assisting the GPU, not replacing it.
2. **If a few layers must stay in RAM:** for one-token decode a layer's weights are used once, so the
   choice is "CPU reads them at RAM bandwidth" vs "GPU pulls them over PCIe". Stage 0 measures both;
   whichever is faster wins per token, and neither overlaps with the GPU part in plain decode.
3. **Prefill and MTP verify** use each weight for many tokens, so streaming RAM layers to the GPU over
   PCIe (double-buffered, pinned) is amortised and should beat CPU arithmetic there.

### Memory tiers

- VRAM: everything used every token (all layers if they fit), KV, recurrent state.
- RAM: embedding table, layers that do not fit, pinned staging buffers (bounded), model pages.
- NVMe: cold model files only. Never in the decode loop.

## What we take from other projects (verified 2026-12-05)

See [RELATED_WORK.md](RELATED_WORK.md). Short version: none of them is a dependency. Strata, Maya,
FreeToken, MoE-Infinity and most of Colibri's tiering are about **MoE expert** placement; Bonsai 4B/9B/27B
are dense, so those ideas apply here as transfer scheduling and placement policy, and fully only if we
add an MoE model. The most directly useful mechanisms are Strata's measured CPU/PCIe split and its
"time both sides, keep whichever is faster" rule, FreeToken's bandwidth-adaptive split and
double-buffered prefill streaming, and AirLLM's layer prefetch.

## Running

```bash
hetero/stage1/run_ab.sh                      # interleaved A/B of engine configs, medians (~8 min; CHECK=1 adds the per-layer check)
python3 hetero/m0/profile.py                 # stage 0, ~4 min, needs a quiet machine
hetero/stage1/run_profile.sh                 # stage 1, ~1 min per model, needs the GPU free
# optional, user only (sudo): DIMM layout for the profile
sudo dmidecode -t memory > /tmp/dmidecode_memory.txt
python3 hetero/m0/profile.py --skip cpu,pcie,storage,sustained --sudo-dmidecode /tmp/dmidecode_memory.txt
```

Both scripts refuse to run while another process uses the GPU (FORCE=1 / --force overrides) and record
what else was running. Neither changes clocks, power limits, drivers or any setting.
