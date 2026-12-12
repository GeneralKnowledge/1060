# CPU-only track

Goal: useful intelligence per GB of RAM, per second of latency and per watt, on ordinary computers with no discrete GPU.
This directory is separate from the GPU engine (`experiments/llmasm/`) and changes none of its defaults.

## Experiment 1: CPU-native ternary weights (Ternary-Bonsai-1.7B, AVX2)

Question: on an AVX2 laptop CPU (i7-8750H, 6 cores, no AVX-512/VNNI), can our own kernels run a compact ternary
model faster than llama.cpp with **identical weights and identical output**?

### What already existed (checked 2026-12-12)
| Implementation | Ternary CPU path | Holds Bonsai exactly? |
|---|---|---|
| llama.cpp upstream | `Q2_0` (group 64) AVX2 vec_dot, `TQ1_0` / `TQ2_0` AVX2 (q8_K activations) | Q2_0: yes (128-block split in two). TQ1_0/TQ2_0: no, one scale per 256 vs Bonsai's 128 |
| PrismML fork (`prism`) | `PQ2_0` AVX2 vec_dot + 4-row repacked gemv/gemm (q8_K), `PTQ1_0` AVX2 vec_dot (q8_0, no repack) | yes |
| bitnet.cpp | `I2_S` (x86/ARM), `TL2` LUT (x86) | no, one scale per tensor |

So the kernels here have to beat the fork's, not fill a gap. Differences in design:
- **8-row tiles, activation work shared across rows.** Per 128-block the kernel computes the exact integer sum
  `sum(code*x) - sum(x)`; `sum(x)` and the bit-plane order of `x` are computed once per token, not per row (the fork's
  PQ2_0 path does a second `dpbusd(ones, y)` for every row).
- **Two formats, both lossless from PQ2_0:** `Q2T` (2.125 bpw, cheap shift/mask decode) and `T1` (1.75 bpw, base-3,
  trits decoded with `mullo/mulhi` on 16-bit lanes, decoded once per tile and reused across prompt tokens).
- **Fixed float order:** `acc = fmaf((float)S, w_scale * x_scale, acc)` per row in block order, so every kernel,
  format, thread count and batch size gives bit-identical logits (`kbench check`, and q2t vs t1 in the eval).
- **Fewer barriers:** QKV is one job in head units (norm, RoPE and cache store done by the thread that owns the head),
  gate/up/SiLU/quantize is one job in 128-row units, o_proj/down add the residual in place.

### Files
- `engine/kernels.h`: tile formats, packing from PQ2_0, AVX2 kernels, scalar reference.
- `engine/ternc.c`: Qwen3 engine (GGUF reader `gguf.h`, YaRN RoPE as llama.cpp, fp16 KV, greedy). Modes `run`,
  `batch`, `bench`.
- `engine/kbench.c`: `check` (bit-exactness), `bw` (read bandwidth), `mv` (kernel GB/s).
- `tools/pq2_convert.py`: PQ2_0 -> upstream `Q2_0` g64 / Prism `PTQ1_0`, every value verified bit-identical.
- `tools/cpu_eval.py`: GSM8K + code tasks, greedy, token identity vs the fork (exact / near-tie / genuine).
- `run_cpu1.sh`: the laptop bundle (~30-40 min incl. two CPU-only llama.cpp builds), `tools/summarize.py`.

### Cloud check (4-core Xeon VM, AVX2-only builds, not the laptop)
| engine | weights | pp128 tok/s | tg64 tok/s |
|---|---|---|---|
| llama.cpp upstream | Q2_0 g64, 461.8 MiB | 42.5 | 14.7 |
| Prism fork | PQ2_0, 436.2 MiB | 91.8 | 16.3 |
| Prism fork | PTQ1_0, 359.3 MiB | 32.1 | 16.0 |
| ternc (ours) | Q2T, 435.7 MiB | 114.6 | 45.4 |
| ternc (ours) | T1, 358.8 MiB | 60.6 | 40.7 |

Single thread decode: fork 4.4 tok/s, ours 14.3 (Q2T) / 11.6 (T1): the fork's AVX2 decode is compute-bound on this
CPU. Outputs: on a 5-item smoke test our ids match the fork's except at near-ties (top-2 gap < 0.1); Q2T and T1 are
identical to each other. The laptop run is the real result (different memory bandwidth, clocks and thermals).

### Not yet
- Mixed precision needs a non-ternary base (Qwen3-1.7B): step 1b, with group-32 int formats so weights stay identical
  to llama.cpp's.
- Load: first load repacks and writes MODEL.gguf.ternc-q2t|t1; later loads mmap it (--no-cache to skip). KV pages are committed only when used.
- MTP / concept prediction only after this layer is settled.
