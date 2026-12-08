# Results, with sources

Every number in the README comes from this page. Each table says how it was measured and where the raw output
is. "Lab notebook" files are in `engine/bonsai/` and `engine/pascal/` (copied as they were written during the
work). "Run directory" means the raw output on the test laptop; the summaries are quoted in the notebooks, and the
raw files that have been collected are in `bench/results/raw/`.

**Machine:** Dell G3 3779 laptop, GTX 1060 Max-Q 6 GB (GP106, sm_61, ~192 GB/s), NVIDIA driver 550.163.01,
Ubuntu Server, 8 GB RAM, 130 W barrel charger (on the USB-C charger the GPU is power-limited and numbers drop).
**Comparison builds:** stock llama.cpp CUDA (b12021 unless stated) and PrismML's llama.cpp fork
(`prism-d7b289683`), which is the only llama.cpp that reads PQ2_0 / PTQ1_0 and runs Bonsai's MTP layer.

Nothing here is a projection. Where a row was never re-measured after a later change, it says so.

## 1. One conversation, Bonsai-2-9B

### 1a. Engine level (`engine/bonsai/bench_bonsai.sh`, `run_mtp.sh`)

Same GGUF (`Ternary-Bonsai-2-9B-Q2_0.gguf`), same 5 prompt token ids, 128 generated tokens, greedy, a warm-up run
each, 3 interleaved rounds x 3 timed runs, medians. Source: lab notebook `engine/bonsai/RESULTS.md`, 2026-12-05.

| | decode tok/s | vs llama.cpp | output |
|---|---:|---:|---|
| llama.cpp CUDA `llama-server` | 27.5 | 1.00x | |
| this engine, one token per pass | 58.4 | 2.12x | first 102 of 128 ids = llama.cpp (see correctness.md) |
| + MTP, 1 draft per pass (92.6% accepted) | 79.7 | 2.90x | 128/128 = one-token engine |
| + MTP, 2 drafts per pass (90.4% accepted) | 82.2 | 2.99x | 128/128 = one-token engine |
| + MTP, 2 drafts, draft head scores ids < 32768 only (English prompt; **not a default**) | 92.6 | 3.37x | 128/128 = one-token engine |

Later the same day a faster prep kernel took the one-token path to 61.4 tok/s (`docs/lab-notes/gpu-audit.md`,
best of runs 2-3 in one process, so optimistic; the interleaved medians above are the conservative figures).

### 1b. As a server, measured from the HTTP client (`engine/bonsai/run_table.sh` + `table_bench.py`)

Both servers measured the same way: 4 chat prompts, greedy, thinking off, 256 tokens, 3 interleaved rounds,
median of round medians. Fork = PrismML `llama-server -ngl 99 -fa 1`. Commit ad574a3, run directory
`table_runs/20261206T2357Z`, PASS. Source: lab notebook `engine/bonsai/INTEGRATION_RESULTS.md` section 2.

| | tok/s |
|---|---:|
| Fork, plain / MTP 1 draft / MTP 2 drafts (its best) | 31.5 / 57.9 / 67.7 |
| **Ours, plain / MTP 1 draft / MTP 2 drafts** | **56.3 / 77.9 / 76.5** |

Ours with MTP produced the same text as ours plain on 12/12 prompts. Since this run, adaptive draft count became the
default (1.01x on short chats, 1.11x after 8K-16K tokens of context, 18/18 texts identical;
`engine/bonsai/MTP_FORK_COMPARE.md`).

### 1c. Against stock Qwen3.5-9B on stock llama.cpp

The question "how much faster is Bonsai on this engine than the model people would otherwise run". Qwen3.5-9B
Q4_K_M (unsloth GGUF, 5227 of 6144 MiB, fully on the GPU, ctx 4096) on llama.cpp b12021, vs Bonsai-2-9B on this
engine. Same client-side method as 1b. Commit 58750ff (lab branch, before per-64 prompt scales), run directory
`e11/out/20261207T1101Z`.

| | decode tok/s | TTFT ~231 tok | TTFT ~2992 tok |
|---|---:|---:|---:|
| Qwen3.5-9B Q4_K_M, stock llama.cpp | 18.6 | 1.05 s | 10.0 s |
| Bonsai-2-9B, this engine, plain | 56.2 (3.0x) | 0.80 s | 9.9 s |
| Bonsai-2-9B, this engine, MTP | 78.3 (4.2x) | 0.83 s | 10.2 s |

| Quality (greedy, 512-token cap) | Qwen3.5-9B | Bonsai-2-9B |
|---|---:|---:|
| GSM8K, first 50 test problems | 47 | 46 |
| Code tasks, unit-tested (the 9 both finished) | 9 | 9 |

Qwen's run was stopped by the laptop's memory watchdog at 59 of 60 items (its 10th code task), so the code
row compares the 9 tasks both runs finished. GSM8K differences: Qwen alone solved two problems (on one
Bonsai answered wrongly, on the other it hit the token cap); Bonsai alone solved one (Qwen hit the cap).

## 2. Bonsai-2-27B on the 6 GB card

Model `Ternary-Bonsai-2-27B-PTQ1_0.gguf` (1.75 bits per weight). This engine keeps every layer on the GPU (peak
6050 of 6144 MiB, embedding in host RAM). The fork cannot: its best setting puts 62 of 64 layers on the GPU.

| | decode tok/s | TTFT ~3K tokens | source |
|---|---:|---:|---|
| Fork, stock build, `-ngl 62 -fa 1 -ctk q8_0 -ctv q8_0 -ub 128` | 8.9 | 73.4 s | `run_table27.sh`, run `table27_runs/20261207T0219Z` (8/8 texts identical to ours) |
| Fork with our Pascal PTQ1_0 mat-vec patch (K1) | 10.5-10.8 | | lab low-bit kernel work, 185/185 tests, identical text |
| This engine at that run | 16.9 | 44.9 s | same run |
| **This engine, current default (dynamic-shared mat-vec, 8 rows)** | **17.8** | **44.8 s** | `run_matvec27.sh` run `k6/out/20261207T0453Z` (17.15 -> 17.82, ids identical); TTFT from `run_gemm27` default rows |
| This engine + MTP (opt-in, context limited to 1536 tokens) | 22.3 | | `run_vec27.sh`; exact vs the reference |

Warm start: the engine is ready in 2-3 s, the HTTP server answers `/health` in 3.1-4.2 s (fork 8.4 s). Cold start
is bound by the laptop's 5400 rpm disk (~37 s). Source: `run_start27.sh`, run `k7/out/20261207T0611Z`.

## 3. Several conversations at once (9B)

Live autotune profile (`autotune.py --modes-only`), commit 2fce64c, run directory `night_runs/20261207T1551Z`.
Decode tok/s is the steady state while all agents generate. Full table with every layout and join time:
`engine/bonsai/INTEGRATION_RESULTS.md` section 3.

| agents x context | K/V layout | total tok/s | per agent | picked as |
|---|---|---:|---:|---|
| 1 x 90880 (largest that fits) | own memory | 57.0 | 57.0 | single (profile runs it at 65536) |
| 4 x 20480 | own memory each | 111.6 | 27.9 | |
| 8 x 8704 | own memory each | **177.8** | 22.2 | **interactive** (join of a 4K prompt 5.27 s, longest pause of running agents 0.19 s) |
| 16 x 16384 | shared pool of 32-token blocks | **221.1** | ~13.8 | **throughput** |

Fork comparison (`run_table.sh`, section 1b's run): `llama-server -np 4`, 4 conversations at once = 64.9 tok/s total,
16.3 each. The fork was not measured at 8 or 16 slots.

Why 16 agents is a batch mode, not an interactive one: when all 16 conversations grow at once, the shared pool
(52K tokens, ~3.3K per agent) runs out, and first-token time reaches p95 204 s. With 8 agents it stays at p95 37 s.
Source: `pool_pressure.py`, run `night_runs/20261207T0856Z`, `INTEGRATION_RESULTS.md` section 4.

## 4. Prompts and long context (9B)

| | ours | fork | source |
|---|---:|---:|---|
| TTFT, 256-token prompt (engine level) | 0.86 s | 1.58 s (stock llama.cpp, pp256) | `docs/lab-notes/prefill.md` |
| TTFT, ~232-token chat prompt (server, client side) | 0.87 s | 0.88 s | section 1b's run |
| Prompt rate at ~4K depth | 309 tok/s | 292.7 tok/s (pp512 at depth 4096) | `run_ppcompare.sh`, `INTEGRATION_RESULTS.md` section 7 |
| TTFT, ~30K-token prompt | 148.5 s | **131.6 s** (`-fa 1`) | section 1b's run; ours not re-measured since two prefill changes worth ~4% each |
| Largest validated context, one conversation | 65536 | | autotune end-to-end check (65472 tokens filled) |

Where the 30K time goes: TTFT(N) = 3.381 ms x N + 51.36 ns x N^2; attention is ~49% of a prompt pass at 30K depth
(`prefill_profile.py`).

**Summarising a 29K-token story** (Maria Edgeworth, "The Little Merchants"; `engine/bonsai/summ/run_summ.sh`,
lab commits 16c4cd6 and 9b468ce):

| | wall time | note |
|---|---:|---|
| Fork, one conversation | 139 s | |
| Fork + MTP | 140 s | |
| **This engine, one conversation** | **130 s** | |
| Fork `-np 8`, story split in 8 parts + a final merge | 136 s | 8-part prompt reading 95 s |
| This engine, 8 agents, same split | 136 s | 8-part prompt reading 117 s (slower, see negatives.md) |

Comprehension check on the same story (20 questions after the whole text): fork 18/20, this engine 18/20 with
per-64 prompt scales, 18/20 with per-32, the same questions right and wrong in all three.

## 5. Small model: Qwen3-0.6B Q8_0 (the first engine)

| | decode tok/s |
|---|---:|
| llama.cpp CUDA `llama-bench` tg128 (with or without flash attention) | 111.7 |
| **This engine (`engine/pascal/qwen3_pascal.c`)** | **183.4 (1.64x)** |

Teacher-forced over 20 positions against an fp32 NumPy reference: 19/20 argmaxes agree, the other is a 0.013-logit
near-tie. Weight upload 0.8 s. Source: lab notebook `engine/pascal/RESULTS.md`, 2026-12-05.

## 6. Kaggle Tesla T4 (Turing, 16 GB, driver 580 open module)

The engine with `engine/turing/nvt.h` in place of the Pascal driver layer and kernels rebuilt for sm_75. One T4
against llama.cpp b12021 on the same T4. Bundle v5 (lab commit 497b73f, 2026-12-07); tensor-core prefill from
bundle v6 (433f5cf). Source: `docs/lab-notes/kaggle-t4.md`; v6 raw logs are not published yet.

| | ours | llama.cpp | |
|---|---:|---:|---|
| Qwen3-0.6B Q8_0 decode | 277-278 | 163.3 | 1.70x |
| Bonsai-2-9B Q2_0 decode | 82.8 | 49.4 | 1.67x |
| Bonsai-2-9B + MTP (2 drafts, 32K draft vocab) | 146.3 | | 90-93% accepted |
| Bonsai-2-27B Q2_0 decode | 26.8 | 16.7 | 1.60x, 128/128 ids identical |
| Server generation | 108-131 | 48 | |
| TTFT 30K prompt, dp4a prefill (v5) | 112 s | 33 s | 3.4x slower |
| TTFT 30K prompt, int8 tensor-core prefill (v6, bit-identical to dp4a) | 93.9 s | 32.5 s | still 2.8x slower |

## 7. Load and memory

| | value | source |
|---|---|---|
| 9B weight upload | 2.3 s warm page cache, 26 s cold | `engine/bonsai/RESULTS.md` |
| 27B ready, warm | 2-3 s (upload 2.1-2.3 s) | `run_start27.sh` |
| 9B single conversation, fp16 K/V | 32K context default; 65K validated | autotune |
| 27B single conversation | ~5.9K context in the VRAM left over (no MTP) | `run_serve27.sh` |
