# GPU performance audit of the PR 21 engine (bonsai_pascal), 2026-12-05

Laptop GTX 1060 Max-Q 6 GB, driver 550.163.01, Dell 130 W charger. During the runs the GPU ran at
1670 MHz SM / 4006 MHz memory on PCIe 3.0 x8, so the memory clock was at full speed, not the P2
downclock. Raw data: `results/stage1/20261205T1506*` (profiles, variants, prefill) and
`results/m0/20261205T150731Z` (PCIe). Tools: `experiments/llmasm/bonsai/prof.h` (BONSAI_PROFILE,
BONSAI_PB_VARIANT) and `stage1/run_audit.sh`.

**How to read the numbers (corrections after review, 2026-12-05 evening):**

- The A/B tables below report the **best of in-process runs 2-3** of a single process per config,
  measured one config after another. That is an optimistic pick, not a median. They are being
  re-measured with `stage1/run_ab.sh` (configs interleaved over 5 rounds, medians and paired
  differences); until then treat the percentages as indicative.
- Per-kernel times come from an instrumented token: every launch is followed by a 16-byte semaphore
  release with a GPU timestamp. That raises the per-launch floor from 1.38 to 1.95 us (+0.57 us x 324
  launches = ~0.18 ms, about 1% of a token), and this overhead sits inside the kernel times shown.
  Totals are checked against an uninstrumented token (17.57 ms plain vs 17.32 ms summed kernels).
- 27B statements below are **projections** from tensor sizes (`vram_budget.py`) and kernel bandwidth,
  not a run on the card.

## Where one decode token goes (Bonsai-2-9B Q2_0, 17.57 ms = 56.9 tok/s)

| Bucket | ms/token | Share | Notes |
|---|---:|---:|---|
| Layer mat-vecs (`k_q2_r4` 64x, `k_q2_add` 64x) | 12.40 | 71% | 163 and 144 GB/s |
| Output head + argmax (`k_q2_argmax`) | 1.67 | 10% | 172 GB/s, already near the ~182 GB/s peak |
| `k_prep` (Hadamard + RMSNorm + quantize), 129x | 2.06 | 12% | 16 us each; **1 CTA when n = 4096**, so one SM of ten |
| `k_delta` (DeltaNet), 24x | 0.94 | 5% | 39 us each; fp32 state 2 MB/layer read and written, ~100 GB/s, 32 CTAs |
| conv, attention, RoPE, embed, finalize | 0.27 | 2% | |
| Launch floor (included above) | 0.45 | 3% | 1.38 us per launch x 324 |
| Host/submit | ~0 | | all tokens are queued up front; 0.25 ms only when the host waits per token |

The roofline (every weight read once at ~182 GB/s) is 12.25 ms (82 tok/s). The engine is at 70% of
it. Bonsai-2-4B (12.53 ms, 79.8 tok/s) is at 52%: its mat-vecs reach only 121-127 GB/s, and prep
takes 14%.

## Synchronisation (the review's WAIT_FOR_IDLE question)

64 tokens, 3 in-process repeats, compared with the unpatched run's token ids:

| Variant | Decode tok/s | Same ids? |
|---|---:|---|
| Baseline | 58.40 | yes |
| No WAIT_FOR_IDLE after any launch | 58.34 (-0.1%) | yes |
| No constant-cache invalidate | 58.81 (+0.7%) | yes |
| No WAIT_FOR_IDLE + no constant invalidate | 58.79 (+0.7%) | yes |
| No data-cache invalidate | 58.35 | **no** (stale L1 reads) |
| No WAIT_FOR_IDLE after `k_prep` only | 65.30 (+11.8%) | **no** (a race: the mat-vec starts before prep has finished) |

**Conclusion:** WAIT_FOR_IDLE costs nothing measurable. Almost every launch depends on the one
before, and the hardware already serialises them. The +11.8% variant is wrong output, not a
speed-up. The whole launch floor is 3% of the token, so cheaper barriers or a persistent kernel
would buy at most ~0.4 ms. The constant-cache invalidate is safe to drop, because the QMDs are
static (+0.7%). The data-cache invalidate must stay.

## Prefill / time to first token

| | 5-token prompt | 256-token prompt |
|---|---:|---:|
| Engine (token by token) | 58.4 tok/s | 58.0 tok/s → **4.41 s** |
| llama.cpp CUDA (batched) | 77.4 tok/s | 163.7 tok/s → **1.56 s** |

Prefill is the engine's weakest point: decode is 1.9x faster than llama.cpp, but time to first token
on a long prompt is 2.8x slower.

## Transfers and load

- PCIe 3.0 x8: 6.4-6.5 GB/s host→GPU for both pageable and pinned memory, 6.7 GB/s back, 11.6 GB/s
  both ways at once. On-card copy: 148 GB/s.
- Weight upload, warm page cache: 1.6 s for 2.55 GB. A cold load is bound by the disk: the 1 TB
  drive is a **Toshiba MQ04ABF100 5400 rpm SATA HDD** (86 MB/s sequential, ~77 random 64 KiB reads
  per second). The 4B took 26.8 s cold, and the 27B takes about 116 s. Async staging cannot fix
  that. The machine has an M.2 NVMe slot (Dell ships some G3 3779s with a 128 GB NVMe drive there);
  `lsblk` shows no NVMe drive, so the slot looks empty.
- 27B decision input: a layer of the 27B PTQ1_0 (~85 MB) takes ~13 ms over PCIe, against ~9 ms
  computed on the CPU in llama.cpp. So for one-token decode, a layer that lives in RAM is better
  computed by the CPU than shipped to the GPU. Prefill and verify are different: there the weights
  are reused across many tokens.

## Ranked optimisations

Gains are estimates from the profile. Each change is accepted only if the 64 greedy ids stay
identical to baseline in all 3 repeats, `CHECK=1 run_bonsai.sh` passes (per-layer error < 1%), and
the gain holds over 3 interleaved runs.

| # | Change | Bottleneck it removes | Expected | Measure / accept |
|---|---|---|---|---|
| 1 | **Batched prefill**: run the prompt through the multi-column Q2_0 mat-vec (1-4 columns, already written for MTP), then a real dp4a GEMM tile (16-64 tokens) | Prompt read token by token: every weight is re-read per prompt token | 256-token TTFT 4.4 s → ~1.5 s with 4 columns, < 1 s with a GEMM | `run_audit.sh` step 3; accept when pp256 ≥ llama.cpp's 164 tok/s and the prompt's last-token argmax and the following 64 ids are identical to the token-by-token path |
| 2 | **Fix `k_prep` parallelism**: fold RMSNorm + Hadamard + quantize into the mat-vec prologue (each CTA transforms x in shared memory), or split prep over all SMs | 129 launches x 16 us on 1-3 CTAs (one SM of ten) | -1.5 to -2.0 ms → ~63-65 tok/s (9B), more on the 4B | profile: `k_prep` share from 12% to < 2%; per-layer check |
| 3 | **`k_q2_add` to the `k_q2_r4` speed** (split-K or more rows per CTA for the narrow down/out projections) | 144 vs 163 GB/s | -0.4 ms | profile GB/s ≥ 160 |
| 4 | **4B mat-vec occupancy** (rows per CTA / CTAs per SM for K = 2560) | 121-127 GB/s on the smaller shapes | 4B 80 → ~95-100 tok/s | profile GB/s ≥ 150 |
| 5 | **`k_delta`**: more CTAs per head (32 CTAs today); optionally fp16 state | ~100 GB/s on 2 MB/layer of state traffic | -0.3 to -0.5 ms | profile; fp16 state needs a quality check (teacher-forced agreement over 256 tokens) |
| 6 | Drop INVALIDATE_SHADER_CONSTANT_CACHE for static token QMDs (keep it for scratch launches that rewrite a slot) | redundant cache flush | +0.7% | measured: ids identical |
| 7 | MTP speculative decode (llm.asm thread) | one weight pass per token | 1.5-2x on decode | after 1-3; acceptance = identical output to greedy |
| 8 | Async double-buffered upload | 1.6 s warm load | ~0.5 s warm; cold unchanged (disk-bound) | low priority |
| - | Not worth doing now: removing WAIT_FOR_IDLE, a persistent kernel, CPU-side work in the 9B token loop | measured ≤ 3% | | |

Doing 2, 3, 5 and 6 together should bring the 9B from 17.6 to about 15 ms (~67 tok/s) before MTP.
That is about 82% of the roofline.

## The 27B on this engine

`stage1/vram_budget.py` on the 27B PTQ1_0 file (64 layers, 16 attention, 48 DeltaNet; layers
5130 MiB, output head 265 MiB, embedding 265 MiB, recurrent state 150 MiB):

- As the engine allocates today (each matrix rounded up to 2 MiB, up to 762 MiB wasted), it does not
  fit.
- With packed allocations and the **token embedding kept in host RAM** (the CPU sends one row per
  token, ~10 KB), it fits at 1024 context (+249 MiB free) and 2048 context (+121 MiB) with fp32 KV.
  With fp16 KV, 4096 context should fit too. The idle GPU shows 2 MiB used of 6144, but the 200 MiB
  driver reserve in the estimate is still a guess.
- So the 27B **should** be able to be fully GPU-resident with no CPU layers (projected; the real
  allocation has not been tried on the card yet). Needed: PTQ1_0 mat-vec kernels for
  the engine (the low-bit thread's standalone ones reach 117-131 GB/s), packed allocation, the
  embedding in RAM, and fp16 KV. At ~125 GB/s for 5.66 GB (layers + head) that is ~45 ms of mat-vec plus ~5 ms of
  small kernels: **a projected ~20 tok/s, against 8.3 today** (an estimate from kernel bandwidth, not a measurement).
- Status: the engine's PTQ1_0 mat-vec (`bonsai/ptq1_kernels.cuh`) is written and passes its unit
  test on all 27B tensor shapes at 90-105 GB/s (k_ptq1_r4; output head 105 GB/s). The full 27B run is
  parked until the prefill GEMM, `k_q2_add` and fused-prep work are done.

## Follow-up, same day: first fixes measured (results/stage1/20261205T190*)

64 greedy tokens x 3 in-process repeats, decode tok/s = best of runs 2-3 of one process per config (optimistic; interleaved medians from `run_ab.sh` replace these when they are in), token ids compared with the unmodified engine:

| Config | tok/s | vs base | Same ids |
|---|---:|---:|---|
| Base | 58.51 | | yes |
| `k_prep2`, G = 4 / 8 / 16 CTAs per chunk | 60.37 / **60.53** / 59.79 | +3.2 / **+3.5** / +2.2% | yes |
| `k_q2_add_r2` / `_r1` (fewer rows per warp) | 55.17 / 50.92 | -5.7 / -13.0% | yes |
| No constant-cache invalidate | 58.89 | +0.6% | yes |
| **`k_prep2` G=8 + no constant invalidate** | **61.42** | **+5.0%** | yes |

- The per-layer fp32 check passes with the combination (worst layer 0.83%, tolerance 1%). That is
  close to the limit, so `run_ab.sh CHECK=1` now prints the per-layer error of the baseline and the
  new defaults side by side against the same fp32 reference, to show whether the 0.83% comes from
  the change or from int8 activation rounding that the baseline has too.
- Both are now the defaults. `BONSAI_PREP2=0` and `BONSAI_PB_VARIANT=` (set, empty) restore the originals.
- Prep fell from 2.06 to 1.36 ms per token (10.6 us per launch). That is less than estimated, and it
  is still 8% of the token. The rest is per-launch latency (global loads, two syncs, quantize), so
  the next step is folding it into the mat-vec or the previous kernel.
- Fewer rows per warp made `k_q2_add` slower, so tail effects were not the cause. Its 143 GB/s
  stays an open item (likely the short K = 4096 rows of the attention/DeltaNet output projection).

Batched prefill on llm.asm's T-column path (256-token prompt, argmax identical to T = 1 at all 256
positions):

| T (tokens per pass) | ms per pass | tok/s | 256-token TTFT |
|---|---:|---:|---:|
| 1 | 18.4 | 54.3 | 4.71 s |
| 2 | 20.6 | 97.1 | 2.64 s |
| 4 | 36.1 | 110.9 | 2.31 s |
| llama.cpp CUDA pp256 | | 163.7 | 1.56 s |

From T = 2 to T = 4 the pass time almost doubles. So at T = 4 the per-column work (DeltaNet, prep,
attention, 4-column mat-vec compute) dominates, not the weight read. Beating llama.cpp needs a
real tiled dp4a GEMM for prefill, plus column-parallel DeltaNet/prep kernels (`k_prep_cols` has the
same 1-CTA problem that `k_prep2` fixed).

## Host memory and storage (results/m0/20261205T191232Z)

- RAM read bandwidth: 32.2 GB/s with 4 threads, 22.7 with 1. That is above anything one
  DDR4-2666 channel can deliver (21.3 theoretical), so **the RAM is already dual channel**. A
  2 x 16 GB upgrade adds capacity, not bandwidth.
- AVX2 int8 throughput: 1090 GOPS on all threads, 4.8x what RAM can feed with Q2_0 weights. It drops
  6.9% over 60 s of sustained all-core load. **The CPU package reached 99 °C** (97 °C at the end;
  cores 93-99 °C) and the average clock fell from 2435 to 2051 MHz (-16%): it is thermally
  throttling at its 100 °C limit. (An earlier version of this file said 88 °C; that was a
  transcription error, the committed `hardware_profile.json` of the same run says 99.) The GPU was
  idle in that run. So sustained CPU-heavy model work is out on this laptop until the cooling is
  looked at; CPU work in the pipeline stays light (staging, sampling, scheduling), and CPU-heavy
  checks (the NumPy reference) run capped at 2 threads.
- llama.cpp's CPU layers of the 27B run at about 10 GB/s effective, a third of the RAM bandwidth.

### Upgrade recommendation (evidence above)

1. **An NVMe SSD in the M.2 slot first.** The models live on a 5400 rpm HDD (86 MB/s): a cold 27B
   load takes about 2 minutes, and anything that pages model data stalls. On the GPU-first path, disk
   is the only tier that is badly slow. Even a PCIe 3.0 x4 drive is 20-40x faster.
2. **2 x 16 GB RAM: not needed for the current plan.** The bandwidth is already dual channel, and
   the 27B can be fully GPU-resident on this engine. It becomes worth buying if you want MoE models
   (Strata, Maya and the expert-cache systems all assume 24-32 GB or more), several models kept warm
   in page cache at once, or long contexts with KV in host RAM.
