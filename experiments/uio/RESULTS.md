# UIO results

## Bundle 1 (laptop, cde260f, 2026-12-13 14:14–16:02Z, rc 0)

Logs on the laptop: `~/uio-runs/spf-20261213T1414Z/`, `~/uio-runs/stage0-20261213T1440Z/`. Evidence level: laptop measurement, one session, arms interleaved per workload.

### Shared prefill (Bonsai-9B Q2_0, 16 agents × 4K, paged, AGEMM 1 16, 64 tokens each)

**Exactness: 256/256 agent runs exact vs solo, 0 near-tie, 0 genuine** (every arm, every workload, with and without STA).

| Workload | B independent wall | C FOLLOW + server hint (today's default) | D shared prefill | D vs C | Followers / prompt tokens not recomputed |
|---|---|---|---|---|---|
| W1 flat (system + shared doc + question) | 145.5 s (TTFT p95 133.3 s) | 103.0 s (99.0 s) | **16.4 s (10.6 s)** | 6.3x | 15 / 33,600 |
| W2 nested (4 groups × 4) | 147.4 s | 104.5 s | **36.2 s** | 2.9x | 12 / 26,880 |
| W3 half the agents arrive late | 145.6 s | 103.0 s | **16.7 s** | 6.2x | 7 / 15,680 (late arrivals start from the saved entry instead) |
| W4 no overlap | 8.2 s | 8.3 s | 8.3 s | 1.0x (no overhead) | 0 |

With STA on (second engine): W1 D 15.3 s, W2 D 36.2 s, so no measurable difference at these ~2.3K-token contexts. That is expected: STA's measured gain starts at 1.1–1.8x at 8K and needs long shared contexts in decode.

### Stage 0: Qwen3-1.7B on stock llama.cpp (CUDA, all layers on the GPU)

| Weights | fa | pp512 tok/s | tg128 tok/s | VRAM peak |
|---|---|---|---|---|
| BF16 (bit-identical to official) | 0 | 862.3 | 37.0 | 3787 MiB |
| BF16 | 1 | 862.1 | **38.2** | 3783 MiB |
| F16 (lossy: 226,844 weights changed) | 0 | 859.6 | 36.5 | – |
| F16 | 1 | 856.5 | 37.7 | – |

Context, BF16 fa1: pp2048 787.3 (tg32 at depth 2048: 35.8), pp4096 708.0 (34.1), pp8192 587.2 (30.8). 8K fits.

BF16 runs on Pascal and is no slower than F16, so **the reference is BF16**. tg128 38.2 tok/s × ~3.44 GB per token ≈ 131 GB/s ≈ 68% of the 192 GB/s peak: that gap is the room for our stage 1 and FP16-R.

Gaps in this run: `llama-batched-bench` is not in the laptop build (the 1/4/8-sequence and shared-prompt `-pps` baseline is missing), and section 5 (greedy text BF16 vs F16) printed nothing.

## Qwen3-1.7B stage 1: plain BF16 in our engine (626c058, laptop 17:33Z, RESULT PASS)

Single agent, unmodified BF16 weights (widened to fp32 in registers), fp32 K/V, ctx 2048. Out `~/uio-runs/stage1-20261213T1733Z`.

| Config | Launches/token | Decode tok/s (p0/p1/p2) | µs/token | Weight GB/s | vs fp32 reference |
|---|---|---|---|---|---|
| plain (QWEN3_FUSE=0) | 340 | 45.87 / 45.84 / 45.86 | 21,799 | 157.8 | 3/3 exact (75 + 128 + 128 tokens) |
| fused q\|k\|v, gate\|up (QWEN3_FUSE=1) | 256 | 46.72 / 46.69 / 46.72 | 21,403 | 160.8 | 3/3 exact; ids = plain |

- Exact 331 / near-tie 0 / genuine 0 tokens against the fp32 numpy reference (smallest reference top-2 gaps 0.49, 0.40, 0.25).
- Logits hash over 64 positions of prompt 0: plain = fused = `83d1a8c2ee4240b0` (bit-identical).
- Stage 0 (stock llama.cpp, same BF16 file): tg128 37.0 (fa0) / 38.2 (fa1). Ours is 1.20-1.26x faster at decode.
- 3.441 GB of weights per token; ceiling at ~192 GB/s ≈ 56 tok/s, so we run at ~82% of peak bandwidth.
- Weak spots: the prompt is processed token by token (~38 tok/s, vs llama.cpp pp512 862), and the weight upload takes 48 s.

## Bundle 2 (368ff2e, laptop 20:10-20:52Z): batched BF16 prefill + shared-prefill ladder

### Track B: Qwen3-1.7B batched prefill (`QWEN3_PF`), `~/uio-runs/prefill-20261213T2010Z`

**Identity.**
- 3 reference prompts × 128 tokens at PF 0 / 16 / 64: ids are equal in every case, and all 331 tokens match the fp32 reference exactly.
- Logits hashes over every generated position:

| Prompt | Hash | Result |
|---|---|---|
| p0 × 64 | `83d1a8c2ee4240b0` | PF 0 = 16 = 64 (also = stage 1) |
| 512-token × 32 | `258065d93d5f75b8` | PF 0 = PF 128 |
| 2000-token × 16 | `1a38e623bae139eb` (PF 0) | PF 256 returned no hash |

- The missing PF 256 hash was a harness bug, not a numerical one. In hash mode the batched passes waited through `run_now`, which allows 5 s, and the 2000-token prefill takes about 6 s. This is fixed: hash mode now waits up to 900 s. The hash check gets rerun in the next bundle.
- At 2000 tokens, the speed part's ids at PF 64 / 128 / 256 / 512 equal PF 0's.

**Speed.** Prompt tok/s includes the last token's per-token pass. Decode is 64 tokens at that depth.

| Prompt | Token by token | PF 64 | PF 128 | PF 256 | PF 512 | llama.cpp (fa 1) | Decode, ours | Decode, llama.cpp |
|---|---|---|---|---|---|---|---|---|
| 512 | 46.0 | **408.4** | 408.0 | 400.7 | 392.5 | 870.7 (pp512) | 44.7 | tg128 38.3 (depth 0) |
| 2000 | 42.9 | 323.5 | 326.5 | **327.6** | 327.2 | 781.5 (pp2000) | 39.1 | 35.8 (depth 2048, stage 0) |

- Batched prefill is 8.9× faster than token by token at 512 tokens and 7.6× at 2000, but it is still only 0.47× / 0.42× llama.cpp.
- Chunk size barely matters, because each GEMM block covers 16 tokens whatever the chunk. 512 tokens take 1.25 s, which is about 1.4 TFLOP/s for 1.76 TFLOP of projections. Weight rereads are about 88 GB/s, so the kernel is not bandwidth-bound. The likely limit is shared-memory loads per FMA (16 rows × 16 tokens per block). The next lever is a larger register tile, keeping the same order.
- Decode stays ahead of llama.cpp at depth (39.1 vs 35.8 near 2K).

**Upload** (PF 64, prompt 0):

| | File read / page-in | Host → GPU copy |
|---|---|---|
| Cold (pages evicted) | 45.6 s (75 MB/s, HDD) | 3.1 s (1.1 GB/s) |
| Warm (×2) | 0.2 s | 0.8 s (4.5 GB/s) |

- The 48 s cold start is the HDD. Warm, the whole load takes about 1 s. The laptop has 7.8 GB RAM, and the 3.4 GB file stays in the page cache between runs.

**llama.cpp, llama-batched-bench** (512 prompt + 128 generated, fa 1), aggregate tok/s:

| Sequences | Private prompts: PP / TG / total | Shared prompt (`-pps`): PP / TG / total |
|---|---|---|
| 1 | 848 / 37.5 / 159 | 842 / 37.5 / 159 |
| 4 | 879 / 64.8 / 250 | 854 / 64.1 / 119 |
| 8 | 875 / 63.4 / 246 | 852 / 63.2 / 91 |

- llama.cpp's multi-sequence decode saturates at about 64 tok/s from 4 sequences up.
- With `-pps` the "total" column falls. This is batched-bench's accounting (the shared prompt counted once, time including it), so S_TG is the comparable figure.

**Settings parity.** llama-bench tg128 runs at depth 0 with f16 K/V. Ours runs at depth 23-29 with fp32 K/V. At this depth the K/V bytes are negligible next to the 3.44 GB of weights per token, so the decode comparison holds. The 2K comparison mixes ours at 2000 + 64 with stage 0's tg32 at depth 2048, which is close but not identical.

### Track A: shared prefill ladder (Bonsai-9B, 4K, 64 tokens), `~/uio-runs/ladder-20261213T2029Z`

Exact vs solo in every arm: 186/186 agent runs, 0 near-tie, 0 genuine.

| Agents | Workload | B independent wall s | C follow (old default) | D shared prefill | D vs C | took / saved prompt tokens / late |
|---|---|---|---|---|---|---|
| 1 | W1 | 10.7 | 10.8 | 10.8 | 1.0× | – |
| 2 | W1 | 19.9 | 17.5 | 11.0 | 1.59× | 1 / 2,240 / 0 |
| 4 | W1 | 38.6 | 30.2 | 11.6 | 2.60× | 3 / 6,720 / 0 |
| 8 | W1 | 74.4 | 54.6 | 13.1 | 4.17× | 7 / 15,680 / 0 |
| 16 | W5 staggered | 146.7 | 104.4 | 23.9 | 4.37× | 14 / 20,608 / 1 |
| 16 | W6 staggered nested | 148.5 | 106.3 | 42.5 | 2.50× | 11 / 16,192 / 1 |

- **No-overlap guard (W4)** at 1 / 2 / 4 / 8 agents: D/C wall 0.999 / 1.000 / 0.998 / 1.000, TTFT p95 1.001 / 1.001 / 1.000 / 0.999. No measurable overhead.
- "Saved" counts prompt tokens not recomputed. It is not bytes or GPU time.
- Bundle 1's 16-agent W1 figure (6.3×) still stands. The ladder shows the gain grows with the agent count and is neutral at 1.

## Bundle 3: prefill schedules, per-op profile, SIMT operating point, reuse toggles (laptop 22:24-22:36Z, cea4ea4)

Log: `~/uio-runs/prefill-20261213T2224Z/`. RESULT: FAIL (1) = gufuse prefill, see below.

- **T, exact GEMM schedules** (best of 2): 512 tok PFK0 411.2 tok/s, PFK1 0.983x, PFK2 0.888x, PFK3 0.871x, PFK4 **1.053x**;
  2000 tok PFK0 329.8, PFK4 **1.028x**. PFK 1-4 hashes = PF0 (258065d93d5f75b8). 2000-token PF0 vs PF256 hash rerun: equal.
- **P, per-op profile, layer 0** (ms per layer, PFK0): 512 tokens: qkv 6.59, attention 5.62, o 3.96, gate+up 19.87, down 9.06,
  total 45.65 (GEMMs ~86%, ~1.1-1.4 TFLOP/s). 2000 tokens (pass of 512 at positions 744-1255): attention **14.95 ms = 27.1%**
  of 55.21. With PFK5 attention is 40.8% of the layer. Small ops: rmsnorm ~0.09, rope+kv ~0.14, swiglu ~0.23 ms.
  Attention logical K/V at 2000: 16 heads x 512 queries x ~1000 positions x 1 KB = ~8.4 GB per layer in 14.95 ms = ~560 GB/s
  logical, about 3x the DRAM ceiling: an *effective reuse estimate* (L1/L2 serve most re-reads), not DRAM bytes.
- **Q, PFK5 SIMT (non-exact operating point)**: vs fp32 reference p0/p1/p2 and 512x32 / 2000x32 all exact, ids = exact path;
  speed 512: 653 vs 392 tok/s (1.67x), 2000: 487 vs 327 (1.49x).
- **R, reuse toggles**: rope1/rope2 hashes = baseline (decode and prefill); no measurable speed change (decode 46.71/46.69/46.70,
  pf512 392.1/392.3/392.1, pf2000 327.3/327.4/327.4). gufuse decode hash = baseline; **gufuse prefill did not run**: k_gemm_gu_bf16
  spills 5 LDL/STL at 128 registers, which the driver path refuses (my f791795 check looked only at PTX .local, not SASS
  spills). Fixed: k_gemm_gu8_bf16 (8 tokens per block, 120 regs, no spills, same per (row, token) order); rerun part R.

Decision-rule reading (audit doc): prefill attention > 25% of a 2000-token pass -> item 4 (query-tiled GQA) is justified for
long prompts; at 512 it is 12%, so short-prompt prefill stays GEMM-bound.

## Query-tiled GQA prefill attention, Q sweep (laptop 2026-12-14 01:20Z, 20a6a89 + 6608d16; prefill-20261214T0120Z)

Exact: every Q hash = baseline (512x32 PF128 258065d93d5f75b8, incl. forced global scratch Q2g/Q4g) and = k_attn_b at
2000x16 PF256 (1a38e623bae139eb). PTX op-form gate PASS. gufuse prefill rerun (part R): PASS.

| Layer-0 attention ms | Q0 (k_attn_b) | Q1 | Q2 | Q4 | Q8 |
|---|---|---|---|---|---|
| 512 tokens | 5.53 | 14.87 | 5.89 | **5.38** | 6.40 |
| 2000 tokens (pass at 744-1255) | **15.01** | 29.90 | 21.18 | 19.92 | 22.19 |

Prefill tok/s vs Q0: PFK0 512 Q4 1.004x, 2000 Q4 0.916x (best Q); PFK5 512 Q4 1.015x, 2000 Q4 0.885x.

Reading: the explicit reuse buys nothing at 512 and loses 8-29% at 2000. k_attn_b's 2000-token attention already runs at
~560 GB/s logical, which is the measured L2 ceiling (656-700 GB/s, audit B2): the repeated K/V reads are served by L2,
so removing them explicitly saves little, while the tiled kernel pays for fewer CTAs (KV x T/Q instead of H x T),
per-pair softmax phases run one after another with block barriers, lower occupancy (59-158 regs), and at 2000 tokens
(ctx 4096) global score scratch. Q1 (head pairing only) is 2-2.7x slower: the structure costs more than the reuse.
Not a production path as built. A version worth trying would run all pairs' softmax phases concurrently (one 128-thread
group per pair) and keep scores in shared memory by tiling positions (needs a two-pass max: changes nothing in order only
if the max/sum combine stays k_attn_b's) - not started.

## Weight reuse track, item A: Qwen3 multi-sequence lockstep decode (laptop 2026-12-14 10:17Z, ms-20261214T1017Z, PASS)

Exactness: every sequence's logits hash (n_gen+1 positions) and ids = its solo run, for N 1/2/4/8 and every R built.
Workload: the 3 reference prompts cycled, 128 generated tokens per sequence, ctx 512, 2 rounds (agree within 0.2%).

| N | R | ms/step | tok/s per sequence | aggregate tok/s | vs solo (46.72) | weight GB/s |
|---|---|---|---|---|---|---|
| 1 | 1-4 | 21.3-21.4 | 46.7-47.0 | 46.7-47.0 | 1.00-1.01x | 160 |
| 2 | 4 | 21.44 | 46.64 | 93.28 | 2.00x | 160 |
| 4 | 1 | 33.14 | 30.17 | 120.69 | 2.58x | 104 |
| 4 | 4 | 22.59 | 44.27 | **177.08** | **3.79x** | 152 |
| 8 | 1 | 60.42 | 16.55 | 132.39 | 2.83x | 57 |
| 8 | 2 | 37.84 | 26.43 | **211.41** | **4.52x** | 91 |

- One weight read now serves N tokens: at N=4 R=4 a step costs 1.06x a solo token for 4 tokens.
- R (rows per warp) matters from N=4: with R=1 each warp re-loads every sequence's activations per row; R=4 reuses
  them across 4 rows. N=8 R=4 is not built (register pressure); N=8 is limited by activation loads, not weights.
- Reference only (different engine and setup, not a like-for-like comparison): llama.cpp batched-bench TG at 1/4/8
  sequences = 37.5 / 64.8 / 63.4 (bundle 2).
- Scope: lockstep decode, short context (ctx 512). Attention and per-sequence work grow with context; not measured here.
