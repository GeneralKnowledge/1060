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
