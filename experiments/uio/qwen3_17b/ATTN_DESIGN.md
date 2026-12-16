# Query-tiled GQA attention for Qwen3 prefill (register items 4 + B) - DESIGN ONLY

Status: design, 2026-12-13 23:1xZ. Nothing built. Gate already met: attention = 27.1% of a 2000-token prefill layer
(14.95 of 55.21 ms, PFK0) and 40.8% with the PFK5 GEMM (bundle 3, cea4ea4).

## Redundant work removed (label: memory traffic)

Today `k_attn_b` runs one CTA per (query head, query token). Each CTA reads K and V of its KV head for every position
up to its own: for a 512-token pass at positions 744-1255, 16 heads x 512 queries x ~1000 positions x 1 KB = ~8.4 GB
logical per layer. Two kinds of repeat: (1) the 2 query heads of a GQA group read the same KV head; (2) the 512 query
tokens of the pass read the same prefix. Measured effective rate ~560 GB/s logical, ~3x the DRAM ceiling, so caches
already absorb part of it (effective reuse estimate, not DRAM bytes).

## Exactness contract (bit-identical to k_attn_b / k_attn per (head, query))

The per-query arithmetic stays exactly as now; only who loads K/V and when changes.
1. Score for position j: 32 lanes x float4 of q and k, `s = qx*kx + qy*ky + qz*kz + qw*kw`, `warp_sum`, `* scale`.
   Any warp may compute it: the expression and butterfly are per (query, j), not per CTA.
2. Max: thread t of a 128-thread group takes j = t, t+128, ... in order, `warp_max`, then max of the 4 warp values in
   the fixed order `fmaxf(fmaxf(r0, r1), fmaxf(r2, r3))`. Reproduced with one 128-thread group per (head, query).
3. Exp and sum: same strided pattern, `warp_sum`, then `r4 + r5 + r6 + r7`.
4. Output: thread t (dimension t) accumulates `acc += sc[j] * v[j][t]` for j = 0 .. n-1 in ascending order, then
   `acc / sum`. A tiled kernel keeps one accumulator per (head, query, t) and walks V tiles in ascending j: same chain.
PTX check after build: float-op sequence per (head, query) equal to k_attn_b's, as for every earlier exact kernel.

## Kernel shape (k_attn_qt, candidate)

- CTA = one KV head x 2 query heads (its GQA group) x Q query tokens (Q = 4 or 8), 128 threads x (2Q/4) groups or a
  loop over groups. Grid = KV heads x ceil(T / Q).
- Phase 1, scores: walk K in tiles of Bk = 32 positions, tile in shared memory (32 x 128 x 4 = 16 KB), every
  (head, query) pair computes its scores from the same tile: K read once per CTA instead of 2Q times.
- Scores need n floats per (head, query): 2Q x n x 4 B. At n = 2000, Q = 4: 64 KB > 48 KB shared, so scores go to
  a global scratch [T][H][n] (small next to K/V: 4 B vs 512 B per position per head) or Q = 2 for long n. Option chosen
  by the profile: scratch traffic ~ 2 x n x 4 B per (head, query) vs K/V 1 KB per position.
- Phase 2, max and sum per (head, query) exactly as steps 2-3 (scores re-read from shared or scratch).
- Phase 3, V: walk V tiles in ascending j (16 KB each), each thread holds 2Q accumulators (its dimension, every
  (head, query)), so V is read once per CTA instead of 2Q times.
- Causal edge: query i of the pass stops at its own position; tiles past it are skipped per query (the chain for
  that query simply ends, as in k_attn_b).

## Expected effect and how it is measured

- Logical K/V reads per layer drop by 2Q (8x at Q = 4): ~8.4 GB -> ~1.05 GB at 2000 tokens.
- Measurement: per-op profile (QWEN3_PROF=1, part P) attention ms at 512 / 2000, same workloads as bundle 3; prefill
  tok/s at 512 / 2000 interleaved vs k_attn_b; hashes 512x32 PF128 = 258065d93d5f75b8 and 2000-token PF hash = PF0.
- Ceiling: if attention fell to the GEMM-only time, 2000-token prefill PFK0 would go from ~330 to ~450 tok/s (the
  27% share removed); realistic target half of that. With PFK5 the share is 41%, so the relative gain is larger.

## Not in this design

- Online softmax / FlashAttention single pass: changes the reduction order -> separate numerical operating point.
- FP16 K/V: separate numerical operating point (halves 229 KB/position).
- Decode attention (k_attn): GQA dedupe only (2 heads per CTA), small at short context; measured separately after
  the audit's decode profile reports.

## Build (2026-12-13 23:3xZ, after Reuben's 23:07Z review): Q = 1 / 2 / 4 / 8 as one exact family

- `k_attn_qt{Q}_s` (scores in shared memory, used when 2Q x max_ctx floats + the 16 KB tile fit in 48 KB) and
  `k_attn_qt{Q}_g` (global scratch [T][H][max_ctx]); QWEN3_ATTQ=Q, QWEN3_ATTQS=g forces scratch. Q=0 = k_attn_b.
- K and V tiles are fp32 copied to shared memory unchanged (no conversion or rounding before the arithmetic).
- Registers (no spills): Q1 59/72, Q2 68/75, Q4 96/96, Q8 127/158 (s/g); 128 threads per CTA.
- Build gate `check_attn_ptx.py` (PASS): float opcode set = k_attn_b's (same rounding/ftz, no new contraction), every
  exp = sub -> mul log2(e) -> ex2.approx, score chains mul -> fma -> fma -> fma. Then the hash tests decide.
- CPU emulation of the tiling/causal indexing (T = 37 not a multiple of Q, pos 5): max error 1.3e-15 vs reference.
- Profile now reports, per pass: attention ms, logical K/V references per layer, logical GB/s, score scratch bytes.
- Laptop: run_prefill.sh part A (~30 min): PTX gate, hashes Q 1/2/4/8 (+2g, 4g) = baseline at 512 and = k_attn_b at
  2000, profile Q 0-8 at 512 / 2000, speed PFK 0 and 5 x Q 0-8, 2 rounds. Production Q chosen only from those numbers.
