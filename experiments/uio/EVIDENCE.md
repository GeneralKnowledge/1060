# UIO evidence records

*2026-12-13. Each record is one laptop session: GTX 1060 Max-Q 6 GB, driver 550, no-CUDA engine. Full numbers are in RESULTS.md. The records are kept separate on purpose: the models, workloads and phases differ, so there is no combined speedup figure.*

## Summary: three separate results

| Result | What is reused | Best measured | Where it holds | Exactness |
|---|---|---|---|---|
| **Shared prefill** (Bonsai-9B, agent mode) | Prompt computation (prompt tokens not recomputed) | 6.3× lower wall time vs FOLLOW (16 agents, W1 flat, 2.3K prompts). Ladder W1: 1.6× / 2.6× / 4.2× at 2 / 4 / 8 agents. At 16 agents: staggered 4.4×, staggered nested 2.5× | Overlapping prompts. No measurable cost without overlap (D/C 0.998-1.000) | 442/442 agent runs exact vs solo (256 + 186) |
| **Shared-tile attention** (Bonsai-9B; exact-data-reuse paper thread) | Shared-context K/V reads during decode | 3.75× aggregate decode at 16 agents, 64K shared context | Long shared contexts (1.8× at 8K, 3.7× at 64K). No gain at 2.3K | Bit-identical ids and state vs solo (paper sec 5c) |
| **Qwen3-1.7B BF16 path** (single agent) | Nothing yet; this is a full-weight baseline | Decode 45.9 tok/s vs llama.cpp 38.2 (1.20×); 39.1 vs 35.8 near 2K. Prefill 408 / 328 tok/s vs 871 / 782 (0.47× / 0.42×) | Unmodified official weights | 331/331 exact vs fp32; batched prefill = token by token (one hash check pending) |

How the three combine is open. The four-arm test in bundle 3 measures it.

## Record 1: UIO bundle 1 (cde260f, 2026-12-13 14:14-16:02Z)

- **Shared prefill.** Bonsai-9B Q2_0, 16 agents, 4K ctx, 64 tokens, paged K/V, `AGEMM 1 16`. Four workloads (W1 flat, W2 nested, W3 half late, W4 no overlap) × arms B independent / C FOLLOW / D shared prefill. C and D were also run with STA.
  - 256/256 agent runs exact vs solo.
  - D vs C wall time: W1 103.0 → 16.4 s (6.3×), W2 104.5 → 36.2 (2.9×), W3 103.0 → 16.7 (6.2×), W4 8.3 → 8.3 (1.0×).
  - STA made no measurable difference at 2.3K prompts.
- **Qwen3-1.7B stage 0.** Stock llama.cpp, BF16 file, which is checked bit for bit against the official weights.
  - pp512 862, tg128 38.2 (fa 1), 3.78 GB.
  - F16 is lossy (226,844 weights change) and no faster.
- **Limits.** One session, one agent count, short prompts. "Saved" counts prompt tokens, not bytes or GPU time. llama-batched-bench was missing.

## Record 2: Qwen3-1.7B stage 1 (626c058, 17:33Z)

- Plain BF16 single-agent path, fp32 K/V.
- 45.87 tok/s (157.8 GB/s, about 82% of nominal). With fused launches, 46.72 tok/s (+1.9%, 340 → 256 launches).
- 331/331 tokens exact vs an fp32 numpy reference. Fused logits hash = plain logits hash.
- **Limits.** Prompts were processed token by token (about 38 tok/s). Settings parity with llama-bench: our depth is 23-29 with fp32 K/V, against depth 0 with f16 K/V. At this depth the K/V bytes are negligible next to 3.44 GB of weights per token.

## Record 3: UIO bundle 2 (368ff2e, 20:10-20:52Z)

- **Batched prefill.**
  - Ids equal token by token at 23, 512 and 2000 tokens.
  - Logits hashes are equal at 23 and 512 tokens. The 2000-token hash failed through a harness timeout (fixed in 89f0f4a, rerun queued).
  - 408 tok/s at 512 tokens and 328 at 2000.
  - Upload: 45.6 s of HDD reads plus 3.1 s of copy when cold; about 1 s when warm.
- **llama.cpp batched.** Decode in total tok/s, 512 prompt + 128 generated: 37.5 / 64.8 / 63.4 at 1 / 4 / 8 sequences. These are not yet compared with our multi-agent path at matched settings.
- **Shared prefill ladder.**
  - 186/186 exact vs solo.
  - D vs C: 1.0× / 1.59× / 2.60× / 4.17× at 1 / 2 / 4 / 8 agents (W1). At 16 agents: 4.37× (W5 staggered) and 2.50× (W6 staggered nested).
  - No-overlap guard D/C 0.998-1.000.
- **Limits.** One session per measurement. The prefill bottleneck (shared memory per FMA) is a hypothesis until the tile variants are measured.
