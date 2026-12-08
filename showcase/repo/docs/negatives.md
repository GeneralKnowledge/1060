# What didn't work, and where it is still weak

The rule during this work was "keep only gains": a change stays only if it is faster in an interleaved A/B test
and its output is identical (or, where agreed, splits only at near-ties). This page lists what lost, what is still
behind llama.cpp, and the traps that cost the most time. Sources are the lab notebooks in `engine/bonsai/`.

## Still behind llama.cpp

| Where | Ours | llama.cpp | Why |
|---|---:|---:|---|
| 9B, 30K-token prompt, time to first token | 148.5 s | 131.6 s (fork, `-fa 1`) | attention is ~49% of a prompt pass at 30K depth and grows with N^2; ours not re-measured after two ~4% prefill gains |
| 9B, 8 conversations reading 3.7K prompts at once | 117 s | 95 s (fork `-np 8`) | the agent engine's fused passes still use older prefill kernels and per-32 scales (17% slower per pass at 4K); partly closed since (+2-3%, ~1 s lower join time) |
| T4, 30K-token prompt | 93.9 s | 32.5 s | llama.cpp uses int8 tensor cores with large tiles; our tensor-core path (bit-identical to dp4a) helped 1.21x but is still 16-64 columns per pass |
| MTP gain ratio | 1.38x | 2.15x (fork) | not a missing technique: our one-token step is already near the bandwidth ceiling, so extra verify columns cost ~40% of a step; in absolute terms ours is faster (77.9 vs 67.7 tok/s) |

## Tried and removed (or left off)

| Idea | Result | Verdict |
|---|---|---|
| Draft head limited to ids < 32768 | English 82.2 -> 92.6 tok/s, but French acceptance 44% -> 32%, Chinese 88% -> 16% (43.9 tok/s) | opt-in only |
| MTP on French text at all | 44% acceptance, 55.1 tok/s, slower than one token per pass (58.3) | open: no automatic MTP-off yet |
| MTP in multi-agent mode | 0.96-0.99x | removed |
| Decode prep chained into the mat-vec without a wait-for-idle (per-CTA flags) | 0.75x, then 1.006x at best | removed |
| Bit-identical prefill GEMM variants (split dp4a chains, 1 row per lane, both) | 0.86-0.99x | removed: the loop is bound by instruction issue |
| 27B ternary prefill GEMM redesign (trit chains, 2 rows per lane) | bit-identical, 3K TTFT 44.8 -> 56.0 / 66.1 s | removed |
| 27B 16-column ternary GEMM for decode | 20-32% slower | removed |
| 27B mat-vec with 16-byte shared loads (1 column) | 17.84 vs 17.89 tok/s | opt-in; the 2-column version won and is default for MTP |
| Pinned host memory for model upload | slower than plain staged copies on this machine | not built further |
| Larger query groups for long-prompt attention | K/V re-reads are only ~6.5 of ~103 ms per pass at 30K | not built |
| Fused joins that top up passes with extra prompt tokens | 5-10% faster joins, failed the exactness check (5/8) | removed |
| Short-joiners-first scheduling | short turns' p95 135 -> 9.9 s, but long prompts starved (332 s) | off; a fair version needs aging |
| 16 agents for interactive use | fine with ordinary joins; under correlated growth the shared pool runs dry, first-token p95 204 s | batch mode only |
| Easy model tweaks (head vocabulary trim, layer skipping) | reversible toggles built; stopped before a quality run | opt-in, unmeasured |
| Lossy coarser prompt activation scales (per 64) for the 9B | ~9% faster prompts; one summary scored 13 vs 19 facts, but a 20-question test gave identical answers | **kept as default** after the second test; `BONSAI_PF_SCALE=32` reverts |

## Correctness surprises

- **Silent wrong numbers from driver constants.** Pascal keeps `blockDim` / `gridDim` at different constant-bank
  offsets than the Ampere code we started from. Every multi-block kernel saw 1 x 1: single-block kernels were right,
  copies were right but 30x slower, quantisation was wrong. Found with a kernel that writes its own thread ids.
- **Silent stale parameters.** Reusing a launch slot without invalidating the constant cache made later copies use
  the first copy's arguments; every token came out as id 0.
- **Per-thread local memory frames fault on our launch path,** and register spills hide their frame size from the
  loader. The loader now counts spill instructions and refuses such kernels.
- **Command buffers replayed past their end** are harmless no-ops on Pascal and faults on Turing.
- **int8 activations flip near-ties.** At one position of one prompt the 9B's per-layer error grows from 0.16% to
  ~76% mid-network; a CPU reference that only adds our int8 rounding drifts the same way. llama.cpp's rounding
  happened to keep fp32's choice there. See correctness.md.

The full list of Pascal porting traps, with how each one showed up, is in [porting-notes.md](porting-notes.md).

## Machine limits

- The laptop has a 5400 rpm hard disk (~86 MB/s), so a cold start of the 27B takes ~37 s and streaming weights
  from disk during inference is pointless.
- 8 GB of system RAM: the 27B file plus a second model don't fit in the page cache together.
- 27B decode mat-vecs run at 105-131 GB/s, limited by instruction issue (about 5 ALU operations per `dp4a` to unpack
  ternary codes). No further identical-output lever was found.
