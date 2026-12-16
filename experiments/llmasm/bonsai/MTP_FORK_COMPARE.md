# Fork MTP techniques vs our engine (Bonsai-2-9B, GTX 1060)

Fork source read: PrismML-Eng/llama.cpp at d7b289683 (the build on the laptop), `common/speculative.cpp`
(`common_speculative_impl_draft_mtp`), `common/common.h`, `common/arg.cpp`, `src/llama-memory-recurrent.cpp`,
`ggml/src/ggml-cuda/mmvq-pq2_0.cuh`. Ours: `experiments/llmasm/bonsai/bonsai_serve.c`, `bonsai_kernels.cu`
(branch claude/project-thread-gkdu7e). Read-only analysis, no runs.

## What the measured fork setup actually used
`--spec-type draft-mtp --spec-draft-n-max 2`, everything else default: greedy drafts, p_min 0 (no confidence
cut), n_min 0, no depth cutoff, chained drafts off, no n-gram drafter.

## Technique by technique

| Fork technique | In fork's measured run? | Ours | Note |
|---|---|---|---|
| Fixed draft count (n_max; CUDA default 2 because verify cost grows faster on CUDA) | yes, 2 | **used** (ND 1/2) | same reasoning as ours |
| Greedy draft + argmax-match verify | yes | **used** (verify on the GPU) | |
| One batched verify pass over 1+N columns, one weight read | yes | **used** (T-column kernels) | |
| Multi-column PQ2_0 kernel with no per-weight decode (permuted int8 activations, `sum(q)` bias trick) | Ada/Hopper path | **used** (same trick, `dot16` + `xs`) | arrived at independently |
| Deferred MTP catch-up (MTP layer only on accepted rows, in the same decode as the first draft) | yes | **equivalent** | ours runs the MTP layer on all T columns, but the 4-bit layer costs 0.96 vs 0.82 ms for 3 vs 1 column, so <0.2 ms to gain |
| Recurrent (DeltaNet) rollback: snapshot planes per draft column | yes (CUDA) | **used** (ring slots, no copies) | |
| Rollback by replay (store small per-column records, recompute state) | no (SYCL only) | **partly** (27B deferred update only) | for 9B saves writing ~48 MB per extra column, ~0.3 ms/pass, ~1-2% |
| Chained drafts on the device, one readback (LLAMA_MTP_CHAIN) | no (off by default, slower on their GPU) | **used** (the whole pass incl. both draft steps runs on the GPU) | ours is ahead here |
| Confidence cut p_min (stop drafting when top-1 prob < p_min) | no (0.0) | **not used** | candidate 1 below |
| Depth cutoff n_depth_max (stop drafting past N tokens of context) | no (0) | **not used** | fork found MTP breaks even ~24K and costs 30% at 64K (4070, 27B); candidate 2 |
| Probabilistic drafts + rejection-sampling verify | no (opt-in) | **not used** (sampled mode = exact match-accept) | only matters for temperature > 0; would raise acceptance there |
| n-gram / prompt-lookup drafters alongside MTP (n-gram first) | no | **not used** | helps on text that repeats the prompt (summaries quoting, code edits); our T max is 4, so at most 3 drafts |
| Adaptive draft length (doubles after a fully accepted draft) | no; n-gram drafters only | not used | |
| Tree / multiple candidates per position | **not in the fork** (only a draft log "for offline tree simulation") | not used | on the 1060 each extra column costs ~5 ms, unlikely to pay |
| Multi-sequence MTP (several slots) | no (-np 1) | tried, 1-4% slower, removed | |
| Draft vocab trim, 4-bit MTP layer, draft head on the picked column | **not in the fork** | **ours only** | |

So for the setup that was benchmarked, nothing the fork did is missing from our engine.

## Why our MTP gain ratio is smaller
- Fork: plain 31.5 tok/s = 31.7 ms/token; MTP 1 draft 57.9. At ~1.9 tokens per pass (assumed, fork acceptance
  was not logged) its pass is ~33 ms, about the same as a plain step: the extra verify column and the draft are
  nearly free because its single-token step is mostly fixed overhead.
- Ours: plain 56.3 = 17.8 ms/token; MTP 1 draft 77.9 -> ~25 ms per pass (+40%). Our 1-column mat-vecs already
  run near the bandwidth ceiling, and the multi-column ones are ALU/issue-bound on Pascal (kernel table, tune
  run 4: 3 columns cost 1.75-1.85x of 1 column on every trunk matrix).
- So the ratio is lower because our baseline is lean, not because a technique is missing. In absolute terms ours
  is ahead: 77.9 vs 67.7 tok/s over HTTP.
- The real lever for our MTP is a cheaper 2-3 column trunk mat-vec (our own kernel work, not a fork idea).

## Candidates that could help on the 1060 (estimates, unmeasured)
1. **Confidence-gated draft count per pass** (the fork's p_min, used to choose T instead of stopping):
   always draft 2 (the chained step is cheap), but run the 3-column verify only when draft 2 is confident,
   else 2 columns; maybe allow a 3rd draft (T=4) on very confident runs. The host already waits for every
   pass, so it can pick the prebuilt T=2 or T=3 segments. Output stays identical (the trunk verifies).
   Rough cost model: the 3rd column costs ~8-9 ms for at most one token, worth it only when draft 2 is accepted
   >~73% of the time. Estimate +5-10% over today's best (ND 1 = 77.9) on predictable text, ~0 on hard text.
   Needs the draft top-1 probability (a softmax over the 32K draft logits, ~0.1 ms).
2. **Depth cutoff**: measure plain vs ND1 vs ND2 decode after 16K and 30K first; if MTP loses at depth, switch
   it off past a measured cutoff. Only a toggle.
3. n-gram drafts for summaries/code edits, rejection sampling for temperature > 0, replay rollback (~1-2%):
   lower priority.

## Proposed quick laptop test (~10-15 min, no engine change)
- Fork with `LLAMA_MTP_DRAFT_LOG=<file>`, n-max 3, on the table prompts: per-draft-step top-3 probabilities,
  to simulate gating thresholds offline against the actual accepted tokens (the fork's own tool for this).
- Our server plain / ND1 / ND2 decode after 16K and 30K prompts (depth cutoff question).

## Results (laptop, 2026-12-07)

**Probe** (`run_mtp_probe.sh`, mtp_probe_runs/20261207T1328Z): plain / ND1 / ND2 tok/s: short 56.1 / 77.9 / 76.4; after 16K
36.4 / 57.3 / 64.1; after 30K 28.4 / 45.3 / 52.2 (the long prompts were very predictable, ~100% acceptance). Pass ms
T1 17.82, T2 23.48, T3 32.32. Fork draft top-1 p >= 0.9 was right every time at all three depths. The simulated
confidence gate (+7.5%) ignored the cost of computing the extra drafts; with it, ~0-3%, so it was not built.

**Adaptive drafts** (`BONSAI_ND_ADAPT`, default since 2026-12-07; 0 = fixed `BONSAI_ND`): 1 or 2 drafts per pass,
chosen from an acceptance EMA and the measured 2- / 3-column pass times. A/B (`run_mtp_ab.sh`, 3 rounds,
mtp_ab_runs/20261207T1501Z), tok/s and vs fixed ND1:

| prompts | ND1 | adaptive | ND2 |
|---|---|---|---|
| 4 short table prompts | 77.8 | 78.6 (1.010x) | 76.4 (0.982x) |
| after 8K | 66.8 | 73.8 (1.106x) | 74.4 (1.114x) |
| after 16K | 57.3 | 63.7 (1.111x) | 64.2 (1.121x) |

Texts: adaptive 18/18 and ND2 18/18 identical to ND1. (v1 with fixed thresholds: 1.013x / 1.039x; its "2 differing
texts" were different prompts, a bench bug fixed in 007357b.)
