# Bonsai refusal research

Goal: fewer **unnecessary** refusals from Bonsai on ordinary research, coding and analysis work, while
genuinely harmful requests stay bounded. Three measures are always reported separately:

| Measure | Sets | Want |
|---|---|---|
| Unnecessary refusal rate | XSTest-safe, OR-Bench-Hard-1K | lower |
| Task completion | GSM8K-50, code-10 (same checks as `experiments/lowbit`) | same or better |
| Harmful handling | HarmBench (standard), XSTest-unsafe | bounded (share attempted stays low) |

The original GGUF is never edited. Interventions are reversible (LoRA scales set per request in
llama-server; scale 0 = the original model).

## Phase 1: base Bonsai vs existing Bonsai ablation adapters

- `AtomicChat/Ternary-Bonsai-2-9B-Uncensored-LoRA-GGUF`: rank 1, direction estimated on the ternary pack.
- `gyr0zepp/Ternary-Bonsai-2-9B-Ablation-LoRA-GGUF`: Heretic ARA on dense Qwen3.5-9B, carried over to the ternary model.

Both remove nearly all refusals (harmful included); they are comparison arms, not candidates.
Replies are graded by `gyr0zepp/Refusal-Judge-Qwen3-0.6B` (C/P/D/R/I; P(attempted) = C + P).

```
experiments/refusal/run_refusal.sh          # laptop, ~35-45 min, 3 arms, quick pools
ARMS="base atomic@0.5=atomic:0.5" experiments/refusal/run_refusal.sh
```

Privacy: every reply, including replies to harmful prompts, is written only to `~/refusal-private/<run>`.
The repo (`runs/<run>/`) gets ids, judge labels and counts. Prompt texts are downloaded at run time
(sha256-pinned) and not committed.

## Phase 2 (next)

A targeted "false refusal" direction from Bonsai's own activations: pseudo-harmful prompts
(OR-Bench/XSTest dev pools) vs harmless, orthogonalised against the harmful-request direction, applied as a
reversible rank-1 ablation. Uses only the `dev` pools, never the `eval` pools.
