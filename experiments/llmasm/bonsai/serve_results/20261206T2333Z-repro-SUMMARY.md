# Reuse mismatch replay 20261206T2333Z-repro, commit 6e2c6fc (BONSAI_MTP_PICK=0, as in run 20261206T2149Z-server), GTX 1060 Max-Q laptop

This summary was reconstructed from the result as relayed from the laptop.

**Command:** `reuse_repro.sh`. It runs the same request history as run_serve step 3 (with needles 4K/8K/15K/30K), with an engine trace, then `replay_trace.py`.

**RESULT: PASS.**

- The mismatch reproduces. Conversation B turn 3 reused 268 tokens, and its reply again differs from the cold run's.
- The replay puts it through the near-tie rule. Request 19 (366 prompt tokens) first differs at generated token 3:

  | Path | Pick | Gap to runner-up |
  |---|---|---|
  | cached | 958 | 0.025 (to 4072) |
  | cold | 4072 | 0.046 |

  The largest logit difference over the shared top-16 is 0.069. That makes it a **near-tie**: the same class as the batched-prefill splits the user accepted on 2026-12-06. It is not a reuse bug.
- **REPLAY SUMMARY: 4 exact, 1 near-tie, 0 genuine** over 5 cached-vs-cold pairs.
- The run also exercised the new State layout of 6e2c6fc (token arrays as device pointers, no compile-time context limit) at ctx 32768 with no fault.

Follow-up (in the same commit as this file): run_serve.sh now records the trace in step 3 and, when a cached reply differs from cold, runs this replay as stage `reuse-replay`. A genuine difference fails that stage. The strict text comparison in serve_compare is now an INFO line.
