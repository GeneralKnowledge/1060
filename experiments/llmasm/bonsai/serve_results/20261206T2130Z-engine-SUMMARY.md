# Server run part 1 (engine checks) 20261206T2130Z-engine, commit 8cfd296 (post-#24 defaults), GTX 1060 Max-Q laptop

This summary was reconstructed from the run's SUMMARY block as relayed from the laptop. The full log stays on the laptop at
`serve_runs/20261206T2130Z-engine/run.log`. Part 2 (server vs llama-server) is a separate run.

**RESULT: PASS.** 10 stages ran and none failed; 14 checks passed and none failed.

## Stages

| Result | Stages |
|---|---|
| PASS | selftest, build, reference, engine-checks, fp32-arbiter |
| SKIPPED | llama-reference, serve, long-context, compare (ENGINE_ONLY); agent (AGENT=0) |

## Correctness

The three categories are kept separate and never merged into one rate.

| Comparison | Exact | Near-tie split | Genuine |
|---|---|---|---|
| Gated prompts: vs 4-column passes, vs fp32 KV, vs bonsai_pascal | 26 | 1 | 0 |
| MONITOR (French, Chinese; not a pass condition) | 3 | 1 | 0 |

Details:
- **Server greedy vs bonsai_pascal:** ids identical 64/64.
- **Host-picked path vs GPU greedy:** ids identical 64/64.
- **Defaults vs 4-column passes:** 13/13 gated prompts token-identical.
- **Defaults vs fp32 KV:** 12/13 identical. The one near-tie is prose, identical for 12/32 tokens.
- **French vs 4-column passes:** now a near-tie. In the 18:22Z run (before #24) it was a genuine disagreement.
  - Defaults pick 629 (gap 0.041); 4-column passes pick 25763.
  - The largest logit difference is 0.090 (was 0.193).
- **fp32 arbiter (information only):**
  - On French, fp32 prefers the 4-column passes' pick by 0.025 nats.
  - On prose, both paths make the same pick.
- **Prompt reuse:**
  - Checkpoint: reused 163 tokens, ids identical 32/32. A 208-token prompt takes 814 ms cold vs 243 ms reused.
  - Live cache: reused 239 of 244 tokens, ids identical 24/24. A 244-token prompt takes 885 ms cold vs 78 ms reused.
- **Context-limit checks:** 4/4 PASS.

## Speed

| Measurement | Result |
|---|---|
| 2048-token prompt, cold, defaults | 7324 ms (280 tok/s) |
| 2048-token prompt, cold, 4-column passes | 16619 ms (123 tok/s) |
| 2048-token prompt, cold, fp32 KV | 7363 ms |
| Engine-check prompt (164 tokens) | 605 ms |
| Greedy decode, then | 50.7 tok/s; drafts accepted 28/72 |
| Host-picked decode | 33.3 tok/s |
| bonsai_pascal MTP reference | 51.45 tok/s |

Decode on this story prompt is lower than the 9B MTP headline (80+ tok/s at ~90% acceptance on run_mtp.sh's English prompt) because this prompt's drafts are accepted less often. It is not a regression. The pre-#24 run 20261206T1822Z measured the same prompt at 49.2 tok/s with 28/72 drafts accepted, and bonsai_pascal at 51.76 tok/s.
