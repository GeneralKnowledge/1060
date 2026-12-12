# B1 results: 27B-plan lossless ceiling (simulated, not online)

Laptop run b1797f1, 2026-12-12 17:31-17:51Z, b1_runs/20261212T1731Z (laptop). 64 prompts (GSM8K-50, code-10, 4 table prompts).
Plans = 27B answers re-tokenised for the 9B; costs = B0 measurements; MTP baseline = 9B's measured MTP run.

| Config | Speed vs adaptive MTP |
|---|---|
| Best: k=4, ring, cool-down gate | 0.936x |
| Ring k=4 / 8 / 12 / 15 | 0.915 / 0.896 / 0.837 / 0.792x |
| Save-and-replay, all k | 0.68-0.77x |
| Code subset only (k=8, ring, cool-down) | up to 1.21x |

- Tokens per plan pass 2.74-3.61; about 49% of tokens arrive through the plan.
- Accepted per pass (best config): 0: 891, 1: 428, 2: 249, 3: 194, 4: 781 (bimodal: plan is either on track or off).
- 27B answer identical to the 9B answer on 0/64 prompts.
- B1b: 27B planning took 898 s total (median 13.1 s/prompt) vs 211 s for the entire 9B MTP run.

Verdict: B1a STOP for the lossless track (< 1.15x even with an oracle-quality 27B plan). As the user predicted, the lossless version loses to MTP.
