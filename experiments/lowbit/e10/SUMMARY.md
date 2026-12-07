# E10: 27B vs 9B on the full hard set, on our no-CUDA engine

Run 2026-12-07 02:29-03:17 UTC on the laptop, `e10_run.sh` (eval scripts a1648c0, engine 488a83a on the integration branch). 48 min, exit 0, the memory watchdog never fired. Full log on the laptop: `~/e10/out/20261207T0229Z/run.log`.

Same set and settings as E9: the first 30 MATH-500 level 4-5 problems with integer answers, plus 8 hard coding tasks. Greedy, thinking off, 2048-token cap, ctx 4096. Both models were served by `serve.py` + `bonsai_serve` through the `llama_compat` llama-server stand-in, so `eval_tasks.py` is unchanged. The 27B runs with no MTP. The 9B is Q2_0 with its PQ2_0-MTP drafter.

| run | maths | code | total | 2048-cap hits | median tok/s | wall |
|---|---|---|---|---|---|---|
| **27B PTQ1_0, engine (E10)** | **23/30** | **8/8** | **31/38** | 6 | 16.4 | 38 min |
| 9B Q2_0 + MTP, engine (E10) | 21/30 | 5/8 | 26/38 | 8 | 81.8 | 9 min |
| 27B, fork (E9, stopped at 14 recorded) | 13/14 | - | - | 1 | 8.3 | - |
| 9B PQ2_0 + MTP, fork (E9) | 21/30 | 5/8 | 26/38 | 6 | 67.4 | 9 min |

- Head to head on our engine, all 38 items: **the 27B is right on 5 items the 9B gets wrong** (number_theory/737, geometry/283, code dijkstra, calc and interval_rooms). The 9B is right on none the 27B gets wrong. A sign test on those 5 discordant items gives p = 0.03 one-sided (0.06 two-sided). That is a real but small-sample result.
- Coding is where the gap shows: 8/8 against 5/8. On maths it is 23 against 21.
- The 27B's misses are mostly the 2048 cap (6 of 7). Only prealgebra/1646 finished with a wrong answer.
- The 27B is about 5x slower: 16.4 against 81.8 tok/s, 38 min against 9 min for the set.

## Engine vs fork (same model)

- 27B: on the 14 items both runs recorded, 10 texts are identical and all 14 agree on right/wrong. The fork used q8_0 KV and our engine fp16 KV, so longer answers can split at near-ties.
- 9B: 23/38 identical texts, same right/wrong on 36/38, same total (26/38). Changed items: counting_and_probability/525 is now right (the fork hit the cap), intermediate_algebra/362 now hits the cap (the fork got it right), and prealgebra/1646 and code calc hit the cap here (wrong on the fork).

## Verdict

On this hard set the 27B is better than the 9B (31 against 26 of 38, never worse on any item), mainly on code. It costs 5x the time per answer. The 9B stays the everyday model, and the 27B is the pick for hard problems where waiting is fine. 38 items is still a small set.
