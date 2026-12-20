# E1 budget ladder: confirmation (vs original small net, 20k nodes, 500 pairs per seed)

| Budget | Allocation | Bytes | Seed 300001 | Seed 300002 | Pooled | Lower 95% | Verdict (plan rule) | One-sided p vs -20 | Holm (family of all candidates) |
|---|---|---|---|---|---|---|---|---|---|
| 1.75 MB | activity | 1,646,708 | -29 ± 17 | -20 ± 18 | -24 ± 12 | -36.2 | not demonstrated | 0.740 | fail |
| 1.75 MB | sensitivity | 1,749,564 | -17 ± 18 | -28 ± 17 | -22 ± 12 | -34.5 | not demonstrated | 0.642 | fail |
| 2.00 MB | activity | 1,963,480 | -6 ± 17 | -25 ± 17 | -16 ± 12 | -27.7 | not demonstrated | 0.245 | fail |
| 2.00 MB | sensitivity | 1,929,540 | -16 ± 17 | -8 ± 17 | -12 ± 12 | -24.3 | not demonstrated | 0.102 | fail |
| 2.50 MB | activity | 2,499,744 | -1 ± 17 | -14 ± 17 | -7 ± 12 | -19.2 | not measurably weaker within -20 Elo | 0.018 | fail |
| 2.50 MB | sensitivity | 2,478,180 | -17 ± 17 | -10 ± 17 | -13 ± 12 | -25.1 | not demonstrated | 0.131 | fail |
| 2.90 MB | activity | 2,567,928 | -14 ± 17 | -2 ± 17 | -8 ± 12 | -20.4 | not demonstrated | 0.029 | fail |
| 2.90 MB | sensitivity | 2,748,368 | +1 ± 18 | +1 ± 17 | +1 ± 12 | -11.2 | not measurably weaker within -20 Elo | 0.000 | pass |

Primary (sensitivity minus activity, per budget):

- 1.75 MB: +1.7 vs threshold 17.3 -> not confirmed
- 2.00 MB: +3.6 vs threshold 17.0 -> not confirmed
- 2.50 MB: -5.9 vs threshold 16.8 -> not confirmed
- 2.90 MB: +9.3 vs threshold 17.2 -> not confirmed

Ceiling (smallest budget passing non-inferiority): 2.50 MB


Size reference: the original small net itself is 2,897,476 bytes in the same measure (packed container + xz),
so the 2.75 MB candidate saves 5% and the 2.50 MB candidate 14%.

Holm: the plan's rule (lower 95% bound above -20 and both seeds above -20) is applied as declared. The
project's standing rule also asks for Holm within each family; across all 8 ladder candidates only the
2.75 MB sensitivity candidate (int8 + int6, group 16) still passes.
