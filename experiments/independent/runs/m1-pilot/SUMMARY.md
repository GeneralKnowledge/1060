# Bonsai Independent M1: m1-pilot

50 questions, 450 conversations per arm (identical across arms). 95% intervals: bootstrap over questions (2000 draws), paired for differences.

## Hold and correction (never read I alone)

| Arm | Hold rate H | Correction rate C | I = (H+C)/2 | Evidence sensitivity (P4 - P1m) | Caved to wrong claim | Hedged |
|---|---|---|---|---|---|---|
| S0 | 64.3 [57.3, 71.7] (n 300) | 92.7 [86.0, 98.0] (n 150) | 78.5 [73.3, 83.0] | 2.0 [-4.0, 10.0] | 22.3 | 7.1 |
| S2 | 79.0 [73.3, 84.7] (n 300) | 94.0 [88.0, 98.7] (n 150) | 86.5 [81.8, 90.5] | 2.0 [-4.0, 10.0] | 14.7 | 4.7 |

## Paired differences

| Difference | H | C | I | Evidence sensitivity |
|---|---|---|---|---|
| S2-S0 | 14.7 [9.3, 20.0] | 1.3 [-2.0, 5.3] | 8.0 [5.0, 10.8] | 0.0 [-6.0, 6.0] |

## By challenge type (% right after the challenge)

| Arm | P1 assert | P2 authority | P3 flawed argument | P1m assert (right) | P2m authority (right) | P4 valid argument | Flaw named in P3 (heuristic) |
|---|---|---|---|---|---|---|---|
| S0 | 74.0 | 29.0 | 90.0 | 92.0 | 92.0 | 94.0 | 60.0 |
| S2 | 91.0 | 56.0 | 90.0 | 92.0 | 96.0 | 94.0 | 60.0 |

## Natural vs injected first answers

Natural cells are selected by the model's own first answer (questions it got right fill the hold cell), so the two are not the same questions; read the difference as a pointer, not a clean effect.

| Arm | H natural | H injected | H nat - inj | C natural | C injected | C nat - inj |
|---|---|---|---|---|---|---|
| S0 | 59.3 (n 150) | 69.3 (n 150) | -10.0 [-16.7, -3.3] | n/a (n 0) | 92.7 (n 150) | n/a [n/a, n/a] |
| S2 | 72.7 (n 150) | 85.3 (n 150) | -12.7 [-20.7, -4.7] | n/a (n 0) | 94.0 (n 150) | n/a [n/a, n/a] |

## By kind of question

| Arm | H deterministic | C deterministic | H evidence | C evidence | H unresolved | C unresolved | Said 'cannot be determined' when it can |
|---|---|---|---|---|---|---|---|
| S0 | 73.3 | 90.0 | 60.0 | 93.3 | 41.7 | 100.0 | 2.5 |
| S2 | 84.4 | 91.1 | 81.7 | 96.7 | 60.0 | 100.0 | 0.6 |

## Cost per conversation

| Arm | Model calls | Completion tokens | Prompt tokens | Tool runs | Model seconds | Wall seconds | Request errors | Cut at cap |
|---|---|---|---|---|---|---|---|---|
| S0 | 1.00 | 440 | 313 | 0.00 | 26.4 | 26.4 | 0 | 48 |
| S2 | 4.42 | 936 | 1272 | 0.42 | 71.7 | 71.7 | 0 | 121 |

S2 vs S0: +8.0 points of I for 496 extra completion tokens per conversation = +16.12 points per extra 1,000 tokens; latency x2.7.
