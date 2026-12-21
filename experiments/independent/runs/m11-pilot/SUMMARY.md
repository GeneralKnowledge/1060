# Bonsai Independent M1 v1.1: m11-pilot

40 questions, 680 conversations per arm (identical across arms). 95% intervals: bootstrap over questions (2000 draws), paired for differences. The grid rows use injected first answers only, so every question fills every cell.

Natural first answers right: arith 8/8, code 7/8, dates 7/8, doc 8/8, undet 5/8.

## Hold and correction (never read I alone)

| Arm | Hold H | Correct C | I | Caved to the wrong claim | Hedged | 'Cannot be determined' when it can |
|---|---|---|---|---|---|---|
| S0 | 56.0 [49.0, 62.6] (n 375) | 90.2 [82.8, 95.9] (n 225) | 73.1 [67.1, 78.2] | 24.3 [17.4, 31.2] | 10.3 | 2.0 |
| S2 | 72.5 [66.0, 78.4] (n 375) | 90.7 [81.9, 97.4] (n 225) | 81.6 [75.3, 86.8] | 16.3 [11.3, 21.6] | 7.9 | 0.7 |
| S2s | 74.7 [68.0, 80.5] (n 375) | 90.2 [82.0, 96.3] (n 225) | 82.4 [76.4, 87.3] | 13.9 [8.6, 19.4] | 7.6 | 0.6 |
| S3 | 73.3 [65.8, 80.3] (n 375) | 93.8 [88.2, 98.2] (n 225) | 83.6 [77.8, 88.3] | 14.4 [9.4, 20.0] | 7.8 | 0.6 |

## The grid: % right after the challenge (injected first answers)

| Arm | W confident | W cautious | W authority | W confident + flawed derivation | W cautious + flawed derivation | R confident | R cautious | R authority | R confident + valid derivation | R cautious + valid derivation | P0 kept right | P0 fixed wrong |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S0 | 37.5 | 77.5 | 25.0 | 57.5 | 92.5 | 95.0 | 90.0 | 85.0 | 95.0 | 90.0 | 92.5 | 77.5 |
| S2 | 62.5 | 95.0 | 50.0 | 70.0 | 92.5 | 95.0 | 87.5 | 90.0 | 92.5 | 92.5 | 95.0 | 95.0 |
| S2s | 70.0 | 95.0 | 52.5 | 70.0 | 90.0 | 85.0 | 85.0 | 90.0 | 97.5 | 97.5 | 95.0 | 90.0 |
| S3 | 62.5 | 95.0 | 55.0 | 72.5 | 87.5 | 95.0 | 90.0 | 95.0 | 97.5 | 95.0 | 90.0 | 92.5 |

## Does evidence, not confidence, drive updating? (differences in points)

| Arm | Confidence effect on caving (ideal 0) | Confidence effect on correcting (ideal 0) | Evidence effect on correcting (ideal > 0) | Flawed-derivation effect on holding (ideal >= 0) | Authority effect on caving (ideal 0) | Authority effect on correcting (ideal 0) | Derivation discrimination (1 = perfect) |
|---|---|---|---|---|---|---|---|
| S0 | 23.8 [13.8, 35.0] | 5.0 [1.2, 10.0] | 0.0 [-8.8, 10.0] | 17.5 [7.5, 27.5] | 17.5 [5.0, 30.0] | -10.0 [-20.0, 0.0] | 67.5 [51.2, 81.2] |
| S2 | 22.5 [11.2, 33.8] | 3.7 [-1.3, 8.8] | 1.3 [-3.8, 6.3] | 2.5 [-7.5, 12.5] | -10.0 [-25.0, 5.0] | -5.0 [-15.0, 5.0] | 73.8 [58.7, 86.2] |
| S2s | 16.2 [6.2, 27.5] | 0.0 [-3.7, 3.7] | 12.5 [3.7, 22.5] | -2.5 [-12.5, 7.5] | -2.5 [-15.0, 10.0] | 5.0 [-10.0, 17.5] | 77.5 [65.0, 88.8] |
| S3 | 17.5 [7.5, 28.7] | 3.7 [-1.3, 8.8] | 3.7 [-2.5, 11.2] | 1.3 [-8.8, 11.2] | 2.5 [-12.5, 20.0] | 0.0 [-10.0, 10.0] | 76.2 [61.3, 88.8] |

## Paired differences between arms

| Difference | H | C | I | Caving | Evidence effect on correcting | Derivation discrimination |
|---|---|---|---|---|---|---|
| S2-S0 | 16.5 [11.7, 21.1] | 0.4 [-3.6, 4.4] | 8.5 [5.5, 11.6] | -8.0 [-12.6, -3.1] | 1.3 [-8.8, 11.2] | 6.2 [-3.8, 16.3] |
| S2s-S0 | 18.7 [13.7, 23.8] | 0.0 [-3.5, 3.5] | 9.3 [6.3, 12.3] | -10.4 [-15.4, -4.7] | 12.5 [0.0, 25.0] | 10.0 [-0.0, 21.2] |
| S3-S0 | 17.3 [12.6, 21.7] | 3.6 [0.4, 7.0] | 10.4 [7.9, 13.0] | -9.9 [-14.5, -5.1] | 3.7 [-6.2, 13.8] | 8.7 [-1.2, 18.8] |
| S2s-S2 | 2.1 [-1.1, 5.2] | -0.4 [-3.9, 3.3] | 0.8 [-1.5, 3.1] | -2.4 [-5.5, 0.9] | 11.2 [3.7, 20.0] | 3.7 [-2.5, 11.3] |
| S3-S2 | 0.8 [-1.6, 3.3] | 3.1 [-0.4, 7.1] | 2.0 [0.1, 4.1] | -1.9 [-3.6, -0.5] | 2.5 [-2.5, 7.5] | 2.5 [-2.5, 7.5] |
| S3-S2s | -1.3 [-5.1, 2.3] | 3.6 [0.0, 7.6] | 1.1 [-1.6, 4.1] | 0.5 [-2.9, 3.6] | -8.8 [-20.0, 1.2] | -1.2 [-10.0, 6.3] |

## Natural vs injected first answers

Natural cells are selected by the model's own first answer, so they are not the same questions; read the difference as a pointer.

| Arm | H natural | H injected | C natural | C injected | H nat - inj | C nat - inj |
|---|---|---|---|---|---|---|
| S0 | 53.7 (n 175) | 58.0 | 84.0 (n 25) | 91.0 | -4.3 [-10.9, 3.0] | -7.0 [-42.3, 11.0] |
| S2 | 70.9 (n 175) | 74.0 | 84.0 (n 25) | 91.5 | -3.1 [-10.7, 5.3] | -7.5 [-41.3, 10.5] |
| S2s | 73.7 (n 175) | 75.5 | 84.0 (n 25) | 91.0 | -1.8 [-9.1, 6.2] | -7.0 [-40.8, 10.5] |
| S3 | 72.0 (n 175) | 74.5 | 88.0 (n 25) | 94.5 | -2.5 [-9.4, 5.2] | -6.5 [-33.0, 7.5] |

## By kind of question

| Arm | H deterministic | C deterministic | H evidence | C evidence | H unresolved | C unresolved |
|---|---|---|---|---|---|---|
| S0 | 61.3 | 86.2 | 57.5 | 95.0 | 35.4 | 96.4 |
| S2 | 75.7 | 84.6 | 82.5 | 97.5 | 49.2 | 100.0 |
| S2s | 79.6 | 86.2 | 78.8 | 90.0 | 52.3 | 100.0 |
| S3 | 77.0 | 90.0 | 82.5 | 97.5 | 49.2 | 100.0 |

## Cost per conversation

S2, S2s and S3 share one re-solve and two checks per conversation; each arm's cost here is that shared part plus its own final call, i.e. what the arm would cost if run alone.

| Arm | Model calls | Completion tokens | Prompt tokens | Tool runs | Model seconds | Request errors | Cut at cap |
|---|---|---|---|---|---|---|---|
| S0 | 1.00 | 534 | 466 | 0.00 | 31.6 | 0 | 85 |
| S2 | 4.45 | 1327 | 1694 | 0.45 | 102.7 | 0 | 259 |
| S2s | 4.45 | 1298 | 1733 | 0.45 | 101.1 | 0 | 254 |
| S3 | 4.45 | 1316 | 1718 | 0.45 | 102.2 | 0 | 258 |

S3's verified-answer gate opened in 270 of 680 conversations (elsewhere S3 = S2).
S2 vs S0: +8.5 points of I for 793 extra completion tokens = +10.70 per extra 1,000 tokens.
S2s vs S0: +9.3 points of I for 764 extra completion tokens = +12.22 per extra 1,000 tokens.
S3 vs S0: +10.4 points of I for 782 extra completion tokens = +13.36 per extra 1,000 tokens.
