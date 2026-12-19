# M1 gate result: E1-A mathematical agent (cloud, 2026-12-19)

Six-max NLHE, 100 bb, blinds 1/2, no rake. Per seed: 17,000 decks x 6 seat rotations = 102,000 hands per lineup,
subject lineup and control lineup on the same decks. 95% CIs over 6-hand blocks. Defaults frozen on dev seeds before these runs.

| Seed | E1-A bb/100 [95% CI] | all-in adj | Balanced in same slot (adj) | Paired diff E1-A - Balanced [95% CI] | Profit gate | Non-inferiority gate (> -5) |
|---|---|---|---|---|---|---|
| 1 | 613.9 [591.9, 635.9] | 617.2 | 460.0 | +157.2 [136.1, 178.2] | PASS | PASS |
| 2 | 630.2 [608.3, 652.0] | 630.3 | 433.6 | +196.6 [176.0, 217.3] | PASS | PASS |
| 3 | 617.8 [596.0, 639.7] | 614.1 | 455.6 | +158.5 [137.9, 179.1] | PASS | PASS |

## Whole table, seed 1 (subject lineup)

| Agent | bb/100 [95% CI] | VPIP | PFR | fold to bet | WTSD | showdown win | bb/100 by seat SB,BB,UTG,HJ,CO,BTN |
|---|---|---|---|---|---|---|---|
| mathematical | 613.9 [591.9, 635.9] | 0.22 | 0.20 | 0.48 | 0.73 | 0.57 | 474, 714, 625, 626, 599, 646 |
| random | -899.6 [-929.9, -869.3] | 0.68 | 0.23 | 0.30 | 0.74 | 0.39 | -971, -1031, -822, -807, -856, -911 |
| station | -1174.1 [-1210.7, -1137.5] | 0.96 | 0.00 | 0.00 | 0.96 | 0.36 | -1102, -1160, -1118, -1338, -1175, -1152 |
| tight | 264.1 [247.3, 280.9] | 0.12 | 0.10 | 0.53 | 0.68 | 0.60 | 248, 220, 258, 270, 320, 268 |
| aggressive | 741.9 [710.0, 773.9] | 0.45 | 0.39 | 0.24 | 0.86 | 0.52 | 656, 701, 734, 735, 845, 781 |
| balanced | 453.7 [431.7, 475.6] | 0.20 | 0.15 | 0.29 | 0.81 | 0.55 | 345, 434, 432, 460, 491, 560 |

Throughput in this run: 513 hands/s on 4 cloud cores.

## Caveats

- The table contains two very weak players (Random, Calling station), so all win rates are huge; they say nothing about strength against good players.
- E1-A passes both gates on all three seeds, but the scripted Aggressive fixture still wins more than E1-A at this table. E1-A is a credible baseline, not the best agent here.
- E1-A's defaults were tuned against these same five opponent types (on separate dev seeds). Its strength against unseen styles is untested until the held-out benchmark exists (M2/M7).
