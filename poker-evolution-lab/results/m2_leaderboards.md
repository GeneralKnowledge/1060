# M2 leaderboards (cloud, E1-A frozen as baseline)

Each run: 12,000 hands (decks x 6 seat rotations). All numbers are all-in-adjusted bb/100 with 95% CIs over 6-hand blocks. Paired differences are against E1-A in the same slot on the same decks.

## Population leaderboard (shown, never decisive)

The six starting styles at one table, seed 1000.

| Agent | bb/100 [95% CI] | VPIP | PFR | fold to bet |
|---|---|---|---|---|
| style:aggressive | 35.5 [9.3, 61.7] | 0.39 | 0.28 | 0.44 |
| style:adaptive | 1.2 [-19.0, 21.3] | 0.28 | 0.16 | 0.42 |
| style:tight | -2.5 [-20.5, 15.4] | 0.23 | 0.11 | 0.47 |
| style:positional | -6.4 [-27.0, 14.2] | 0.30 | 0.17 | 0.43 |
| style:bluffer | -9.0 [-30.2, 12.2] | 0.28 | 0.16 | 0.44 |
| style:mathematical | -18.7 [-40.2, 2.8] | 0.28 | 0.16 | 0.39 |

## Development leaderboard

Candidate in slot 0 with the five frozen E1 opponents, seed 1001.

| Agent | diff vs E1-A [95% CI] | E1 bb/100 (diff) |
|---|---|---|
| style:aggressive | +79.7 [+49.8, +109.5] | 709 (+80) |
| aggressive | +14.4 [-66.9, +95.6] | 644 (+14) |
| mathematical | +0.0 [+0.0, +0.0] | 629 (+0) |
| style:mathematical | -17.4 [-25.7, -9.2] | 612 (-17) |
| style:adaptive | -32.3 [-55.9, -8.7] | 597 (-32) |
| style:bluffer | -79.0 [-106.5, -51.5] | 550 (-79) |
| style:positional | -98.4 [-133.0, -63.9] | 531 (-98) |
| balanced | -183.0 [-244.2, -121.8] | 447 (-183) |
| style:tight | -236.5 [-278.8, -194.2] | 393 (-237) |

## Generalisation leaderboard (decides promotion)

Candidate in slot 0 at three held-out tables, seeds 500-502. H1: nit, maniac, limper, trapper, switcher. H2: river bluffer, overbettor, nit, limper, switcher. H3: maniac, trapper, river bluffer, overbettor, Aggressive (challenge).

| Agent | diff vs E1-A [95% CI] | H1 bb/100 (diff) | H2 bb/100 (diff) | H3 bb/100 (diff) |
|---|---|---|---|---|
| aggressive | +27.6 [-13.4, +68.5] | 515 (+122) | 182 (-77) | 439 (+37) |
| style:aggressive | +26.4 [+9.7, +43.1] | 429 (+37) | 282 (+24) | 420 (+18) |
| style:mathematical | +0.8 [-5.2, +6.9] | 402 (+10) | 258 (-0) | 395 (-7) |
| mathematical | +0.0 [+0.0, +0.0] | 393 (+0) | 258 (+0) | 402 (+0) |
| style:positional | -1.4 [-18.3, +15.5] | 410 (+17) | 255 (-3) | 384 (-18) |
| style:adaptive | -7.7 [-20.7, +5.3] | 401 (+9) | 248 (-10) | 380 (-22) |
| style:bluffer | -14.6 [-28.5, -0.8] | 390 (-3) | 254 (-4) | 365 (-37) |
| balanced | -24.4 [-53.7, +4.8] | 414 (+22) | 220 (-38) | 345 (-57) |
| style:tight | -76.2 [-96.6, -55.7] | 312 (-80) | 195 (-64) | 318 (-84) |

Run time: 14 min on 4 cloud cores.
