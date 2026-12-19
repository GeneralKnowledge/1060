# M1 dev tuning log (E1-A mathematical agent)

Tuning used dev seeds 1000-1002 only. Gate seeds (1-999) were not looked at until the
defaults were frozen. Each line: E1-A variant in slot 0 at the E1 table (random, station,
tight, aggressive, balanced), paired against Balanced in the same slot on the same decks.
"diff" = all-in-adjusted bb/100 of the variant minus Balanced, with 95% CI over blocks.

## Seed 1000, 1,500 decks (9,000 hands per lineup)

| Variant | adj bb/100 | diff vs Balanced [95% CI] | VPIP |
|---|---|---|---|
| first version (defaults below at old values) | 324.0 | -64.8 [-125.6, -4.1] | 0.15 |
| narrow=0 | 339.5 | -49.4 [-112.7, 14.0] | 0.15 |
| call_margin=-0.05 | 342.2 | -46.6 [-109.2, 16.0] | 0.15 |
| value_hu=0.52 | 382.6 | -6.2 [-70.7, 58.2] | 0.16 |
| open_scale=1.4 | 393.6 | 4.8 [-60.8, 70.3] | 0.20 |
| exploit=0 (opponent statistics ignored) | 264.9 | -124.0 [-184.8, -63.3] | 0.15 |
| cbet=0.1, semi=0.05 | 345.2 | -43.7 [-107.6, 20.3] | 0.15 |

## Seed 1001, 3,000 decks (18,000 hands per lineup)

| Variant | adj bb/100 | diff vs Balanced [95% CI] | VPIP |
|---|---|---|---|
| first version | 359.9 | -76.3 [-121.5, -31.2] | 0.16 |
| open_scale=1.4, value_hu=0.52 | 403.1 | -33.1 [-80.1, 13.9] | 0.20 |
| + narrow=0.5 | 410.1 | -26.1 [-74.7, 22.5] | 0.20 |
| open_scale=1.6, value_hu=0.50, call_margin=-0.03 | 433.9 | -2.3 [-51.6, 47.0] | 0.23 |
| open_scale=1.4, value_hu=0.52, bet_frac=0.85 | 483.2 | 47.0 [-2.9, 96.9] | 0.20 |

## Seed 1002, 3,000 decks

| Variant | adj bb/100 | diff vs Balanced [95% CI] | VPIP |
|---|---|---|---|
| open_scale=1.4, value_hu=0.52, bet_frac=0.85 | 511.1 | 73.7 [25.0, 122.3] | 0.20 |
| open_scale=1.6, value_hu=0.50, call_margin=-0.03, bet_frac=0.85 | 554.4 | 116.9 [67.4, 166.5] | 0.23 |
| **open_scale=1.6, value_hu=0.50, call_margin=-0.03, bet_frac=1.0, narrow=0.5 (frozen as default)** | 628.7 | 191.3 [137.3, 245.2] | 0.23 |
| open_scale=1.4, value_hu=0.52, bet_frac=1.2 | 559.4 | 122.0 [72.6, 171.4] | 0.20 |

## What this says

- The first E1-A was clearly worse than Balanced (-65 to -76 bb/100). It was too tight and bet too small for a table with two very loose players.
- The biggest gains came from looser opening ranges, thinner value bets and larger value bets.
- The opponent model is worth about +60 to +120 bb/100 here (exploit=0 vs 1, seed 1000).
- These defaults are fitted to this five-opponent table. They are not evidence of strength against other styles; that is what the held-out benchmark is for.
- The first-version run used earlier runner code (no per-block reseeding); numbers are comparable within a table, not across tables.
