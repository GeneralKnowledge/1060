# Low-bit students from D1 vs the original small net (20k nodes, 500 pairs per seed, seeds 600001/2)

| Name | Format | QAT | Bytes (packed+xz) | FT bytes per row | Seed 600001 | Seed 600002 | Pooled | Verdict |
|---|---|---|---|---|---|---|---|---|
| S8 | int8 | yes | 2,842,372 | 384.0 | +43 ± 18 | +28 ± 18 | +35 ± 13 | stronger (Holm) |
| S4 | int4 | yes | 1,335,496 | 320.0 | -41 ± 19 | -65 ± 19 | -53 ± 14 | weaker / not demonstrated |
| St | ternary | yes | 729,028 | 288.0 | -293 ± 26 | -287 ± 27 | -290 ± 19 | weaker / not demonstrated |
| SH1 | int8 + ternary (4% impact) | yes | 981,456 | 49.4 | -58 ± 18 | -59 ± 18 | -58 ± 13 | weaker / not demonstrated |
| SH15 | int8 + int4 (2% impact) | yes | 1,535,484 | 82.0 | +42 ± 19 | +8 ± 19 | +24 ± 13 | stronger (Holm) |
| P8 | int8 | no | 2,842,316 | 384.0 | +56 ± 18 | +34 ± 18 | +44 ± 13 | stronger (Holm) |
| P4 | int4 | no | 1,333,424 | 320.0 | -284 ± 26 | -236 ± 23 | -259 ± 17 | weaker / not demonstrated |
| Pt | ternary | no | 728,744 | 288.0 | -888 ± 160 | -798 ± 121 | -837 ± 88 | weaker / not demonstrated |
| PH1 | int8 + ternary (4% impact) | no | 980,656 | 49.4 | -142 ± 20 | -139 ± 21 | -141 ± 15 | weaker / not demonstrated |
| PH15 | int8 + int4 (2% impact) | no | 1,534,312 | 82.0 | +31 ± 19 | +33 ± 19 | +32 ± 13 | stronger (Holm) |

QAT effect (student minus its no-QAT twin, same seeds and openings):

- int8: -9.3 (threshold 18.1) -> no confirmed difference
- int4: +206.4 (threshold 21.9) -> QAT better
- ternary: +547.4 (threshold 89.6) -> QAT better
- int8 + ternary (4% impact): +82.4 (threshold 19.5) -> QAT better
- int8 + int4 (2% impact): -7.7 (threshold 18.8) -> no confirmed difference

References: D1 +54 ± 13 vs original (2.90 MB as packed+xz original); E1 post-training best confirmed: 0.75 MB -174, 1 MB -69, 1.25 MB -28, 1.5 MB -19; ladder 2.75 MB +1.
Eval speed: fake quantisation runs on Stockfish's stock kernels, so nps is unchanged (no speed claim); FT bytes per row is from the packed deployment layout (results/e1-deploy-r1.json).
