# SNG baselines (frozen E1-A and SHARINGAN B-local)

Six entrants, 1500 chips, levels every 10 hands, payouts 50/30/20 of 6 buy-ins. Each block = one tournament played in all six seat rotations on the same cards; 95% intervals over blocks. Payout return = prize per buy-in (1.000 = break even). Dev seeds only.

## e1_table (seed 31, 500 blocks = 3000 tournaments, config standard)

### E1-A

digest `df2f14f4c0313e96`, 73.2 hands per tournament (min 5, max 151), 126 s

| Slot | Agent | Win rate | Avg finish | ITM | Payout return | 95% CI | bb/100 | all-in adj bb/100 |
|---|---|---|---|---|---|---|---|---|
| 0 | mathematical | 0.386 | 2.36 | 0.761 | 1.724 | [1.680, 1.769] | +83.4 | +85.7 |
| 1 | random | 0.026 | 4.72 | 0.110 | 0.192 | [0.170, 0.213] | -564.0 | -517.4 |
| 2 | station | 0.028 | 5.08 | 0.120 | 0.210 | [0.189, 0.231] | -852.4 | -779.2 |
| 3 | tight | 0.120 | 2.49 | 0.860 | 1.530 | [1.500, 1.560] | +20.8 | +24.8 |
| 4 | aggressive | 0.198 | 3.69 | 0.395 | 0.866 | [0.822, 0.910] | -29.3 | -8.9 |
| 5 | balanced | 0.243 | 2.66 | 0.755 | 1.478 | [1.439, 1.518] | +36.2 | +36.8 |

Slot 0 (mathematical) by stage: early 23067 hands, 240.5 bb/100, equity +0.361 buy-ins/tournament [+0.342, +0.380]; middle 42 hands, 205.0 bb/100, equity +0.001 buy-ins/tournament [-0.000, +0.002]; late 76004 hands, 116.4 bb/100, equity +0.326 buy-ins/tournament [+0.290, +0.361]; heads_up 65445 hands, 5.5 bb/100, equity +0.036 buy-ins/tournament [+0.022, +0.051]

Slot 0 by own stack depth: <10bb 23795 hands 5.5 bb/100; 10-20bb 24397 hands 17.3 bb/100; 20-40bb 34326 hands 42.3 bb/100; 40bb+ 82040 hands 155.6 bb/100

### Balanced (control)

digest `8ef5fa3154c27de4`, 76.5 hands per tournament (min 2, max 141), 105 s

| Slot | Agent | Win rate | Avg finish | ITM | Payout return | 95% CI | bb/100 | all-in adj bb/100 |
|---|---|---|---|---|---|---|---|---|
| 0 | balanced | 0.324 | 2.57 | 0.727 | 1.569 | [1.525, 1.612] | +46.2 | +50.0 |
| 1 | random | 0.023 | 4.66 | 0.144 | 0.233 | [0.211, 0.255] | -522.0 | -477.5 |
| 2 | station | 0.033 | 4.99 | 0.137 | 0.244 | [0.221, 0.268] | -721.4 | -640.5 |
| 3 | tight | 0.101 | 2.55 | 0.844 | 1.479 | [1.450, 1.509] | +25.8 | +29.4 |
| 4 | aggressive | 0.218 | 3.64 | 0.412 | 0.930 | [0.887, 0.974] | -0.3 | +17.1 |
| 5 | balanced | 0.300 | 2.58 | 0.735 | 1.544 | [1.501, 1.587] | +45.4 | +48.1 |

Slot 0 (balanced) by stage: early 22386 hands, 252.5 bb/100, equity +0.315 buy-ins/tournament [+0.293, +0.337]; middle 30 hands, 111.7 bb/100, equity +0.001 buy-ins/tournament [-0.001, +0.002]; late 85577 hands, 36.3 bb/100, equity +0.182 buy-ins/tournament [+0.151, +0.213]; heads_up 56981 hands, 8.7 bb/100, equity +0.071 buy-ins/tournament [+0.057, +0.084]

Slot 0 by own stack depth: <10bb 32293 hands 5.5 bb/100; 10-20bb 27642 hands 10.0 bb/100; 20-40bb 32573 hands 24.1 bb/100; 40bb+ 72466 hands 110.7 bb/100

### SHARINGAN

digest `8dd40d8f957e96e9`, 74.9 hands per tournament (min 11, max 143), 263 s

| Slot | Agent | Win rate | Avg finish | ITM | Payout return | 95% CI | bb/100 | all-in adj bb/100 |
|---|---|---|---|---|---|---|---|---|
| 0 | sharingan:8090 | 0.255 | 2.60 | 0.756 | 1.495 | [1.455, 1.534] | +27.8 | +30.7 |
| 1 | random | 0.031 | 4.69 | 0.130 | 0.230 | [0.206, 0.253] | -488.6 | -433.8 |
| 2 | station | 0.034 | 4.97 | 0.139 | 0.249 | [0.226, 0.272] | -612.8 | -542.6 |
| 3 | tight | 0.118 | 2.55 | 0.827 | 1.481 | [1.450, 1.512] | +24.9 | +28.5 |
| 4 | aggressive | 0.232 | 3.63 | 0.420 | 0.962 | [0.919, 1.005] | +12.0 | +27.0 |
| 5 | balanced | 0.331 | 2.56 | 0.728 | 1.584 | [1.540, 1.628] | +49.8 | +49.2 |

Slot 0 (sharingan:8090) by stage: early 24880 hands, 102.1 bb/100, equity +0.289 buy-ins/tournament [+0.271, +0.306]; middle 87 hands, 106.1 bb/100, equity +0.002 buy-ins/tournament [+0.001, +0.004]; late 77826 hands, 37.3 bb/100, equity +0.174 buy-ins/tournament [+0.141, +0.208]; heads_up 53911 hands, 4.4 bb/100, equity +0.030 buy-ins/tournament [+0.017, +0.042]

Slot 0 by own stack depth: <10bb 22594 hands 5.4 bb/100; 10-20bb 28071 hands 7.7 bb/100; 20-40bb 35416 hands 18.5 bb/100; 40bb+ 70623 hands 66.5 bb/100

Paired, slot 0 (same seeds, seats and cards):

| Comparison | Payout return diff | 95% CI | Win rate diff | 95% CI | Avg finish diff | 95% CI |
|---|---|---|---|---|---|---|
| E1-A - Balanced (control) | +0.156 | [+0.100, +0.211] | +0.062 | [+0.037, +0.086] | -0.22 | [-0.281, -0.153] |
| E1-A - SHARINGAN | +0.230 | [+0.175, +0.284] | +0.131 | [+0.107, +0.155] | -0.24 | [-0.302, -0.179] |
| Balanced (control) - SHARINGAN | +0.074 | [+0.021, +0.126] | +0.069 | [+0.046, +0.092] | -0.02 | [-0.083, +0.037] |

## e1_table_noante (seed 32, 500 blocks = 3000 tournaments, config noante)

### E1-A

digest `8a4422e4c31baa0a`, 74.6 hands per tournament (min 10, max 154), 120 s

| Slot | Agent | Win rate | Avg finish | ITM | Payout return | 95% CI | bb/100 | all-in adj bb/100 |
|---|---|---|---|---|---|---|---|---|
| 0 | mathematical | 0.380 | 2.39 | 0.751 | 1.695 | [1.651, 1.738] | +84.7 | +90.5 |
| 1 | random | 0.024 | 4.70 | 0.122 | 0.206 | [0.185, 0.227] | -544.9 | -502.2 |
| 2 | station | 0.032 | 5.06 | 0.119 | 0.217 | [0.194, 0.240] | -877.8 | -823.6 |
| 3 | tight | 0.111 | 2.50 | 0.855 | 1.520 | [1.489, 1.551] | +13.3 | +17.1 |
| 4 | aggressive | 0.218 | 3.64 | 0.412 | 0.920 | [0.874, 0.967] | -27.9 | +0.6 |
| 5 | balanced | 0.235 | 2.71 | 0.741 | 1.442 | [1.401, 1.483] | +28.7 | +33.9 |

Slot 0 (mathematical) by stage: early 22378 hands, 263.4 bb/100, equity +0.374 buy-ins/tournament [+0.353, +0.394]; middle 27 hands, 87.6 bb/100, equity +0.000 buy-ins/tournament [-0.000, +0.001]; late 75493 hands, 119.4 bb/100, equity +0.287 buy-ins/tournament [+0.253, +0.321]; heads_up 66812 hands, 6.5 bb/100, equity +0.034 buy-ins/tournament [+0.021, +0.047]

Slot 0 by own stack depth: <10bb 24869 hands 5.2 bb/100; 10-20bb 24493 hands 11.8 bb/100; 20-40bb 33404 hands 29.7 bb/100; 40bb+ 81944 hands 170.0 bb/100

### SHARINGAN

digest `2c1f134cd2eff0c9`, 75.5 hands per tournament (min 10, max 151), 245 s

| Slot | Agent | Win rate | Avg finish | ITM | Payout return | 95% CI | bb/100 | all-in adj bb/100 |
|---|---|---|---|---|---|---|---|---|
| 0 | sharingan:8090 | 0.258 | 2.61 | 0.753 | 1.490 | [1.449, 1.530] | +25.7 | +31.5 |
| 1 | random | 0.030 | 4.66 | 0.142 | 0.243 | [0.220, 0.266] | -458.7 | -413.8 |
| 2 | station | 0.033 | 4.97 | 0.143 | 0.254 | [0.229, 0.279] | -612.2 | -560.8 |
| 3 | tight | 0.138 | 2.49 | 0.841 | 1.537 | [1.503, 1.571] | +22.8 | +25.4 |
| 4 | aggressive | 0.230 | 3.64 | 0.421 | 0.957 | [0.910, 1.003] | -0.6 | +26.5 |
| 5 | balanced | 0.311 | 2.63 | 0.701 | 1.520 | [1.475, 1.565] | +43.4 | +48.3 |

Slot 0 (sharingan:8090) by stage: early 24740 hands, 98.5 bb/100, equity +0.285 buy-ins/tournament [+0.267, +0.304]; middle 71 hands, 7.2 bb/100, equity -0.000 buy-ins/tournament [-0.002, +0.002]; late 77940 hands, 36.9 bb/100, equity +0.182 buy-ins/tournament [+0.149, +0.215]; heads_up 51680 hands, 2.7 bb/100, equity +0.022 buy-ins/tournament [+0.009, +0.035]

Slot 0 by own stack depth: <10bb 21714 hands 3.9 bb/100; 10-20bb 26515 hands 7.7 bb/100; 20-40bb 35661 hands 22.6 bb/100; 40bb+ 70541 hands 61.8 bb/100

Paired, slot 0 (same seeds, seats and cards):

| Comparison | Payout return diff | 95% CI | Win rate diff | 95% CI | Avg finish diff | 95% CI |
|---|---|---|---|---|---|---|
| E1-A - SHARINGAN | +0.205 | [+0.153, +0.258] | +0.122 | [+0.099, +0.145] | -0.22 | [-0.281, -0.158] |

## head_to_head (seed 33, 300 blocks = 1800 tournaments, config standard)

### 3 E1-A v 3 SHARINGAN

digest `6a1661052d7ace47`, 78.2 hands per tournament (min 23, max 145), 364 s

| Slot | Agent | Win rate | Avg finish | ITM | Payout return | 95% CI | bb/100 | all-in adj bb/100 |
|---|---|---|---|---|---|---|---|---|
| 0 | mathematical | 0.165 | 3.65 | 0.459 | 0.935 | [0.885, 0.984] | -10.2 | -7.1 |
| 1 | sharingan:8090 | 0.172 | 3.32 | 0.552 | 1.088 | [1.037, 1.139] | -3.3 | -3.5 |
| 2 | mathematical | 0.172 | 3.63 | 0.468 | 0.958 | [0.910, 1.005] | -5.6 | -5.9 |
| 3 | sharingan:8090 | 0.163 | 3.38 | 0.531 | 1.042 | [0.994, 1.090] | -5.9 | -4.5 |
| 4 | mathematical | 0.159 | 3.64 | 0.461 | 0.933 | [0.884, 0.982] | -10.2 | -9.5 |
| 5 | sharingan:8090 | 0.169 | 3.38 | 0.531 | 1.045 | [0.995, 1.094] | -5.7 | -3.4 |

Slot 0 (mathematical) by stage: early 41630 hands, -4.9 bb/100, equity -0.025 buy-ins/tournament [-0.054, +0.004]; middle 5604 hands, 3.2 bb/100, equity -0.004 buy-ins/tournament [-0.023, +0.015]; late 17722 hands, 1.6 bb/100, equity -0.027 buy-ins/tournament [-0.061, +0.006]; heads_up 15763 hands, -2.2 bb/100, equity -0.009 buy-ins/tournament [-0.023, +0.005]

Slot 0 by own stack depth: <10bb 10607 hands 0.1 bb/100; 10-20bb 13592 hands 3.9 bb/100; 20-40bb 19020 hands 3.2 bb/100; 40bb+ 37500 hands -8.2 bb/100

Team payout return (each agent's three copies together; the two add up to 2):

- E1-A (slots 0,2,4): 0.942 [0.918, 0.965]
- SHARINGAN (slots 1,3,5): 1.058 [1.035, 1.082]

## symmetric (seed 34, 300 blocks = 1800 tournaments, config standard)

### 6 x E1-A

digest `99ab28e44e7f35e0`, 70.5 hands per tournament (min 22, max 149), 170 s

| Slot | Agent | Win rate | Avg finish | ITM | Payout return | 95% CI | bb/100 | all-in adj bb/100 |
|---|---|---|---|---|---|---|---|---|
| 0 | mathematical | 0.179 | 3.47 | 0.509 | 1.030 | [0.984, 1.076] | -6.2 | -6.2 |
| 1 | mathematical | 0.168 | 3.51 | 0.496 | 1.003 | [0.955, 1.051] | -8.4 | -7.0 |
| 2 | mathematical | 0.172 | 3.49 | 0.496 | 0.999 | [0.952, 1.045] | -6.0 | -6.4 |
| 3 | mathematical | 0.162 | 3.48 | 0.504 | 1.005 | [0.961, 1.049] | -9.9 | -6.6 |
| 4 | mathematical | 0.144 | 3.54 | 0.493 | 0.951 | [0.904, 0.998] | -16.2 | -11.9 |
| 5 | mathematical | 0.176 | 3.51 | 0.502 | 1.012 | [0.964, 1.060] | -9.1 | -6.6 |

Slot 0 (mathematical) by stage: early 35588 hands, 5.4 bb/100, equity +0.010 buy-ins/tournament [-0.017, +0.038]; middle 2655 hands, 0.0 bb/100, equity -0.001 buy-ins/tournament [-0.015, +0.013]; late 18246 hands, 3.3 bb/100, equity +0.014 buy-ins/tournament [-0.016, +0.045]; heads_up 18715 hands, 1.3 bb/100, equity +0.007 buy-ins/tournament [-0.007, +0.021]

Slot 0 by own stack depth: <10bb 8855 hands -0.7 bb/100; 10-20bb 11238 hands -4.1 bb/100; 20-40bb 16909 hands 3.2 bb/100; 40bb+ 38202 hands 7.2 bb/100

### 6 x SHARINGAN

digest `5c0b0b5309e26b33`, 82.5 hands per tournament (min 33, max 120), 491 s

| Slot | Agent | Win rate | Avg finish | ITM | Payout return | 95% CI | bb/100 | all-in adj bb/100 |
|---|---|---|---|---|---|---|---|---|
| 0 | sharingan:8090 | 0.169 | 3.49 | 0.507 | 1.017 | [0.968, 1.066] | -4.1 | -2.1 |
| 1 | sharingan:8090 | 0.163 | 3.48 | 0.509 | 1.009 | [0.962, 1.057] | -4.6 | -3.6 |
| 2 | sharingan:8090 | 0.171 | 3.50 | 0.502 | 1.001 | [0.950, 1.052] | -7.7 | -7.1 |
| 3 | sharingan:8090 | 0.167 | 3.46 | 0.510 | 1.016 | [0.969, 1.063] | -2.6 | -2.9 |
| 4 | sharingan:8090 | 0.157 | 3.55 | 0.486 | 0.963 | [0.913, 1.012] | -7.2 | -4.6 |
| 5 | sharingan:8090 | 0.172 | 3.52 | 0.487 | 0.993 | [0.944, 1.043] | -5.4 | -5.3 |

Slot 0 (sharingan:8090) by stage: early 45177 hands, -0.6 bb/100, equity -0.005 buy-ins/tournament [-0.033, +0.022]; middle 5867 hands, 0.5 bb/100, equity -0.002 buy-ins/tournament [-0.021, +0.017]; late 17994 hands, 4.7 bb/100, equity +0.023 buy-ins/tournament [-0.012, +0.058]; heads_up 22251 hands, 0.0 bb/100, equity +0.001 buy-ins/tournament [-0.014, +0.017]

Slot 0 by own stack depth: <10bb 15516 hands 3.0 bb/100; 10-20bb 15777 hands 1.6 bb/100; 20-40bb 21731 hands -0.4 bb/100; 40bb+ 38265 hands -0.0 bb/100

