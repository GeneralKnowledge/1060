# Paired benchmark: chess NNUE + poker

CPU: Intel(R) Xeon(R) Processor @ 2.30GHz, 4 threads, torch 2.16.0+cu132

## chess_nnue_nn-37f18f62d772

`{"net_sha256_12": "37f18f62d772", "synthetic": false, "l1": 128, "positions": 41903, "position_source": "Stockfish 18 search dump search_evals_bench_d13.tsv.xz", "position_seed": 7, "python_featurise_us_per_position": 27.8, "exact_limit": 16777216}`

**exact** correctness PASS: mismatches 0, engine_mismatches 0, items 41903, reference_seconds 2.656

| batch | CPU e2e items/s | CPU us/call |
|---:|---:|---:|
| 1 | 5,486 | 182.29 |
| 8 | 38,541 | 207.57 |
| 32 | 110,943 | 288.44 |
| 128 | 226,170 | 565.94 |
| 512 | 360,279 | 1421.12 |
| 2048 | 659,680 | 3104.54 |
| 8192 | 752,321 | 10888.97 |
| 32768 | 301,479 | 108690.79 |

Native CPU reference: 4,052,274 items/s (Stockfish 18 incremental small-net eval 987.1 ns x 4 threads); best torch CPU 752,321 items/s.

**float32** correctness PASS: max_abs_diff 0.000244140625, output_scale 6782.3, items 41903, reference_seconds 3.462

| batch | CPU e2e items/s | CPU us/call |
|---:|---:|---:|
| 1 | 5,756 | 173.73 |
| 8 | 39,004 | 205.11 |
| 32 | 134,012 | 238.78 |
| 128 | 98,544 | 1298.92 |
| 512 | 634,263 | 807.24 |
| 2048 | 1,057,346 | 1936.92 |
| 8192 | 1,040,786 | 7870.98 |
| 32768 | 485,665 | 67470.42 |

Native CPU reference: 4,052,274 items/s (Stockfish 18 incremental small-net eval 987.1 ns x 4 threads); best torch CPU 1,057,346 items/s.

## chess_nnue_synthetic_L1_512

`{"net_sha256_12": null, "synthetic": true, "l1": 512, "positions": 16384, "position_source": "seeded random play", "position_seed": 7, "python_featurise_us_per_position": 30.6, "exact_limit": 16777216}`

**exact** correctness PASS: mismatches 0, items 16384, reference_seconds 0.531

| batch | CPU e2e items/s | CPU us/call |
|---:|---:|---:|
| 1 | 5,206 | 192.08 |
| 8 | 29,305 | 272.99 |
| 32 | 66,099 | 484.12 |
| 128 | 106,115 | 1206.24 |
| 512 | 209,879 | 2439.5 |
| 2048 | 206,210 | 9931.63 |
| 8192 | 86,366 | 94852.41 |
| 32768 | 84,027 | 389968.73 |

## chess_nnue_synthetic_L1_1024

`{"net_sha256_12": null, "synthetic": true, "l1": 1024, "positions": 16384, "position_source": "seeded random play", "position_seed": 7, "python_featurise_us_per_position": 30.8, "exact_limit": 16777216}`

**exact** correctness PASS: mismatches 0, items 16384, reference_seconds 1.627

| batch | CPU e2e items/s | CPU us/call |
|---:|---:|---:|
| 1 | 4,810 | 207.89 |
| 8 | 22,793 | 350.99 |
| 32 | 43,424 | 736.92 |
| 128 | 80,738 | 1585.37 |
| 512 | 116,247 | 4404.42 |
| 2048 | 55,860 | 36663.02 |
| 8192 | 45,089 | 181686.25 |
| 32768 | 47,677 | 687295.24 |

## poker_policy_ppo_s48

`{"checkpoint": "ppo_s48.npz", "checkpoint_sha256_12": "66541959a50b", "feature_samples": 48, "synthetic": false, "hidden": 128, "decisions": 60940, "population": 16, "population_seed": 11}`

**fp32** correctness PASS: max_abs_prob 9.834766387939453e-07, max_abs_value 9.5367431640625e-07, argmax_exact 60928, argmax_near_tie 0, argmax_genuine 0, illegal_mass 0.0, items 60928, reference_seconds 0.089

| batch | CPU e2e items/s | CPU us/call |
|---:|---:|---:|
| 1 | 28,532 | 35.05 |
| 16 | 288,254 | 55.51 |
| 64 | 715,901 | 89.4 |
| 256 | 1,534,212 | 166.86 |
| 1024 | 3,413,154 | 300.02 |
| 4096 | 3,785,243 | 1082.1 |
| 16384 | 4,055,805 | 4039.64 |
| 65536 | 1,856,139 | 35307.7 |

**pop16** correctness PASS: max_abs_prob 7.748603820800781e-07, max_abs_value 1.9073486328125e-06, argmax_exact 60928, argmax_near_tie 0, argmax_genuine 0, illegal_mass 0.0, items 60928, reference_seconds 0.099

| batch | CPU e2e items/s | CPU us/call |
|---:|---:|---:|
| 16 | 239,926 | 66.69 |
| 64 | 664,658 | 96.29 |
| 256 | 1,455,285 | 175.91 |
| 1024 | 3,098,790 | 330.45 |
| 4096 | 3,708,435 | 1104.51 |
| 16384 | 3,854,438 | 4250.68 |
| 65536 | 1,842,203 | 35574.81 |

`{"golden": {"bc_outputs_max_abs_prob": 0.0, "bc_outputs_max_abs_value": 0.0}, "decision_cost_cpu": {"equity_samples": 48, "equity_us_per_decision": 110.4, "numpy_forward_batch1_us": 9.7, "forward_share_of_decision": 0.081}}`

## poker_policy_synthetic_h512

`{"checkpoint": "ppo_s48.npz", "checkpoint_sha256_12": "66541959a50b", "feature_samples": 48, "synthetic": true, "hidden": 512, "decisions": 60940, "population": 16, "population_seed": 11}`

**fp32** correctness PASS: max_abs_prob 2.980232238769531e-07, max_abs_value 9.5367431640625e-07, argmax_exact 60928, argmax_near_tie 0, argmax_genuine 0, illegal_mass 0.0, items 60928, reference_seconds 0.444

| batch | CPU e2e items/s | CPU us/call |
|---:|---:|---:|
| 1 | 18,857 | 53.03 |
| 16 | 153,341 | 104.34 |
| 64 | 243,095 | 263.27 |
| 256 | 418,541 | 611.65 |
| 1024 | 698,438 | 1466.13 |
| 4096 | 704,197 | 5816.55 |
| 16384 | 487,082 | 33637.05 |
| 65536 | 400,438 | 163660.78 |

## poker_policy_synthetic_h2048

`{"checkpoint": "ppo_s48.npz", "checkpoint_sha256_12": "66541959a50b", "feature_samples": 48, "synthetic": true, "hidden": 2048, "decisions": 60940, "population": 16, "population_seed": 11}`

**fp32** correctness PASS: max_abs_prob 5.960464477539062e-07, max_abs_value 1.817941665649414e-06, argmax_exact 60927, argmax_near_tie 1, argmax_genuine 0, illegal_mass 0.0, items 60928, reference_seconds 3.029

| batch | CPU e2e items/s | CPU us/call |
|---:|---:|---:|
| 1 | 2,724 | 367.12 |
| 16 | 18,691 | 856.03 |
| 64 | 39,714 | 1611.54 |
| 256 | 58,019 | 4412.34 |
| 1024 | 58,635 | 17463.91 |
| 4096 | 55,242 | 74147.11 |
| 16384 | 50,094 | 327065.47 |
| 65536 | 48,577 | 1349110.84 |

## poker_hand_eval_7card

`{"hands": 1000000, "seed": 21, "enriched_rare_categories": "3% (SF, quads, FH)"}`

**exact** correctness PASS: tie_mismatches 0, order_violations 0, distinct_keys 4824, distinct_ranks 4824, items 1000000, reference_seconds 0.878

| batch | CPU e2e items/s | CPU us/call |
|---:|---:|---:|
| 1 | 2,485 | 402.43 |
| 16 | 37,379 | 428.05 |
| 64 | 138,685 | 461.48 |
| 256 | 318,183 | 804.57 |
| 1024 | 670,470 | 1527.29 |
| 4096 | 1,168,012 | 3506.81 |
| 16384 | 1,664,133 | 9845.37 |
| 65536 | 1,741,625 | 37629.23 |

Native CPU reference: 4,555,809 items/s (lab phevaluator ev() via Python x 4 threads); best torch CPU 1,741,625 items/s.

## poker_equity_s48

`{"spots": 4096, "samples": 48, "seed": 31, "hand_evals_per_spot_max": 288}`

**exact** correctness PASS: mismatched_spots 0, items 4096, reference_seconds 0.387

| batch | CPU e2e items/s | CPU us/call |
|---:|---:|---:|
| 1 | 332 | 3009.94 |
| 8 | 1,488 | 5376.36 |
| 32 | 2,838 | 11275.58 |
| 128 | 4,758 | 26900.51 |
| 512 | 5,366 | 95413.84 |
| 2048 | 6,070 | 337392.41 |
| 4096 | 5,106 | 802131.67 |

Native CPU reference: 36,232 items/s (lab equity() 110.4 us x 4 threads); best torch CPU 6,070 items/s.

## Stockfish 18 anchor (bench, depth 13)

`{"threads_1": {"nodes": 2532254, "nps": 761809, "ns_per_node": 1312.7}, "threads_4": {"nodes": 9148478, "nps": 3270818, "ns_per_node": 305.7}, "bench_signature": 2050811}`

## Chess: evaluation inside real search (patched Stockfish 18, 1 thread)

| engine | nodes/s | eval calls/node | ns per eval | eval share of search |
|---|---:|---:|---:|---:|
| default_nets | 716,315 | 0.44 | 1847.9 | 57% |
| small_net_only | 1,023,746 | 0.48 | 987.1 | 50% |

Bound: with evaluation free, small-net search could reach at most 2,148,412 nodes/s (2.02x).

Best-case search speed if every evaluation went to this backend in batches of b (alpha-beta cannot actually batch without losing pruning, so this is an upper bound):

| backend | b=1 | b=8 | b=32 | b=128 | b=512 |
|---|---:|---:|---:|---:|---:|
| CPU torch | 11,339 (182,290 ns/pos) | 77,210 (25,946 ns/pos) | 208,196 (9,014 ns/pos) | 385,627 (4,421 ns/pos) | 555,192 (2,776 ns/pos) |

## Poker: table simulation (lab simulator, PokerKit)

| lineup | workers | hands/s | decisions/s |
|---|---:|---:|---:|
| engine_only (all check/call) | 1 | 122.8 | 2948.3 |
| engine_only (all check/call) | 4 | 374.2 | 8980.4 |
| E1 lineup (MC-equity agents) | 1 | 178.9 | 2657.5 |
| E1 lineup (MC-equity agents) | 4 | 453.3 | 6725.9 |
| neural x6 (ppo_s48, 48 equity samples) | 1 | 293.5 | 2462.5 |
| neural x6 (ppo_s48, 48 equity samples) | 4 | 545.3 | 5622.6 |

Where one table's time goes (neural lineup, 1 worker): `{"rules engine + runner (PokerKit, not agent)": 0.346, "equity (phevaluator MC, 48 samples)": 0.516, "other features": 0.092, "policy network forward": 0.021, "rest of agent": 0.025}`

## Gates

| gate | result | detail |
|---|---|---|
| G0 correctness CPU chess_nnue_nn-37f18f62d772/exact | PASS | bit-identical psqt and positional outputs vs lab SmallNet.forward_int (Stockfish integer path) and vs Stockfish 18's own outputs logged during search |
| G1/G2/G4 chess_nnue_nn-37f18f62d772/exact | NOT RUN | no GPU result yet |
| G0 correctness CPU chess_nnue_nn-37f18f62d772/float32 | PASS | float path vs lab SmallNet.forward, rel tol 1e-4 |
| G1/G2/G4 chess_nnue_nn-37f18f62d772/float32 | NOT RUN | no GPU result yet |
| G0 correctness CPU chess_nnue_synthetic_L1_512/exact | PASS | bit-identical psqt and positional outputs vs CPU exact model |
| G1/G2/G4 chess_nnue_synthetic_L1_512/exact | NOT RUN | no GPU result yet |
| G0 correctness CPU chess_nnue_synthetic_L1_1024/exact | PASS | bit-identical psqt and positional outputs vs CPU exact model |
| G1/G2/G4 chess_nnue_synthetic_L1_1024/exact | NOT RUN | no GPU result yet |
| G0 correctness CPU poker_policy_ppo_s48/fp32 | PASS | masked probs + value vs lab numpy forward (tol p 1e-05, v 0.0001); argmax flips split near-tie (top-2 gap < 0.001) / genuine |
| G1/G2/G4 poker_policy_ppo_s48/fp32 | NOT RUN | no GPU result yet |
| G0 correctness CPU poker_policy_ppo_s48/pop16 | PASS | masked probs + value vs lab numpy forward (tol p 1e-05, v 0.0001); argmax flips split near-tie (top-2 gap < 0.001) / genuine |
| G1/G2/G4 poker_policy_ppo_s48/pop16 | NOT RUN | no GPU result yet |
| G0 correctness CPU poker_policy_synthetic_h512/fp32 | PASS | masked probs + value vs lab numpy forward (tol p 1e-05, v 0.0001); argmax flips split near-tie (top-2 gap < 0.001) / genuine |
| G1/G2/G4 poker_policy_synthetic_h512/fp32 | NOT RUN | no GPU result yet |
| G0 correctness CPU poker_policy_synthetic_h2048/fp32 | PASS | masked probs + value vs lab numpy forward (tol p 1e-05, v 0.0001); argmax flips split near-tie (top-2 gap < 0.001) / genuine |
| G1/G2/G4 poker_policy_synthetic_h2048/fp32 | NOT RUN | no GPU result yet |
| G0 correctness CPU poker_hand_eval_7card/exact | PASS | order isomorphism with phevaluator ranks (equal keys <=> equal ranks; reversed order) |
| G1/G2/G4 poker_hand_eval_7card/exact | NOT RUN | no GPU result yet |
| G0 correctness CPU poker_equity_s48/exact | PASS | integer pot shares x 60 identical to the lab's equity loop on the same draws |
| G1/G2/G4 poker_equity_s48/exact | NOT RUN | no GPU result yet |
