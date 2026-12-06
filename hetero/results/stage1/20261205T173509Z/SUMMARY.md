## Stage 1: where the GTX 1060 waits (bonsai_pascal, one decode token)

### Ternary-Bonsai-2-9B-Q2_0

- Decode token: **17.18 ms** (58.2 tok/s) on the normal path; 16.88 ms with a timestamp after each of 324 launches (timer step 2656 ns).
- Weight streaming (mat-vec): 14.31 ms, 85% of GPU time, 2.23 GB at **156 GB/s** (peak ~182; at 170 GB/s it would take 13.12 ms).
- Other kernels: 2.58 ms (15%) over 195 launches.
- Launch floor: 1.50 us per launch (empty-ish kernel, host clock; 2.08 with timestamps) x 324 launches = **0.49 ms (3% of the token)**.
- Host/submit gap: +0.30 ms (plain token minus profiled GPU timeline).
- Roofline: all weights once at 182 GB/s = 12.25 ms (82 tok/s ceiling); the engine is at 71% of it.

| kernel | launches | us/token | share | weight GB/s | us each |
|---|---:|---:|---:|---:|---:|
| k_q2_r4 | 64 | 8364 | 49.5% | 160 | 130.7 |
| k_q2_add | 64 | 4254 | 25.2% | 142 | 66.5 |
| k_q2_argmax | 1 | 1697 | 10.0% | 169 | 1696.6 |
| k_prep2 | 129 | 1379 | 8.2% |  | 10.7 |
| k_delta | 24 | 952 | 5.6% |  | 39.6 |
| k_conv | 24 | 112 | 0.7% |  | 4.7 |
| k_attn256 | 8 | 87 | 0.5% |  | 10.9 |
| k_qk_rope256 | 8 | 36 | 0.2% |  | 4.5 |
| k_embed_q2 | 1 | 15 | 0.1% |  | 15.3 |
| k_finalize | 1 | 3 | 0.0% |  | 2.8 |

| layer type | layers | us per layer | weight MB per layer | GB/s incl. small kernels |
|---|---:|---:|---:|---:|
| deltanet | 24 | 486 | 61.3 | 126 |
| attention | 8 | 439 | 59.0 | 134 |

Slowest non-mat-vec launches: k_delta L4 40 us, k_delta L8 40 us, k_delta L16 40 us, k_delta L0 40 us, k_delta L20 40 us, k_delta L13 40 us

