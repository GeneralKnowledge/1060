## Stage 1: where the GTX 1060 waits (bonsai_pascal, one decode token)

### Ternary-Bonsai-2-9B-Q2_0

- Decode token: **16.95 ms** (59.0 tok/s) on the normal path; 16.88 ms with a timestamp after each of 324 launches (timer step 2592 ns).
- Weight streaming (mat-vec): 14.27 ms, 85% of GPU time, 2.23 GB at **156 GB/s** (peak ~182; at 170 GB/s it would take 13.12 ms).
- Other kernels: 2.55 ms (15%) over 195 launches.
- Launch floor: 1.37 us per launch (empty-ish kernel, host clock; 1.92 with timestamps) x 324 launches = **0.44 ms (3% of the token)**.
- Host/submit gap: +0.07 ms (plain token minus profiled GPU timeline).
- Roofline: all weights once at 182 GB/s = 12.25 ms (82 tok/s ceiling); the engine is at 72% of it.

| kernel | launches | us/token | share | weight GB/s | us each |
|---|---:|---:|---:|---:|---:|
| k_q2_r4 | 64 | 8344 | 49.6% | 161 | 130.4 |
| k_q2_add | 64 | 4233 | 25.2% | 143 | 66.1 |
| k_q2_argmax | 1 | 1697 | 10.1% | 169 | 1696.8 |
| k_prep2 | 129 | 1364 | 8.1% |  | 10.6 |
| k_delta | 24 | 944 | 5.6% |  | 39.3 |
| k_conv | 24 | 109 | 0.7% |  | 4.5 |
| k_attn256 | 8 | 84 | 0.5% |  | 10.6 |
| k_qk_rope256 | 8 | 35 | 0.2% |  | 4.4 |
| k_embed_q2 | 1 | 15 | 0.1% |  | 15.1 |
| k_finalize | 1 | 3 | 0.0% |  | 2.7 |

| layer type | layers | us per layer | weight MB per layer | GB/s incl. small kernels |
|---|---:|---:|---:|---:|
| deltanet | 24 | 484 | 61.3 | 127 |
| attention | 8 | 437 | 59.0 | 135 |

Slowest non-mat-vec launches: k_delta L4 40 us, k_delta L20 40 us, k_delta L8 40 us, k_delta L0 40 us, k_delta L12 40 us, k_delta L21 40 us

