## Stage 1: where the GTX 1060 waits (bonsai_pascal, one decode token)

### Ternary-Bonsai-2-9B-Q2_0

- Decode token: **17.57 ms** (56.9 tok/s) on the normal path; 17.32 ms with a timestamp after each of 324 launches (timer step 2528 ns).
- Weight streaming (mat-vec): 14.07 ms, 81% of GPU time, 2.23 GB at **158 GB/s** (peak ~182; at 170 GB/s it would take 13.12 ms).
- Other kernels: 3.24 ms (19%) over 195 launches.
- Launch floor: 1.38 us per launch (empty-ish kernel, host clock; 1.95 with timestamps) x 324 launches = **0.45 ms (3% of the token)**.
- Host/submit gap: +0.25 ms (plain token minus profiled GPU timeline).
- Roofline: all weights once at 182 GB/s = 12.25 ms (82 tok/s ceiling); the engine is at 70% of it.

| kernel | launches | us/token | share | weight GB/s | us each |
|---|---:|---:|---:|---:|---:|
| k_q2_r4 | 64 | 8222 | 47.5% | 163 | 128.5 |
| k_q2_add | 64 | 4181 | 24.1% | 144 | 65.3 |
| k_prep | 129 | 2064 | 11.9% |  | 16.0 |
| k_q2_argmax | 1 | 1668 | 9.6% | 172 | 1668.4 |
| k_delta | 24 | 935 | 5.4% |  | 39.0 |
| k_conv | 24 | 110 | 0.6% |  | 4.6 |
| k_attn256 | 8 | 82 | 0.5% |  | 10.3 |
| k_qk_rope256 | 8 | 33 | 0.2% |  | 4.2 |
| k_embed_q2 | 1 | 14 | 0.1% |  | 14.2 |
| k_finalize | 1 | 3 | 0.0% |  | 2.6 |

| layer type | layers | us per layer | weight MB per layer | GB/s incl. small kernels |
|---|---:|---:|---:|---:|
| deltanet | 24 | 500 | 61.3 | 123 |
| attention | 8 | 453 | 59.0 | 130 |

Slowest non-mat-vec launches: k_delta L30 40 us, k_delta L4 39 us, k_delta L28 39 us, k_delta L2 39 us, k_delta L18 39 us, k_delta L21 39 us

