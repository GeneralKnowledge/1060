## Stage 1: where the GTX 1060 waits (bonsai_pascal, one decode token)

### Ternary-Bonsai-2-4B-Q2_0

- Decode token: **12.53 ms** (79.8 tok/s) on the normal path; 12.20 ms with a timestamp after each of 324 launches (timer step 2976 ns).
- Weight streaming (mat-vec): 9.34 ms, 77% of GPU time, 1.18 GB at **126 GB/s** (peak ~182; at 170 GB/s it would take 6.95 ms).
- Other kernels: 2.86 ms (23%) over 195 launches.
- Launch floor: 1.51 us per launch (empty-ish kernel, host clock; 2.08 with timestamps) x 324 launches = **0.49 ms (4% of the token)**.
- Host/submit gap: +0.32 ms (plain token minus profiled GPU timeline).
- Roofline: all weights once at 182 GB/s = 6.49 ms (154 tok/s ceiling); the engine is at 52% of it.

| kernel | launches | us/token | share | weight GB/s | us each |
|---|---:|---:|---:|---:|---:|
| k_q2_r4 | 64 | 5472 | 44.9% | 127 | 85.5 |
| k_q2_add | 64 | 2535 | 20.8% | 121 | 39.6 |
| k_prep | 129 | 1715 | 14.1% |  | 13.3 |
| k_q2_argmax | 1 | 1334 | 10.9% | 134 | 1334.4 |
| k_delta | 24 | 888 | 7.3% |  | 37.0 |
| k_conv | 24 | 115 | 0.9% |  | 4.8 |
| k_attn256 | 8 | 87 | 0.7% |  | 10.9 |
| k_qk_rope256 | 8 | 37 | 0.3% |  | 4.6 |
| k_embed_q2 | 1 | 11 | 0.1% |  | 10.9 |
| k_finalize | 1 | 3 | 0.0% |  | 3.0 |

| layer type | layers | us per layer | weight MB per layer | GB/s incl. small kernels |
|---|---:|---:|---:|---:|
| deltanet | 24 | 348 | 31.7 | 91 |
| attention | 8 | 309 | 30.2 | 98 |

Slowest non-mat-vec launches: k_delta L10 38 us, k_delta L22 37 us, k_delta L29 37 us, k_delta L6 37 us, k_delta L8 37 us, k_delta L14 37 us

