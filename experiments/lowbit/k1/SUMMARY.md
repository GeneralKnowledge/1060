# K1: one-token mat-vec bandwidth per weight format on the GTX 1060 (PrismML fork d7b2896)

Run 2026-12-05 13:28 UTC by Reuben over SSH, GPU idle (2 MiB used). Command: `test-backend-ops perf -b CUDA0 -o MUL_MAT -p 'n=1,'`. Raw output: `perf_n1.txt` on the laptop.
GB/s = weight bytes (m*k*bits/8) / time. Activation bytes ignored (<1%). Card peak is about 192 GB/s.

| type | bits/weight | m x k (27B role) | us | GB/s | % of 192 |
|---|---|---|---|---|---|
| ptq1_0 | 1.750 | 17408 x 5120 (ffn_up/gate) | 276 | 71 | 37% |
| ptq1_0 | 1.750 | 5120 x 17408 (ffn_down) | 393 | 50 | 26% |
| ptq1_0 | 1.750 | 10240 x 5120 (attn_qkv) | 163 | 70 | 37% |
| ptq1_0 | 1.750 | 12288 x 5120 (attn_q) | 196 | 70 | 37% |
| ptq1_0 | 1.750 | 6144 x 5120 (attn_gate) | 101 | 68 | 36% |
| ptq1_0 | 1.750 | 5120 x 6144 (ssm_out) | 88 | 78 | 41% |
| ptq1_0 | 1.750 | 4096 x 14336 (-) | 148 | 87 | 45% |
| pq2_0 | 2.125 | 17408 x 5120 (ffn_up/gate) | 197 | 120 | 62% |
| pq2_0 | 2.125 | 5120 x 17408 (ffn_down) | 199 | 119 | 62% |
| pq2_0 | 2.125 | 10240 x 5120 (attn_qkv) | 121 | 115 | 60% |
| pq2_0 | 2.125 | 248320 x 4096 (lm_head (9B)) | 2214 | 122 | 64% |
| q4_0 | 4.500 | 17408 x 5120 (ffn_up/gate) | 419 | 120 | 62% |
| q4_0 | 4.500 | 5120 x 17408 (ffn_down) | 396 | 127 | 66% |
| q4_0 | 4.500 | 10240 x 5120 (attn_qkv) | 248 | 119 | 62% |
| q8_0 | 8.500 | 17408 x 5120 (ffn_up/gate) | 697 | 136 | 71% |
| q8_0 | 8.500 | 5120 x 17408 (ffn_down) | 694 | 136 | 71% |
| q8_0 | 8.500 | 10240 x 5120 (attn_qkv) | 412 | 135 | 70% |

## Reading

- Q8_0 reaches about 136 GB/s (71%), Q4_0 and PQ2_0 about 120 GB/s (62%). Those kernels are close to memory-bound.
- PTQ1_0 reaches only 50-71 GB/s (26-37%). It is decode-bound: in wall time PQ2_0 is 1.4x faster on ffn_up and 2.0x faster on ffn_down although it reads 21% more bytes.
- ffn_down (k = 17408) is the worst PTQ1_0 shape at 50 GB/s.
- Target: a Pascal PTQ1_0 mat-vec at PQ2_0's ~120 GB/s would cut the 27B's PTQ1_0 mat-vec time by about 1.7-2.4x. Estimate for the 27B: from about 114 to about 75 ms per token, so 8.3 to roughly 12-13 tok/s, if mat-vec is most of the GPU time (not yet measured).
- The decode is the base-3 recurrence (5 trits per byte, multiply by 3 and shift per trit). First thing to try: a 256-entry shared-memory table from byte to 5 int8 trits, so each byte costs one lookup instead of five multiplies.
