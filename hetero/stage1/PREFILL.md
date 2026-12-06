# Batched prefill (Bonsai-2-9B Q2_0, GTX 1060 Max-Q)

The prompt runs through the layers 16 tokens per pass. Each pass uses a Q2_0 dp4a GEMM
(`experiments/llmasm/bonsai/prefill_kernels.cuh`) and writes the one-token path's conv state, DeltaNet
state and KV cache directly, so decode continues unchanged. The builder is in `prefill_build.h`, which the
server front end shares. It is on by default for Q2_0 models (`BONSAI_PREFILL=16`; `0` = token by token).

## Result (2026-12-06, commit d206eca, `run_prefill.sh`, median of runs 2-3)

| 256-token prompt | TTFT | prompt tok/s | 64 generated ids vs token by token |
|---|---|---|---|
| token by token | 4.19 s | 61 | - |
| prefill T=16 (default), repetitive prompt | **0.86 s** | 299 | identical |
| prefill T=16 (default), varied prompt | **0.86 s** | 297 | identical |
| llama.cpp CUDA (same GGUF, llama-bench pp256) | 1.58 s | 161.5 | - |

pp512 on llama.cpp: 180.3 tok/s. Decode is unchanged at 60.3 tok/s.

Layer check at the last of 37 prompt tokens: prefill differs from token by token by at most 3.3% (T=16)
and 10.7% (T=8). The noise floor is 16.3%: token by token with the old prep kernel differs from the
default that much, through float summation order alone. Argmax is the same everywhere.

## Where a 16-token pass goes (BONSAI_PF_PROFILE, 52.2 ms on the GPU)

| kernel | share |
|---|---|
| GEMM, y = Wx (k_q2g16w4_set) | 54.5% |
| GEMM, y += Wx (k_q2g16w4_add) | 30.7% |
| DeltaNet state update (k_delta_pf3, k_delta_pf2 measured the same) | 9.7% |
| prep: RMSNorm + Hadamard + int8 (k_prep_cols3) | 3.5% |
| conv, attention, gated norm, rest | ~1.5% |

The GEMM is now 85% of the pass. It runs at about 45% of the dp4a peak, and that is close to its ceiling
with per-32 activation scales: the conversion and scaling around every 8 dp4a take ~40% of its
instructions. Coarser activation scales would be faster but change the output. Parked by the user
(2026-12-06): revisit only with an equal-quality check (GSM8K, code) and a worthwhile speedup.

## Steps that got here (each an interleaved A/B in run_prefill.sh, same ids)

| change | 256-token TTFT |
|---|---|
| v1 GEMM (activations read from global memory), T=8 | 2.77 s |
| v2: activation chunk staged in shared memory, next weights prefetched | 1.18 s |
| no I2F in the inner loop (dp4a seeded with 1.5·2^23 bits, one exact FADD) | 1.16 s |
| k_delta_pf2: state-free work for all tokens up front, 3 syncs per token instead of ~12 | 1.09 s |
| GEMM with 4 row groups per CTA (activations staged once per 256 rows, BONSAI_PF_WR) | -86 ms alone |
| prep with 1 CTA per column chunk instead of 8 (BONSAI_PF_PREP_G) | -84 ms alone |
| all of the above | 0.91 s |
| prep as 64 x 64 row + column FWHTs (k_prep_cols3) instead of 64-term sums per output | **0.86 s** |

Non-default variants can diverge from token by token at generated tokens 43-44 of the varied prompt.
That is a near-tie flipped by rounding order (see the token-102 drift analysis in
`experiments/llmasm/bonsai/RESULTS.md`).

## Host CPU

The engine is C plus CUDA C, with no handwritten asm. Decode costs ~0.25 µs of host time per token: the
whole token sequence is queued at once, and argmax runs on the GPU. The wait loop used to spin a core at
100%. It now sleep-polls every 50 µs (`NVP_WAIT_US`, 0 = spin), with the same prefill, decode and MTP
speed (85.6 tok/s) at 6-10% of one core.
