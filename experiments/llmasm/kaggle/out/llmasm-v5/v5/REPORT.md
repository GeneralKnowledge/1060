# Kaggle T4 bundle v5 report

- Commit 497b73fbf3224e58b18d34206f068f94646554c3 (HEAD), tree hash 20922f3958516dd0, manifest 2026-12-07T04:30:31Z
- GPU 0, Tesla T4, 00000000:00:04.0, 580.178.04, 90.04.A7.00.01, 15360 MiB, 1590 MHz, 5001 MHz, 70.00 W, 36
- GPU 1, Tesla T4, 00000000:00:05.0, 580.178.04, 90.04.A7.00.01, 15360 MiB, 1590 MHz, 5001 MHz, 70.00 W, 41
- Model Qwen3-0.6B-Q8_0.gguf: 0.64 GB, sha256 9465e63a22add535, unknown
- Model Ternary-Bonsai-2-27B-Q2_0.gguf: 7.63 GB, sha256 4f99aed01b8a877e, prism-ml/Ternary-Bonsai-2-27B-gguf@839bd57023c1558945afea70a74fa83c054f35f9/Ternary-Bonsai-2-27B-Q2_0.gguf
- Model Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf: 2.68 GB, sha256 c79fcdfaf6b7bf47, prism-ml/Ternary-Bonsai-2-9B-gguf@82265ccc78ddaac4700286a35e9badcc32376dd9/Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf
- Model Ternary-Bonsai-2-9B-Q2_0.gguf: 2.56 GB, sha256 1f884aa56aacd2bb, prism-ml/Ternary-Bonsai-2-9B-gguf@82265ccc78ddaac4700286a35e9badcc32376dd9/Ternary-Bonsai-2-9B-Q2_0.gguf
- Experiments: 10 PASS, 4 FAIL
- Id checks over all experiments (each counted once, as the tools printed them; suite summaries are the tools' own totals): 73 exact, 15 near-tie, 9 genuine

| Lane | Experiment | Status | Time | Exact | Near-tie | Genuine | Note |
|---|---|---|---|---|---|---|---|
| gpu0 | a_qwen3 | PASS | 42 min | 0 | 1 | 0 |  |
| gpu0 | b_9b_bench | PASS | 1 min | 3 | 1 | 0 |  |
| gpu0 | c_9b_mtp | FAIL | 0 min | 3 | 1 | 3 |  |
| gpu0 | c_9b_mtp_langs | FAIL | 0 min | 0 | 0 | 0 |  |
| gpu0 | d_9b_drift | PASS | 3 min | 0 | 0 | 0 |  |
| gpu0 | d_9b_tie | PASS | 1 min | 0 | 0 | 0 |  |
| gpu0 | e_27b_bench | PASS | 2 min | 3 | 0 | 0 |  |
| gpu0 | e_27b_drift | PASS | 9 min | 0 | 0 | 0 |  |
| gpu0 | e_27b_layers | PASS | 14 min | 0 | 0 | 0 |  |
| gpu0 | e_27b_tie | PASS | 0 min | 1 | 0 | 0 |  |
| gpu1 | f_tune | FAIL | 61 min | 0 | 0 | 0 |  |
| gpu1 | g_t4_knobs | PASS | 3 min | 0 | 0 | 0 |  |
| gpu1 | h_multi | PASS | 5 min | 0 | 0 | 0 |  |
| gpu1 | i_serve | FAIL | 21 min | 63 | 12 | 6 |  |

The 27B layer check (e_27b_layers) covers token 0 only, layer by layer; the multi-position checks are d_9b_drift and e_27b_drift.

## gpu0 / a_qwen3: PASS

`SKIP_REF=1 bash kaggle/v5/a_qwen3.sh`

```
== build llama.cpp b12021 for sm_75 in the background
== waiting for the llama.cpp build
[qwen3] prompt 13 tokens: 510.00 ms (25.5 tok/s, token by token)
[qwen3] decode 128 tokens: 465.41 ms (275.03 tok/s, 3636.0 us/token)
[qwen3] prompt 13 tokens: 42.76 ms (304.0 tok/s, token by token)
[qwen3] decode 128 tokens: 460.34 ms (278.05 tok/s, 3596.4 us/token)
[qwen3] prompt 13 tokens: 42.78 ms (303.9 tok/s, token by token)
[qwen3] decode 128 tokens: 460.45 ms (277.99 tok/s, 3597.2 us/token)
llama run 0: 128 tokens, 154.39 tok/s (warm-up)
llama run 1: 128 tokens, 163.34 tok/s
llama run 2: 128 tokens, 164.19 tok/s
llama run 3: 128 tokens, 160.50 tok/s
[qwen3] decode 128 tokens: 461.41 ms (277.41 tok/s, 3604.8 us/token)
== summary, steady-state decode tok/s (cold first run and llama warm-up excluded)
llama.cpp CUDA : median 163.3, min 160.5, max 164.2 (n=3)
speed-up (medians): 1.70x
== greedy ids vs llama.cpp (near-tie aware)
greedy tokens identical for 8/128, then a near-tie at position 8: ours 879 = llama.cpp's runner-up, top-2 gap 0.0441 nats (< 0.1); later tokens diverge as expected
== llama.cpp greedy text
== fp32 teacher-forced check skipped (SKIP_REF; passed on the T4 2026-12-06: 26/29, 3 near-ties)
```

## gpu0 / b_9b_bench: PASS

`MODEL=/tmp/k3/models/Ternary-Bonsai-2-9B-Q2_0.gguf ROUNDS=3 RUNS=3 LLAMA_BIN=/tmp/k3/llama.cpp/build/bin bash bonsai/bench_bonsai.sh`

```
[bonsai] weights uploaded in 1.8 s (2.55 GB on the GPU)
[bonsai] 4 runs, token ids identical in every run
llama-server ready after 2.575759879 s
[bonsai] weights uploaded in 1.8 s (2.55 GB on the GPU)
[bonsai] 4 runs, token ids identical in every run
llama-server ready after 2.589977731 s
[bonsai] weights uploaded in 1.9 s (2.55 GB on the GPU)
[bonsai] 4 runs, token ids identical in every run
llama-server ready after 2.586312757 s
no-CUDA engine : median 82.77, min 82.50, max 83.08 (n=9)
llama.cpp CUDA : median 49.43, min 49.23, max 49.61 (n=9)
speed-up (medians): 1.67x
greedy tokens identical for 32/128, then a near-tie at position 32: ours 9338 = llama.cpp's runner-up, top-2 gap 0.0577 nats (< 0.1); later tokens diverge as expected
BENCH OK
```

## gpu0 / c_9b_mtp: FAIL

`MODEL=/tmp/k3/models/Ternary-Bonsai-2-9B-Q2_0.gguf MTP=/tmp/k3/models/Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf CONFIGS=1:0 2:0 2:32768 RUNS=3 LLAMA_BIN=/tmp/k3/llama.cpp/build/bin bash bonsai/run_mtp.sh`

```
=== one-token engine (reference) ===
one-token decode: median 82.38 tok/s
one-token vs llama.cpp: greedy tokens identical for 32/128, then a near-tie at position 32: ours 9338 = llama.cpp's runner-up, top-2 gap 0.0577 nats (< 0.1); later tokens diverge as expected
[bonsai] MTP accepted tokens per decode pass: 1:5 2:63 3:0 4:0, mean 1.926; draft acceptance 92.6%
[bonsai] MTP accepted tokens per decode pass: 1:5 2:63 3:0 4:0, mean 1.926; draft acceptance 92.6%
[bonsai] MTP accepted tokens per decode pass: 1:5 2:63 3:0 4:0, mean 1.926; draft acceptance 92.6%
[bonsai] MTP accepted tokens per decode pass: 1:5 2:63 3:0 4:0, mean 1.926; draft acceptance 92.6%
[bonsai] 4 runs, token ids identical in every run
MTP ND=1 DV=0: mean 1.926; draft acceptance 92.6%
MTP ND=1 DV=0: median 122.48 tok/s vs one-token 82.38 (1.49x); ids identical to the one-token engine for 32/128 tokens
MTP ND=1 DV=0 vs llama.cpp: MISMATCH at position 102: ours 11751, llama.cpp 9338 (runner-up 11751, gap 0.6234 nats)
MTP ND=1 output differs from both the one-token engine and llama.cpp
[bonsai] MTP accepted tokens per decode pass: 1:3 2:3 3:41 4:0, mean 2.809; draft acceptance 90.4%
[bonsai] MTP accepted tokens per decode pass: 1:3 2:3 3:41 4:0, mean 2.809; draft acceptance 90.4%
[bonsai] MTP accepted tokens per decode pass: 1:3 2:3 3:41 4:0, mean 2.809; draft acceptance 90.4%
[bonsai] MTP accepted tokens per decode pass: 1:3 2:3 3:41 4:0, mean 2.809; draft acceptance 90.4%
[bonsai] 4 runs, token ids identical in every run
MTP ND=2 DV=0: mean 2.809; draft acceptance 90.4%
MTP ND=2 DV=0: median 130.04 tok/s vs one-token 82.38 (1.58x); ids identical to the one-token engine for 32/128 tokens
MTP ND=2 DV=0 vs llama.cpp: MISMATCH at position 102: ours 11751, llama.cpp 9338 (runner-up 11751, gap 0.6234 nats)
MTP ND=2 output differs from both the one-token engine and llama.cpp
[bonsai] MTP accepted tokens per decode pass: 1:3 2:3 3:41 4:0, mean 2.809; draft acceptance 90.4%
[bonsai] MTP accepted tokens per decode pass: 1:3 2:3 3:41 4:0, mean 2.809; draft acceptance 90.4%
[bonsai] MTP accepted tokens per decode pass: 1:3 2:3 3:41 4:0, mean 2.809; draft acceptance 90.4%
[bonsai] MTP accepted tokens per decode pass: 1:3 2:3 3:41 4:0, mean 2.809; draft acceptance 90.4%
[bonsai] 4 runs, token ids identical in every run
MTP ND=2 DV=32768: mean 2.809; draft acceptance 90.4%
MTP ND=2 DV=32768: median 146.32 tok/s vs one-token 82.38 (1.78x); ids identical to the one-token engine for 32/128 tokens
MTP ND=2 DV=32768 vs llama.cpp: MISMATCH at position 102: ours 11751, llama.cpp 9338 (runner-up 11751, gap 0.6234 nats)
MTP ND=2 output differs from both the one-token engine and llama.cpp
MTP FAILED
```

## gpu0 / c_9b_mtp_langs: FAIL

`MODEL=/tmp/k3/models/Ternary-Bonsai-2-9B-Q2_0.gguf MTP=/tmp/k3/models/Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf bash bonsai/run_mtp_prompts.sh`

```
##### code
##### french
##### chinese
```

## gpu0 / d_9b_drift: PASS

`MODEL=/tmp/k3/models/Ternary-Bonsai-2-9B-Q2_0.gguf THREADS=2 bash bonsai/drift_check.sh`

```
GPU dumps done at positions: 24 48 64 80 95 106
GPU vs fp32 reference: relative L2 error of x after layer
GPU vs fp32 reference with int8-emulated activations: relative L2 error of x after layer
```

## gpu0 / d_9b_tie: PASS

`MODEL=/tmp/k3/models/Ternary-Bonsai-2-9B-Q2_0.gguf THREADS=2 bash bonsai/tie_check.sh`

```
first difference after 37 tokens: ours,llama = 9338,11751
fp32 reference at position 36: top-5 11751 (-1.3813), 9338 (-1.4190), 6924 (-1.7078), 524 (-3.0296), 1076 (-3.0332)
```

## gpu0 / e_27b_bench: PASS

`MODEL=/tmp/k3/models/Ternary-Bonsai-2-27B-Q2_0.gguf ROUNDS=2 RUNS=3 LLAMA_BIN=/tmp/k3/llama.cpp/build/bin bash bonsai/bench_bonsai.sh`

```
[bonsai] weights uploaded in 11.1 s (7.66 GB on the GPU)
[bonsai] 4 runs, token ids identical in every run
llama-server ready after 4.143324455 s
[bonsai] weights uploaded in 5.9 s (7.66 GB on the GPU)
[bonsai] 4 runs, token ids identical in every run
llama-server ready after 3.612632999 s
no-CUDA engine : median 26.84, min 26.69, max 27.00 (n=6)
llama.cpp CUDA : median 16.73, min 16.39, max 17.22 (n=6)
speed-up (medians): 1.60x
greedy tokens identical: 128/128
BENCH OK
```

## gpu0 / e_27b_drift: PASS

`MODEL=/tmp/k3/models/Ternary-Bonsai-2-27B-Q2_0.gguf THREADS=2 bash bonsai/drift_check.sh`

```
GPU dumps done at positions: 24 48 64 80 95 106
```

## gpu0 / e_27b_layers: PASS

`MODEL=/tmp/k3/models/Ternary-Bonsai-2-27B-Q2_0.gguf CHECK=1 OMP_NUM_THREADS=2 bash bonsai/run_27b.sh`

```
[nvt] GPU ready: driver 580.178.04, Turing compute class 0xc5c0, doorbell token 0xb, no libcuda
[bonsai] weights uploaded in 10.3 s (7.66 GB on the GPU)
worst layer rel err 0.0078 (tolerance 0.01)
LAYERS OK
```

## gpu0 / e_27b_tie: PASS

`MODEL=/tmp/k3/models/Ternary-Bonsai-2-27B-Q2_0.gguf THREADS=2 bash bonsai/tie_check.sh`

```
no divergence
```

## gpu1 / f_tune: FAIL

`MODEL=/tmp/k3/models/Ternary-Bonsai-2-9B-Q2_0.gguf MTP=/tmp/k3/models/Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf PHASES=ABCQM LONG=512,8000,16000,30000 M_LONG=8000 CTX=32768 bash bonsai/run_tune.sh`

```
STAGE build: PASS
kernel                     thr  regs  smem B local B CTAs/SM occupancy limit  spills
kernel                     thr  regs  smem B local B CTAs/SM occupancy limit  spills
static SASS instruction mix (instructions in the kernel body, not executed counts):
STAGE sass: PASS
STAGE tune_test: PASS
== 3. q2_bench (real tensors; GEMV occupancy + GEMM tile sweep)
    k_q2c4_r2      skipped: spills registers on this GPU
    k_q2c4_r2      skipped: spills registers on this GPU
    k_q2c4_r2      skipped: spills registers on this GPU
    k_q2c4_r2      skipped: spills registers on this GPU
    k_q2c4_r2      skipped: spills registers on this GPU
    k_q2c4_r2      skipped: spills registers on this GPU
    k_q2c4_r2      skipped: spills registers on this GPU
    k_q2c4_r2      skipped: spills registers on this GPU
ALL OK
STAGE q2_bench: PASS
SOME CHECKS FAILED
STAGE q8_bench: FAIL(exit 1)
== 4. tune_check (toggles: correctness, speed, profiles)
INFO ACCEPT MTP layer Q4 (on defaults): 2K prompt: 32/34 vs new 32/32
INFO ACCEPT MTP layer Q4 (on defaults): story: 23/48 vs new 24/50
INFO ACCEPT MTP layer Q4 (on defaults): code: 26/44 vs new 24/48
INFO ACCEPT MTP layer Q4 (on defaults): French: 24/50 vs new 25/48
INFO ACCEPT MTP layer Q4 (on defaults): Chinese: 17/60 vs new 17/60
INFO ACCEPT MTP layer Q4 (on defaults): tool JSON: 30/36 vs new 30/36
INFO ACCEPT MTP layer Q4 (on defaults): prose: 21/52 vs new 20/54
INFO ACCEPT MTP layer Q4 (on defaults): length 15: 30/38 vs new 29/38
INFO ACCEPT MTP layer Q4 (on defaults): length 16: 29/38 vs new 28/38
INFO ACCEPT MTP layer Q4 (on defaults): length 17: 28/38 vs new 29/38
INFO ACCEPT MTP layer Q4 (on defaults): length 33: 28/40 vs new 28/40
INFO ACCEPT MTP layer Q4 (on defaults): 4K mixed code/French/Chinese (2726 tok): 27/42 vs new 28/42
INFO ACCEPT MTP layer Q4 (on defaults): 8K notes (8000 tok): 29/38 vs new 29/38
RESULT ALL NEW (defaults) vs old path: 8 of 13 exact, 5 near-tie, 0 genuine; MTP drafts accepted 343/562 vs old path 342/568 [near-tie: story (identical for 23/48); code (identical for 41/48); French (identical for 3/48); prose (identical for 12/48); length 16 (identical for 47/48)]
RESULT decode prep cols3 alone vs old path: 8 of 13 exact, 5 near-tie, 0 genuine; MTP drafts accepted 343/560 vs old path 342/568 [near-tie: story (identical for 3/48); French (identical for 3/48); Chinese (identical for 6/48); prose (identical for 12/48); length 16 (identical for 47/48)]
RESULT fused conv+DeltaNet alone vs old path: 13 of 13 exact, 0 near-tie, 0 genuine; MTP drafts accepted 342/568 vs old path 342/568
RESULT tiled decode attention alone vs old path: 11 of 13 exact, 2 near-tie, 0 genuine; MTP drafts accepted 340/566 vs old path 342/568 [near-tie: story (identical for 3/48); French (identical for 20/48)]
RESULT tiled prefill attention alone vs old path: 11 of 13 exact, 1 near-tie, 1 genuine; MTP drafts accepted 342/564 vs old path 342/568 [near-tie: prose (identical for 41/48)] [GENUINE: French (identical for 20/48)]
RESULT MTP draft head on the picked column alone vs old path: 13 of 13 exact, 0 near-tie, 0 genuine; MTP drafts accepted 342/568 vs old path 342/568
RESULT trunk mat-vec hb (on defaults) vs new path: 8 of 13 exact, 5 near-tie, 0 genuine; MTP drafts accepted 340/568 vs new path 343/562 [near-tie: story (identical for 23/48); code (identical for 41/48); French (identical for 28/48); prose (identical for 12/48); length 16 (identical for 47/48)]
RESULT MTP draft head on all columns (on defaults) vs new path: 13 of 13 exact, 0 near-tie, 0 genuine; MTP drafts accepted 343/562 vs new path 343/562
RESULT MTP Q8 rows/warp 4 (on defaults) vs new path: 13 of 13 exact, 0 near-tie, 0 genuine; MTP drafts accepted 343/562 vs new path 343/562
RESULT MTP Q8 rows/warp 8 (on defaults) vs new path: 13 of 13 exact, 0 near-tie, 0 genuine; MTP drafts accepted 343/562 vs new path 343/562
RESULT MTP layer Q4 (on defaults) vs new path: 13 of 13 exact, 0 near-tie, 0 genuine; MTP drafts accepted 344/558 vs new path 343/562
RESULT CORRECTNESS: 124 exact, 18 near-tie splits, 1 genuine disagreements
== B. speed, interleaved A/B: 5 rounds (>= 24K tokens: 3), paired medians
SPEED round 1: decode short tok/s old 91.32 new 98.06; TTFT 2048 s old 6.11 new 5.88; decode after 2048 tok/s old 103.22 new 110.66; TTFT 512 s old 1.38 new 1.38; decode after 512 tok/s old 109.89 new 117.38; TTFT 8000 s old 29.08 new 24.42; decode after 8000 tok/s old 74.25 new 87.77; TTFT 16000 s old 70.47 new 53.02; decode after 16000 tok/s old 66.84 new 82.24; TTFT 30000 s old 175.01 new 113.42; decode after 30000 tok/s old 49.89 new 64.71
SPEED round 2: decode short tok/s old 90.45 new 97.71; TTFT 2048 s old 6.15 new 5.89; decode after 2048 tok/s old 103.31 new 111.01; TTFT 512 s old 1.39 new 1.38; decode after 512 tok/s old 109.82 new 117.62; TTFT 8000 s old 28.68 new 24.37; decode after 8000 tok/s old 74.93 new 87.86; TTFT 16000 s old 70.13 new 53.08; decode after 16000 tok/s old 67.24 new 81.75; TTFT 30000 s old 173.84 new 113.32; decode after 30000 tok/s old 49.89 new 64.78
SPEED round 3: decode short tok/s old 90.33 new 97.88; TTFT 2048 s old 6.14 new 5.89; decode after 2048 tok/s old 103.08 new 110.47; TTFT 512 s old 1.39 new 1.38; decode after 512 tok/s old 109.96 new 117.10; TTFT 8000 s old 28.70 new 24.41; decode after 8000 tok/s old 74.89 new 87.62; TTFT 16000 s old 70.14 new 52.99; decode after 16000 tok/s old 66.77 new 82.68; TTFT 30000 s old 173.92 new 113.35; decode after 30000 tok/s old 49.98 new 64.91
SPEED round 4: decode short tok/s old 90.63 new 97.72; TTFT 2048 s old 6.14 new 5.90; decode after 2048 tok/s old 103.33 new 110.54; TTFT 512 s old 1.39 new 1.39; decode after 512 tok/s old 110.06 new 117.24; TTFT 8000 s old 28.65 new 24.38; decode after 8000 tok/s old 74.96 new 87.63; TTFT 16000 s old 70.16 new 53.02; decode after 16000 tok/s old 67.24 new 82.47
SPEED round 5: decode short tok/s old 90.98 new 97.81; TTFT 2048 s old 6.13 new 5.90; decode after 2048 tok/s old 103.70 new 110.29; TTFT 512 s old 1.38 new 1.38; decode after 512 tok/s old 110.64 new 117.10; TTFT 8000 s old 28.71 new 24.39; decode after 8000 tok/s old 74.70 new 87.60; TTFT 16000 s old 70.20 new 53.00; decode after 16000 tok/s old 66.76 new 82.17
RESULT SPEED decode short tok/s: old median 90.63, new median 97.81, paired speed-up median 1.078x (min 1.074, max 1.084, 5 rounds)
RESULT SPEED TTFT 2048 s: old median 6.14, new median 5.89, paired speed-up median 1.041x (min 1.038, max 1.044, 5 rounds)
RESULT SPEED decode after 2048 tok/s: old median 103.31, new median 110.54, paired speed-up median 1.072x (min 1.064, max 1.075, 5 rounds)
RESULT SPEED TTFT 512 s: old median 1.39, new median 1.38, paired speed-up median 1.002x (min 1.000, max 1.003, 5 rounds)
RESULT SPEED decode after 512 tok/s: old median 109.96, new median 117.24, paired speed-up median 1.065x (min 1.058, max 1.071, 5 rounds)
RESULT SPEED TTFT 8000 s: old median 28.70, new median 24.39, paired speed-up median 1.177x (min 1.175, max 1.191, 5 rounds)
RESULT SPEED decode after 8000 tok/s: old median 74.89, new median 87.63, paired speed-up median 1.173x (min 1.169, max 1.182, 5 rounds)
RESULT SPEED TTFT 16000 s: old median 70.16, new median 53.02, paired speed-up median 1.324x (min 1.321, max 1.329, 5 rounds)
RESULT SPEED decode after 16000 tok/s: old median 66.84, new median 82.24, paired speed-up median 1.230x (min 1.216, max 1.238, 5 rounds)
... 81 more in log.txt
```

## gpu1 / g_t4_knobs: PASS

`MODEL=/tmp/k3/models/Ternary-Bonsai-2-9B-Q2_0.gguf OUT=/kaggle/working/v5/gpu1/g_t4_knobs/out bash kaggle/t4_tune.sh`

```
dec_add_r1           75.06 tok/s decode    -7.1% vs default  ids same
dec_add_r2           80.16 tok/s decode    -0.8% vs default  ids same
dec_base             80.78 tok/s decode    +0.0% vs default  ids same
dec_constinv         80.62 tok/s decode    -0.2% vs default  ids same
dec_nowfi           100.21 tok/s decode   +24.1% vs default  ids DIFFER  FAIL x2
dec_prep2_0          76.20 tok/s decode    -5.7% vs default  ids same
dec_prep2_16         79.95 tok/s decode    -1.0% vs default  ids same
dec_prep2_4          78.95 tok/s decode    -2.3% vs default  ids same
dec_spin             80.74 tok/s decode    -0.0% vs default  ids same
pre_pf0            3885.89 ms prompt     +360.2% vs default  ids DIFFER
pre_pf16            844.46 ms prompt       +0.0% vs default  ids same
pre_pf16_g0         843.32 ms prompt       -0.1% vs default  ids same
pre_pf16_r4         934.90 ms prompt      +10.7% vs default  ids DIFFER
pre_pf16_wr1        769.20 ms prompt       -8.9% vs default  ids DIFFER
pre_pf16_wr2        724.25 ms prompt      -14.2% vs default  ids same
pre_pf8             937.28 ms prompt      +11.0% vs default  ids DIFFER
```

## gpu1 / h_multi: PASS

`MODEL=/tmp/k3/models/Ternary-Bonsai-2-9B-Q2_0.gguf MTP=/tmp/k3/models/Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf bash bonsai/run_multi.sh`

```
selftest: RESULT: PASS
selftest: deliberate split detected (RESULT: FAIL as expected)
== multi_bench: 4 prompts (48, 49, 69, 60 tokens), 192 tokens each, agent context 8192; GPU memory before: 769, 15360
  stock: [serve] weights uploaded in 3.7 s (2.55 GB)
  stock: [serve] buffers 0.76 GB (KV fp16 0.27 GB for 8192 positions, 4 checkpoints of 52.7 MB); total on the GPU 3.30 GB
  stock: ready in 4.1 s (READY 248320 8192 1 0); GPU memory used/total MiB: 5880, 15360
  stock prompt 0: 192 tokens, prompt 48 tok, TTFT 365 ms, decode 79.1 tok/s
  stock prompt 1: 192 tokens, prompt 49 tok, TTFT 137 ms, decode 79.0 tok/s
  stock prompt 2: 192 tokens, prompt 69 tok, TTFT 196 ms, decode 78.3 tok/s
  stock prompt 3: 192 tokens, prompt 60 tok, TTFT 189 ms, decode 78.3 tok/s
== 1b. stock server engine with MTP (2 drafts): the everyday single-agent speed
  stock+MTP: [serve] weights uploaded in 1.7 s (2.55 GB)
  stock+MTP: [serve] MTP layer uploaded (0.26 GB), 2 drafts per pass
  stock+MTP: [serve] buffers 0.79 GB (KV fp16 0.30 GB for 8192 positions, 4 checkpoints of 52.7 MB); total on the GPU 3.60 GB
  stock+MTP: ready in 2.0 s (READY 248320 8192 3 1); GPU memory used/total MiB: 8110, 15360
  stock+MTP prompt 0: 192 tokens, prompt 48 tok, TTFT 348 ms, decode 93.2 tok/s
  stock+MTP prompt 1: 192 tokens, prompt 49 tok, TTFT 155 ms, decode 117.1 tok/s
  stock+MTP prompt 2: 192 tokens, prompt 69 tok, TTFT 219 ms, decode 123.1 tok/s
  stock+MTP prompt 3: 192 tokens, prompt 60 tok, TTFT 209 ms, decode 110.1 tok/s
== 2. agent engine, 4 slots
  agents: [serve] weights uploaded in 1.8 s (2.55 GB)
  agents: [agents] prefix cache: 1 slot of up to 4096 tokens, 0.189 GB; key model 2556640128/ac46553b3654e6e3 kv16 1 ring 1 pf 16 wr 4 g 1 delta 2 prep 3 att 2 svprep 3 rope 1e+07/64 hb 4096
  agents: [agents] 4 agents, context 8192 each; shared buffers 0.01 GB; per agent 0.324 GB (DeltaNet/conv state 0.055 in 1 slot, KV fp16 0.268, State 0.001); total on the GPU 4.04 GB (weights 2.55)
  agents: [agents] pushbuffer 57212 dwords, QMD pool 5095 KiB of 8192; 15 lockstep passes, prefill 16
  agents: ready in 2.0 s (READY 248320 8192 4 16); GPU memory used/total MiB: 8110, 15360
  GPU memory with the agent engine loaded (used,total MiB): 8110, 15360
  alone, prompt 0: wall 2.9 s, 192 tokens = 66.6 tok/s incl. prompts; lockstep 1 agents: 207 passes, 12.8 ms/pass = 78.3 tok/s total
    agent 0 prompt 0 (48 tok): 192 tok, TTFT 437 ms, decode 78.2 tok/s
  alone, prompt 1: wall 2.6 s, 192 tokens = 74.0 tok/s incl. prompts; lockstep 1 agents: 192 passes, 12.8 ms/pass = 78.1 tok/s total
    agent 0 prompt 1 (49 tok): 192 tok, TTFT 142 ms, decode 77.9 tok/s
  alone, prompt 2: wall 2.7 s, 192 tokens = 70.8 tok/s incl. prompts; lockstep 1 agents: 196 passes, 12.9 ms/pass = 77.4 tok/s total
    agent 0 prompt 2 (69 tok): 192 tok, TTFT 236 ms, decode 77.3 tok/s
  alone, prompt 3: wall 2.7 s, 192 tokens = 69.8 tok/s incl. prompts; lockstep 1 agents: 203 passes, 12.9 ms/pass = 77.7 tok/s total
    agent 0 prompt 3 (60 tok): 192 tok, TTFT 278 ms, decode 77.4 tok/s
  CHECK agent-alone vs stock, prompt 0: exact
  CHECK agent-alone vs stock, prompt 1: exact
  CHECK agent-alone vs stock, prompt 2: exact
  CHECK agent-alone vs stock, prompt 3: exact
== 3. shared system prompt: 4 agents, prompts 823, 805, 810, 808 tokens, common prefix 777
  cold (no cache), task 0: wall 5.0 s, 192 tokens = 38.7 tok/s incl. prompts; lockstep 1 agents: 198 passes, 13.4 ms/pass = 74.6 tok/s total
    agent 0 prompt 4 (823 tok): 192 tok, TTFT 2398 ms, decode 74.5 tok/s
  cold (no cache), task 1: wall 4.9 s, 192 tokens = 39.2 tok/s incl. prompts; lockstep 1 agents: 196 passes, 13.4 ms/pass = 74.7 tok/s total
    agent 0 prompt 5 (805 tok): 192 tok, TTFT 2327 ms, decode 74.6 tok/s
  cold (no cache), task 2: wall 4.9 s, 192 tokens = 39.0 tok/s incl. prompts; lockstep 1 agents: 201 passes, 13.3 ms/pass = 75.1 tok/s total
    agent 0 prompt 6 (810 tok): 192 tok, TTFT 2376 ms, decode 74.9 tok/s
  cold (no cache), task 3: wall 4.9 s, 192 tokens = 39.4 tok/s incl. prompts; lockstep 1 agents: 199 passes, 13.3 ms/pass = 75.3 tok/s total
    agent 0 prompt 7 (808 tok): 192 tok, TTFT 2336 ms, decode 75.2 tok/s
  saver: task 0 alone, snapshot at the prefix: wall 4.9 s, 192 tokens = 39.2 tok/s incl. prompts; lockstep 1 agents: 198 passes, 13.3 ms/pass = 75.4 tok/s total
    agent 0 prompt 4 (823 tok): 192 tok, TTFT 2358 ms, decode 75.3 tok/s
  3 agents reusing the prefix: wall 4.4 s, 576 tokens = 130.9 tok/s incl. prompts; lockstep 1 agents: 2 passes, 13.3 ms/pass = 75.2 tok/s total; 2 agents: 3 passes, 16.1 ms/pass = 124.0 tok/s total; 3 agents: 196 passes, 20.6 ms/pass = 145.3 tok/s total
    agent 0 prompt 5 (805 tok): 192 tok, TTFT 367 ms, decode 48.4 tok/s, reused 768 tokens from prefix (3 ms)
    agent 1 prompt 6 (810 tok): 192 tok, TTFT 470 ms, decode 48.7 tok/s, reused 768 tokens from prefix (3 ms)
    agent 2 prompt 7 (808 tok): 192 tok, TTFT 429 ms, decode 48.5 tok/s, reused 768 tokens from prefix (3 ms)
== 4. two-turn conversations: turn 2 continues the agent's own state
  turn 1 on agents (0, 1): wall 1.3 s, 128 tokens = 95.5 tok/s incl. prompts; lockstep 1 agents: 15 passes, 12.5 ms/pass = 79.9 tok/s total; 2 agents: 64 passes, 14.5 ms/pass = 137.6 tok/s total
    agent 0 prompt 0 (48 tok): 64 tok, TTFT 440 ms, decode 70.5 tok/s
    agent 1 prompt 1 (49 tok): 64 tok, TTFT 240 ms, decode 68.6 tok/s
  turn 2 on agents (0, 1): wall 3.2 s, 384 tokens = 119.9 tok/s incl. prompts; lockstep 2 agents: 198 passes, 15.7 ms/pass = 127.4 tok/s total
    agent 0 prompt 8 (134 tok): 192 tok, TTFT 196 ms, decode 63.5 tok/s, reused 111 tokens from live (0 ms)
    agent 1 prompt 9 (135 tok): 192 tok, TTFT 196 ms, decode 63.5 tok/s, reused 112 tokens from live (0 ms)
... 175 more in log.txt
```

## gpu1 / i_serve: FAIL

`MODEL=/tmp/k3/models/Ternary-Bonsai-2-9B-Q2_0.gguf MTP=/tmp/k3/models/Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf AGENT=0 PORT=8299 LPORT=8291 LLAMA_BIN=/tmp/k3/llama.cpp/build/bin bash bonsai/run_serve.sh`

- correctness summary: 21 exact, 4 near-tie, 2 genuine
- monitor summary: 2 exact, 2 near-tie, 0 genuine
- reuse alignment summary: 6 exact, 0 near-tie, 0 genuine
- correctness summary: 21 exact, 4 near-tie, 2 genuine
- monitor summary: 2 exact, 2 near-tie, 0 genuine
- reuse alignment summary: 6 exact, 0 near-tie, 0 genuine
- correctness summary: 21 exact, 4 near-tie, 2 genuine
```
STAGE selftest: PASS
STAGE build: PASS
reference (bonsai_pascal MTP): [bonsai] run 1: MTP decode: 64 tokens in 36 passes, 766.86 ms = 83.46 tok/s, 21.30 ms per pass
STAGE reference: PASS
greedy: 164 prompt tokens in 657 ms (250 tok/s incl. first pass), 64 tokens in 714 ms after the first = 88.3 tok/s, 35 passes, drafts accepted 30/68
host-picked: 74.2 tok/s, drafts accepted 30/68
INFO defaults vs 4-column passes: 9 of 13 prompts token-identical, 2 split at a near-tie: prose (identical for 12/32 after 31 prompt tokens); length 32 (identical for 7/32 after 32 prompt tokens), 2 real differences
INFO MONITOR defaults vs 4-column passes (French, Chinese; not a pass condition): 1 token-identical, 1 near-tie: French (identical for 3/32 after 38 prompt tokens), 0 real
FAIL defaults vs 4-column passes: no real differences over 13 prompts  2K prompt (identical for 7/32 after 2048 prompt tokens); code (identical for 15/32 after 101 prompt tokens)
INFO defaults vs fp32 KV: 12 of 13 prompts token-identical, 1 split at a near-tie: length 32 (identical for 7/32 after 32 prompt tokens), 0 real differences
INFO MONITOR defaults vs fp32 KV (French, Chinese; not a pass condition): 1 token-identical, 1 near-tie: French (identical for 28/32 after 38 prompt tokens), 0 real
PASS serve greedy ids = bonsai_pascal ids (or a near-tie)  first 28 of 64 identical; split at a near-tie
INFO CORRECTNESS SUMMARY: 21 exact matches, 4 near-tie splits, 2 genuine disagreements (server defaults vs 4-column passes, vs fp32 KV, vs bonsai_pascal)
INFO MONITOR SUMMARY (French, Chinese; not a pass condition): 2 exact matches, 2 near-tie splits, 0 genuine disagreements
prompt 2048 tokens cold: defaults (batched prefill, fp16 KV) 5885 ms (348 tok/s); 4-column passes 10541 ms (194 tok/s); fp32 KV 6123 ms (334 tok/s)
INFO REUSE ALIGNMENT SUMMARY: 6 exact, 0 near-tie splits, 0 genuine disagreements over 6 offsets
PASS prompt reuse at unaligned offsets = cold (or a near-tie), 6 offsets
ENGINE CHECKS: SOME FAILED
STAGE engine-checks: FAIL (exit 1)
needle 4000 7341-PELICAN 4.084429502487183
needle 8000 7341-PELICAN 8.366872310638428
needle 15000 7341-PELICAN 15.818756580352783
needle 30000 7341-PELICAN 33.48060202598572
STAGE llama-reference: PASS
needle 4000 7341-PELICAN 11.443142175674438
needle 8000 7341-PELICAN 24.915533304214478
needle 15000 7341-PELICAN 49.264363527297974
needle 30000 7341-PELICAN 112.39905190467834
STAGE serve: PASS
== 3b. serve.py at ctx 49152: needles 45000
needle 45000 7341-PELICAN 189.3644781112671
PASS needle ~45000 at ctx 49152: found  prompt 44223 tok in 189.1 s, gen 53.3 tok/s
STAGE long-context: PASS
PASS needle at ~4000 tokens found by ours  '7341-PELICAN'
INFO needle ~4000: llama found ('7341-PELICAN')
PASS needle at ~8000 tokens found by ours  '7341-PELICAN'
INFO needle ~8000: llama found ('7341-PELICAN')
PASS needle at ~15000 tokens found by ours  '7341-PELICAN'
INFO needle ~15000: llama found ('7341-PELICAN')
PASS needle at ~30000 tokens found by ours  '7341-PELICAN'
INFO needle ~30000: llama found ('7341-PELICAN')
speed (tok/s) and time to first token, our server vs llama-server (same Q2_0 model):
request                prompt tok  ours TTFT s llama TTFT s  ours gen  llama gen ours accept
needle ~4000                 3890        11.35         3.81      98.0       47.7         6/6
needle ~8000                 8010        24.81         7.93      89.7       46.6         6/6
needle ~15000               14890        49.14        15.26      80.4       44.8         6/6
needle ~30000               29639       112.22        32.69      64.1       40.3         6/6
STAGE compare: PASS
STAGE agent: SKIPPED (AGENT=0)
INFO fp32 arbiter, 4-column passes, French [near-tie]: defaults pick 7657 (fp32 logprob -1.287, rank 2), other pick 9005 (fp32 logprob -1.240, rank 1); fp32 prefers the other path's pick by 0.047 nats; top-16 logits vs fp32 (max deviation after removing the mean offset / raw): defaults 0.048 / 0.044, other 0.046 / 0.049
INFO fp32 arbiter, 4-column passes, prose [near-tie]: defaults pick 26814 (fp32 logprob -1.227, rank 1), other pick 26814 (fp32 logprob -1.227, rank 1); fp32 prefers the other path's pick by 0.000 nats; top-16 logits vs fp32 (max deviation after removing the mean offset / raw): defaults 0.039 / 0.040, other 0.035 / 0.037
INFO fp32 arbiter, 4-column passes, length 32 [near-tie]: defaults pick 8160 (fp32 logprob -0.683, rank 1), other pick 8160 (fp32 logprob -0.683, rank 1); fp32 prefers the other path's pick by 0.000 nats; top-16 logits vs fp32 (max deviation after removing the mean offset / raw): defaults 0.044 / 0.046, other 0.045 / 0.066
INFO fp32 arbiter, fp32 KV, French [near-tie]: defaults pick 28736 (fp32 logprob -0.963, rank 1), other pick 28736 (fp32 logprob -0.963, rank 1); fp32 prefers the other path's pick by 0.000 nats; top-16 logits vs fp32 (max deviation after removing the mean offset / raw): defaults 0.024 / 0.021, other 0.039 / 0.038
INFO fp32 arbiter, fp32 KV, length 32 [near-tie]: defaults pick 8160 (fp32 logprob -0.683, rank 1), other pick 90700 (fp32 logprob -0.704, rank 2); fp32 prefers the defaults' pick by 0.021 nats; top-16 logits vs fp32 (max deviation after removing the mean offset / raw): defaults 0.044 / 0.046, other 0.034 / 0.046
INFO fp32 arbiter, 4-col + fp32 KV (bonsai_pascal stand-in), vs bonsai_pascal [near-tie]: defaults pick 88663 (fp32 logprob -1.819, rank 1), other pick 88663 (fp32 logprob -1.819, rank 1); fp32 prefers the other path's pick by 0.000 nats; top-16 logits vs fp32 (max deviation after removing the mean offset / raw): defaults 0.037 / 0.037, other 0.043 / 0.051
STAGE fp32-arbiter: PASS
===== SUMMARY (paste back from here; also in /tmp/llmasm-lane1/bonsai/serve_runs/20261207T0409Z/SUMMARY.txt) =====
STAGE selftest:PASS
STAGE build:PASS
STAGE reference:PASS
... 54 more in log.txt
```
