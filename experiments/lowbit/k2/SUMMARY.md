# K2: Bonsai-2-27B PTQ1_0 re-test with the no-CUDA engine (2026-12-06)

Run 2026-12-06 19:11 UTC on the laptop, `run_27b_retest.sh` (4ad988a), engine at 09vybx f6ea3dd. Full log on the laptop: `~/k2/out/20261206T1911Z/run.log`.

## Result

| setup | decode tok/s | greedy ids vs fork |
|---|---|---|
| stock fork llama-server, ngl 62 | 9.16 | reference |
| K1-patched fork, llama-bench tg64, ngl 62 | 10.80 (first run; see note) | identical (K1) |
| **no-CUDA engine, all 65 layers on the GPU** | **17.45** | **64/64 identical** |

- The engine is 1.9x the stock fork and 1.6x the K1 fork. That is inside the 15-18 tok/s estimate given before the run.
- Load: 205.6 s upload from the HDD, 5.70 GB on the GPU. Peak VRAM 6064 of 6144 MiB, so there is almost no headroom (ctx 1024, fp32 KV). Host RSS 6.09 GB of the 8 GB RAM.
- Prompt: token by token, 5 tokens in 490 ms (10 tok/s). The batched prefill kernels are sized for the 9B.
- Text: coherent (capitals list), same as the fork.
- Fork control note: path on 10.80, off 9.05, on again 9.05. The last run probably throttled (GPU 54 C, 1670 MHz at the end). K1 measured +18% on 2026-12-05 with interleaved runs.

## Profile (one decode token, medians over 8 tokens)

Token 57.16 ms. Mat-vecs 50.29 ms (88%): 5.60 GB at 111 GB/s, 54% of the ~182 GB/s roofline. Launch floor 0.97 ms (2%).

| kernel | launches | us/token | share | weight GB/s |
|---|---:|---:|---:|---:|
| k_ptq1_r4 | 128 | 32486 | 56.6% | 112 |
| k_ptq1_add | 128 | 15303 | 26.6% | 110 |
| k_delta | 48 | 3023 | 5.3% | |
| k_ptq1_argmax (head) | 1 | 2505 | 4.4% | 111 |
| k_prep2 + k_prep_n + k_prep | 257 | 3600 | 6.3% | |
| conv, attn, rope, embed | | ~520 | ~0.9% | |

## Reading and next levers

- The 27B is mat-vec bound: 88% of the token is weight streaming at 111 GB/s. Each +10 GB/s in the PTQ1_0 mat-vec is worth about +1.5 tok/s.
- The standalone bench (K1 v4) reached 117-131 GB/s with the same decode. Getting the engine kernel there would give about 19-20 tok/s. The hardware ceiling is about 27 tok/s at 182 GB/s, and about 22 at a realistic 150.
- Reliability: VRAM is within 80 MiB of full and host RSS is 6.1 GB. Lower the host footprint during upload (stream the GGUF instead of holding it) before this is a daily setup.
- No MTP head exists for the 27B, so speculative decoding can't help here.
