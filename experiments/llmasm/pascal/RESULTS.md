# Step 2 result: Qwen3-0.6B Q8_0 on the GTX 1060 with no CUDA (2026-12-05)

Laptop: GTX 1060 Max-Q 6 GB, driver 550.163.01, Ubuntu. Same GGUF (Qwen3-0.6B-Q8_0) for both engines.

| | Decode (128 tokens) | Notes |
|---|---|---|
| llama.cpp CUDA (llama-bench tg128) | 111.7 tok/s | ±0.04; same with flash attention on |
| **qwen3_pascal (this port, no libcuda)** | **183.4 tok/s** (5.45 ms/token) | static per-token pushbuffer, 284 launches per token |

Speed-up: 1.64x. Weight load is 0.8 s through BAR1 staging. The 4-token prefill runs token by token
(122 ms, which includes the GPU clocking up from idle).

## Correctness

- `CHECK=1`: every kernel of the first token matches NumPy from the GPU's own inputs, within the
  int8-activation error (~0.4%).
- Teacher-forced over 20 positions against plain fp32 NumPy: 19/20 argmaxes agree. The one
  difference is a 0.013-logit near-tie, while positions with gaps of 0.10, 0.13 and 0.18 agree.
- Free-running text differs from llama.cpp's because the very first token is that near-tie
  ("Hello, world!" -> fp32 gives "Welcome", we give "This", llama.cpp gives "I").

## Comparison with llm.asm's own numbers

llm.asm reports Qwen3-0.6B Q8_0 at 711 tok/s on an RTX 3090 (936 GB/s): roughly 47% of its
memory bandwidth. This port reads ~633 MB per token at 183 tok/s = ~116 GB/s, roughly 60% of the
1060 Max-Q's ~190 GB/s. llama.cpp on the 1060 is ~37%. (Bandwidth shares are estimates.)
