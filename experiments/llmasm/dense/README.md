# Dense engine (no CUDA, Pascal)

Dense GQA transformers on the GTX 1060 through the same raw-driver path as `../pascal` (Qwen3) and `../bonsai`.
Grown from `../pascal/qwen3_pascal.c` for the newer-small-models track: MiniCPM5-2B (GGUF arch `llama`) tied
Bonsai-2-9B on the frozen capability core screen (65.6 vs 66.0 macro), so it is the first non-Qwen model here.

| File | What |
|---|---|
| `dense_pascal.c` | host: GGUF (qwen3, llama), per-tensor Q8_0 / Q4_K / Q6_K weights in one VRAM arena, one pushbuffer per token |
| `dense_kernels.cu` (+ `.cubin`) | Qwen3 kernels plus Q4_K / Q6_K mat-vec, lm-head argmax, Q4_K embedding, RoPE + QK-norm switches |
| `check_kquant_math.py` | cloud check: the kernels' integer Q4_K / Q6_K math on real MiniCPM5 rows vs gguf-py dequantize (2e-8) |
| `compare_dense.py` | greedy ids vs llama-server on the same GGUF, splits classified by llama.cpp's own top-2 gap |
| `run_dense.sh` | laptop bundle: GPU unit test, id check, decode speed vs llama-bench |

Build the cubin: `python3 ../pascal/build_cubin.py dense_kernels.cu --use_fast_math -default-device -std=c++17 -I<cuda_runtime include>`.
Limits today: head dim 128, context up to 4096, prompt token by token, one sequence, fp32 KV.
