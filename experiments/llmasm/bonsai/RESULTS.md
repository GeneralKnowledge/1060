# Step 3 result: Ternary-Bonsai-2-9B (Q2_0) on the GTX 1060, no CUDA

2026-12-05, laptop GTX 1060 Max-Q 6 GB, driver 550.163.01. Same GGUF (`Ternary-Bonsai-2-9B-Q2_0.gguf`,
prism.hadamard v1) for both engines. Prompt "The capital of France is", greedy, 64 tokens.

| | decode tok/s | notes |
|---|---:|---|
| **bonsai_pascal (this engine, no libcuda)** | **57.1** (17.5 ms/token) | 324 launches in one static pushbuffer per token |
| llama.cpp CUDA (pinned build, `llama-bench` tg128) | 29.5 | same file |
| llama.cpp PrismML fork, PQ2_0 + MTP draft (E7/E8, different file) | 61-72 | speculative decoding, not comparable 1:1 |

- **Same output:** 64/64 greedy tokens identical to llama.cpp CUDA.
- **Per-layer check (token 0):** x after every one of the 32 layers within 0.3% of the fp32 NumPy reference
  (`CHECK=1 run_bonsai.sh`, `check_layers.py`). The reference itself matched llama.cpp 6/6 on the 4B (`validate_ref.sh`).
- **Effective bandwidth:** 2.55 GB of weights per token in 17.5 ms = ~146 GB/s (~76% of ~192 GB/s).
  The Q2_0 mat-vec alone reaches 132-170 GB/s (`run_q2_bench.sh`).
- **Load:** 2.3 s warm (26 s cold page cache), BAR1 staging.
- Prefill is token by token (23 tok/s on 5 tokens); no batched prefill yet.

What made it fast is listed in `../pascal/PORTING_NOTES.md` (carry-forward table): one pushbuffer per
token, Q2_0 repacked to aligned rows, 4 rows per warp, activations permuted so 2-bit codes feed dp4a
with a shift and a mask, and Hadamard + RMSNorm + quantize fused into one prep kernel per matmul input.

Possible next steps: speculative decoding with the MTP head (the PQ2_0-MTP file has a Q8_0 nextn
layer), batched prefill, fusing the small kernels (conv into DeltaNet, prep into the previous mat-vec).
