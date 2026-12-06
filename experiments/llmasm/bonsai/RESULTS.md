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

## Update 2026-12-05 evening: like-for-like bench and MTP speculative decoding

128 generated tokens, same prompt ids, greedy, warm runs (medians):

| | decode tok/s | vs llama.cpp |
|---|---:|---:|
| llama.cpp CUDA, `llama-server` (`bench_bonsai.sh`) | 27.5 | 1.00x |
| this engine, one token per pass | 58.4 | 2.12x |
| **this engine + MTP, 1 draft per pass** (`run_mtp.sh`) | **79.7** | 2.90x |
| **this engine + MTP, 2 drafts per pass** | **82.2** | 2.99x |
| **this engine + MTP, 2 drafts, draft head limited to ids < 32768** (`BONSAI_DRAFT_VOCAB=32768`) | **92.6** | 3.37x |
| PrismML fork llama.cpp, PQ2_0 + MTP (E7/E8, its best setting) | 61-72 | |

- **MTP:** the trunk checks 1 + ND tokens per pass in one weight read (T-column kernels), the Q8_0
  nextn layer of `Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf` (blk.32, 0.26 GB) drafts. Rejected columns
  are discarded through ring slots for DeltaNet/conv state (no copies). Drafts accepted: 92.6% with
  1 draft (1.93 tokens per pass), 90.4% with 2 (2.81 per pass, 6.4% of passes were cut short).
- **Output unchanged by MTP:** 128/128 ids identical to the one-token engine for both settings.
- **The position-102 divergence is int8 activation noise at a sensitive point, not a kernel bug**
  (2026-12-06, `drift_check.sh`, `ref_seq.py`): an fp32 reference prefers llama.cpp's token there by
  0.75 nats. Our x per layer stays within ~1-3.5% of fp32 at positions 24-95, but at position 106 it
  drifts from layer 6 to 68-76% mid-network. A CPU reference that only adds our int8 activation
  rounding (no GPU code) drifts the same way at 106 (79-85% vs fp32), and the GPU is much closer to that
  reference (19-23%) than to fp32. So the model is numerically hypersensitive at that position and any
  int8 scheme can flip the top-2; llama.cpp's q8_1 rounding happened to keep fp32's choice. The batched
  reference was self-tested against the token-by-token one (2.6e-6 per layer).
- **vs llama.cpp:** the first 102 of 128 ids are identical. At position 102 we pick llama.cpp's
  runner-up (top-2 gap 0.37 nats in llama.cpp), and the texts diverge after that. 0.37 nats is more
  than a plain rounding tie, so this is open: both engines quantize activations to int8 differently
  (ours per 32 after the Hadamard transform). An fp32 reference at that position would settle which
  one is closer.
- Two drafts gain little over one (82 vs 80): the second MTP step and the third verify column cost
  almost as much as the extra tokens they bring. Next: cheaper drafting (the MTP head reads the full
  248k-row output matrix, as big as the MTP layer itself), batched prefill, fused small kernels.

- **Draft vocabulary limit** (later run): scoring only token ids < 32768 in the MTP head (Qwen's BPE ids
  roughly follow frequency) cuts the head's weight read 7.6x. On this English prompt acceptance did not
  change at all (92.6% / 90.4%), and decode went 79.7 -> 85.4 (1 draft) and 82.4 -> 92.6 (2 drafts);
  65536 gave 84.5. Output is still identical, since the trunk verifies every draft. Text with rarer tokens
  (code, other languages) may accept fewer drafts: worth checking before making it the default.
- The pipeline thread's faster prep kernel (k_prep2, branch claude/project-thread-wboyaw) took the
  one-token path to 61.3 and MTP to 81.1 / 81.5 before the vocab limit; combined numbers pending.
