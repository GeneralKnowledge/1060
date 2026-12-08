# Qwen4-35B-A3B on Kaggle (2x T4)

One queued Kaggle run of the Qwen4 MoE (35B total, 3B active, plus a 20B n-gram "engram" table) on
stock llama.cpp CUDA. Our no-CUDA engine does not support Qwen4 or MoE, so this is llama.cpp only.

| config | file | where |
|---|---|---|
| 2-bit | Unsloth `UD-IQ2_XXS` (11.9 GB; experts IQ2_XXS early to IQ3_XXS late) | one T4 |
| 4-bit | Unsloth `UD-Q4_K_XL` (24.7 GB), falls back to `UD-IQ4_XS` then `UD-Q3_K_XL` only if it cannot load | split over both T4s |

The engram shard (11.5 GB, byte-identical in every Unsloth quant) is downloaded once and kept on the
CPU with `-ot per_layer_token_embd=CPU`, as Unsloth's guide runs it. Each config runs plain and with
MTP drafting (`--spec-type draft-mtp --spec-draft-n-max 2`, if the build has it).

Measured per config: load time, VRAM per GPU, RSS, prompt tok/s (~0.5K/4K/16K), decode tok/s, MTP
acceptance and output identity, 5 sanity prompts, GSM8K-50 + code-10 (512 cap) and MATH-500 L4-5 30
(2048 cap), greedy, thinking off: the same sets and grader as the 1060 lab's E-series.

    ./run_kaggle.sh      # from the laptop (Kaggle login there); REPORT.md comes back in out/qwen4-35b-a3b/qwen4/

`entry.sh` (Kaggle side) builds the newest llama.cpp release made after Qwen4 support landed
(PR 33626, 2026-12-03), falling back to master, for sm_75 only.
