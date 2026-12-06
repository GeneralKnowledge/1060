# Easy speed toggles for Bonsai-9B (no-CUDA engine)

Reversible, off by default, one environment variable each; the model files are never changed. They work in
`bonsai_pascal` (bench) and `bonsai_serve` (server, greedy passes). Code: `tweaks.h`; kernels: the `*_h`
argmax variants in `bonsai_kernels.cu` (existing kernels compile to the same PTX as before).

| Toggle | What it does | Trade-off |
|---|---|---|
| `BONSAI_HEAD_VOCAB=N` | the output head scores only token ids < N plus the special tokens at the end of the vocabulary (`<\|im_end\|>`, `<think>`, tool tokens), so stopping still works | a token id >= N can never be produced (rare words, other scripts); greedy only, sampled requests keep the full head |
| `BONSAI_DRAFT_VOCAB=N` | the same for the MTP draft head only; now also keeps the special tokens | only acceptance changes (bad for non-English text) |
| `BONSAI_SKIP_LAYERS=a,b,..` | skips whole trunk layers (mixer + FFN); the residual passes through | quality, and MTP acceptance (the MTP head was trained on the full trunk) |
| `BONSAI_IMPORTANCE=k` | bench only: prints each layer's block influence (1 - cos of x before/after) over every k-th prompt position, to choose layers to skip | measurement only |

When the head is trimmed, the draft head is trimmed at least as far (a draft the trunk can never pick is wasted).

Quick test (~15 min, waits for a free GPU): `run_tweaks.sh` -> `tweaks_runs/<time>/` (coverage.txt,
importance.txt, results.txt). Results: below once run.
