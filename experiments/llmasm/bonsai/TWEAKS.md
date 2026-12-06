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
importance.txt, results.txt).

## Results (laptop, 2026-12-06, run_tweaks.sh at 00b97a9, MTP 2 drafts)

Head coverage (98 English/code texts, 35,663 tokens, largest id used 236,399; specials start at 248,044):
ids >= 16k 9.1% of tokens, >= 32k 5.4%, >= 48k 3.0%, >= 64k 1.0% (in 66 of 98 texts), >= 98k or 128k 0.13%.
Qwen's ids are not frequency-ordered far enough for a prefix head to be safe.

Layer importance (block influence, least first): 1 4 25 3 2 26 5 28 13 8 9 24 29 12 23 27 10 14 16 11 7 21 22 17 15 20 30 18 19 6.

| config | maths: agree / text-acc / tok/s / accept | code: agree / text-acc / tok/s / accept |
|---|---|---|
| base (full heads) | 100 / 87.1 / 79.6 / 88.3% | 100 / 77.5 / 80.9 / 90.4% |
| draft head 32k (output unchanged) | 100 / 87.1 / 82.3 / 77.5% | 100 / 77.5 / 86.1 / 82.7% |
| head 32k | 92.8 / 81.1 / 89.5 / 78.4% | 97.5 / 76.0 / 86.6 / 73.6% |
| head 64k | 97.1 / 85.4 / 92.9 / 88.3% | 99.0 / 77.0 / 80.7 / 69.4% |
| skip 2 layers (1,4) | 92.3 / 84.0 / 85.3 / 92.4% | 89.0 / 73.0 / 87.0 / 94.4% |
| skip 4 (1,3,4,25) | 81.4 / 76.8 / 91.3 / 95.6% | 61.5 / 53.0 / 91.8 |
| skip 6 | 51.3 / 48.1 / 86.8 | 49.0 / 41.5 / 95.7 |
| head 64k + skip 4 | 79.4 / 75.1 / 106.5 / 92.4% | 60.5 / 52.5 / 105.6 |

agree = teacher-forced next-token argmax equal to the untouched model; text-acc = equal to the 9B's own answer text.
128-token continuations identical to base: draft32k 128/128 both; head 32k 1 and 30; head 64k 1 and 69; skip 2 9 and 10.

Verdict: no lossy tweak is worth it. Skipping even 2 layers changes ~8-11% of next-token picks for +7%;
a 64k head changes 1-3% of picks and does not speed up code. Toggles stay in the code, off by default;
the draft-head limit (lossless) remains the only one to use, for English/code only.
