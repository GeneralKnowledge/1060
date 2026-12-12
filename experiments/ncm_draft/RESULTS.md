# NCM-inspired DFlash draft head: Experiment A (2026-12-12)

**Verdict: negative.** A draft head that predicts NCM-style hierarchical codes for the
next 8-token block loses badly to a plain DFlash-style head with the same parameter
budget. Neither softer variant (codes guiding a token head, codes as a training-only
aid) beats the plain head either. No laptop GPU run was requested, because there is
no win to measure.

## Setup (cloud CPU only, no laptop or GPU used)

- **Target or verifier:** Qwen3-0.6B, greedy decoding, thinking off. Answers to 480
  prompts (half GSM8K, half Alpaca), 64K answer tokens (`gen.py`, 37 min). Split by
  prompt: 52K train anchors and 8.5K test anchors, of which 4K were evaluated.
- **Acceptance is exact for greedy decoding.** A draft token counts only while it
  equals the text *and* the verifier's teacher-forced greedy token, which agreed with
  the text on 100% of tokens. "Tokens per pass" means 1 plus the accepted drafts,
  with block size B = 8.
- **Every head sees the same inputs:** hidden layers 7, 14 and 27 over the last 16
  positions, used as cross-attention memory (DFlash-style KV injection), plus the
  anchor token. Each has 2 layers at width 256 and outputs through the target's frozen
  tied LM head, limited to a 34K draft vocabulary (ids below 32768 plus every training
  token; 3.5% of test tokens fall outside it).
- **Training:** 1000 steps at batch 128 for every head. The codebook ("concept
  tokenizer") trains for 2000 steps. It is a multiscale residual VQ with levels of
  1, 2, 4, 8 and 8 codes, 1024 entries each, nested dropout, and a 1-layer
  encoder and decoder (`ncm_draft.py`).

## Results

| Head | Draft-time params | Passes | 1st draft right | Tokens/pass (8 drafts) | CPU latency, 1 thread | Train time |
|---|---|---|---|---|---|---|
| Plain DFlash-lite, same backbone | 3.43 M (6.5 MB fp16) | 1 | 38.4% | **1.62** | 43 ms | 556 s |
| Plain DFlash-lite, matched to NCM size | 4.23 M (8.1 MB) | 1 | 39.3% | **1.67** | 45 ms | 579 s |
| NCM codes, coarse to fine, decoded to tokens | 4.23 M (8.1 MB) | 5 | 6.4% | 1.07 | 59 ms | 344 s + 972 s codebook |
| Option B, cond: predicted coarse codes guide a token head | 3.76 M (7.2 MB) | 2 | 13.3% | 1.14 | 51 ms | 702 s + codebook |
| Option B, aux: coarse codes as a training-only loss | 3.43 M (6.5 MB) | 1 | 36.2% | 1.57 | ~43 ms (same as plain) | 613 s + codebook |
| Oracle: codebook round trip of the true block | | | 88.9% | 6.22 | | |

All heads share the verifier's LM head, so extra VRAM is 6.5 to 8.1 MB for any of
them, which is negligible. Raw numbers are in `results_quick.json` and
`results_hybrid.json`.

## Why it fails

Oracle with only the first k levels of the true codes (tokens per pass, 1st-draft right):

| Levels kept | 1 (1 code) | 1–2 (3 codes) | 1–3 (7 codes) | 1–4 (15 codes) | all 5 |
|---|---|---|---|---|---|
| Tokens/pass | 1.08 | 1.14 | 1.35 | 4.96 | 6.22 |
| 1st draft right | 8% | 13% | 33% | 81% | 89% |

1. **An 8-token block has no useful "concept" level.** Even the *true* coarse codes
   carry almost no token information. Nearly everything sits in the two finest
   levels, which have one code per token. In effect, those levels are just a second,
   harder vocabulary. NCM's hierarchy works on 128-token sequences with 8 to 32
   levels, and a draft block is far too short for that.
2. **Predicting codes is harder than predicting tokens.** The head has to hit an
   arbitrary 1024-way code at each level, with no help from the LM head's structure.
   Code losses stayed at 3 to 10 nats, and a single wrong coarse code corrupts every
   finer level. This is also why the round trip only reached 89%, against 99.9% in
   the paper.
3. **Conditioning on predicted codes hurts (the cond variant).** The token pass learns
   to trust coarse codes, which are right in training (teacher-forced) but wrong at
   inference. The aux variant avoids this but does not help either (−0.05 to −0.09
   tokens per pass, within noise of plain).
4. **Cost goes the wrong way.** Our engine pays per pass. The full NCM head needs 5
   sequential passes and cond needs 2, where a plain head needs 1.

## Caveats

- The target is small (0.6B), the data is small (52K anchors), and the runs are short
  (1000 steps). The plain head is therefore weak in absolute terms. A trained DFlash
  on a 9B model reaches several tokens per pass. The *comparison* uses identical data,
  steps and budgets.
- The codebook had a shorter training budget than the paper's. Its 89% round trip
  caps the NCM head at 6.2 tokens per pass, but the head reached only 1.07, so the
  codebook is not the bottleneck.

## What could still be worth trying (not done)

- Use the coarse levels for **block-level choices rather than tokens**: for example,
  predict a "block type" to pick the draft length or for DSpark-style confidence.
  The block-length gate we built for MTP already does a cheap version of this.
- A hierarchy over much longer spans (64 to 128 tokens) for planning or drafting
  whole sentences. That is a different experiment, closer to NCM's own setting.

## Reproduce

```bash
python gen.py --model Qwen3-0.6B --out data.pt --n 480 --bs 48 --max-new 192        # ~37 min on 4 CPU cores
python ncm_draft.py --data data.pt --out results_quick.json --steps 1000 --tok-steps 2000 --match --eval-n 4000
python ncm_draft.py --data data.pt --out results_hybrid.json --steps 1000 --tok-steps 2000 --eval-n 4000 \
    --only hybrid_cond,hybrid_aux
```

The data uses GSM8K (`openai/gsm8k`) and Alpaca (`tatsu-lab/alpaca`) parquet files
from the Hugging Face Hub (paths are set in `gen.py`).

Sources: [NCM paper (arXiv 2610.14162)](https://arxiv.org/pdf/2610.14162),
[Speculators algorithms](https://docs.vllm.ai/projects/speculators/en/latest/user_guide/algorithms/)
([DFlash](https://docs.vllm.ai/projects/speculators/en/latest/user_guide/algorithms/dflash/),
[DFlash2](https://docs.vllm.ai/projects/speculators/en/latest/user_guide/algorithms/dflash2/),
[DSpark](https://docs.vllm.ai/projects/speculators/en/latest/user_guide/algorithms/dspark/),
[MTP/FastMTP](https://docs.vllm.ai/projects/speculators/en/latest/user_guide/algorithms/mtp/)).
