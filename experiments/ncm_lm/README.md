# NCM-LM Track B: MHFP-0 (P0 code)

Code for the multi-horizon future-state prediction pilot. The frozen spec is `05-mhfp0-spec.md` (v1.1) in the
project files under `ncm-lm/`; docs 01–04 there hold the evidence dossier, architecture and programme.

**Scope: P0 plus offline data-pipeline code.** CPU code and tests on synthetic data. No downloads, no Kaggle or
laptop runs. The real Mistral tokenizer and FineWeb-Edu shards are used only after a separate approval (smoke
session, spec section 7).

| File | What |
|---|---|
| `mhfp/config.py` | Model (8x512, d_ff 1408, ctx 1024, 32K vocab), arms A0/A1/A2/A3/A2s, training config, config hash |
| `mhfp/model.py` | Trunk (RMSNorm, RoPE, SDPA causal, SwiGLU, tied embedding), aux heads, losses per spec section 4 |
| `mhfp/data.py` | Dedup, packing with document ids, fixed window order (shared by all arms), A2s partner choice |
| `mhfp/flops.py` | Analytic training FLOPs per token (spec section 5) |
| `mhfp/prep.py` | Parquet -> dedup -> SentencePiece -> doc-disjoint splits by SHA-256(source id) -> uint16/uint32 memmaps + manifest |
| `mhfp/validate.py` | Pre-flight checks, no training: EOS and boundaries, disjoint splits, quotas, file hashes, train tokens vs A0 need, window stats, A2s on real windows; with the sources also re-tokenising and split reproduction |
| `mhfp/train.py` | Run plans (equal-FLOP, A0-tok, A0-rep), AdamW + warmup/cosine, fp16 AMP on CUDA, full-state checkpoints, accounting |

Tests (52, about 15 s on CPU; `test_prep.py` trains a 300-token SentencePiece model and writes parquet locally):

```bash
python -m pytest experiments/ncm_lm/tests -q
```

They check: parameter counts (25.69M trunk, 42.07M total); the FLOP table (277.6 / 418.6 / 315.2 / 456.2 M
per token, 302.8 M full attention) and agreement with `torch.utils.flop_counter` within 5%; causality of the
trunk and every head; validity masks at document boundaries; the BoW n_t >= 8 rule and its equality with the
soft-label CE; stop-gradient latent targets; A2s document-disjoint partners and the control-pool fallback;
finite losses for every arm; bit-exact resume (A0, A3, A2s) including RNG, data cursor and optimiser; A0-rep
repetition order; the EMA-target variant.

Pipeline checks (`test_prep.py`): dedup (exact and whitespace variants, empty documents), quotas filled without
cutting documents, byte-identical output on rerun and with 2 tokeniser processes, byte-identical token and doc-id
files when the parquet rows are shuffled, including the same text under several source ids (the canonical copy is
the one with the smallest (SHA-256(salt+id), SHA-256(raw text)); doc ids are ranks in hash order), tokenizer mismatch refused, and the validator catching an EOS inside a document, a
missing EOS, a document leaking between splits, and a changed file.

The validator separates **structural** checks (the pipeline is wrong if one fails; exit code) from **capacity**
checks (split quotas, train tokens for A0's ~200M: a single shard can be valid but too small). The A2s overlap check
is sampled (first 200 micro-batches), not every window. `manifest.json` records peak RSS, wall time and document
counts, to be reported for the first real shard.

On real data (after approval):

```bash
python -m mhfp.prep  <out> --parquet <shard>.parquet --tokenizer tokenizer.model
python -m mhfp.validate <out> --parquet <shard>.parquet --tokenizer tokenizer.model --json preflight.json
```
