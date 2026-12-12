# Model compression lab: how much of a network's stored information is necessary?

Asked for by Reuben on 2026-12-08. TinyStories (GPT-Neo, 8M and 33M, trained on the same task) is the
laboratory; anything that works is then checked on real Bonsai-9B matrices.

Three questions, kept apart:

1. **Lossless**: reconstruct exactly the same weights (round trips are checked, not assumed), or run an
   exactly-equivalent representation (same function in exact arithmetic; the drift reported is fp32 rounding).
2. **Structure**: which compact matrix structures do trained weights actually contain? Each family is compared
   with the same matrix with its entries shuffled, so only real structure counts.
3. **Lossy, controlled**: fp16 -> int8 -> 4-bit -> ternary (PTQ1_0 layout, 1.75 bpw) -> LittleBit 0.7/0.55/0.3
   -> hybrid (factors + ternary residual), per part of the model, plus sensitivity-guided mixed allocation.

Measured for every configuration: bytes, PPL on TinyStories validation text, KL to the reference, top-1
agreement, greedy-story token agreement, sample stories, conversion time, numpy prefill/decode speed.

## Engine path

TinyStories is GPT-Neo, which the no-CUDA Bonsai engine does not run. `tsmodel.py` is a small numpy GPT-Neo
(no torch: weights load from `pytorch_model.bin` through a restricted unpickler) whose linear layers are
objects with `.apply(x)`, so LittleBit and hybrid layers run **factorised, without building W**.
Quantised formats run dequantised (numpy has no int kernels): their sizes are exact, their speed is not
meaningful. A GPU kernel comes only for a representation that earns it.

## Files

| file | what |
|---|---|
| `tsmodel.py` | loading, tokenizer, numpy GPT-Neo forward with pluggable linear ops |
| `formats.py` | lossless coding/analysis, attention gauge rewrite, lossy formats (reuses `../littlebit/lbprep.py`) |
| `ladder.py` | stages: `stage0`, `lossless`, `lossy` (`all` runs them, `report` renders REPORT.md) |
| `structure.py` | structure probe: low-rank, Toeplitz, block-circulant, Kronecker, block dictionary, tensor train, sparsity; TinyStories or a Bonsai GGUF |
| `sensitivity.py` | per-matrix sensitivity map, budgeted allocation, full-model validation vs uniform |
| `test_ladder.py` | offline tests (synthetic weights) |
| `results/` | reports of the runs |

## Run

```bash
pip install numpy tokenizers zstandard safetensors
M=models/TinyStories-33M; D=data/TinyStories-valid.txt
# models: roneneldan/TinyStories-33M, -8M (config.json, vocab.json, merges.txt, tokenizer.json, pytorch_model.bin)
# data:   datasets/roneneldan/TinyStories TinyStories-valid.txt; first 100 MB of TinyStories-train.txt for vocab counts
python3 ladder.py all --model $M --data $D --out runs/33m --timing --trim-counts train-head100MB.counts.npy
python3 sensitivity.py --model $M --data $D --out runs/33m
python3 structure.py --model $M --out runs/33m
python3 ladder.py report --model $M --out runs/33m
python3 structure.py --gguf ~/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf --out runs/bonsai9b   # laptop
```
