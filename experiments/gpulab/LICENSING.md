# Licensing and provenance (gpulab)

The 1060 repository has no top-level licence yet; that is a separate decision. This file records what in
`experiments/gpulab/` comes from or depends on Stockfish (GPL-3.0-or-later), so the status of each part is
explicit rather than assumed. It is a record of provenance, not legal advice.

## Not committed

- **Stockfish nets** (`nn-37f18f62d772.nnue`, `nn-c288c895ea92.nnue`), the **edge net** made from the small net,
  and every **`*.gnue`** weight file. Each run builds them from a net the user already has (npm
  `stockfish@18.0.8`, or tests.stockfishchess.org); only their sha256 is committed (`results/sets/sets.json`).
- **Stockfish source and binaries.** `setup_sf.sh` clones the official tag `sf_18` and applies the patch at run time.

## Committed, GPL-3.0-or-later

These files are, or are written from, Stockfish 18. The same decision as the chess lab (user, 2026-12-19
17:30Z: chess lab GPL-3.0-or-later) applies to them. Each carries an SPDX line.

| File | Why |
|---|---|
| `patches/sf18-evalprobe.patch` | A modification of Stockfish's `src/evaluate.cpp`: a derivative of Stockfish |
| `pascal/nnue_body.h`, `pascal/nnue_kernels.cu`, `pascal/nnue_emu.c` | The small net's integer forward pass, written from Stockfish 18's `src/nnue/` sources |
| `workloads/chess_nnue.py` | The same forward pass in torch (via the chess lab's `e1b/smallnet.py`, itself GPL-3.0-or-later) |
| `pascal/gnue.py`, `pascal/make_sets.py`, `pascal/export_nnue.py`, `pascal/gpk.py`, `pascal/make_packed_sets.py` | Read the net through the chess lab's `nnuec/sf18.py` (layout from Stockfish) and repeat the forward pass |
| `pascal/chess_mini.h`, `pascal/selfplay.c` | HalfKAv2_hm feature indexing and the integer forward pass written from Stockfish 18 (the move generator itself is original) |
| `pascal/nnue_kernels.cubin`, `pascal/nnue_kernels_sm75.cubin` | Compiled from `nnue_kernels.cu` (rebuild: `pascal/build_cubins.sh`) |

The chess lab code is imported at run time from its own checkout and never copied here.

## Committed data derived from Stockfish runs

| File | Content | Provenance |
|---|---|---|
| `results/search_evals_bench_d13.tsv.xz` | 41,903 FENs + Stockfish's small-net outputs (psqt, positional) | Positions Stockfish 18 visited while searching its built-in bench positions (`src/benchmark.cpp`) to depth 13, with the probe patch, `GPULAB_FORCE_SMALL=1`, net `nn-37f18f62d772` |
| `results/sets/real_*.bin.xz` | Feature indices + the same outputs | The positions above, featurised (HalfKAv2_hm indices) |
| `results/sets/edge_*.bin.xz` | Feature indices + Stockfish's outputs with the edge net | Stockfish 18 run with the edge net on its bench positions (depth 9) and on `pascal/edge_positions.epd` (our own positions, 3,000 nodes each); sampled to 40,000 + 20,000 |
| `results/sets/pk-*_*.bin.xz` | Feature indices + Stockfish's outputs with the packed test nets | Stockfish 18 run with each `pascal/gpk.py` variant's dequantised net (derived from nn-37f18f62d772) on its bench positions, depth 9, 20,000 sampled |
| `results/search_probe_cloudcpu.json`, `results/cpu_cloud4.json` | Timings and counts | Our measurements |

No net weights are in these files: they hold board positions, feature indices and evaluation outputs. Because the
positions come from Stockfish's bench list and search, and the outputs from running the GPL net, they are
documented here and kept with the GPL-3.0-or-later chess material, not presented as independent of Stockfish.
They should move with the chess code if it is ever split out (for example into `chess-evolution-lab`).

## Everything else

The shared layer (`gpulab/`), the poker workloads (`workloads/poker_*.py`, using the MIT/Apache poker stack:
PokerKit MIT, phevaluator Apache-2.0), `run_bench.py`, `compare.py`, the run scripts and the tests contain no
Stockfish code. They import the poker lab from its own checkout.
