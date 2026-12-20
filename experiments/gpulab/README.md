# gpulab: paired GPU vs CPU benchmark for chess and poker

First milestone of the GPU research platform (Bonsai, chess, poker on one execution layer): does the GPU
beat the CPU on **real** chess and poker workloads? Every experiment has a CPU reference, a correctness
comparison, throughput, memory and a pre-registered pass/fail gate. **No GPU run has happened yet**;
the laptop and Kaggle parts wait for the user's go.

## Layout

| Path | What |
|---|---|
| `gpulab/` | Shared execution layer, knows nothing about chess or poker: device setup + reproducibility switches (`device.py`), pinned staging and batching (`batching.py`), synchronised timing and interleaved A/B (`profile.py`), device/host memory (`memory.py`), content hashes (`repro.py`), batch-size sweep (`sweep.py`) |
| `workloads/chess_nnue.py` | Batched Stockfish 18 small-net evaluation in torch. `exact` = integer-exact (fp32 only where every partial sum is an integer below 2^24, checked from the weights) |
| `workloads/poker_policy.py` | Batched policy/value inference of the lab's PPO net (fp32, fp16, 16-policy population) |
| `workloads/poker_hands.py` | Batched seven-card evaluator and Monte Carlo equity on pre-drawn cards (integer pot shares) |
| `pascal/` | NNUE kernel for **our no-CUDA engine**: `nnue_kernels.cu` + `nnue_body.h`, host `nnue_pascal.c` on the Bonsai driver layer (`nvp.h` on the GTX 1060, `nvt.h` on T4), CPU emulation `nnue_emu.c`, exporter, committed sm_61/sm_75 cubins (`build_cubins.sh` reproduces them) |
| `patches/sf18-evalprobe.patch` | Stockfish 18 probe: time spent in NNUE evaluation, and a dump of positions from real search with the engine's own outputs (off unless `GPULAB_*` is set; bench stays 2050811) |
| `chess_search_probe.py` | Evaluation share of Stockfish search + the real-search position dump |
| `poker_table_baseline.py` | The poker lab's own table simulator (PokerKit) as the CPU baseline, with a time profile |
| `run_bench.py`, `compare.py` | One device per run; pairing and gates |
| `run_laptop.sh`, `kaggle/run_t4.sh` | GPU runs (user go 2026-12-19 22:24Z): GTX 1060 with thermal interlocks, Kaggle T4 x2 (chess on GPU 0, poker on GPU 1) |
| `pascal/gnue.py`, `pascal/make_sets.py`, `results/sets/` | Gate A: torch-free weight writer + edge net; committed position sets (real search 41,903, edge 60,000) with Stockfish's own outputs |
| `results/` | CPU results from the cloud (4 vCPU), the search dump (`search_evals_bench_d13.tsv.xz`) |

No Stockfish net, net-derived weight file or Stockfish source is committed: the nets come from npm
`stockfish@18.0.8` via the chess lab's `e1/get_nets.py` (only their sha256 is recorded), and Stockfish is cloned
and patched at run time. Some committed files ARE GPL-3.0-or-later: the probe patch
(`patches/sf18-evalprobe.patch`, a modification of Stockfish) and the code written from Stockfish's NNUE sources
(the kernel, its emulation, the chess workload, the set builders). The committed position sets hold Stockfish's
evaluation outputs. [LICENSING.md](LICENSING.md) lists each file's status and the datasets' provenance. The chess
and poker labs are imported from their own checkouts, never copied.

## Run (CPU, here)

```bash
pip install torch chess pokerkit==0.7.8 phevaluator==0.6.0 pytest "nvidia-cuda-nvrtc-cu12==12.6.*"
CHESSLAB=<chess lab>/experiments/chesslab ./setup_sf.sh        # Stockfish 18 + probe, bench 2050811
python3 chess_search_probe.py --sf $SF --out results/search_probe.json --dump /tmp/evals.tsv
python3 run_bench.py --device cpu --chesslab $CHESSLAB --net $NET --pokerlab $POKERLAB \
    --search-dump results/search_evals_bench_d13.tsv.xz --sf $SF --out results/cpu.json
python3 poker_table_baseline.py --pokerlab $POKERLAB --out $PWD/results/poker_tables.json
python3 compare.py --cpu results/cpu.json --search results/search_probe.json --tables results/poker_tables.json --md report.md
GPULAB_CHESSLAB=$CHESSLAB GPULAB_NET=$NET GPULAB_POKERLAB=$POKERLAB python3 -m pytest -q tests
python3 tools_exhaustive_7card.py $POKERLAB results/hand_eval_exhaustive.json   # all 133,784,560 hands, ~5 min
```

## Gates for a GPU result (user 2026-12-19 22:24Z)

- **A, numerical.** Zero mismatches against Stockfish's own outputs on the real-search set and on the edge set, and on
  every call of every batch size in the sweep (repeatability across batch sizes). The edge net
  (`pascal/gnue.py edge_tensors`, seed 20261219) pushes each integer step to its boundary: accumulators to
  -31,630..32,974 (past both clamp edges on ~92% of lanes), int8 weights at -128/+127, fc0 sums to -182,225,
  75% of squared activations saturated, negative skip terms and negative final sums (truncating divisions).
  Its reference is Stockfish 18 run with that net; a numpy int64 model, the lab SmallNet and the kernel's CPU
  emulation all agree with it exactly (`results/sets/sets.json`). Odd negative PSQT differences occur only in
  the real set (11,555 positions).
- **B, actual acceleration.** S = T_CPU / T_GPU, end to end (upload, launch, kernel, readback), per batch size.
  Chess CPU reference = Stockfish's small-net eval at 987 ns x 4 cores; poker equity reference = the lab's
  equity() loop x cores. The crossover batch is the first batch from which S stays >= 1.
- **C, scaling.** At least 3 batch sizes over at least 2 classes: interactive (1-32), offline bulk (64-4096),
  large-scale self-play (>= 8192).

## What was reused from the Bonsai engine (not rebuilt)

`pascal/nvp.h` (device bring-up, memory, cubin loading, QMD launches, pushbuffers, semaphores),
`kaggle/nvt.h` (its Turing twin), `pascal/build_cubin.py` (NVRTC, no toolkit), `bonsai/kernel_audit.py`
(registers, spills, occupancy), `kaggle/load_check.c` (CPU loader check: both cubins pass),
`bonsai/gpu_wait.sh` (one GPU job at a time). Kernel rules from `PORTING_NOTES.md` followed: no local
arrays or spills (pain points 14, 15), a fresh QMD slot per launch (11), CPU-checkable phases (the
engine's `check_ref.py` idea: the kernel's own phases run on the CPU in `nnue_emu.c`).
