# Reproducing the numbers

All benchmark scripts live in `engine/bonsai/` (they start the engine, the server and each other from that
directory). Each one builds what it needs, waits until the GPU is idle, writes a run directory next to itself
(`*_runs/<UTC time>/`) with the full log and a summary, and never needs sudo or downloads.

Common environment:

```bash
export MODEL=$PWD/models/Ternary-Bonsai-2-9B-Q2_0.gguf
export MTP=$PWD/models/Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf
export FORK=/path/to/llama.cpp/build/bin     # a llama.cpp build with llama-server (PrismML's fork for PQ2_0/PTQ1_0/MTP)
```

Run one benchmark at a time with nothing else on the GPU, on mains power (on the 1060 laptop: the 130 W charger,
not USB-C), and with the card below ~85 C; the scripts log GPU clocks, temperature and any Xid errors.

| Number (README / docs/results.md) | Script | Time | Output |
|---|---|---|---|
| 9B engine vs llama.cpp, one token per pass (58.4 vs 27.5) | `bench_bonsai.sh` (`LLAMA_BIN=` a stock build dir) | ~5 min | prints the medians |
| 9B MTP, 1 and 2 drafts (79.7 / 82.2) | `run_mtp.sh` | ~6 min | prints tok/s, acceptance, id check |
| 9B server vs fork server, client side (56.3 / 77.9 vs 31.5 / 67.7; fork `-np 4`; TTFT 256 and 30K) | `run_table.sh` | ~45 min | `table_runs/<t>/TABLE.md` |
| 27B ours vs fork (17.8 vs 8.9; TTFT 3K) | `run_table27.sh` (`MODEL=` the 27B PTQ1_0 file) | ~20 min | `table27_runs/<t>/TABLE.md` |
| Agent modes (177.8 interactive, 221.1 throughput) | `run_autotune.sh` first (makes the profile), then `run_night.sh` with `PARTS=modeslive` (re-measures the agent modes into it) | ~15 + ~35 min | `night_runs/<t>/SUMMARY.txt` + modes table |
| Shared pool under load (p95 204 s vs 37 s) | `run_night.sh` with `PARTS=poolpress` | ~30-35 min | `night_runs/<t>/poolpress.log` |
| Prompt rate at 4K depth (309 vs 292.7) | `run_ppcompare.sh` | ~10 min | `pp_runs/<t>/run.log` |
| Long-story summary and reading test | `summ/run_summ.sh` (`TASK=qa` for the 20 questions) | ~15-30 min | `summ/summ_runs/<t>/SUMMARY.md` |
| Server correctness counts (23 / 4 / 0) | `run_serve.sh` (`ENGINE_ONLY=1` for the engine checks) | ~25 min | `serve_runs/<t>/` summary |
| Autotune profile for your machine | `run_autotune.sh` | ~15 min | `autotune_runs/<t>/report.md` |
| Qwen3-0.6B (183.4 vs 111.7) | `engine/pascal/run_qwen3.sh` | ~3 min | prints tok/s |

`run_night.sh` runs several of these as one bundle with per-part time limits (see its header for the part list).

## Measurement rules used throughout

- Interleaved A/B: configurations alternate within each round (order rotated), and the result is the median of
  round medians. Never one config after another.
- Client-side numbers for servers: the same prompts, sent the same way, to every server.
- Every speed result is paired with an output check (exact / near-tie / genuine, see `docs/correctness.md`).
- Thermals and power are logged; runs on battery or a weak charger are discarded.

## Results in this directory

`results/` holds the summaries of the runs quoted in the docs, as far as they have been collected from the test
laptop. The lab notebooks in `engine/bonsai/*.md` quote the rest with their run directory names.
