# Autotune: the most out of this GPU for this model

`autotune.py` finds the best lossless settings of the server engine (`bonsai_serve`) for one GPU, driver and
model, and writes a profile that `serve.py` loads at start. Run it once per machine and again whenever the GPU,
driver, model file or engine changes (serve.py says when the engine has moved on since the profile was made).

```bash
./run_autotune.sh                 # quick: ~15 min for Bonsai-9B (2 rounds, fewer candidates)
QUICK=0 ./run_autotune.sh         # full search: ~45-60 min
EXTRA="--knobs NVP_WAIT_US,BONSAI_PREFILL" ./run_autotune.sh   # only some knobs
python3 autotune.py --model M.gguf --mtp MTP.gguf --dry         # print the plan, run nothing
```

## What it does

1. **Machine**: GPU name, driver, VRAM (nvidia-smi) and a content id of the model and MTP files give the
   profile key (`tune_key.py`): `<gpu>_drv<driver>_<model>_<id>_mtp<id>`.
2. **Fit**: the largest context that fits. The engine's own cap (from its max_ctx check; MAXSEQ is 65536 today), VRAM measured
   with nvidia-smi at two context sizes (fixed cost + cost per token, so fp16 KV, checkpoints and MTP are all
   counted as the engine really allocates them), minus what other programs hold and `--reserve-mib` (256).
   Then a start at that size and a long-prompt fill (whole context; 4K in quick mode) must succeed.
3. **Baseline**: the engine defaults at that context. Reference ids for four chat prompts (English, Python,
   French, Chinese) and a long prompt, decode tok/s per language and prompt tok/s.
4. **Tune**, one knob at a time (coordinate descent). For each knob, every round starts a fresh engine for the
   incumbent and each candidate in alternating order (interleaved A/B, like `hetero/stage1/run_ab.sh`). A
   candidate wins on the median of per-round paired gains, only if it is faster in every round (2 rounds) or
   most rounds (3+) by at least `--min-gain` (1%), with no language slower by more than 2%, and for knobs that
   touch both decode and prefill, neither getting worse by more than 1%.
   **Output gate** (user rule 2026-12-06): ids must equal the reference ids on every prompt, or split only at a
   near-tie (`serve_check.tie_report`: both top-2 gaps < 0.1, logits within 0.1, picks in each other's top 2),
   probed by restarting both settings at the split. Hotter than `--max-temp` (87 C)? It waits to cool first.
5. **Confirm**: defaults vs the tuned set, interleaved, both workloads.
6. **Profile**: `~/.local/share/bonsai/profiles/<key>.json` (one per machine, shared by every checkout;
   `BONSAI_PROFILE_DIR` overrides), plus `autotune_runs/<time>/` with `report.md`, `trials.jsonl` (every run),
   `autotune.log`, `engine.log`, `profile.json`.

`serve.py --profile auto` (default) applies the profile's context and settings; `--ctx`, `--nd` and any
`BONSAI_*`/`NVP_*` variable already set win over it; `--profile off` ignores it; `--profile PATH` uses a file.

## Knobs

| knob | default | tried | decides on |
|---|---|---|---|
| context (`max_ctx`) | 32768 | largest that fits | fit step |
| `NVP_WAIT_US` host wait | 50 | 0, 20, 100 | decode + prefill |
| `BONSAI_ND` MTP drafts | 2 | 1, off | decode |
| `BONSAI_PREFILL` tokens per prompt pass | 16 | 8, 0 | prefill |
| `BONSAI_PF_WR` GEMM row groups | 4 | 1, 2 | prefill |
| `BONSAI_PF_PREP_G` prep CTAs | 1 | 0, 2, 4 | prefill |
| `BONSAI_PREP2` (prefill builder only) | 8 | 0 | prefill |
| `BONSAI_PF_PREP`, `BONSAI_PF_DELTA` kernel versions | 3, 2 | 2; 1, 3 | prefill |
| `NVP_L1` L1 caching | 1 | 0 | decode + prefill |
| `BONSAI_DRAFT_VOCAB` | off | 32768, 65536 | **opt-in only** (`--knobs`) |

Not tuned, on purpose:
- Lossy toggles (`BONSAI_SKIP_LAYERS`, `BONSAI_HEAD_VOCAB`, coarser activation scales) are never tried.
- `BONSAI_DRAFT_VOCAB` is lossless but cuts draft acceptance on French (32%) and Chinese (16%); the user's
  review (2026-12-06) says it must not become a default, so the tuner only tries it when named.
- `BONSAI_KV` stays fp16 (validated; 32 doubles KV memory for no speed gain), `BONSAI_NCK` stays 4.
- `BONSAI_PREP2`/`BONSAI_ADD_R` are decode knobs of `bonsai_pascal` only: `bonsai_serve`'s multi-column
  decode (`k_prep_cols`, `k_q2c*`) never reads them.

## Other GPUs

Nothing in the tuner is GTX 1060 specific: candidates are the engine's env knobs, the fit is measured, and the
key includes the GPU name and driver. On a new card (Kaggle T4, later others) run the same script; for Kaggle it
belongs inside a bundle (one long queued run), not a run of its own.

## Dry run without a GPU

`serve_selftest/fake_engine.py` speaks the engine protocol. `FAKE_FAST=VAR=value` makes that setting 10%
faster, `FAKE_DIFF=VAR=value` makes it change the answer (the gate must reject it):

```bash
T=$(mktemp -d); python3 serve_selftest/make_gguf.py $T/tiny.gguf
printf '#!/bin/bash\nexec python3 %s/serve_selftest/fake_engine.py "$@"\n' "$PWD" > $T/fake; chmod +x $T/fake
FAKE_FAST=NVP_WAIT_US=0 BONSAI_SERVE_EXE=$T/fake BONSAI_PROFILE_DIR=$T/prof python3 autotune.py --model $T/tiny.gguf --mtp $T/tiny.gguf --quick
```
