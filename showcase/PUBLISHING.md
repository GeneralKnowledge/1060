# Publishing the showcase repo

This directory prepares a standalone public repo for the no-CUDA GTX 1060 engine: fresh history (one commit), not a
fork of this lab repo, MIT, with llm.asm's MIT credit in `NOTICE`.

- `repo/`: the files written for the new repo (README, LICENSE, NOTICE, Makefile, docs/, server/, bench/).
- `MANIFEST`: which lab files go where, read from pinned commits (engine = PR 28's branch at 28fce71).
- `export.sh`: builds the new repo's tree from both, runs the checks, makes the one commit.
- `collect_results.sh`: run once on the laptop to copy the raw run summaries into `repo/bench/results/raw/`.

## Steps

1. (Optional, recommended) On the laptop: `showcase/collect_results.sh`, then commit and push `repo/bench/results/raw`.
2. Read the draft README and docs (`repo/`), change anything you'd say differently.
3. Create an **empty** repository on GitHub (no README, no license; you choose public or private).
4. Export and push:

   ```bash
   cd ~/1060 && git fetch -q origin claude/project-thread-jnliqg && git checkout -q --detach FETCH_HEAD
   showcase/export.sh /tmp/showcase-out          # ~1 min: builds, CPU self-tests, privacy scan, one commit
   cd /tmp/showcase-out
   git remote add origin git@github.com:<you>/<name>.git
   git push -u origin main
   ```

   Optional byte-for-byte kernel check during export: `NVRTC_PY=<venv python with nvidia-cuda-nvrtc-cu12==12.6.* and
   nvidia-cuda-runtime-cu12==12.6.*> showcase/export.sh /tmp/showcase-out`.

## Before publishing: decisions for you

- **Name.** Suggested: `nocuda-1060` (or `pascal-llm`, `bonsai-1060`). The README title doesn't use a repo name.
- **Snapshot.** The engine is pinned to PR 28's head (28fce71), which is not merged yet. Moving the pin in
  `MANIFEST` and re-running `export.sh` refreshes everything.
- **Copyright line.** `LICENSE` says "Copyright (c) 2026 GeneralKnowledge" (your GitHub name). Change it if you want
  your own name there.
- **Lab notebooks.** `engine/bonsai/*.md` are copied as written. They mention lab branches, threads and "user
  decision" timestamps. Fine for transparency; trim if you prefer.

## What is not in it (on purpose)

- Model weights (Apache-2.0, PrismML; `docs/models.md` says where to get them).
- The 1060 lab's other projects (research loop, mind, low-bit evaluations), the ixOS work, the Kaggle bundle tooling,
  the parked easy-tweak data (GSM8K/MATH items), LittleBit and compression experiments.
- Anything private: `export.sh` fails if it finds the laptop's address, user name or account names.
