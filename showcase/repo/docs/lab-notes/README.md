# Lab notebooks

These were written while the engine was built, one experiment at a time, and are kept as they were. They are
detailed and sometimes refer to the lab repository's branches, threads and paths rather than this repo's layout.
The curated story is in the other docs; these are the evidence behind it.

| Notebook | What |
|---|---|
| [`engine/pascal/RESULTS.md`](../../engine/pascal/RESULTS.md) | Qwen3-0.6B: the first no-CUDA engine on Pascal |
| [`engine/bonsai/RESULTS.md`](../../engine/bonsai/RESULTS.md) | Bonsai-9B engine, MTP, the position-102 investigation |
| [`gpu-audit.md`](gpu-audit.md) | Where a 9B token's time goes, first fixes |
| [`prefill.md`](prefill.md) | Batched prompt passes |
| [`engine/bonsai/TUNE_RESULTS.md`](../../engine/bonsai/TUNE_RESULTS.md) | Kernel audit, toggles, what was kept and removed |
| [`engine/bonsai/INTEGRATION_RESULTS.md`](../../engine/bonsai/INTEGRATION_RESULTS.md) | Everything merged: defaults, server table, agents, pool pressure, correctness |
| [`engine/bonsai/AUTOTUNE.md`](../../engine/bonsai/AUTOTUNE.md) | The autotuner |
| [`engine/bonsai/MTP_FORK_COMPARE.md`](../../engine/bonsai/MTP_FORK_COMPARE.md) | Our MTP vs the fork's |
| [`engine/bonsai/TWEAKS.md`](../../engine/bonsai/TWEAKS.md) | Reversible model tweaks (unmeasured) |
| [`engine/bonsai/serve_results/`](../../engine/bonsai/serve_results/) | Server check summaries |
| [`kaggle-t4.md`](kaggle-t4.md) | The Turing port on Kaggle T4s |
