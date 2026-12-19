# ADR 001: What to reuse, what to build

Status: proposed, 2026-12-18. Audit of the repositories at the commits below,
read in full where it matters. A cloud prototype checked the pyribs part.

## Decision

| Part | Choice | Status |
|---|---|---|
| Emulator and game interface | **stable-retro 1.0.2** (Farama) | Already in use |
| Baseline NEAT | **neat-python 0.92**, the library the original used | Already in use; loads the 2020 config and checkpoints unchanged |
| Behaviour archive / MAP-Elites | **pyribs** (MIT), archive only at first | Adopt in Milestone 3 |
| SimpleNEAT | **Reference only**: no licence, so its code cannot be copied | Its Mario *setup* becomes a third baseline config on neat-python |
| Dashboard | **Our own small FastAPI page**, read-only over run directories; NeuroArena as a design reference | Later milestone |
| QDax, EvoTorch | Not now. Revisit when there is a fixed-size controller worth running on the GPU | Parked |
| Experiment runner, records, evaluation | **Ours** (built in PR 54) | No library does this for NEAT on stable-retro |

No fork and no vendored code. Two new dependencies at most (pyribs now, FastAPI later).

## SimpleNEAT (InexperiencedMe/SimpleNEAT @ 8fb4d87, 2026-03-20)

* **Licence: none.** The repository has no LICENSE file and the README names none, so by default all rights are reserved. We can learn from it, but we cannot copy code from it.
* About 500 lines of NEAT. It is deliberately not faithful to NEAT: a split connection stays active, activations are tanh only, and the compatibility threshold adapts to a target species count. It is clear code, but it is no better as a NEAT implementation than neat-python, and it is not the algorithm our baseline used.
* The Mario example as published calls `runEvolution(config)`, but the function needs an environment maker as its second argument, so the script fails before training starts.
* **What is worth taking is the setup, not the code.** Its reported Mario success (solved in under 10 hours, 16-hour run, hardware not stated) comes from very different choices from the original tutorial:
  * DonutPlains1, not Yoshi's Island 2
  * 16x16 inputs, green channel only, from the bottom-right 70 % of the screen (256 inputs, not 1,554)
  * 6 buttons, not 12 (B, Y, Down, Left, Right, A)
  * a population of 240, not 20
  * fitness = progress, minus 0.1 per frame, plus 2,000 for finishing; it stops after 300 frames with no progress
  * a dynamic compatibility threshold
  * win detection from `$1493 > 0`, `$13CE >= $80` or animation 12. That is wider than our `$1493` test, and we should adopt it.
* **Action:** add a `simpleneat_setup` config on neat-python that reproduces these environment choices. Comparing it with our baseline shows whether their success came from the setup or from their NEAT variant. A few of these choices (the action subset, the crop-and-colour encoder, the dynamic threshold) become named switches.

## pyribs (icaros-usc/pyribs @ 29fa9b0, v0.12.2, MIT)

* Archives (Grid, CVT, sliding boundaries, density/proximity for novelty), emitters (Gaussian, iso-line, CMA-ME/CMA-MAE, gradient), schedulers, and the standard QD statistics (coverage, QD score).
* **The fixed-dimension catch is real, but it doesn't block us.** Emitters need fixed-length parameter vectors, so they can't evolve NEAT genomes. The archive itself works fine as a store: `GridArchive(solution_dim=1, …, extra_fields={"genome_key": …, "generation": …})` holds NEAT genome keys next to their objective and behaviour measures. The cloud prototype inserted 100 keyed genomes and got coverage, QD score and the best genome key back, plus a pandas export. NEAT keeps topology evolution, and pyribs only keeps score.
* Emitters (CMA-ME) become useful in the fixed-size-controller milestone (CMA-ES over a small GRU/MLP), where they fit naturally.
* Dependencies: numba, pandas, scikit-learn, scipy. These are CPU only and fine on the laptop. The first `add` takes about 3 s of numba compilation.

## NeuroArena (hamza-m-farooqi/neuro-arena @ d31235e, 2026-03-21)

* The README says MIT, but there is no LICENSE file. That's fine for taking ideas; confirm with the author before copying code.
* Stack: FastAPI + WebSocket, React 19 + Vite + Recharts, MongoDB (motor), JWT admin, neat-python 2.0, pygame. Its only environment is Flappy Bird.
* **Worth copying as design:** named runs with resume, per-run overrides from the UI, a live stream over WebSocket, saved champions you can compete against, and a `BaseEnvironment` registry.
* **Not worth taking:** MongoDB and authentication (one user on a private laptop), the trainer running as a thread inside the web server (one crash takes both down; our runs are separate processes with files on disk), and neat-python 2.0 (it refuses our baseline config). It has no replay yet, which is the feature we most need.
* **Action:** the dashboard reads our run directories (manifest, metrics, episodes, traces, lineage), replays traces through the emulator, and starts or stops runs as separate processes. It's small, with no database.

## QDax and EvoTorch

Not evaluated in depth. QDax needs JAX and EvoTorch needs PyTorch. Neither evolves topologies, and their speed advantage comes from vectorised environments, which an emulator doesn't give us. Before adopting either, check that a current JAX or PyTorch build still supports this Pascal GPU (sm_61) with driver 550, and measure whether the GPU helps at all when the emulator is the bottleneck.

## Consequences

* Nothing built in PR 54 is thrown away. The environment adapter, evaluation suite, run records and traces are exactly the parts no library provides for this combination.
* Milestone 3 (behaviour archive) is mostly integration: NEAT genomes, our behaviour descriptors, and a pyribs archive keyed by genome. That makes the headline experiment possible: **does a NEAT population find several different ways through a level?** The archive cells are routes and styles, for example average height in the level × jump rate.
