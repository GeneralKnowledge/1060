# Mario Evolution Lab (MEL)

A research platform for evolving game-playing agents, with Super Mario World
as the first environment. The original
[MarioWorldAI-NEAT](https://github.com/healthpotionstudios/MarioWorldAI-NEAT)
(MIT, commit `41df8eb`) is kept as the permanent baseline. Every new technique
has to beat that baseline on a frozen evaluation suite.

Status: Milestone 1 (expanded, see below) is built and tested on the
synthetic stand-in game. The first Super Mario World run is
`scripts/laptop_m1.sh` on the laptop. Reuse decisions (stable-retro,
neat-python, pyribs, SimpleNEAT, NeuroArena) are in
[docs/adr-001-reuse.md](docs/adr-001-reuse.md).

Milestone 1 covers:

* the original `marioworld.py` running **byte for byte unchanged** under
  `legacy/run_original.py`, which swaps in substitutes for the Windows/GUI/old-Gym
  pieces only; a test shows it gives the same per-genome fitness as the
  lab's legacy mode over two generations;
* legacy and modern NEAT baselines, each environment change a named switch;
* raw, structured (MarI/O-style tile/sprite grid read from RAM) and hybrid
  observations (`configs/structured_neat.yaml`, `configs/hybrid_neat.yaml`);
* every episode of every genome recorded with its button trace, parents and
  species (`episodes/gen-NNNNN.jsonl.gz`, `lineage.jsonl`), replayable
  exactly (`mel replay-trace`, checked against the recorded fitness);
* evaluation on the training level plus held-out levels, reported
  separately; paired comparison of two agents (`mel compare`, sign test);
* budgets (frames, minutes, stall generations) and a CPU temperature guard
  that pauses or stops between generations;
* `mel report RUN`: where and why agents die or stall, diversity, progress.

## Layout

| Path | What |
|---|---|
| `legacy/original_neat/` | The original scripts, config and data files, byte for byte. `legacy/fetch_legacy.sh` fetches the save states and the three 21 MB checkpoints at the pinned commit and checks their SHA-256 |
| `mel/environments/` | `MarioEnv` (Gymnasium-style `reset(seed)` / `step` → 5-tuple, headless), the action contract (`actions.py`), observation encoders (`observations.py`), the extended RAM map (`integration/data.json`), and `synthetic.py`, a small deterministic side-scroller so everything runs without the ROM |
| `mel/agents/` | The `Agent` contract (`act`, `reset`, `save`, `load`) and `NeatAgent` |
| `mel/evolution/neat_runner.py` | Seeded, checkpointed NEAT training with process-parallel, fault-isolated evaluation |
| `mel/evaluation/` | Fitness rules (`legacy`, `progress_v1`), episode runner with behaviour descriptors, evaluation suite, determinism check |
| `mel/storage/experiments.py` | Run directories: manifest (config, seeds, git revision, package versions, hardware, ROM hash), metrics, failures, champions, checkpoints |
| `configs/` | `legacy_neat.yaml` (NEAT v1 as originally run), `baseline_neat.yaml` (same NEAT, corrected environment), `smoke_synthetic.yaml` |
| `scripts/laptop_m1.sh` | The first real run on the laptop (about 30 minutes, CPU only) |

## Legacy versus modern baseline

Both use neat-python 0.92 (the version the original ran on; it loads the
2020 checkpoints and config unchanged) and the identical NEAT config. They
differ only in the environment handling, and every difference is a named
switch in the config, so it can be ablated one at a time:

| Setting | Legacy (`legacy_neat.yaml`) | Modern (`baseline_neat.yaml`) |
|---|---|---|
| `observation` | `legacy_pixels`: the exact original code, including a BGR/RGB swap before grey conversion (blue is weighted as red) and a 37-wide by 42-high resize | `modern_pixels`: same 37x42 grid (still 1,554 inputs), correct grey, area resampling, scaled to [0, 1] |
| `action_decoder` | `legacy_truncate`: retro does `int(output)`, so a button is pressed only when a sigmoid output is exactly 1.0 | `threshold`: pressed at >= 0.5 |
| `fitness` | `legacy`: game reward (score x 10) + final score; stops after 350 frames without a *score* increase or at the first lost life; `xMax` is computed but never used | `progress_v1`: distance + completion bonus + time bonus; stops at death, completion, or 600 frames without new *distance* |
| `episode_end` | `scenario` (lives == -1) | `life` (first death or completion) |
| workers | 1 (the original was sequential) | 3 |

Legacy and modern results are reported separately. For a comparison, both
champions run the same evaluation suite (same states, seeds, no-op starts,
`progress_v1` scoring), each with its own input/output contract.

Facts found while porting:

* The original code reads `info['x']`, but the repository's `data.json` has
  no `x`, so it could not have run as published. The lab's RAM map adds `x`
  (`$7E0094`), `y`, player animation (death = 9), end-of-level timer, game
  mode, power-up and level number. Reading the six original save states
  directly (`mel inspect-state`) gives plausible values (x = 16, lives = 4,
  game mode 20, timers 300 or 400). Completion and death detection still
  need confirming on the emulator: `mel doctor` and the laptop run do that.
* Every original state starts with 4 lives, so the original `lives == 3`
  rule means the first death ends the episode.
* The original checkpoints hold the population after reproduction: only
  the elite genome has a fitness. "Which genome finished the level" has to
  be found by replaying all 20, which `laptop_m1.sh` does.
* The YoshiIsland2 champion's outputs are saturated (exactly 1.0 or about
  1e-26), which fits having evolved under the truncating decoder.

## Reproducibility

* `random.seed(training.seed)` before the population is built; checkpoints
  carry the RNG state, so a resumed run continues the same sequence.
* Each episode's seed is derived from (run seed, generation, genome,
  state, episode), never from worker scheduling, so 1 worker and N workers
  produce identical metrics (tested).
* The emulator is deterministic; seeds only change the number of no-op
  frames before the agent starts (`noop_max`). The suite records the
  SHA-256 of every button trace, so identical play is checkable.
* A genome that raises, or whose worker process dies (retried once in a
  fresh pool), gets `failure_fitness` and a line in `failures.jsonl`; the
  rest of the generation is unaffected (tested).

## Running it

```bash
python3 -m venv ~/mel-venv && ~/mel-venv/bin/pip install -e '.[retro,test]'
./legacy/fetch_legacy.sh
~/mel-venv/bin/python -m stable_retro.import /dir/with/your/rom   # Super Mario World (USA), SHA-1 6b47bb75...
mel doctor --states YoshiIsland2Yellow,YoshiIsland1
mel train --config configs/baseline_neat.yaml --generations 5
mel evaluate --config configs/baseline_neat.yaml --agent runs/<run>/champions/best.pkl.gz
mel replay --config configs/baseline_neat.yaml --agent <agent> --video replay.mp4
python -m pytest -q          # no ROM needed
```

The ROM is not included and cannot be: it has to be a copy you own.

## M2: multi-level, varied-start NEAT

M1 (single level, `configs/{legacy,baseline,structured}_neat.yaml`) stays as the
fixed reference. M2 keeps the same three tracks in `configs/m2_{legacy,modern,structured}.yaml`:

* **Levels.** Train on Yoshi's Island 1-4, two per generation in a seeded
  rotation. Validation levels (Donut Plains 1 and 3) pick the generalist
  champion and are never part of fitness. Test levels (Donut Plains 2 and 4,
  Forest 1, Vanilla Dome 3) are touched only by `mel evaluate` after training.
  The config refuses any overlap between the three sets.
* **Starts.** 0-30 random idle frames before control. Every genome in a
  generation gets exactly the same starts (paired selection); they change
  between generations.
* **Objective.** Legacy keeps the original fitness rule unchanged. Modern and
  structured use `progress_v2`: furthest progress first, then completion and
  time, minus 200 for dying. Score counts only after 256 px of progress, at
  0.1 per point and capped at 200, so score farming can't beat progress.
* **Two champions.** `champions/best.pkl.gz` (best training fitness) and
  `champions/generalist.pkl.gz` (every 5 generations the top 3 genomes play
  the validation levels with 3 fixed seeds; best mean wins; `validation.jsonl`).
* **Safety.** The guard before every genome (pause/resume), a hard abort
  inside an episode at `thermal.stop_c`, `budget.max_episode_seconds`,
  `budget.max_generation_minutes`, `budget.max_minutes`, and `thermal.jsonl`
  (CPU temperature every 5 s for the whole run). Aborted genomes are in
  `failures.jsonl`, and per generation in `metrics.jsonl` (`aborted`).

Obstacle study (`mel deaths RUN --x-min 1280 --x-max 1407`): replays every
distinct episode that died in that range, plus episodes that got past it.
Writes `OBSTACLE.md` and `deaths.json`. These hold the last 90 frames of
position, speed and buttons, the take-off of each death compared with the
crossers' take-offs (`absent` / `early` / `late` / `slow` / `in_range`), and
the cause (`fall` / `enemy`). Also writes screenshot contact sheets and the
tile grid. Save states taken 200 px before the obstacle form an
obstacle-specific evaluation set. `scripts/laptop_m2.sh` runs the study on
the M1 runs and then M2 for all three tracks.

Roadmap (M2 Mario levels, then M3-M6 cross-game generalisation starting with Donkey Kong Country): [docs/roadmap.md](docs/roadmap.md).

## Notes for later milestones

* neat-python 2.x refuses the 2020 config (new required keys). Moving to
  it is its own controlled experiment, not part of the baseline.
* neat-python 0.92 checkpoints pickle `itertools.count`, which Python 3.14
  drops. The laptop runs Python 3.12.
* Speed: the 1,554-input recurrent network costs about 1.4 ms per frame in
  pure Python (about 680 frames/s with the synthetic game on the cloud
  machine). On the laptop the emulator adds its own cost; the run reports
  frames per second per generation. A vectorised network that gives
  identical outputs is the obvious first speed-up.
