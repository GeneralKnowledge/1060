# ADR-002: What to reuse from four external projects

Status: proposed, 2026-12-19. This ADR records an audit only: no code was
copied, nothing was forked and the lab was not changed. Each item becomes
code only after it shows a measured improvement over what the lab already
has.

The source of each repository was read at the commit below:

| Project | Commit | Licence | Language and size |
|---|---|---|---|
| [MatPoliquin/stable-retro-scripts](https://github.com/MatPoliquin/stable-retro-scripts) | f4dee3c | MIT | Python, ~10k lines (SB3/PyTorch) |
| [umd-xlab/mario-kart](https://github.com/umd-xlab/mario-kart) | f24905b | **none** | Python, ~1.1k lines |
| ↳ its game integration, [esteveste/gym-SuperMarioKart-Snes](https://github.com/esteveste/gym-SuperMarioKart-Snes) | f84a1a9 | MIT, **but it ships `rom.sfc`** | stable-retro integration and Lua |
| [LionelBergen/Bizhawk-NEAT-GameSolver-ML-AI](https://github.com/LionelBergen/Bizhawk-NEAT-GameSolver-ML-AI) | 1f15274 | **none** | Lua, own NEAT |
| [ScottStevenson/SuperAstra](https://github.com/ScottStevenson/SuperAstra) | b88da7f | MIT | Python and Lua, ~1.4k lines (OpenAI API agent) |

A repository with no licence can be read and cited, but its code can't be
copied. MIT code can be adapted, with attribution in the file it lands in.

## Findings per project

### stable-retro-scripts (MIT)

- **What it is:** a PPO training stack built on Stable-Baselines3. Its games
  are NHL94 and Mortal Kombat II on the Genesis, plus Pong. It has no SNES
  platformer. `es.py` is a 3-action Pong stub, not a usable evolution
  strategy.
- **Curriculum** (`train_curriculum.py`, `curriculum/*.json`): a list of
  phases (state, timesteps). Each phase starts from the previous phase's
  model (`merge_phase_config` sets `load_p1_model`). Phases advance after a
  fixed number of steps. There is no promotion criterion, no held-out
  evaluation and no seeds per phase. Our M5 curriculum needs all three, so
  the only thing worth taking is the JSON shape (common block plus phases).
- **Comparison** (`compare_models.py`): two models play side by side on
  video, with their TensorBoard reward curves. There are no paired seeds and
  no statistics. `mel compare` already does more.
- **Worth taking: `StochasticFrameSkip`** (`env_wrappers.py`). These are
  sticky actions: with probability p, the previous action repeats for a
  frame. This is the standard guard against agents that memorise a
  deterministic emulator (Machado et al. 2018 use p = 0.25). It answers
  "learn Mario, not exploit YI2" more directly than idle-frame starts do.
  About 30 lines.
- **Later, for a PPO comparison track:** the per-game observation-wrapper
  registry (`game_wrappers_mgr.py`) and the IMPALA and Nature CNN extractors
  (`models.py`).

### umd-xlab/mario-kart (no licence) and the SMK integration (MIT)

- **What it is:** PPO on Super Mario Kart through stable-retro-scripts.
  `trace.py` writes per-step CSV traces (x, y, direction, speed, surface,
  checkpoint, lap). `telex_mario/test_mario.py` then checks Signal Temporal
  Logic rules on those traces with the external `telex` tool. Its rules are:
  - a global speed limit, `G[0,2000](speed < 900)`;
  - "return to the track within 120 frames";
  - "wait to accelerate in the first curve".
  - The checker returns a pass/fail and a robustness margin.
- **Worth taking: the idea, not the code.** We would state behaviour rules
  over the telemetry the lab already records, and report a robustness margin
  next to fitness. Lab examples:
  - never die twice at the same x in one evaluation;
  - after a jump, land within N frames;
  - no score gain without progress (score farming);
  - the same outcome across the 20 starts.
  - The always/eventually-within-a-window operators take about 50 lines, so
    we don't need `telex` (unmaintained, Python 2 era).
- **Super Mario Kart as the third game:** esteveste's integration has 25
  track save states, a RAM map (kart x/y, speed, direction, surface,
  checkpoint, lap), and a `script.lua` reward of checkpoint + lap ×
  lap-size. That is a ready-made progress signal for racing. **The
  repository also contains `rom.sfc`.** We must never clone it with that
  file or use it. Only `data.json`, `scenario.json`, `script.lua` and the
  states are needed, and the user imports their own ROM (SHA-1
  `47e103d8398cf5b7cbb42b95df3a3c270691163b`).

### Bizhawk-NEAT-GameSolver (no licence: reference only)

- **What it is:** its own NEAT in Lua, MarI/O lineage, with a `Rom`
  interface: `getInputs`, `getButtonOutputs`, `isWin`, `isDead`,
  `calculateFitness`. Super Mario World is the only implementation. This
  matches the adapter interface in our roadmap, which confirms the design.
  Its NEAT has nothing that neat-python 0.92 lacks.
- **Where its setup differs from ours:**

  | | Bizhawk solver | MEL M1/M2 |
  |---|---|---|
  | Population | **300** | 20 (the original's config) |
  | Stall timeout | 20 frames without new rightmost x | 600 frames |
  | Fitness | rightmost x − frames/2, + win bonus, + death penalty | progress first, death −200 (`progress_v2`) |
  | Death signal | `$9D` lock-animation flag ≠ 0 | `$71` = 9 or lives drop |
  | Tile input | `$7FC800` low byte == 1 (same MarI/O rule) | same |
  | Sprite input | separate codes: normal, carryable, kicked, carried, extended sprites (fireballs), power-ups (sprite numbers 0x74-0x78) | one code for all active sprites |

  - The README claims a level completion by generation 15. That is about
    4,500 evaluations against our 1,000 per M1 track. The level isn't named,
    so we can't check the claim.
  - `$9D` is also set by pipe, goal and power-up animations, so our death
    signal is the safer one.
- **Worth testing:**
  - **Typed sprite channels** in the structured observation (enemy,
    carryable shell, power-up, projectile). Our grid can't currently tell a
    mushroom from a Koopa.
  - **Population size at an equal evaluation budget** (20 × 50 against
    100 × 10), only once the thermal guard has been shown to work.

### SuperAstra (MIT)

- **What it is:** a desktop companion. An OpenAI model edits a running SNES
  game through BizHawk Lua. The model and API loop are not useful to us. Its
  memory-investigation method is.
- **Worth taking:**
  - **RAM narrowing scan** (`memory.py`, `Scanner`, about 35 lines). Take
    the full 128 KiB WRAM, then keep the addresses that are equal, changed,
    unchanged, increased or decreased against the last snapshot.
  - **Controlled branch experiments** (`toolbox.py`, `experiment`). Start
    from a checkpoint, run 1-300 frames with a control input and with a
    changed input, compare WRAM, and restore.
  - **Per-cartridge profiles keyed by ROM SHA-1**, with an address, width
    and valid range for each field, and findings kept apart from verified
    facts.
  - In stable-retro all of this is `em.get_state()` / `em.set_state()` plus
    `data.memory.blocks`. That gives a `mel ram-scan` for M3. To find Donkey
    Kong Country's x position, compare holding RIGHT for 60 frames against
    idling and keep the addresses that increase in one run and stay put in
    the other. Death and level-end flags can be found the same way.

## Decision: in order, each behind a test

| # | What | Source | Test that must pass before it is kept |
|---|---|---|---|
| 1 | Sticky actions as an evaluation condition (and optionally in training) | stable-retro-scripts (MIT) | Evaluate M1/M2 champions with p = 0 vs 0.25 on 20 paired seeds. A large drop means they memorised inputs. Report both, keeping p = 0 as the reference |
| 2 | `mel ram-scan`: narrowing scan, branch experiments, SHA-1 profiles | SuperAstra (MIT) | Rediscover known SMW addresses ($94 x, $71 death animation, $13CE level beaten) blind, then use it for the DKC adapter (M3) |
| 3 | Behaviour rules with robustness margins in reports | mario-kart (idea only) | Must flag the known cases: score farming and repeated deaths at x≈1,300 in the M1 runs |
| 4 | Typed sprite channels in `structured` | Bizhawk solver (idea only) | Structured vs structured + types: paired seeds, same budget, unseen levels |
| 5 | Population size at an equal evaluation budget | Bizhawk solver (observation) | Only after the thermal guard has been shown to work on the laptop |
| 6 | Super Mario Kart integration files (not the ROM) | gym-SuperMarioKart-Snes (MIT) | When racing is added: the user's ROM matches the SHA-1, and checkpoint progress is repeatable from the states |
| 7 | Curriculum JSON shape (common block plus phases) | stable-retro-scripts (MIT) | Only once M5 exists, with promotion criteria and held-out checks that the original lacks |

## Not adopted

- `telex` (unmaintained).
- Any Lua NEAT.
- Stable-Baselines3/PPO as a replacement for NEAT. It may come later only as
  a separate comparison track.
- SuperAstra's LLM agent loop.
- Forking any of the four.
