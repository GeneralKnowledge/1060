# Roadmap

The original Mario NEAT (healthpotionstudios/MarioWorldAI-NEAT, commit 41df8eb)
stays as the permanent baseline, and M1 stays as an untouched reference. Every
new method must beat an established baseline on paired seeds. Three tracks run
side by side: Legacy, Modern and Structured.

There are two kinds of generalisation, and they are measured separately:

* **Level generalisation:** unseen levels of the same game (M2).
* **Game generalisation:** entirely different games. This tests whether a
  controller learned skills that transfer (M3 to M6).

## Order (user, 2026-12-19)

| | Milestone | Status |
|---|---|---|
| M1 | Reproduce the original; legacy vs modern vs structured baseline on Yoshi's Island 2 | done (laptop 2026-12-19) |
| M2 | Generalise within Mario: train on YI1-4 with varied starts, validation levels pick a generalist champion, test levels held out; x≈1,300 obstacle study alongside | built, quick laptop run queued |
| M2b | Novelty + progress with a pyribs archive on Mario (plain NEAT as control), before DKC (user, 08:34Z: "Yes" to novelty first) | planned |
| M3 | Cross-game environment adapters, Donkey Kong Country first: reliable observations, actions, reset, completion detection, repeatable scoring | planned |
| M4 | Transfer: Mario-trained agents on DKC with no retraining, after a fixed adaptation budget, and against DKC-from-scratch | planned |
| M5 | Multi-game evolution: rotate games during evolution, keep species diversity, measure reusable skills | planned |
| M6 | Broader games: Kirby, Super Metroid, then F-Zero, each genre evaluated on its own objective | planned |

Mario-side work from the 2026-12-19 review still stands, but this table doesn't
number it yet: hybrid observations, curriculum, and a generalisation benchmark. PPO and world
models come only once there is evidence of where NEAT fails.

## Cross-game design (M3 to M6)

```
Evolution lab -> shared Agent API -> controller
    -> per-game adapter (observation, progress, completion, death)
    -> common action set -> emulator
```

* **Three approaches, all compared:** independent NEAT (one per game),
  transferred NEAT (start from another game's population or champion), and
  multi-game NEAT (one controller across games).
* **Two observation conditions, kept apart:**
  * Pixel: a standardised screen and the common actions. No game RAM reaches
    the agent.
  * Structured: per-game adapters map RAM to common concepts (position,
    velocity, obstacles, enemies, hazards, progress, objective).
  * A test must show that the pixel condition never receives structured
    telemetry. Telemetry may still be logged for analysis.
* **Measures:**
  * zero-shot performance on an unseen game;
  * gain after a fixed adaptation budget;
  * progress on the real objective;
  * survival and completion;
  * spread across starts;
  * transfer back to the original game;
  * margin over a random controller and over a game-specific baseline.
  * Multiple seeds throughout.
* **Later idea:** reusable skills (navigate to objective, avoid hazards, time
  jumps, manage momentum, explore, recover), chosen per game by a higher-level
  controller.

External projects reviewed for reuse: [adr-002-external-reuse.md](adr-002-external-reuse.md). First games: Super Mario World, Donkey Kong Country, then Super Mario Kart (user, 08:34Z).

## What stable-retro 1.0.2 supports (checked 2026-12-19)

1.0.2 is the latest release on PyPI. These results come from its bundled
integrations. The GitHub main branch was not readable from the cloud session.

| Game | Integration | Save states | RAM variables | What M3 must add |
|---|---|---|---|---|
| Super Mario World | stable | 25 levels | coins, lives, score | done in `mel/environments/integration/` |
| Donkey Kong Country | **stable** | 2 (Jungle Hijinks, Ropey Rampage) | lives, score (score flagged "suspicious type") | x position, level-complete and death signals, more level states |
| Donkey Kong Country 2 | stable | 1 | lives, bananas | as DKC |
| Donkey Kong Country 3 | stable | 2 | lives, score | as DKC |
| Kirby Super Star | **none** | - | - | a whole integration: data.json, scenario, states |
| Super Metroid | **none** | - | - | a whole integration |
| F-Zero | **none** | - | - | a whole integration |

Close alternatives that are already integrated: Yoshi's Island (SMW2, 1
state), Mega Man X (experimental, 1 state), and the NES games Kirby's
Adventure and Metroid.

stable-retro's snes9x core runs any SNES ROM. A missing integration is
therefore our own work, not a blocker: find the RAM addresses, write
data.json and scenario.json, and record save states with the emulator. This
is the same work M1 already did to extend Super Mario World.

**ROMs:** each must be the user's own legally obtained copy, imported on the
laptop. Nothing is downloaded or committed. stable-retro checks the SHA-1:
DKC expects `cd606e77ab2034438e06891cd2d067dad69b4d1a`, the version the
stable integration was made for. Use `python -m stable_retro.import <dir>`,
or extend `scripts/import_rom.sh`.
