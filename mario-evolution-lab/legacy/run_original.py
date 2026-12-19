"""Run the original marioworld.py, byte for byte unchanged, headless on Linux.

The original cannot run as published anywhere today: it imports the
Windows-only ``win32api``, the removed ``gym.envs.classic_control.rendering``
viewer, the old ``retro`` (gym-retro) package with its 4-value ``step``, it
opens OpenCV windows, and it reads ``info['x']`` which its own data.json does
not define. This runner puts substitutes for exactly those pieces in
``sys.modules`` and then executes the untouched file:

* ``win32api.GetCursorPos`` returns (1, 1), so the "mouse in the corner"
  kill switch never fires;
* the image viewer and the OpenCV window calls do nothing;
* ``retro.make`` returns an adapter over stable-retro (or the synthetic
  game, for tests) with the old API: ``reset() -> obs``,
  ``step(a) -> (obs, rew, done, info)``, ``render('rgb_array')``. It uses the
  lab's RAM map (which adds ``x``) and the original scenario.json;
* ``neat.Population.run`` is capped at ``--generations`` and records every
  genome's fitness to fitness.jsonl (the original would run until the
  fitness threshold).

Nothing else changes: same preprocessing, same raw float actions (stable-retro
truncates them with int() exactly as gym-retro did), same fitness loop, same
NEAT config and neat-python 0.92.

    python legacy/run_original.py --out runs/original --generations 2 --seed 1
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
import runpy
import shutil
import sys
import types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ORIGINAL = HERE / "original_neat"
LAB = HERE.parent
sys.path.insert(0, str(LAB))


class _Space:
    def __init__(self, shape):
        self.shape = shape

    def sample(self):
        return np.zeros(self.shape, dtype=np.int8)


class LegacyRetroEnv:
    """gym-retro's 2020 API over today's backends."""

    def __init__(self, game: str, state: str, backend: str):
        self.backend = backend
        self.viewer = None
        if backend == "synthetic":
            from mel.environments.actions import ActionDecoder
            from mel.environments.synthetic import SyntheticGame

            self.game = SyntheticGame(0)
            self.decoder = ActionDecoder("legacy_truncate", mask_start_select=True)
            self.frame = self.game.screen()
        else:
            import stable_retro as retro

            from mel.environments.mario import INTEGRATION_DIR, resolve_state

            self.env = retro.make(
                "SuperMarioWorld-Snes-v0" if game == "SuperMarioWorld-Snes" else game,
                state=retro.State.NONE, info=str(INTEGRATION_DIR / "data.json"),
                scenario=str(ORIGINAL / "scenario.json"), render_mode=None,
                inttype=retro.data.Integrations.ALL)
            with gzip.open(resolve_state(game, state), "rb") as fh:
                self.env.initial_state = fh.read()
            self.frame = None
        self.observation_space = _Space((224, 256, 3))
        self.action_space = _Space((12,))

    def reset(self):
        if self.backend == "synthetic":
            self.game.reset()
            self.frame = self.game.screen()
        else:
            self.frame, _ = self.env.reset()
        return self.frame

    def step(self, action):
        if self.backend == "synthetic":
            before = self.game.score
            self.game.step(self.decoder.decode(action))
            info = self.game.info()
            self.frame = self.game.screen()
            return self.frame, float(self.game.score - before), info["lives"] == -1, info
        self.frame, rew, term, trunc, info = self.env.step(action)
        return self.frame, rew, bool(term or trunc), info

    def render(self, mode="human", close=False):
        return None if close else self.frame

    def close(self):
        pass


class FitnessRecorder:
    """neat-python reporter: every genome's fitness, every generation."""

    def __init__(self, path: Path):
        self.path = path
        self.generation = 0

    def start_generation(self, generation):
        self.generation = generation

    def post_evaluate(self, config, population, species, best_genome):
        with open(self.path, "a") as fh:
            fh.write(json.dumps({"generation": self.generation,
                                 "fitness": {str(k): g.fitness for k, g in sorted(population.items())}}) + "\n")

    def end_generation(self, config, population, species_set):
        pass

    def post_reproduction(self, config, population, species):
        pass

    def complete_extinction(self):
        pass

    def found_solution(self, config, generation, best):
        pass

    def species_stagnant(self, sid, species):
        pass

    def info(self, msg):
        pass


def install_substitutes(backend: str, generations: int, record: Path) -> None:
    win32api = types.ModuleType("win32api")
    win32api.GetCursorPos = lambda: (1, 1)
    sys.modules["win32api"] = win32api

    rendering = types.ModuleType("gym.envs.classic_control.rendering")

    class SimpleImageViewer:
        def imshow(self, arr):
            pass

        def close(self):
            pass

    rendering.SimpleImageViewer = SimpleImageViewer
    for name in ("gym", "gym.envs", "gym.envs.classic_control"):
        sys.modules[name] = types.ModuleType(name)
    sys.modules["gym.envs.classic_control.rendering"] = rendering
    sys.modules["gym.envs.classic_control"].rendering = rendering

    retro = types.ModuleType("retro")
    retro.make = lambda game, state=None, **kw: LegacyRetroEnv(game, state, backend)
    sys.modules["retro"] = retro

    import cv2

    for name in ("namedWindow", "resizeWindow", "imshow", "destroyAllWindows", "waitKey"):
        setattr(cv2, name, lambda *a, **k: None)

    import warnings

    import neat

    warnings.simplefilter("ignore", DeprecationWarning)
    original_run = neat.Population.run

    def capped_run(self, fitness_function, n=None):
        self.add_reporter(FitnessRecorder(record))
        return original_run(self, fitness_function, generations)

    neat.Population.run = capped_run


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", required=True, help="working directory (checkpoints, winner.pkl, fitness.jsonl)")
    p.add_argument("--generations", type=int, default=2)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--backend", choices=("retro", "synthetic"), default="retro")
    a = p.parse_args(argv)
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(ORIGINAL / "config-feedforward-mw", out / "config-feedforward-mw")
    record = out / "fitness.jsonl"
    record.unlink(missing_ok=True)
    install_substitutes(a.backend, a.generations, record)
    import os

    os.chdir(out)
    random.seed(a.seed)
    runpy.run_path(str(ORIGINAL / "marioworld.py"), run_name="__main__")
    print(f"original marioworld.py finished; per-genome fitness in {record}")


if __name__ == "__main__":
    main()
