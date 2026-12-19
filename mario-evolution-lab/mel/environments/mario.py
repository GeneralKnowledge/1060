"""The environment adapter: one Gymnasium-style interface over two backends.

``retro``      Super Mario World in stable-retro (needs the imported ROM).
``synthetic``  The deterministic stand-in game in synthetic.py (no ROM).

    env = make_env(EnvConfig(...))
    obs, info = env.reset(seed=42)
    obs, reward, terminated, truncated, info = env.step(agent_outputs)

``step`` takes the agent's 12 raw outputs and decodes them with the
configured action decoder (actions.py); ``step_mask`` takes a button mask.
Nothing here opens a window: retro runs with ``render_mode=None``.
"""

from __future__ import annotations

import gzip
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .actions import NUM_BUTTONS, ActionDecoder
from .observations import ObservationEncoder
from .structured import RamView
from .synthetic import DEATH_ANIMATION, SyntheticGame, SyntheticView

PACKAGE_DIR = Path(__file__).resolve().parent
INTEGRATION_DIR = PACKAGE_DIR / "integration"
LAB_ROOT = PACKAGE_DIR.parent.parent
LEGACY_STATES = LAB_ROOT / "legacy" / "original_neat" / "states"

DEFAULT_GAME = "SuperMarioWorld-Snes-v0"
EPISODE_END_MODES = ("scenario", "life")


@dataclass
class EnvConfig:
    backend: str = "retro"  # "retro" or "synthetic"
    game: str = DEFAULT_GAME
    # A save state: a path, a file name in legacy/original_neat/states, a
    # state name built into stable-retro (e.g. "YoshiIsland1"), or for the
    # synthetic backend "level-<seed>".
    state: str = "YoshiIsland2Yellow"
    observation: str = "modern_pixels"
    action_decoder: str = "threshold"
    mask_start_select: bool = True
    # "scenario": end only when the game's scenario says done (lives == -1),
    #             as the original did; the fitness function stops earlier.
    # "life":     end at the first death or when the level is completed.
    episode_end: str = "life"
    max_frames: int = 20_000
    noop_max: int = 0  # reset() waits a seeded random 0..noop_max frames
    frame_skip: int = 1
    # Sticky actions (Machado et al. 2018): each step, with this probability
    # the previous step's buttons are repeated instead of the agent's choice.
    # Seeded from the reset seed, so an episode stays reproducible; the
    # buttons actually pressed are what info["buttons"] and traces record.
    sticky_prob: float = 0.0
    downscale: int = 6  # 6 gives the original 37x42 = 1554 inputs
    grid_radius: int = 6  # structured/hybrid: (2r+1)^2 cells around Mario
    info_path: str = str(INTEGRATION_DIR / "data.json")
    scenario_path: str = str(INTEGRATION_DIR / "scenario.json")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "EnvConfig":
        known = {f for f in cls.__dataclass_fields__}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown environment settings: {sorted(unknown)}")
        return cls(**data)


class _RetroBackend:
    """stable-retro, one emulator per process (a retro limitation)."""

    _shared = None  # (key, env) cached per process

    def __init__(self, cfg: EnvConfig):
        try:
            import stable_retro as retro
        except ImportError as exc:  # pragma: no cover - depends on install
            raise RuntimeError(
                "stable-retro is not installed: pip install -e '.[retro]', then import the ROM "
                "with `python -m stable_retro.import <dir with the .sfc>`"
            ) from exc
        self.retro = retro
        key = (cfg.game, cfg.info_path, cfg.scenario_path)
        if _RetroBackend._shared is not None and _RetroBackend._shared[0] == key:
            self.env = _RetroBackend._shared[1]
        else:
            if _RetroBackend._shared is not None:
                _RetroBackend._shared[1].close()
                _RetroBackend._shared = None
            self.env = retro.make(
                cfg.game,
                state=retro.State.NONE,
                info=cfg.info_path,
                scenario=cfg.scenario_path,
                render_mode=None,
                use_restricted_actions=retro.Actions.FILTERED,
                inttype=retro.data.Integrations.ALL,
            )
            _RetroBackend._shared = (key, self.env)
        self.state_path = resolve_state(cfg.game, cfg.state)
        with gzip.open(self.state_path, "rb") as fh:
            self.state_bytes = fh.read()
        self.buttons = tuple(self.env.buttons)

    def reset(self):
        # The emulator is shared by every env in this process, so each reset
        # loads this env's own save state.
        self.env.initial_state = self.state_bytes
        frame, _ = self.env.reset()
        return frame, self.env.data.lookup_all()

    def step(self, mask):
        frame, reward, done, _trunc, info = self.env.step(mask)
        return frame, float(reward), bool(done), dict(info)

    def view(self) -> RamView:
        return RamView.from_blocks(self.env.data.memory.blocks)

    def close(self):
        pass  # the emulator is reused by the next env in this process


class _SyntheticBackend:
    def __init__(self, cfg: EnvConfig):
        seed = 0
        if cfg.state.startswith("level-"):
            seed = int(cfg.state.split("-", 1)[1])
        self.game = SyntheticGame(level_seed=seed)
        self.buttons = SyntheticGame.buttons
        self.state_path = cfg.state

    def reset(self):
        self.game.reset()
        return self.game.screen(), self.game.info()

    def step(self, mask):
        before = self.game.score
        self.game.step(mask)
        info = self.game.info()
        reward = float(self.game.score - before)  # same scale as score * 10
        done = info["lives"] == -1
        return self.game.screen(), reward, done, info

    def view(self) -> SyntheticView:
        return SyntheticView(self.game)

    def close(self):
        pass


def resolve_state(game: str, state: str) -> str:
    """Find a save-state file for ``state``; returns an absolute path."""
    candidates = [Path(state), LEGACY_STATES / state, LEGACY_STATES / f"{state}.state"]
    for c in candidates:
        if c.is_file():
            return str(c.resolve())
    try:
        import stable_retro as retro

        name = state if state.endswith(".state") else f"{state}.state"
        path = retro.data.get_file_path(game, name, retro.data.Integrations.ALL)
        if path and os.path.isfile(path):
            return path
    except ImportError:
        pass
    raise FileNotFoundError(
        f"save state {state!r} not found (looked in {LEGACY_STATES} and the stable-retro "
        f"integration for {game}). Run legacy/fetch_legacy.sh for the original states."
    )


class MarioEnv:
    def __init__(self, cfg: EnvConfig):
        if cfg.episode_end not in EPISODE_END_MODES:
            raise ValueError(f"episode_end must be one of {EPISODE_END_MODES}")
        if cfg.frame_skip < 1:
            raise ValueError("frame_skip must be >= 1")
        self.cfg = cfg
        self.decoder = ActionDecoder(cfg.action_decoder, mask_start_select=cfg.mask_start_select)
        self.encoder = ObservationEncoder(cfg.observation, downscale=cfg.downscale, radius=cfg.grid_radius)
        if cfg.backend == "retro":
            self.backend = _RetroBackend(cfg)
        elif cfg.backend == "synthetic":
            self.backend = _SyntheticBackend(cfg)
        else:
            raise ValueError(f"unknown backend {cfg.backend!r}")
        if tuple(self.backend.buttons) != tuple(
            ("B", "Y", "SELECT", "START", "UP", "DOWN", "LEFT", "RIGHT", "A", "X", "L", "R")
        ):
            raise RuntimeError(f"unexpected controller layout {self.backend.buttons}")
        self.observation_size = self.encoder.size
        self.num_actions = NUM_BUTTONS
        self.last_frame: np.ndarray | None = None
        self._frame = 0
        self._start_lives = 0

    # The Gymnasium-style API --------------------------------------------------
    def reset(self, seed: int | None = None):
        frame, raw = self.backend.reset()
        self._frame = 0
        self._start_lives = int(raw.get("lives", 0))
        self._sticky_rng = np.random.default_rng([0 if seed is None else int(seed), 0x571C])
        self._prev_mask = None
        noops = 0
        if self.cfg.noop_max:
            noops = int(np.random.default_rng(seed).integers(0, self.cfg.noop_max + 1))
        zero = np.zeros(NUM_BUTTONS, dtype=np.uint8)
        for _ in range(noops):
            frame, _, _, raw = self.backend.step(zero)
        self.last_frame = frame
        info = self._info(raw)
        info.update(noops=noops, seed=seed)
        return self._encode(frame), info

    def step(self, outputs):
        mask = self.decoder.decode(outputs)
        if self.cfg.sticky_prob > 0:
            stick = self._sticky_rng.random() < self.cfg.sticky_prob  # drawn every step
            if stick and self._prev_mask is not None:
                mask = self._prev_mask
            self._prev_mask = mask
        return self.step_mask(mask)

    def step_mask(self, mask):
        mask = np.asarray(mask, dtype=np.uint8)
        if mask.shape != (NUM_BUTTONS,):
            raise ValueError(f"button mask must have shape ({NUM_BUTTONS},)")
        total = 0.0
        terminated = False
        for _ in range(self.cfg.frame_skip):
            frame, reward, done, raw = self.backend.step(mask)
            self._frame += 1
            total += reward
            info = self._info(raw)
            if done:
                terminated = True
            if self.cfg.episode_end == "life" and (info["dead"] or info["level_complete"]):
                terminated = True
            if terminated:
                break
        self.last_frame = frame
        truncated = not terminated and self._frame >= self.cfg.max_frames
        info["buttons"] = mask
        return self._encode(frame), total, terminated, truncated, info

    def close(self):
        self.backend.close()

    def view(self):
        """Structured view of the current game state (RamView or SyntheticView)."""
        return self.backend.view()

    # ---------------------------------------------------------------------------
    def _encode(self, frame):
        return self.encoder.encode(frame, self.backend.view() if self.encoder.needs_view else None)

    def _info(self, raw: dict) -> dict:
        lives = int(raw.get("lives", 0))
        dead = int(raw.get("player_animation", 0)) == DEATH_ANIMATION or lives < self._start_lives
        return {
            "frame": self._frame,
            "x": int(raw.get("x", 0)),
            "y": int(raw.get("y", 0)),
            "lives": lives,
            "score": int(raw.get("score", 0)),
            "coins": int(raw.get("coins", 0)),
            "dead": bool(dead),
            # Goal tape/orb timer, the "level beaten" bit, or the goal walk
            # animation (the same three signals SimpleNEAT's Mario example uses).
            "level_complete": (int(raw.get("end_level_timer", 0)) > 0
                               or int(raw.get("level_flags", 0)) >= 0x80
                               or int(raw.get("player_animation", 0)) == 12),
            "raw": dict(raw),
        }


def make_env(cfg: EnvConfig | dict) -> MarioEnv:
    if isinstance(cfg, dict):
        cfg = EnvConfig.from_dict(cfg)
    return MarioEnv(cfg)


def emulator_version() -> str | None:
    try:
        import stable_retro as retro

        return getattr(retro, "__version__", None) or (Path(retro.__file__).parent / "VERSION.txt").read_text().strip()
    except Exception:
        return None
