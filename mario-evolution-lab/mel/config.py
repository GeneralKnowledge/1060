"""Experiment configuration (YAML) with defaults and validation."""

from __future__ import annotations

import copy
from pathlib import Path

import yaml

from .environments.mario import EnvConfig

LAB_ROOT = Path(__file__).resolve().parent.parent

DEFAULTS = {
    "name": "experiment",
    "neat_config": "configs/neat/modern-mw.ini",
    "network": "recurrent",
    "env": {},
    "fitness": {"name": "progress_v1", "params": {}},
    "training": {
        "states": None,  # default: [env.state]
        "episodes_per_state": 1,
        "aggregate": "mean",  # mean | min over a genome's episodes
        "generations": 10,
        "workers": 1,
        "seed": 1,
        "checkpoint_every": 10,
        "failure_fitness": -1.0,
        # Stop conditions besides `generations` (null = no limit).
        "budget": {"max_frames": None, "max_minutes": None, "stall_generations": None},
        # CPU guard between generations (°C); null pause_c disables it.
        "thermal": {"pause_c": 90, "resume_c": 75, "stop_c": 97, "max_pause_minutes": 30},
    },
    "evaluation": {
        "states": None,  # default: training states
        # Levels never used in training; reported separately as "unseen".
        "heldout_states": [],
        "seeds": [0, 1, 2],
        "noop_max": 30,
        "fitness": {"name": "progress_v1", "params": {}},
    },
}


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def resolve_path(p: str) -> str:
    path = Path(p)
    return str(path if path.is_absolute() else (LAB_ROOT / path))


def load_config(path_or_dict) -> dict:
    raw = path_or_dict
    if not isinstance(raw, dict):
        raw = yaml.safe_load(Path(path_or_dict).read_text())
    unknown = set(raw) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"unknown top-level config keys: {sorted(unknown)}")
    cfg = _merge(DEFAULTS, raw)
    env = EnvConfig.from_dict(cfg["env"])  # validates keys
    cfg["env"] = env.to_dict()
    t = cfg["training"]
    if not t["states"]:
        t["states"] = [env.state]
    if t["aggregate"] not in ("mean", "min"):
        raise ValueError("training.aggregate must be mean or min")
    e = cfg["evaluation"]
    if not e["states"]:
        e["states"] = list(t["states"])
    overlap = set(e["heldout_states"]) & set(t["states"])
    if overlap:
        raise ValueError(f"held-out states are also training states: {sorted(overlap)}")
    cfg["neat_config_path"] = resolve_path(cfg["neat_config"])
    return cfg
