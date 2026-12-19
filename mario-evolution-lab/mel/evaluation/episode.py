"""Run one episode of an agent in an environment and record what happened."""

from __future__ import annotations

import hashlib
import time
import traceback
from dataclasses import asdict, dataclass, field

import numpy as np

from ..environments.actions import BUTTON_INDEX
from .fitness import make_fitness


class EpisodeAborted(Exception):
    pass


@dataclass
class EpisodeResult:
    state: str
    seed: int | None
    fitness: float
    components: dict
    behaviour: dict
    stop_reason: str
    frames: int
    seconds: float
    action_hash: str  # SHA-256 of every button mask; equal hashes = identical play
    error: str | None = None
    actions: list | None = field(default=None, repr=False)

    def to_dict(self, with_actions: bool = False, with_trace: bool = False) -> dict:
        d = asdict(self)
        actions = d.pop("actions", None)
        if with_actions:
            d["actions"] = actions
        if with_trace and actions is not None:
            from .traces import encode_trace

            d["trace"] = encode_trace(actions) if actions else []
        return d


def behaviour_descriptor(masks: np.ndarray, components: dict) -> dict:
    """A behavioural fingerprint: how the agent played, not how well.

    These are the first descriptors for novelty search and MAP-Elites later:
    button usage rates and where/how the episode ended.
    """
    if len(masks) == 0:
        rates = {k: 0.0 for k in ("jump_rate", "spin_rate", "run_rate", "right_rate", "left_rate", "idle_rate")}
    else:
        m = masks.astype(bool)
        rates = {
            "jump_rate": float(m[:, BUTTON_INDEX["B"]].mean()),
            "spin_rate": float(m[:, BUTTON_INDEX["A"]].mean()),
            "run_rate": float((m[:, BUTTON_INDEX["Y"]] | m[:, BUTTON_INDEX["X"]]).mean()),
            "right_rate": float(m[:, BUTTON_INDEX["RIGHT"]].mean()),
            "left_rate": float(m[:, BUTTON_INDEX["LEFT"]].mean()),
            "idle_rate": float((~m.any(axis=1)).mean()),
        }
    rates["progress"] = components.get("progress", 0)
    rates["ended_by_death"] = bool(components.get("died", False))
    return rates


def run_episode(agent, env, fitness: str, fitness_params: dict | None = None,
                seed: int | None = None, keep_actions: bool = False,
                frame_callback=None, abort_check=None, abort_every: int = 300) -> EpisodeResult:
    """Play one episode. Exceptions are caught and reported in ``error`` so a
    single failing agent cannot take down a population evaluation.

    ``abort_check()`` is called every ``abort_every`` frames; if it returns a
    reason (e.g. the CPU is at its hard limit) the episode stops with an
    ``aborted: <reason>`` error."""
    t0 = time.perf_counter()
    fn = make_fitness(fitness, **(fitness_params or {}))
    masks: list[np.ndarray] = []
    digest = hashlib.sha256()
    try:
        agent.reset()
        obs, info = env.reset(seed=seed)
        fn.start(info)
        if frame_callback:
            frame_callback(env.last_frame, info)
        while True:
            outputs = agent.act(obs)
            obs, reward, terminated, truncated, info = env.step(outputs)
            mask = info["buttons"]
            masks.append(mask)
            digest.update(mask.tobytes())
            if frame_callback:
                frame_callback(env.last_frame, info)
            stop = fn.update(reward, info, done=terminated)
            if stop or terminated or truncated:
                break
            if abort_check is not None and (len(masks) - 1) % abort_every == 0:  # frame 1, then every N
                why = abort_check()
                if why:
                    raise EpisodeAborted(why)
        score = fn.result()
        reason = score.stop_reason or ("truncated" if truncated else "terminated")
        arr = np.array(masks, dtype=np.uint8).reshape(-1, 12)
        return EpisodeResult(
            state=env.cfg.state, seed=seed, fitness=score.fitness, components=score.components,
            behaviour=behaviour_descriptor(arr, score.components), stop_reason=reason,
            frames=len(masks), seconds=time.perf_counter() - t0, action_hash=digest.hexdigest(),
            actions=arr.tolist() if keep_actions else None,
        )
    except Exception as exc:  # noqa: BLE001 - isolation is the point
        error = f"aborted: {exc}" if isinstance(exc, EpisodeAborted) else traceback.format_exc(limit=6)
        return EpisodeResult(
            state=getattr(getattr(env, "cfg", None), "state", "?"), seed=seed, fitness=float("nan"),
            components={}, behaviour={}, stop_reason="error", frames=len(masks),
            seconds=time.perf_counter() - t0, action_hash=digest.hexdigest(),
            error=error,
            actions=np.array(masks, dtype=np.uint8).reshape(-1, 12).tolist() if keep_actions else None,
        )
