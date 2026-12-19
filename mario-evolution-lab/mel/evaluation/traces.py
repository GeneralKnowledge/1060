"""Compact button traces (run-length encoded) and exact replay from them.

A trace is a list of [mask_bits, repeat] pairs, where mask_bits packs the 12
buttons as bit i = SNES_BUTTONS[i]. The emulator is deterministic, so a save
state, the no-op seed and the trace reproduce an episode exactly; replay
checks that the recomputed fitness and components match the record.
"""

from __future__ import annotations

import numpy as np

from ..environments.actions import NUM_BUTTONS
from .fitness import make_fitness

_BITS = (1 << np.arange(NUM_BUTTONS)).astype(np.int64)


def encode_trace(masks) -> list[list[int]]:
    arr = np.asarray(masks, dtype=np.int64).reshape(-1, NUM_BUTTONS)
    codes = (arr * _BITS).sum(axis=1)
    out: list[list[int]] = []
    for c in codes.tolist():
        if out and out[-1][0] == c:
            out[-1][1] += 1
        else:
            out.append([c, 1])
    return out


def decode_trace(trace) -> np.ndarray:
    rows = []
    for code, n in trace:
        m = ((int(code) >> np.arange(NUM_BUTTONS)) & 1).astype(np.uint8)
        rows.extend([m] * int(n))
    return np.array(rows, dtype=np.uint8).reshape(-1, NUM_BUTTONS)


def replay_trace(env, record: dict, fitness: str, fitness_params: dict | None = None,
                 frame_callback=None) -> dict:
    """Replay ``record`` (an episode dict with 'trace', 'seed', 'fitness',
    'components') in ``env`` and compare the outcome with the record."""
    masks = decode_trace(record["trace"])
    fn = make_fitness(fitness, **(fitness_params or {}))
    _, info = env.reset(seed=record.get("seed"))
    fn.start(info)
    if frame_callback:
        frame_callback(env.last_frame, info)
    frames = 0
    for m in masks:
        _, reward, terminated, truncated, info = env.step_mask(m)
        frames += 1
        if frame_callback:
            frame_callback(env.last_frame, info)
        if fn.update(reward, info, done=terminated) or terminated or truncated:
            break
    r = fn.result()
    same = (frames == len(masks) and r.fitness == record.get("fitness")
            and r.components == record.get("components"))
    return {"identical": bool(same), "frames": frames, "recorded_frames": len(masks),
            "fitness": r.fitness, "recorded_fitness": record.get("fitness"),
            "components": r.components, "recorded_components": record.get("components")}
