"""Teacher action distributions and the mapping from any agent's action to the 6 neural buckets.

`distribution(agent, obs, k, seed)` calls agent.act(obs) k times, each with its own random stream,
and returns bucket frequencies. The agent's own rng and explanation are restored afterwards, so
sampling a teacher never changes how the game itself is played (tested in test_m3_experience).
"""
from __future__ import annotations

import math
import random

import numpy as np

from ..strategy import bet_sizing as bs
from .neural import ACTIONS, FRACS, legal_mask


def bucket(obs, act) -> tuple[int, float]:
    """(bucket index, raise size as a fraction of pot after calling) for an Action."""
    if act.kind == "f":
        return (0 if obs.to_call > 0 else 1), 0.0
    if act.kind == "c" or not obs.can_raise:
        return 1, 0.0
    frac = (act.amount - obs.my_bet - obs.to_call) / max(1, obs.pot + obs.to_call)
    if act.amount >= obs.max_raise_to:
        return 5, frac
    m = legal_mask(obs)
    best, dist = 5, math.inf
    for k, f in FRACS.items():
        if m[k]:
            d = abs(math.log(max(1, bs.raise_to(obs, f))) - math.log(max(1, act.amount)))
            if d < dist:
                best, dist = k, d
    return best, frac


def distribution(agent, obs, k: int, seed: int) -> np.ndarray:
    saved_rng, saved_last = agent.rng, getattr(agent, "last", None)
    counts = np.zeros(len(ACTIONS), dtype=np.float32)
    try:
        for i in range(k):
            agent.rng = random.Random(seed * 1_000_033 + i)
            counts[bucket(obs, agent.act(obs))[0]] += 1
    finally:
        agent.rng = saved_rng
        if saved_last is not None:
            agent.last = saved_last
    return counts / k
