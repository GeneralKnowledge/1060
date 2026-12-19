"""Fixed, non-learning controllers: the floor a learned agent must beat.

A learned agent that "generalises" to an unseen level should at least beat
holding right, running and jumping on a timer. These need no training and
no observation; they are evaluated through the same harness and paired seeds.
"""

from __future__ import annotations

import numpy as np

from .base import Agent

B, Y, RIGHT, A = 0, 1, 7, 8


class ScriptedAgent(Agent):
    kind = "scripted"
    POLICIES = ("right", "right_run", "right_run_jump", "right_run_spin", "random")

    def __init__(self, policy: str, period: int = 60, hold: int = 20, seed: int = 0, change_every: int = 8):
        if policy not in self.POLICIES:
            raise ValueError(f"unknown scripted policy {policy!r}; expected one of {self.POLICIES}")
        self.policy, self.period, self.hold, self.seed, self.change_every = policy, period, hold, seed, change_every
        self.episode = -1
        self.reset()

    def reset(self) -> None:
        self.t = 0
        self.episode += 1
        self.rng = np.random.default_rng([self.seed, self.episode])
        self.current = np.zeros(12)

    def act(self, observation) -> list[float]:
        out = np.zeros(12)
        p = self.policy
        if p == "random":
            if self.t % self.change_every == 0:
                self.current = (self.rng.random(12) < 0.5).astype(float)
            out = self.current.copy()
        else:
            out[RIGHT] = 1.0
            if p != "right":
                out[Y] = 1.0
            if p in ("right_run_jump", "right_run_spin") and self.t % self.period < self.hold:
                out[B if p == "right_run_jump" else A] = 1.0
        self.t += 1
        return out.tolist()

    def save(self, path) -> None:
        raise NotImplementedError("scripted agents are defined by their name and parameters")

    @classmethod
    def load(cls, path) -> "ScriptedAgent":
        raise NotImplementedError

    def describe(self) -> dict:
        d = {"kind": self.kind, "policy": self.policy}
        if self.policy in ("right_run_jump", "right_run_spin"):
            d.update(period=self.period, hold=self.hold)
        if self.policy == "random":
            d.update(seed=self.seed, change_every=self.change_every)
        return d
