"""Neural policy agent (M5). Pure numpy at play time, so CPU actor processes need no torch.

Input: C0 layer-2 strategic features. Output: a distribution over six discrete actions,
masked by legality taken from the exact state (layer 1). The network can only choose among
legal actions; PokerKit still enforces every rule.
"""
from __future__ import annotations

import numpy as np

from ..environment.actions import CALL, FOLD, RAISE, Action
from ..representation.features import FeatureBuilder
from ..strategy import bet_sizing as bs
from .base import Agent

ACTIONS = ["fold", "check_call", "bet_half", "bet_pot", "bet_2pot", "all_in"]
FRACS = {2: 0.5, 3: 1.0, 4: 2.0}


def legal_mask(obs) -> np.ndarray:
    m = np.zeros(len(ACTIONS), dtype=bool)
    m[0] = obs.can_fold and obs.to_call > 0
    m[1] = True
    if obs.can_raise:
        m[2:] = True
        # sizes that would already be all-in collapse onto the all-in action
        for k, frac in FRACS.items():
            if bs.raise_to(obs, frac) >= obs.max_raise_to:
                m[k] = False
    return m


def to_action(obs, a: int) -> Action:
    if a == 0:
        return Action(FOLD)
    if a == 1:
        return Action(CALL)
    if a == 5:
        return bs.all_in(obs)
    return Action(RAISE, bs.raise_to(obs, FRACS[a]))


def forward(w: dict, x: np.ndarray):
    z = (x - w["mu"]) / w["sd"]
    h = np.maximum(0, z @ w["W1"] + w["b1"])
    h = np.maximum(0, h @ w["W2"] + w["b2"])
    return h @ w["Wp"] + w["bp"], (h @ w["Wv"] + w["bv"]).reshape(-1)


def feature_samples(weights: dict | None, override: int | None = None) -> int:
    """Equity samples to play with: the value the checkpoint was trained on.

    Checkpoints written before the value was stored carry no "feature_samples" key; they need an
    explicit value (neural:<path>,samples=N) so a train/play mismatch is never silent. An explicit
    value that differs from the checkpoint's own is refused.
    """
    stored = None if weights is None or "feature_samples" not in weights else int(weights["feature_samples"])
    if override is None:
        if stored is None:
            raise ValueError("checkpoint has no feature_samples; pass it explicitly (neural:<path>,samples=N)")
        return stored
    if stored is not None and int(override) != stored:
        raise ValueError(f"checkpoint was trained with {stored} equity samples, not {override}")
    return int(override)


class NeuralAgent(Agent):
    name = "neural"

    def __init__(self, seed: int = 0, weights: dict | None = None, greedy: bool = False, record: bool = False,
                 equity_samples: int | None = None):
        super().__init__(seed)
        self.w = weights
        equity_samples = feature_samples(weights, equity_samples)
        self.greedy = greedy
        self.record = record
        self.fb = FeatureBuilder(seed + 101, samples=equity_samples)
        self.hand: list = []
        self.last_x = None
        self.buffer: list = []  # (features, mask, action, logp, value, reward_bb)

    def new_hand(self, seat, n):
        super().new_hand(seat, n)
        self.hand = []

    def act(self, obs):
        self.fb.rng = self.rng  # one rng stream per agent: reproducible per block
        x = self.fb.compute(obs)
        self.last_x = x  # a recorder reuses exactly what the policy saw (no second computation)
        mask = legal_mask(obs)
        logits, v = forward(self.w, x[None])
        logits = np.where(mask, logits[0], -1e9)
        p = np.exp(logits - logits.max())
        p /= p.sum()
        a = int(p.argmax()) if self.greedy else int(self.rng.choices(range(len(p)), weights=p)[0])
        if self.record:
            self.hand.append((x, mask, a, float(np.log(p[a] + 1e-12)), float(v[0])))
        return to_action(obs, a)

    def end_hand(self, result):
        self.fb.end_hand(result)
        if self.record and self.hand:
            r = result.payoffs[self.seat] / result.bb
            self.buffer.extend((x, m, a, lp, v, r) for x, m, a, lp, v in self.hand)
        self.hand = []


def load(path: str) -> dict:
    d = np.load(path)
    return {k: d[k] for k in d.files}
