from __future__ import annotations

import random

from ..environment.actions import CALL, FOLD, Action
from ..environment.observations import Obs, PublicResult


class Agent:
    """An agent sees Obs (its own cards + public information) and PublicResult after each hand."""

    name = "agent"

    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)
        self.seat = 0

    def new_hand(self, seat: int, n_players: int) -> None:
        self.seat = seat

    def act(self, obs: Obs) -> Action:  # pragma: no cover
        raise NotImplementedError

    def end_hand(self, result: PublicResult) -> None:
        pass

    def explain(self) -> dict:
        """Why the last decision was made (for logs and the future table UI)."""
        return {}


def check_or_fold(obs: Obs) -> Action:
    return Action(CALL) if obs.to_call == 0 else Action(FOLD)


def preflop_raised(obs: Obs) -> int:
    """Number of raises so far preflop (the big blind is not a raise)."""
    return sum(1 for e in obs.history if e.street == 0 and e.kind == "r")
