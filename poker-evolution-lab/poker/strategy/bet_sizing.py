"""Discrete, legal bet sizes (the same menu the learned agent will use)."""
from __future__ import annotations

from ..environment.actions import CALL, RAISE, Action
from ..environment.observations import Obs

# Fractions of the pot after calling. 'all-in' is the max legal amount.
SIZES = {"third": 0.33, "half": 0.5, "twothirds": 0.67, "pot": 1.0}


def raise_to(obs: Obs, frac: float) -> int:
    pot_after_call = obs.pot + obs.to_call
    target = obs.my_bet + obs.to_call + int(round(frac * pot_after_call))
    return max(obs.min_raise_to, min(obs.max_raise_to, target))


def bet(obs: Obs, frac: float) -> Action:
    if not obs.can_raise:
        return Action(CALL)
    return Action(RAISE, raise_to(obs, frac))


def open_raise(obs: Obs, bbs: float) -> Action:
    """Preflop open/iso raise to `bbs` big blinds plus one per limper."""
    if not obs.can_raise:
        return Action(CALL)
    limpers = sum(1 for e in obs.street_events() if e.kind == CALL and e.to_call > 0)
    target = int((bbs + limpers) * obs.bb)
    return Action(RAISE, max(obs.min_raise_to, min(obs.max_raise_to, target)))


def three_bet(obs: Obs, mult: float = 3.0) -> Action:
    if not obs.can_raise:
        return Action(CALL)
    current = max(obs.bets)
    return Action(RAISE, max(obs.min_raise_to, min(obs.max_raise_to, int(current * mult))))


def all_in(obs: Obs) -> Action:
    return Action(RAISE, obs.max_raise_to) if obs.can_raise else Action(CALL)
