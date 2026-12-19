"""Held-out opponents for the generalisation leaderboard.

These styles differ from the five development opponents and are never used for
tuning, evolution, training or opponent-model fitting. The set only grows.
"""
from __future__ import annotations

from poker.agents.base import Agent, check_or_fold, preflop_raised
from poker.environment.actions import CALL, FOLD, Action
from poker.strategy import bet_sizing as bs
from poker.strategy.equity import equity, preflop_rank
from poker.strategy.pot_odds import required_equity


def _eq(self, obs, samples=70):
    return equity(obs.hole, obs.board, max(1, obs.n_active - 1), samples, self.rng)


class Nit(Agent):
    """Top ~8% of hands, gives up to aggression without a strong hand."""
    name = "nit"

    def act(self, obs):
        if obs.street == 0:
            r = preflop_rank(obs.hole)
            if preflop_raised(obs) == 0:
                return bs.open_raise(obs, 3.0) if r >= 0.92 else check_or_fold(obs)
            if r >= 0.975:
                return bs.three_bet(obs)
            return Action(CALL) if r >= 0.95 and obs.to_call <= 8 * obs.bb else check_or_fold(obs)
        eq = _eq(self, obs)
        if eq > 0.75:
            return bs.bet(obs, 0.6)
        if obs.to_call == 0:
            return Action(CALL)
        return Action(CALL) if eq > 0.65 else Action(FOLD)


class Maniac(Agent):
    """Raises most of the time on every street, pot-sized, rarely folds."""
    name = "maniac"

    def act(self, obs):
        if obs.street == 0 and preflop_rank(obs.hole) < 0.2 and obs.to_call > 3 * obs.bb:
            return Action(FOLD)
        if self.rng.random() < 0.65:
            return bs.bet(obs, 1.0)
        if obs.to_call and self.rng.random() < 0.08:
            return Action(FOLD)
        return Action(CALL)


class PassiveLimper(Agent):
    """Limps and calls; bets only near-nuts; never raises preflop."""
    name = "limper"

    def act(self, obs):
        if obs.street == 0:
            r = preflop_rank(obs.hole)
            if r >= 0.5 and obs.to_call <= 6 * obs.bb:
                return Action(CALL)
            return check_or_fold(obs)
        eq = _eq(self, obs)
        if eq > 0.88:
            return bs.bet(obs, 0.5)
        if obs.to_call == 0:
            return Action(CALL)
        return Action(CALL) if eq > 0.35 else Action(FOLD)


class Trapper(Agent):
    """Slow-plays strong hands (check/call) and springs a raise on the river."""
    name = "trapper"

    def act(self, obs):
        if obs.street == 0:
            r = preflop_rank(obs.hole)
            if preflop_raised(obs) == 0:
                return bs.open_raise(obs, 2.5) if r >= 0.75 else check_or_fold(obs)
            return Action(CALL) if r >= 0.8 and obs.to_call <= 10 * obs.bb else check_or_fold(obs)
        eq = _eq(self, obs)
        if eq > 0.8:
            return bs.bet(obs, 1.0) if obs.street == 3 else Action(CALL)
        if eq > 0.6 and obs.to_call == 0:
            return bs.bet(obs, 0.5)
        if obs.to_call == 0:
            return Action(CALL)
        return Action(CALL) if eq >= required_equity(obs.to_call, obs.pot) else Action(FOLD)


class RiverBluffer(Agent):
    """Solid until the river, then bluffs half the time when checked to."""
    name = "riverbluffer"

    def act(self, obs):
        if obs.street == 0:
            r = preflop_rank(obs.hole)
            if preflop_raised(obs) == 0:
                return bs.open_raise(obs, 2.5) if r >= 0.72 else check_or_fold(obs)
            return Action(CALL) if r >= 0.85 and obs.to_call <= 10 * obs.bb else check_or_fold(obs)
        eq = _eq(self, obs)
        if obs.to_call == 0:
            if eq > 0.62:
                return bs.bet(obs, 0.7)
            if obs.street == 3 and self.rng.random() < 0.5:
                return bs.bet(obs, 1.0)
            return Action(CALL)
        return Action(CALL) if eq >= required_equity(obs.to_call, obs.pot) else Action(FOLD)


class Overbettor(Agent):
    """Polarised: overbets (2x pot) with strong hands and with air, checks the middle."""
    name = "overbettor"

    def act(self, obs):
        if obs.street == 0:
            r = preflop_rank(obs.hole)
            if preflop_raised(obs) == 0:
                return bs.open_raise(obs, 3.0) if r >= 0.7 else check_or_fold(obs)
            return Action(CALL) if r >= 0.82 and obs.to_call <= 10 * obs.bb else check_or_fold(obs)
        eq = _eq(self, obs)
        if eq > 0.72 or (eq < 0.25 and obs.to_call == 0 and self.rng.random() < 0.4):
            return bs.bet(obs, 2.0)
        if obs.to_call == 0:
            return Action(CALL)
        return Action(CALL) if eq >= required_equity(obs.to_call, obs.pot) + 0.05 else Action(FOLD)


class Switcher(Agent):
    """Changes style during a session: alternates nit and maniac every 40 hands."""
    name = "switcher"

    def __init__(self, seed: int = 0):
        super().__init__(seed)
        self.hands = 0
        self.nit = Nit(seed)
        self.maniac = Maniac(seed + 1)

    def new_hand(self, seat, n):
        super().new_hand(seat, n)
        self.hands += 1

    def act(self, obs):
        mode = self.maniac if (self.hands // 40) % 2 else self.nit
        mode.rng = self.rng
        return mode.act(obs)


HELDOUT = {c.name: c for c in (Nit, Maniac, PassiveLimper, Trapper, RiverBluffer, Overbettor, Switcher)}

# Fixed benchmark tables (five opponents each). Aggressive is the known challenge opponent.
TABLES = {
    "H1": ["nit", "maniac", "limper", "trapper", "switcher"],
    "H2": ["riverbluffer", "overbettor", "nit", "limper", "switcher"],
    "H3": ["maniac", "trapper", "riverbluffer", "overbettor", "aggressive"],
}
SEEDS = range(500, 1000)
