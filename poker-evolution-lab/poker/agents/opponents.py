"""The five controlled opponents for E1. They are test fixtures, not models of real humans."""
from __future__ import annotations

from ..environment.actions import CALL, FOLD, RAISE, Action
from ..strategy import bet_sizing as bs
from ..strategy.equity import equity, preflop_rank
from ..strategy.pot_odds import required_equity
from .base import Agent, check_or_fold, preflop_raised


class RandomAgent(Agent):
    """Random legal actions with safeguards: never folds when checking is free, all-in is rare."""
    name = "random"

    def act(self, obs):
        r = self.rng.random()
        if obs.to_call > 0 and r < 0.30:
            return Action(FOLD)
        if r < 0.80 or not obs.can_raise:
            return Action(CALL)
        if r < 0.98:
            return bs.bet(obs, self.rng.choice([0.5, 0.67, 1.0]))
        return bs.all_in(obs)


class CallingStation(Agent):
    """Calls too often, rarely folds (only junk facing a big bet), raises only very strong hands."""
    name = "station"

    def act(self, obs):
        if obs.street == 0:
            if obs.to_call > 6 * obs.bb and preflop_rank(obs.hole) < 0.35:
                return Action(FOLD)
            return Action(CALL)
        opp = max(1, obs.n_active - 1)
        eq = equity(obs.hole, obs.board, opp, 60, self.rng)
        if eq > 0.85 and obs.can_raise:
            return bs.bet(obs, 0.67)
        if obs.to_call > obs.pot * 0.75 and eq < 0.15:
            return Action(FOLD)
        return Action(CALL)


class TightAgent(Agent):
    """Plays ~12% of hands, straightforward value betting, no bluffs."""
    name = "tight"

    def act(self, obs):
        if obs.street == 0:
            r = preflop_rank(obs.hole)
            raises = preflop_raised(obs)
            if raises == 0:
                if r >= 0.88:
                    return bs.open_raise(obs, 3.0)
                return check_or_fold(obs)
            if r >= 0.96:
                return bs.three_bet(obs)
            if r >= 0.90 and obs.to_call <= 12 * obs.bb:
                return Action(CALL)
            return check_or_fold(obs)
        opp = max(1, obs.n_active - 1)
        eq = equity(obs.hole, obs.board, opp, 80, self.rng)
        if eq > 0.70:
            return bs.bet(obs, 0.67)
        if obs.to_call == 0:
            return Action(CALL)
        if eq >= max(0.5, required_equity(obs.to_call, obs.pot) + 0.1):
            return Action(CALL)
        return Action(FOLD)


class AggressiveAgent(Agent):
    """Plays ~45% of hands, raises and bets often, bluffs about a third of the time."""
    name = "aggressive"

    def act(self, obs):
        if obs.street == 0:
            r = preflop_rank(obs.hole)
            raises = preflop_raised(obs)
            if raises == 0:
                if r >= 0.55:
                    return bs.open_raise(obs, 3.0)
                return check_or_fold(obs)
            if r >= 0.85 or (r >= 0.65 and self.rng.random() < 0.3):
                return bs.three_bet(obs)
            if r >= 0.55 and obs.to_call <= 15 * obs.bb:
                return Action(CALL)
            return check_or_fold(obs)
        opp = max(1, obs.n_active - 1)
        eq = equity(obs.hole, obs.board, opp, 80, self.rng)
        if obs.to_call == 0:
            if eq > 0.5 or self.rng.random() < 0.35:
                return bs.bet(obs, 0.75 if eq > 0.5 else 1.0)
            return Action(CALL)
        if eq > 0.65 or (eq > 0.4 and self.rng.random() < 0.2):
            return bs.bet(obs, 1.0)
        if eq >= 0.9 * required_equity(obs.to_call, obs.pot):
            return Action(CALL)
        return Action(FOLD)


class BalancedBaseline(Agent):
    """Hand equity against random hands, position, pot odds. No opponent model, no bluffs."""
    name = "balanced"

    def act(self, obs):
        n_opp = max(1, obs.n_active - 1)
        if obs.street == 0:
            r = preflop_rank(obs.hole)
            late = obs.position() >= 0.8
            raises = preflop_raised(obs)
            if raises == 0:
                if r >= (0.70 if late else 0.80):
                    return bs.open_raise(obs, 2.5)
                return check_or_fold(obs)
            if r >= 0.95:
                return bs.three_bet(obs)
            if r >= 0.85 and obs.to_call <= 10 * obs.bb:
                return Action(CALL)
            return check_or_fold(obs)
        eq = equity(obs.hole, obs.board, n_opp, 100, self.rng)
        fair = 1.0 / (n_opp + 1)
        if eq > min(0.9, fair + 0.25):
            return bs.bet(obs, 0.67)
        if obs.to_call == 0:
            return Action(CALL)
        if eq >= required_equity(obs.to_call, obs.pot):
            return Action(CALL)
        return Action(FOLD)


OPPONENTS = {
    "random": RandomAgent,
    "station": CallingStation,
    "tight": TightAgent,
    "aggressive": AggressiveAgent,
    "balanced": BalancedBaseline,
}
