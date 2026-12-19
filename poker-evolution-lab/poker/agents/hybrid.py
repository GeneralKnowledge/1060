"""SHARINGAN blueprint + our bounded exploitation layer (base model challenge, hybrid arm).

Per decision: with probability lam take E1-A's exploitative action, otherwise the blueprint's sampled action.
The played strategy is the mixture (1 - lam) * blueprint + lam * exploit, so its total-variation distance
from the blueprint is at most lam in every decision: a hard, per-decision bound on how far we deviate
from the robust strategy (a simple stand-in for OX-Search-style safe exploitation, not OX-Search itself).

modes:
  fixed : lam = lam_max always (fixed conservative exploitation)
  conf  : lam = lam_max * evidence, evidence = mean opponent-model confidence (vpip, fold_to_bet, agg)
          over the opponents still in the hand; no evidence -> pure blueprint
"""
from __future__ import annotations

from .base import Agent
from .mathematical import MathematicalAgent
from .sharingan import SharinganAgent, from_response

STATS = ("vpip", "fold_to_bet", "agg")


class HybridAgent(Agent):
    name = "hybrid"

    def __init__(self, seed: int = 0, port: int = 8090, mode: str = "conf", lam_max: float = 0.5):
        super().__init__(seed)
        assert mode in ("fixed", "conf") and 0 <= lam_max <= 1
        self.bp = SharinganAgent(seed + 1, f"http://127.0.0.1:{port}")
        self.ex = MathematicalAgent(seed + 2)
        self.mode, self.lam_max = mode, lam_max
        self.last = {}

    def new_hand(self, seat, n):
        super().new_hand(seat, n)
        self.bp.new_hand(seat, n)
        self.ex.new_hand(seat, n)

    def evidence(self, obs) -> float:
        opp = [s for s in range(obs.n_players) if s != obs.seat and obs.active[s]]
        if not opp:
            return 0.0
        m = self.ex.model
        return sum(m.get(obs.players[s]).confidence(k) for s in opp for k in STATS) / (len(opp) * len(STATS))

    def act(self, obs):
        # sub-agent randomness is derived from ours, so per-block reseeding reproduces every hand
        self.bp.rng.seed(self.rng.getrandbits(32))
        self.ex.rng.seed(self.rng.getrandbits(32))
        lam = self.lam_max if self.mode == "fixed" else self.lam_max * self.evidence(obs)
        resp = self.bp.query(obs)
        exploit = self.rng.random() < lam
        a = self.ex.act(obs) if exploit else from_response(obs, resp)
        self.last = {"lam": round(lam, 3), "exploit": exploit, "source": resp.get("source")}
        return a

    def end_hand(self, result):
        self.bp.end_hand(result)
        self.ex.end_hand(result)
