"""Selective fallback (reverse hybrid): E1-A plays by default; SHARINGAN's blueprint action is used only
where there is evidence that E1-A is weak in this situation. Unlike HybridAgent (a probabilistic blend),
the choice here is a decision per situation.

modes:
  e1a     : always E1-A's action (same internal randomness as the other modes: the paired control)
  thresh  : blueprint when E1-A's own decision is marginal: it computed an equity estimate and
            |equity - required equity| < t  (t fixed in advance, chosen on train seeds)
  router  : blueprint when a learned router predicts the blueprint's action is worth more
            (logistic model on decision-time features only; trained on train seeds, see
            research/fallback_router.py)
  oracle  : the choice is made by an external hook that knows the future of the hand (upper bound only,
            never deployable): set agent.oracle = callable(agent, obs, a_ex, a_bp) -> "ex" | "bp"

Router features use only what the agent legitimately knows at decision time: public state, E1-A's own
internal estimates (from public information and its own cards) and the blueprint's action distribution.
"""
from __future__ import annotations

import math

import numpy as np

from .base import Agent
from .mathematical import MathematicalAgent
from .sharingan import SharinganAgent, from_response, probs_to_buckets
from .teacher import bucket

STATS = ("vpip", "fold_to_bet", "agg")
FEATURES = ["street_pre", "street_flop", "street_turn", "street_river", "facing_bet", "has_eq", "eq",
            "margin", "abs_margin", "opp_confidence", "n_active_share", "log_spr", "log_pot_bb",
            "bp_p_of_ex_action", "bp_entropy", "bp_p_fold", "bp_p_aggr", "ex_aggr", "ex_fold"]


class FallbackAgent(Agent):
    name = "fallback"

    def __init__(self, seed: int = 0, port: int = 8090, mode: str = "thresh", param: float = 0.05,
                 router: dict | None = None):
        super().__init__(seed)
        assert mode in ("e1a", "thresh", "router", "oracle")
        self.bp = SharinganAgent(seed + 1, f"http://127.0.0.1:{port}")
        self.ex = MathematicalAgent(seed + 2)
        self.mode, self.param, self.router = mode, param, router
        self.oracle = None
        self.log: list | None = None  # set to a list to collect (features, ex_bucket, bp_bucket, choice)
        self.forced: list[str] | None = None  # replay support: choices for the first len(forced) decisions
        self.n_dec = 0
        self.hand_choices: list[str] = []  # choices made so far this hand (replay prefix for the oracle)
        self.last = {}

    def new_hand(self, seat, n):
        super().new_hand(seat, n)
        self.bp.new_hand(seat, n)
        self.ex.new_hand(seat, n)
        self.n_dec = 0
        self.hand_choices = []

    def features(self, obs, resp, a_ex) -> np.ndarray:
        last = self.ex.last or {}
        has_eq = "eq" in last
        eq = float(last.get("eq", 0.0))
        req = float(last.get("req", 0.0))
        opp = [s for s in range(obs.n_players) if s != obs.seat and obs.active[s]]
        m = self.ex.model
        conf = (sum(m.get(obs.players[s]).confidence(k) for s in opp for k in STATS) / (len(opp) * len(STATS))
                if opp else 0.0)
        eff = min([obs.stacks[s] for s in opp] or [0])
        p = probs_to_buckets(obs, resp)
        b_ex = bucket(obs, a_ex)[0]
        ent = float(-(p[p > 0] * np.log(p[p > 0])).sum())
        f = [float(obs.street == k) for k in range(4)] + [
            float(obs.to_call > 0), float(has_eq), eq, eq - req if has_eq else 0.0,
            abs(eq - req) if has_eq else 1.0, conf, obs.n_active / obs.n_players,
            math.log1p(min(50.0, min(eff, obs.my_stack) / max(1, obs.pot))), math.log1p(obs.pot / obs.bb),
            float(p[b_ex]), ent, float(p[0]), float(p[2:].sum()), float(b_ex >= 2), float(b_ex == 0)]
        return np.asarray(f, dtype=np.float32)

    def act(self, obs):
        self.bp.rng.seed(self.rng.getrandbits(32))
        self.ex.rng.seed(self.rng.getrandbits(32))
        a_ex = self.ex.act(obs)
        resp = self.bp.query(obs)
        a_bp = from_response(obs, resp)
        x = self.features(obs, resp, a_ex)
        b_ex, b_bp = bucket(obs, a_ex)[0], bucket(obs, a_bp)[0]
        n = self.n_dec
        self.n_dec += 1
        if self.forced is not None:
            choice = self.forced[n] if n < len(self.forced) else "ex"  # continuation: default policy
        elif b_ex == b_bp or self.mode == "e1a":
            choice = "ex"
        elif self.mode == "thresh":
            choice = "bp" if x[FEATURES.index("abs_margin")] < self.param else "ex"
        elif self.mode == "router":
            z = float(x @ self.router["w"] + self.router["b"])
            choice = "bp" if z > 0 else "ex"
        else:
            choice = self.oracle(self, obs, a_ex, a_bp)
        self.hand_choices.append(choice)
        if self.log is not None:
            self.log.append((x, b_ex, b_bp, choice))
        self.last = {"choice": choice, "differ": b_ex != b_bp}
        return a_bp if choice == "bp" else a_ex

    def end_hand(self, result):
        self.bp.end_hand(result)
        self.ex.end_hand(result)
