"""C0 layer 2: strategic features, computed only from what the acting player may see.

A fixed, named float vector per decision. Layer 3 (learned input: embeddings, quantised
activations, mixed-precision weights) is built on top of this at M5/P1.
"""
from __future__ import annotations

import math
import random

import numpy as np
from phevaluator import evaluate_cards

from ..agents.opponent_model import OpponentModel
from ..environment.observations import Obs
from ..strategy.cards import RANKS
from ..strategy.equity import equity, preflop_rank
from ..strategy.pot_odds import required_equity
from ..strategy.ranges import seat_name

# phevaluator rank boundaries (lower = better): straight flush .. high card
_CATS = [10, 166, 322, 1599, 1609, 2467, 3325, 6185, 7462]


def hand_category(cards: list[str]) -> int:
    """8 = straight flush .. 0 = high card (5+ cards); preflop: 1 for a pair, else 0."""
    if len(cards) < 5:
        return 1 if cards[0][0] == cards[1][0] else 0
    r = evaluate_cards(*cards)
    for i, lim in enumerate(_CATS):
        if r <= lim:
            return 8 - i
    return 0


def draws(hole: list[str], board: list[str]) -> tuple[float, float]:
    """(flush draw, straight draw) flags for 4-to-a-flush / 4-to-a-straight not yet made."""
    if len(board) < 3 or len(board) == 5:
        return 0.0, 0.0
    cards = hole + board
    suits = [c[1] for c in cards]
    fd = float(max(suits.count(s) for s in "cdhs") == 4)
    ranks = {RANKS.index(c[0]) for c in cards}
    if 12 in ranks:
        ranks.add(-1)
    sd = 0.0
    for lo in range(-1, 9):
        window = set(range(lo, lo + 5))
        k = len(window & ranks)
        if k == 5:
            return fd, 0.0
        if k == 4:
            sd = 1.0
    return fd, sd


NAMES = [
    # hand
    "preflop_rank", "equity_random", "hand_category", "flush_draw", "straight_draw",
    "board_paired", "board_monotone",
    # table
    "street_pre", "street_flop", "street_turn", "street_river", "position", "active_share",
    "log_pot_bb", "log_to_call_bb", "pot_odds", "log_spr", "log_eff_stack_bb", "facing_bet", "can_raise",
    # action
    "raises_this_street", "raises_preflop", "i_was_pre_aggressor", "my_raises_this_hand",
    "aggressor_acts_after_me",
    # opponents (active only)
    "opp_vpip_mean", "opp_pfr_mean", "opp_agg_mean", "opp_fold_to_bet_min", "opp_fold_to_bet_mean",
    "opp_confidence_mean", "aggr_agg", "aggr_fold_to_bet", "aggr_confidence",
]


# Monte Carlo equity samples for the equity feature. Training data and play must use the same value:
# a checkpoint records the value it was trained on (key "feature_samples") and NeuralAgent plays with it.
DEFAULT_SAMPLES = 48  # was 100 until 2026-12-19; older data records its own value


class FeatureBuilder:
    """Holds its own opponent model (public information only) and an rng separate from any agent's."""

    def __init__(self, seed: int = 0, samples: int = DEFAULT_SAMPLES):
        self.model = OpponentModel()
        self.rng = random.Random(seed)
        self.samples = samples

    def end_hand(self, result) -> None:
        self.model.update(result)

    def compute(self, obs: Obs) -> np.ndarray:
        n_opp = max(1, obs.n_active - 1)
        bb = obs.bb
        board = obs.board
        hist = obs.history
        f = []
        f.append(preflop_rank(obs.hole))
        f.append(equity(obs.hole, board, n_opp, self.samples, self.rng))
        f.append(hand_category(obs.hole + board) / 8)
        fd, sd = draws(obs.hole, board)
        f += [fd, sd]
        br = [c[0] for c in board]
        f.append(float(len(br) != len(set(br))) if board else 0.0)
        f.append(float(len(board) >= 3 and max(sum(c[1] == s for c in board) for s in "cdhs") >= 3))
        f += [float(obs.street == k) for k in range(4)]
        f.append(obs.position())
        f.append(obs.n_active / obs.n_players)
        f.append(math.log1p(obs.pot / bb))
        f.append(math.log1p(obs.to_call / bb))
        f.append(required_equity(obs.to_call, obs.pot))
        eff = min([obs.stacks[s] for s in range(obs.n_players) if obs.active[s] and s != obs.seat] or [0])
        eff = min(eff, obs.my_stack)
        f.append(math.log1p(min(50.0, eff / max(1, obs.pot))))
        f.append(math.log1p(eff / bb))
        f.append(float(obs.to_call > 0))
        f.append(float(obs.can_raise))
        street_r = [e for e in hist if e.street == obs.street and e.kind == "r"]
        pre_r = [e for e in hist if e.street == 0 and e.kind == "r"]
        f.append(min(4, len(street_r)) / 4)
        f.append(min(4, len(pre_r)) / 4)
        f.append(float(bool(pre_r) and pre_r[-1].seat == obs.seat))
        f.append(min(4, sum(1 for e in hist if e.seat == obs.seat and e.kind == "r")) / 4)
        aggr = street_r[-1].seat if street_r else (pre_r[-1].seat if pre_r else None)
        f.append(float(aggr is not None and aggr != obs.seat and obs.position(aggr) > obs.position()))
        opps = [obs.players[s] for s in range(obs.n_players) if s != obs.seat and obs.active[s]]
        st = [self.model.get(p) for p in opps] or [self.model.get("__none__")]
        f.append(float(np.mean([s.est("vpip") for s in st])))
        f.append(float(np.mean([s.est("pfr") for s in st])))
        f.append(float(np.mean([s.est("agg") for s in st])))
        f.append(min(s.est("fold_to_bet") for s in st))
        f.append(float(np.mean([s.est("fold_to_bet") for s in st])))
        f.append(float(np.mean([s.confidence("vpip") for s in st])))
        if aggr is not None and aggr != obs.seat:
            a = self.model.get(obs.players[aggr])
            f += [a.est("agg"), a.est("fold_to_bet"), a.confidence("agg")]
        else:
            f += [0.0, 0.0, 0.0]
        return np.asarray(f, dtype=np.float32)


SPR_BANDS = ["spr<1", "spr1-3", "spr3-8", "spr>8"]


def strata(obs: Obs) -> dict:
    """Stratum tags for coverage and per-stratum reporting (not model inputs)."""
    eff = min([obs.stacks[s] for s in range(obs.n_players) if obs.active[s] and s != obs.seat] or [0])
    spr = min(eff, obs.my_stack) / max(1, obs.pot)
    band = 0 if spr < 1 else 1 if spr < 3 else 2 if spr < 8 else 3
    big = obs.to_call >= 10 * obs.bb if obs.street == 0 else obs.to_call > 0.75 * (obs.pot - obs.to_call)
    allin_or_large = obs.to_call >= obs.my_stack or big \
        or any(obs.active[s] and obs.stacks[s] == 0 for s in range(obs.n_players) if s != obs.seat)
    return {"street": obs.street, "position": seat_name(obs.seat, obs.n_players), "spr_band": band,
            "multiway": obs.n_active > 2, "allin_or_large": bool(allin_or_large)}
