"""Per-agent statistics from full hand records (scoring side: sees everything)."""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field

from ..environment.observations import HandRecord


@dataclass
class AgentStats:
    hands: int = 0
    chips: int = 0
    allin_adj: float = 0.0
    vpip: int = 0
    pfr: int = 0
    decisions: int = 0
    folds: int = 0
    faced_bet: int = 0
    folded_to_bet: int = 0
    saw_flop: int = 0
    showdowns: int = 0
    showdowns_won: int = 0
    allins: int = 0
    allin_equity_sum: float = 0.0
    by_seat: dict[int, list[int]] = field(default_factory=dict)  # seat -> [hands, chips]
    actions: Counter = field(default_factory=Counter)  # 'street:kind' -> count

    def add(self, rec: HandRecord, seat: int) -> None:
        self.hands += 1
        p = rec.payoffs[seat]
        self.chips += p
        self.allin_adj += rec.allin_adjusted()[seat]
        s = self.by_seat.setdefault(seat, [0, 0])
        s[0] += 1
        s[1] += p
        mine = [e for e in rec.history if e.seat == seat]
        pre = [e for e in mine if e.street == 0]
        if any(e.kind == "r" or (e.kind == "c" and e.to_call > 0) for e in pre):
            self.vpip += 1
        if any(e.kind == "r" for e in pre):
            self.pfr += 1
        for e in mine:
            self.decisions += 1
            kind = e.kind if not (e.kind == "c" and e.to_call == 0) else "x"  # x = check
            self.actions[f"{e.street}:{kind}"] += 1
            if e.kind == "f":
                self.folds += 1
            if e.to_call > 0 and e.street >= 1:
                self.faced_bet += 1
                self.folded_to_bet += e.kind == "f"
        folded_pre = any(e.kind == "f" for e in pre)
        if len(rec.board) >= 3 and not folded_pre:
            self.saw_flop += 1  # includes all-ins before the flop that reach a board
        if rec.showdown[seat]:
            self.showdowns += 1
            self.showdowns_won += p > 0
            if rec.allin_equity is not None:
                self.allins += 1
                self.allin_equity_sum += rec.allin_equity[seat]

    def merge(self, o: "AgentStats") -> None:
        for k in ("hands", "chips", "allin_adj", "vpip", "pfr", "decisions", "folds", "faced_bet",
                  "folded_to_bet", "saw_flop", "showdowns", "showdowns_won", "allins", "allin_equity_sum"):
            setattr(self, k, getattr(self, k) + getattr(o, k))
        for seat, (h, c) in o.by_seat.items():
            s = self.by_seat.setdefault(seat, [0, 0])
            s[0] += h
            s[1] += c
        self.actions.update(o.actions)

    def summary(self, bb: int) -> dict:
        h = max(1, self.hands)
        tot_actions = sum(self.actions.values()) or 1
        return {
            "hands": self.hands,
            "bb_per_100": self.chips / bb / h * 100,
            "allin_adj_bb_per_100": self.allin_adj / bb / h * 100,
            "vpip": self.vpip / h,
            "pfr": self.pfr / h,
            "fold_freq": self.folds / max(1, self.decisions),
            "fold_to_bet": self.folded_to_bet / max(1, self.faced_bet),
            "wtsd": self.showdowns / max(1, self.saw_flop),
            "showdown_win": self.showdowns_won / max(1, self.showdowns),
            "allin_hands": self.allins,
            "allin_avg_equity": self.allin_equity_sum / max(1, self.allins),
            "by_seat_bb_per_100": {str(s): c / bb / max(1, n) * 100 for s, (n, c) in sorted(self.by_seat.items())},
            "action_mix": {k: v / tot_actions for k, v in sorted(self.actions.items())},
            "action_entropy_bits": -sum((v / tot_actions) * math.log2(v / tot_actions)
                                        for v in self.actions.values() if v),
        }


def mean_ci(values: list[float], z: float = 1.96) -> tuple[float, float, float]:
    """Mean and normal 95% interval over independent blocks."""
    n = len(values)
    if n == 0:
        return 0.0, 0.0, 0.0
    m = sum(values) / n
    if n == 1:
        return m, m, m
    var = sum((v - m) ** 2 for v in values) / (n - 1)
    half = z * math.sqrt(var / n)
    return m, m - half, m + half
