"""Observable tendencies per opponent, with uncertainty.

Every statistic is a Beta posterior: (hits + prior * k) / (chances + k). With few
observations the estimate stays near the population prior, so ten hands of data
never make the model confident. `confidence(stat)` = chances / (chances + k).

Only public information is used: actions, and hole cards that were shown at showdown.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from ..environment.observations import PublicResult

# Population priors (roughly a typical 6-max regular) and prior strength in observations.
PRIORS = {
    "vpip": (0.25, 20), "pfr": (0.18, 20), "fold_to_bet": (0.45, 15), "cbet": (0.60, 10),
    "agg": (0.45, 15), "wtsd": (0.28, 10), "fold_to_3bet": (0.55, 8),
}


@dataclass
class Counter:
    hits: float = 0.0
    chances: float = 0.0


@dataclass
class PlayerStats:
    hands: int = 0
    stats: dict[str, Counter] = field(default_factory=lambda: defaultdict(Counter))

    def est(self, name: str) -> float:
        p, k = PRIORS[name]
        c = self.stats[name]
        return (c.hits + p * k) / (c.chances + k)

    def confidence(self, name: str) -> float:
        k = PRIORS[name][1]
        c = self.stats[name]
        return c.chances / (c.chances + k)

    def add(self, name: str, hit: bool) -> None:
        c = self.stats[name]
        c.chances += 1
        c.hits += 1.0 if hit else 0.0


class OpponentModel:
    def __init__(self):
        self.players: dict[str, PlayerStats] = defaultdict(PlayerStats)

    def get(self, name: str) -> PlayerStats:
        return self.players[name]

    def update(self, res: PublicResult) -> None:
        n = res.n_players
        hist = res.history
        pre = [e for e in hist if e.street == 0]
        raisers = [e.seat for e in pre if e.kind == "r"]
        last_raiser = raisers[-1] if raisers else None
        saw_flop = {e.seat for e in hist if e.street >= 1}
        for seat in range(n):
            ps = self.players[res.players[seat]]
            ps.hands += 1
            mine = [e for e in pre if e.seat == seat]
            if mine:
                vol = any(e.kind == "r" or (e.kind == "c" and e.to_call > 0) for e in mine)
                ps.add("vpip", vol)
                ps.add("pfr", any(e.kind == "r" for e in mine))
            # Fold to 3-bet: this seat raised, then faced a re-raise.
            first_r = next((k for k, e in enumerate(pre) if e.seat == seat and e.kind == "r"), None)
            if first_r is not None:
                later = [e for e in pre[first_r + 1:] if e.seat == seat]
                reraised = any(e.kind == "r" and e.seat != seat for e in pre[first_r + 1:])
                if reraised and later:
                    ps.add("fold_to_3bet", later[0].kind == "f")
            post = [e for e in hist if e.street >= 1 and e.seat == seat]
            for e in post:
                if e.to_call > 0:
                    ps.add("fold_to_bet", e.kind == "f")
                if e.kind in ("r", "c") and (e.kind == "r" or e.to_call > 0):
                    ps.add("agg", e.kind == "r")
            if seat == last_raiser and seat in saw_flop:
                flop_first = next((e for e in hist if e.street == 1 and e.seat == seat), None)
                if flop_first is not None and flop_first.to_call == 0:
                    ps.add("cbet", flop_first.kind == "r")
            if seat in saw_flop:
                ps.add("wtsd", res.shown[seat] is not None)

    # --- range estimates used by the decision engine -------------------------
    def preflop_width(self, name: str, raised: bool, reraised: bool) -> float:
        ps = self.players[name]
        w = ps.est("pfr") if raised else ps.est("vpip")
        if reraised:
            w *= 0.4
        return max(0.03, min(1.0, w))

    def postflop_narrow(self, name: str) -> float:
        """How much a bet/raise from this player should narrow their range (1 = not at all).

        Aggressive players bet a wider range, so their bets narrow less.
        """
        agg = self.players[name].est("agg")
        return min(0.95, 0.45 + 0.6 * agg)
