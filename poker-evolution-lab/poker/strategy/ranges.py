"""Starting-hand strength and opponent ranges.

A range here is "the strongest `width` share of the 1326 starting combos", ordered
by heads-up all-in equity. That is a coarse but explainable model: the opponent
model narrows or widens the width from observed behaviour.
"""
from __future__ import annotations

import functools
import random

from phevaluator import evaluate_cards  # noqa: F401  (kept for callers)

from .cards import DECK, hand_class
from .equity import preflop_percentile_table
from .fasteval import ID, ev

# 6-max seat names in PokerKit order (seat 0 posts the small blind, seat n-1 is the button).
SEAT_NAMES_6 = ["SB", "BB", "UTG", "HJ", "CO", "BTN"]

# Share of hands to open-raise when folded to, by seat (standard-ish 6-max ranges).
OPEN_WIDTH_6 = {"UTG": 0.16, "HJ": 0.20, "CO": 0.28, "BTN": 0.45, "SB": 0.38, "BB": 1.0}


def seat_name(seat: int, n: int) -> str:
    if n == 6:
        return SEAT_NAMES_6[seat]
    if seat == 0:
        return "SB"
    if seat == 1:
        return "BB"
    if seat == n - 1:
        return "BTN"
    return "CO" if seat == n - 2 else "UTG"


@functools.lru_cache(maxsize=None)
def combos_by_strength() -> tuple[tuple[str, str], ...]:
    pct = preflop_percentile_table()
    combos = []
    for a in range(52):
        for b in range(a + 1, 52):
            h = (DECK[a], DECK[b])
            combos.append((pct[hand_class(list(h))], h))
    combos.sort(key=lambda x: -x[0])
    return tuple(h for _, h in combos)


def sample_from_range(width: float, dead: set[str], rng: random.Random) -> tuple[str, str]:
    combos = combos_by_strength()
    k = max(10, min(len(combos), int(width * len(combos))))
    for _ in range(200):
        h = combos[rng.randrange(k)]
        if h[0] not in dead and h[1] not in dead:
            return h
    # Range exhausted by dead cards: fall back to any live combo.
    live = [c for c in DECK if c not in dead]
    return tuple(rng.sample(live, 2))


def board_threshold(board: list[str], keep: float, rng: random.Random, dead: set[str], n: int = 120) -> int:
    """phevaluator score a hand must beat (<=) to be in the top `keep` share of hands on this board."""
    live = [ID[c] for c in DECK if c not in dead]
    b = [ID[c] for c in board]
    scores = sorted(ev(b + rng.sample(live, 2)) for _ in range(n))
    return scores[min(n - 1, max(0, int(keep * n) - 1))]


def equity_vs_ranges(hole: list[str], board: list[str], widths: list[float], samples: int,
                     rng: random.Random, keeps: list[float] | None = None) -> float:
    """Pot share against opponents holding hands from the given ranges.

    widths[i]: preflop range width of opponent i (share of strongest starting combos).
    keeps[i]: post-flop narrowing, the share of hands on *this board* the opponent's
    actions are consistent with (1.0 = no narrowing). Applied by rejection sampling.
    """
    if not widths:
        return 1.0
    keeps = keeps or [1.0] * len(widths)
    base_dead = set(hole) | set(board)
    thresholds = [board_threshold(board, k, rng, base_dead) if (k < 0.999 and len(board) >= 3) else None
                  for k in keeps]
    need = 5 - len(board)
    board_i, hole_i = [ID[c] for c in board], [ID[c] for c in hole]
    total = 0.0
    for _ in range(samples):
        dead = set(base_dead)
        opp = []
        for w, th in zip(widths, thresholds):
            h = sample_from_range(w, dead, rng)
            if th is not None:
                for _ in range(30):
                    if ev(board_i + [ID[h[0]], ID[h[1]]]) <= th:
                        break
                    h = sample_from_range(w, dead, rng)
            dead.update(h)
            opp.append(h)
        live = [ID[c] for c in DECK if c not in dead]
        full = board_i + (rng.sample(live, need) if need else [])
        mine = ev(full + hole_i)
        ties = 1
        lost = False
        for h in opp:
            s = ev(full + [ID[h[0]], ID[h[1]]])
            if s < mine:
                lost = True
                break
            if s == mine:
                ties += 1
        if not lost:
            total += 1.0 / ties
    return total / samples
