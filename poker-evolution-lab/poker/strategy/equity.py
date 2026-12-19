"""Monte Carlo hand equity with phevaluator (C, ~500k 7-card evals/s)."""
from __future__ import annotations

import functools
import random
import zlib

from phevaluator import evaluate_cards

from .cards import DECK, hand_class
from .fasteval import ID, ev


def equity(hole: list[str], board: list[str], n_opp: int, samples: int, rng: random.Random) -> float:
    """Share of the pot won against n_opp uniformly random hands (ties split)."""
    if n_opp <= 0:
        return 1.0
    dead = set(hole) | set(board)
    live = [ID[c] for c in DECK if c not in dead]  # same order as the card list: identical draws
    hole_i, board_i = [ID[c] for c in hole], [ID[c] for c in board]
    need_board = 5 - len(board)
    k = need_board + 2 * n_opp
    total = 0.0
    for _ in range(samples):
        draw = rng.sample(live, k)
        full = board_i + draw[:need_board]
        mine = ev(full + hole_i)
        ties = 1
        win = True
        for o in range(n_opp):
            opp = ev(full + draw[need_board + 2 * o: need_board + 2 * o + 2])
            if opp < mine:  # lower is better in phevaluator
                win = False
                break
            if opp == mine:
                ties += 1
        if win:
            total += 1.0 / ties
    return total / samples


def _representative(cls: str) -> list[str]:
    if len(cls) == 2:
        return [cls[0] + "c", cls[1] + "d"]
    if cls[2] == "s":
        return [cls[0] + "h", cls[1] + "h"]
    return [cls[0] + "h", cls[1] + "s"]


@functools.lru_cache(maxsize=None)
def preflop_equity_class(cls: str, n_opp: int, samples: int = 2000) -> float:
    rng = random.Random(zlib.crc32(f"{cls}/{n_opp}/{samples}".encode()))
    return equity(_representative(cls), [], n_opp, samples, rng)


def preflop_equity(hole: list[str], n_opp: int) -> float:
    return preflop_equity_class(hand_class(hole), max(1, min(n_opp, 5)))


@functools.lru_cache(maxsize=None)
def preflop_percentile_table() -> dict[str, float]:
    """Hand class -> share of all starting hands it beats (by heads-up equity, combo-weighted)."""
    from .cards import ALL_CLASSES

    eq = {c: preflop_equity_class(c, 1, 1500) for c in ALL_CLASSES}
    combos = {c: (6 if len(c) == 2 else 4 if c[2] == "s" else 12) for c in ALL_CLASSES}
    order = sorted(ALL_CLASSES, key=lambda c: eq[c])
    out, acc = {}, 0
    for c in order:
        acc += combos[c]
        out[c] = acc / 1326
    return out


def preflop_rank(hole: list[str]) -> float:
    """1.0 = best starting hand, ~0 = worst."""
    return preflop_percentile_table()[hand_class(hole)]


def showdown_equity(holes: list[list[str] | None], board: list[str], samples: int,
                    rng: random.Random) -> list[float]:
    """Each live player's pot share from here with all hole cards known.

    Scoring only (the tournament runner uses it for all-in equity); agents never call this.
    """
    live_seats = [i for i, h in enumerate(holes) if h]
    dead = set(board) | {c for h in holes if h for c in h}
    rest = [c for c in DECK if c not in dead]
    need = 5 - len(board)
    share = [0.0] * len(holes)
    runs = 1 if need == 0 else samples
    for _ in range(runs):
        full = board + (rng.sample(rest, need) if need else [])
        scores = {i: evaluate_cards(*(full + holes[i])) for i in live_seats}
        best = min(scores.values())
        winners = [i for i, s in scores.items() if s == best]
        for i in winners:
            share[i] += 1.0 / len(winners)
    return [s / runs for s in share]
