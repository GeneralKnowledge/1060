"""Independent Chip Model (Malmuth-Harville): tournament equity of each stack.

P(player i finishes 1st) = stack_i / total; the remaining places follow recursively on the remaining stacks.
Equity_i = sum over places of P(i finishes there) * prize. Exact recursion over subsets (fine up to ~9 players).
"""
from __future__ import annotations

from functools import lru_cache


def icm(stacks: list[int] | tuple[int, ...], prizes: list[float] | tuple[float, ...]) -> list[float]:
    """Equity of each player. Busted players (stack 0) get 0 here; their prize is already decided."""
    stacks = tuple(int(s) for s in stacks)
    prizes = tuple(float(p) for p in prizes)
    n = len(stacks)
    alive = tuple(i for i in range(n) if stacks[i] > 0)
    k = len(alive)
    pz = prizes[:k] + (0.0,) * max(0, k - len(prizes))

    @lru_cache(maxsize=None)
    def eq(mask: int) -> tuple[float, ...]:
        # mask = players still to be placed; the next place handed out is k - popcount(mask)
        members = [alive[j] for j in range(k) if mask >> j & 1]
        place = k - len(members)
        out = [0.0] * n
        if place >= len(pz) or pz[place] == 0.0 and not any(pz[place:]):
            return tuple(out)
        total = sum(stacks[i] for i in members)
        for j in range(k):
            if not mask >> j & 1:
                continue
            i = alive[j]
            p = stacks[i] / total
            out[i] += p * pz[place]
            rest = eq(mask & ~(1 << j))
            for m in range(n):
                out[m] += p * rest[m]
        return tuple(out)

    return list(eq((1 << k) - 1))
