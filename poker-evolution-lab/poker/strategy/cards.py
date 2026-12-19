"""Card helpers. Cards are two-character strings like 'Ah', 'Td', '2c'."""
from __future__ import annotations

import random

RANKS = "23456789TJQKA"
SUITS = "cdhs"
DECK = [r + s for r in RANKS for s in SUITS]


def new_deck(rng: random.Random) -> list[str]:
    d = DECK[:]
    rng.shuffle(d)
    return d


def hand_class(hole: list[str]) -> str:
    """Return the 169-class name of two hole cards, e.g. 'AKs', 'QJo', '77'."""
    a, b = hole
    ra, rb = RANKS.index(a[0]), RANKS.index(b[0])
    if ra < rb:
        a, b, ra, rb = b, a, rb, ra
    if ra == rb:
        return a[0] + b[0]
    return a[0] + b[0] + ("s" if a[1] == b[1] else "o")


ALL_CLASSES = []
for i in range(12, -1, -1):
    for j in range(12, -1, -1):
        hi, lo = RANKS[max(i, j)], RANKS[min(i, j)]
        if i == j:
            ALL_CLASSES.append(hi + lo)
        elif i > j:
            ALL_CLASSES.append(hi + lo + "s")
        else:
            ALL_CLASSES.append(hi + lo + "o")
CLASS_INDEX = {c: k for k, c in enumerate(ALL_CLASSES)}
