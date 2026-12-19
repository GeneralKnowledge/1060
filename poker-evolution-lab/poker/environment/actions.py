"""Legal action kinds. Amounts are chips; a raise amount is the total bet to (PokerKit's convention)."""
from __future__ import annotations

from dataclasses import dataclass

FOLD, CALL, RAISE = "f", "c", "r"


@dataclass(frozen=True)
class Action:
    kind: str  # 'f' fold, 'c' check or call, 'r' bet/raise to `amount`
    amount: int = 0
