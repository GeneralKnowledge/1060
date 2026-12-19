"""What an agent may see.

`Obs` is built only from public information plus the acting seat's own hole cards.
`PublicResult` is what agents learn after a hand: payoffs, the board, the action
history and the hole cards that were shown at showdown. Hands that folded stay hidden.
The tournament runner gets the full `HandRecord` (all cards) for scoring only.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Event:
    street: int  # 0 preflop .. 3 river
    seat: int
    kind: str  # 'f', 'c', 'r'
    amount: int  # raise-to amount for 'r', chips put in for 'c'
    pot_before: int  # everything in the middle before the action
    to_call: int  # what the actor faced


@dataclass
class Obs:
    seat: int
    n_players: int
    hole: list[str]
    board: list[str]
    street: int
    pot: int  # everything in the middle, including this street's bets
    to_call: int
    my_bet: int  # my bet on this street
    my_stack: int  # chips behind
    bets: list[int]
    stacks: list[int]
    active: list[bool]  # still holding cards
    can_fold: bool
    can_raise: bool
    min_raise_to: int
    max_raise_to: int
    bb: int
    history: list[Event]
    button: int
    players: list[str]  # public screen names, stable across hands (never the agent type)
    # Forced bets of this hand (public). Defaults keep cash-game callers unchanged.
    sb: int = 0
    ante: int = 0  # per-player ante of this hand (0 = none)
    blinds: list[int] | None = None  # chips each seat posted as a blind (short stacks post less)
    antes: list[int] | None = None  # chips each seat posted as ante
    start_stacks: list[int] | None = None  # stacks before antes and blinds

    @property
    def n_active(self) -> int:
        return sum(self.active)

    def position(self, seat: int | None = None) -> float:
        """Post-flop acting order: 0 = first (small blind), 1 = button."""
        s = self.seat if seat is None else seat
        order = [(self.button + 1 + k) % self.n_players for k in range(self.n_players)]
        return order.index(s) / max(1, self.n_players - 1)

    def street_events(self) -> list[Event]:
        return [e for e in self.history if e.street == self.street]


@dataclass
class PublicResult:
    payoffs: list[int]
    board: list[str]
    shown: list[list[str] | None]  # hole cards shown at showdown, else None
    history: list[Event]
    n_players: int
    bb: int
    players: list[str]


@dataclass
class HandRecord:
    """Full record for scoring and replay. Never given to agents."""
    payoffs: list[int]
    hole: list[list[str]]
    board: list[str]
    showdown: list[bool]
    history: list[Event]
    allin_equity: list[float] | None = None  # equity when all money went in before the river
    allin_pot: int = 0
    allin_invested: list[int] | None = None
    burns: list[str] | None = None
    antes: list[int] | None = None  # chips posted as ante, per seat
    blinds: list[int] | None = None  # chips posted as blinds, per seat

    def allin_adjusted(self) -> list[float]:
        """Payoffs with all-in luck removed: equity share of the pot instead of the actual runout."""
        if self.allin_equity is None:
            return [float(p) for p in self.payoffs]
        return [self.allin_equity[i] * self.allin_pot - self.allin_invested[i] if self.showdown[i]
                else float(self.payoffs[i]) for i in range(len(self.payoffs))]
