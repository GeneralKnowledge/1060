"""Integer-card hand evaluation: the same phevaluator C evaluators, minus per-call string parsing
(Card.to_id was ~30% of simulation time). Results are identical to phevaluator.evaluate_cards."""
from __future__ import annotations

from phevaluator.card import Card
from phevaluator.evaluator import _EVALUATORS

from .cards import DECK

ID = {c: Card(c).id_ for c in DECK}


def ids(cards) -> list[int]:
    return [ID[c] for c in cards]


def ev(int_cards) -> int:
    """phevaluator rank of 5-7 integer cards (lower is stronger)."""
    return _EVALUATORS[len(int_cards)](*int_cards)
