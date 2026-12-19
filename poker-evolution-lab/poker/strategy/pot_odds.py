"""Pot odds, required equity and stack-to-pot ratio."""


def required_equity(to_call: int, pot: int) -> float:
    """Equity needed to break even on a call (pot includes all bets so far)."""
    if to_call <= 0:
        return 0.0
    return to_call / (pot + to_call)


def spr(effective_stack: int, pot: int) -> float:
    return effective_stack / max(1, pot)


def call_ev(equity: float, to_call: int, pot: int) -> float:
    """Chips won on average by calling, ignoring future betting."""
    return equity * (pot + to_call) - to_call
