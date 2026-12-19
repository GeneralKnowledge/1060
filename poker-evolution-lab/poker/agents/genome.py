"""M2 strategy genome: six interpretable genes on top of the E1-A decision engine.

Genes and ranges (the evolution engine mutates inside these bounds):
  looseness   0.5 .. 2.5   share of hands played (scales opening ranges)
  aggression  0.0 .. 1.0   thinner/larger value bets and more raising
  bluff       0.0 .. 0.4   bluff and continuation-bet frequency
  call        -0.08 .. 0.08 equity margin above pot odds needed to call (negative = calls more)
  position    0.0 .. 1.0   how much play widens late and tightens early
  exploit     0.0 .. 1.0   how strongly opponent statistics change decisions
"""
from __future__ import annotations

from .mathematical import MathematicalAgent

BOUNDS = {
    "looseness": (0.5, 2.5),
    "aggression": (0.0, 1.0),
    "bluff": (0.0, 0.4),
    "call": (-0.08, 0.08),
    "position": (0.0, 1.0),
    "exploit": (0.0, 1.0),
}

STARTING_STYLES = {
    "tight": {"looseness": 0.8, "aggression": 0.5, "bluff": 0.05, "call": 0.03, "position": 0.3, "exploit": 0.5},
    "aggressive": {"looseness": 2.0, "aggression": 0.9, "bluff": 0.25, "call": -0.02, "position": 0.3, "exploit": 0.5},
    "mathematical": {"looseness": 1.6, "aggression": 0.6, "bluff": 0.23, "call": -0.03, "position": 0.0, "exploit": 1.0},
    "bluffer": {"looseness": 1.4, "aggression": 0.7, "bluff": 0.40, "call": 0.0, "position": 0.3, "exploit": 0.5},
    "positional": {"looseness": 1.4, "aggression": 0.6, "bluff": 0.20, "call": 0.0, "position": 1.0, "exploit": 0.5},
    "adaptive": {"looseness": 1.4, "aggression": 0.6, "bluff": 0.15, "call": -0.02, "position": 0.5, "exploit": 1.0},
}


def clamp(genome: dict) -> dict:
    return {k: min(hi, max(lo, float(genome[k]))) for k, (lo, hi) in BOUNDS.items()}


def to_params(genome: dict) -> dict:
    g = clamp(genome)
    a = g["aggression"]
    return {
        "open_scale": g["looseness"],
        "value_hu": 0.62 - 0.2 * a,
        "raise_hu": 0.85 - 0.2 * a,
        "bet_frac": 0.5 + 0.75 * a,
        "cbet": min(0.7, 1.5 * g["bluff"]),
        "semi": 0.6 * g["bluff"],
        "call_margin": g["call"],
        "position": g["position"],
        "exploit": g["exploit"],
    }


class GenomeAgent(MathematicalAgent):
    name = "genome"

    def __init__(self, seed: int = 0, genome: dict | None = None, samples: int = 150):
        self.genome = clamp(genome or STARTING_STYLES["mathematical"])
        super().__init__(seed, samples=samples, params=to_params(self.genome))
