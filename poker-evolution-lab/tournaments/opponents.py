"""Every agent a tournament can seat, by name.

`mathematical:value_hu=0.55,cbet=0.4` seats the E1-A agent with parameter overrides.
"""
from poker.agents.mathematical import MathematicalAgent
from poker.agents.opponents import OPPONENTS

REGISTRY = dict(OPPONENTS)
REGISTRY["mathematical"] = MathematicalAgent
REGISTRY["mathematical_frozen"] = lambda seed=0: MathematicalAgent(seed, adapt=False)


def make(name: str, seed: int):
    base, _, args = name.partition(":")
    if args:
        params = {k: float(v) for k, v in (kv.split("=") for kv in args.split(","))}
        if base == "mathematical":
            return MathematicalAgent(seed, params=params)
        if base == "mathematical_frozen":
            return MathematicalAgent(seed, adapt=False, params=params)
        raise ValueError(f"{base} takes no parameters")
    return REGISTRY[base](seed)
