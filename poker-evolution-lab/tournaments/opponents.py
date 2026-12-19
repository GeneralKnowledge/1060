"""Every agent a tournament can seat, by name.

  random, station, tight, aggressive, balanced   the five E1 development opponents (frozen)
  mathematical                                   E1-A (frozen baseline)
  mathematical:value_hu=0.55,cbet=0.4            E1-A with parameter overrides (tuning only)
  style:<name>                                   a starting style of the M2 genome (poker/agents/genome.py)
  genome:looseness=1.2,aggression=0.5,...        any genome (missing genes default to 'mathematical')
  neural:<path.npz>[,samples=N]                  a trained neural policy (greedy), e.g. a checkpoint;
                                                 N only for old checkpoints that don't record it
  heldout:<name>                                 a held-out benchmark opponent; only allowed when the
                                                 caller passes allow_heldout=True (benchmark runs)
"""
from poker.agents.genome import STARTING_STYLES, GenomeAgent
from poker.agents.mathematical import MathematicalAgent
from poker.agents.opponents import OPPONENTS

REGISTRY = dict(OPPONENTS)
REGISTRY["mathematical"] = MathematicalAgent
REGISTRY["mathematical_frozen"] = lambda seed=0: MathematicalAgent(seed, adapt=False)


class HeldoutAccessError(RuntimeError):
    pass


def _kv(args: str) -> dict:
    return {k: float(v) for k, v in (kv.split("=") for kv in args.split(","))}


def make(name: str, seed: int, allow_heldout: bool = False):
    base, _, args = name.partition(":")
    if base == "heldout":
        if not allow_heldout:
            raise HeldoutAccessError(f"{name}: held-out opponents are for benchmark runs only")
        from benchmark.heldout import HELDOUT
        return HELDOUT[args](seed)
    if base == "neural":
        from poker.agents.neural import NeuralAgent, load
        path, _, opt = args.partition(",samples=")
        return NeuralAgent(seed, load(path), greedy=True, equity_samples=int(opt) if opt else None)
    if base == "sharingan":  # "sharingan:<local port>[,search]" -> frozen external blueprint (local server)
        from poker.agents.sharingan import SharinganAgent
        port, _, opt = args.partition(",")
        return SharinganAgent(seed, f"http://127.0.0.1:{port}", search=(opt == "search"))
    if base == "fallback":  # "fallback:<port>,<e1a|thresh|router>,<param or router.json>"
        from poker.agents.fallback import FallbackAgent
        port, mode, param = args.split(",")
        if mode == "router":
            import json as _j
            import numpy as _np
            r = _j.load(open(param))
            return FallbackAgent(seed, int(port), mode, router={"w": _np.asarray(r["w"], dtype=_np.float32),
                                                               "b": float(r["b"])})
        return FallbackAgent(seed, int(port), mode, float(param))
    if base == "hybrid":  # "hybrid:<port>,<fixed|conf>,<lam_max>"
        from poker.agents.hybrid import HybridAgent
        port, mode, lam = args.split(",")
        return HybridAgent(seed, int(port), mode, float(lam))
    if base in ("baitswitch", "showbluffer"):  # dev-pool adversaries for adaptive agents
        from poker.agents.adversaries import BaitSwitch, ShowBluffer
        return {"baitswitch": BaitSwitch, "showbluffer": ShowBluffer}[base](seed)
    if base == "style":
        return GenomeAgent(seed, STARTING_STYLES[args])
    if base == "genome":
        return GenomeAgent(seed, {**STARTING_STYLES["mathematical"], **_kv(args)})
    if args:
        if base == "mathematical":
            return MathematicalAgent(seed, params=_kv(args))
        if base == "mathematical_frozen":
            return MathematicalAgent(seed, adapt=False, params=_kv(args))
        raise ValueError(f"{base} takes no parameters")
    return REGISTRY[base](seed)
