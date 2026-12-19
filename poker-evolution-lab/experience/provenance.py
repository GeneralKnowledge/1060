"""Teacher provenance and behaviour fingerprints for agent specs."""
from __future__ import annotations

import hashlib
import json

PROBE_LINEUP = ["random", "station", "tight", "aggressive", "balanced"]
FIXTURES = {"random", "station", "tight", "aggressive", "balanced"}


def provenance_of(spec: str) -> str:
    """Default provenance class for an agent spec. Neural checkpoints must say what they are."""
    if spec == "mathematical" or spec.startswith("mathematical:"):
        return "e1a"
    if spec in FIXTURES:
        return "fixture"
    if spec.startswith("heldout:"):
        return "heldout"
    if spec.startswith(("style:", "genome:")):
        return "population"
    if spec.startswith("neural:"):
        path = spec.split(":", 1)[1]
        if "bc" in path.rsplit("/", 1)[-1]:
            return "imitation"
        if "ppo" in path:
            return "ppo"
    raise ValueError(f"no default provenance for {spec!r}; register it explicitly")


def fingerprint(spec: str) -> str:
    """Behaviour hash: the agent in seat 0 of a fixed short probe match (24 decks, seed 7).
    For "mathematical" this equals the frozen E1-A fingerprint in tests/test_m2_population.py."""
    if spec.startswith("heldout:"):
        return "heldout-not-probed"
    from tournaments.runner import run_match
    r = run_match([spec] + PROBE_LINEUP, 24, 7, workers=1, chunk=6)
    return hashlib.sha256(json.dumps(r["_blocks"]).encode()).hexdigest()[:16]
