"""Teacher provenance and behaviour fingerprints for agent specs."""
from __future__ import annotations

import hashlib
import json

PROBE_LINEUP = ["random", "station", "tight", "aggressive", "balanced"]
FIXTURES = {"random", "station", "tight", "aggressive", "balanced"}


def provenance_of(spec: str) -> str:
    """Default provenance class for code-defined agents. Checkpoints (neural:) are never guessed from the
    file name: register them with an explicit provenance."""
    if spec == "mathematical" or spec.startswith("mathematical:"):
        return "e1a"
    if spec in FIXTURES:
        return "fixture"
    if spec.startswith("heldout:"):
        return "heldout"
    if spec.startswith("sharingan:"):
        return "external"
    if spec.startswith(("style:", "genome:")):
        return "population"
    raise ValueError(f"no default provenance for {spec!r}; register it explicitly")


def artifact_hash(spec: str) -> str:
    """Hash of what a spec loads: the checkpoint bytes for neural agents, the served blueprint's identity
    (/v1/info) for SHARINGAN, '-' for agents defined by code alone (code changes show in run manifests
    and in the behaviour probe)."""
    base, _, args = spec.partition(":")
    if base == "neural":
        with open(args.partition(",samples=")[0], "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()[:16]
    if base == "sharingan":
        import http.client
        port = int(args.partition(",")[0])
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        c.request("GET", "/v1/info")
        info = json.loads(c.getresponse().read())
        ident = {k: info.get(k) for k in ("model_id", "blueprint", "sizing", "search")}
        return hashlib.sha256(json.dumps(ident, sort_keys=True).encode()).hexdigest()[:16]
    return "-"


def fingerprint(spec: str) -> str:
    """Behaviour hash: the agent in seat 0 of a fixed short probe match (24 decks, seed 7).
    For "mathematical" this equals the frozen E1-A fingerprint in tests/test_m2_population.py."""
    if spec.startswith("heldout:"):
        return "heldout-not-probed"
    from tournaments.runner import run_match
    r = run_match([spec] + PROBE_LINEUP, 24, 7, workers=1, chunk=6)
    return hashlib.sha256(json.dumps(r["_blocks"]).encode()).hexdigest()[:16]
