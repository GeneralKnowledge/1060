"""Fit case 1, chess E1: a compressed net vs the original over game pairs, with the
lab's own pentanomial estimator and a frozen final-confirmation manifest."""

import random

import pytest

from adapters.chess import PentanomialElo
from evolution_core.evaluation import Block, evidence, pair
from evolution_core.heldout import AccessLog, FinalManifest, Grant, HeldoutAccessError, SeedPlan
from evolution_core.promotion import NonInferior

OUTCOMES = [0, 0.25, 0.5, 0.75, 1]


def match(seeds, weights, rng):
    """Blocks for both sides of one candidate-vs-original match: id = (seed, opening)."""
    a, b = [], []
    for sd in seeds:
        for opening in range(500):
            s = rng.choices(OUTCOMES, weights)[0]
            a.append(Block((sd, opening), 1 - s, payload={"pair_score": 1 - s}))
            b.append(Block((sd, opening), s, payload={"pair_score": s}))
    return a, b


def test_chess_confirmation(tmp_path):
    final = FinalManifest("e1-confirm", seeds=(9001, 9002), datasets=(("UHO_Lichess_4852_v1", "0" * 64),))
    final.save(str(tmp_path / "final.json"))
    plan = SeedPlan(search=range(1, 100), final=final)
    log = AccessLog(str(tmp_path / "access.jsonl"))
    rng = random.Random(1)

    search = Grant("e1-evo", frozenset({"search"}), "evolutionary compression search")
    with pytest.raises(HeldoutAccessError):
        plan.seeds("final", search)

    conf = Grant("e1-confirm", frozenset({"final"}), "confirm finalists", final.digest)
    seeds = plan.seeds("final", conf, log, candidate="U1")
    # near-equal net: mostly draws
    a, b = match(seeds, [1, 10, 70, 10, 1], rng)
    ev = evidence(pair(a, b), PentanomialElo(), strata=False)
    assert ev["overall"].method == "pentanomial"
    assert abs(ev["overall"].mean) < 15
    assert NonInferior(margin=-10).decide(ev).ok
    # a clearly weaker net fails the same rule
    a, b = match(seeds, [10, 30, 50, 8, 2], rng)
    assert not NonInferior(margin=-10).decide(evidence(pair(a, b), PentanomialElo(), strata=False)).ok
    # one confirmation per candidate per manifest
    with pytest.raises(HeldoutAccessError):
        plan.seeds("final", conf, log, candidate="U1")
    assert [r["candidate"] for r in log.records()] == ["U1"]


def test_final_manifest_is_immutable(tmp_path):
    p = str(tmp_path / "final.json")
    FinalManifest("x", (1, 2)).save(p)
    with pytest.raises(HeldoutAccessError):
        FinalManifest("x", (1, 3)).save(p)
    import json, os
    os.chmod(p, 0o644)
    d = json.load(open(p))
    d["seeds"] = [1, 4]
    json.dump(d, open(p, "w"))
    with pytest.raises(HeldoutAccessError):
        FinalManifest.load(p)
