"""Fit case 2, poker 6-max: paired bb/100 over duplicate-deal blocks, per held-out
table, the lab's promotion rule, and separate dev / dev-held-out / final access."""

import random

import pytest

from evolution_core.evaluation import Block, NormalMeanCI, evidence, pair
from evolution_core.heldout import AccessLog, FinalManifest, Grant, HeldoutAccessError, SeedPlan
from evolution_core.promotion import All, LowerBoundAbove, NoConditionWorse

TABLES = ("nit", "maniac", "switcher")


def run(seeds, effect, rng, tables=TABLES):
    """Block = deck k at seed s on one table, played 6 times with seats rotated; the
    same (table, seed, k) id for champion and challenger = same cards, same seats."""
    a, b = [], []
    for t in tables:
        for sd in seeds:
            for k in range(200):
                noise = rng.gauss(0, 60)          # shared deal luck cancels in the pair
                base = rng.gauss(20, 15)
                a.append(Block((t, sd, k), base + noise, stratum=t))
                b.append(Block((t, sd, k), base + noise + effect[t] + rng.gauss(0, 20), stratum=t))
    return a, b


RULE = All(LowerBoundAbove(0.0), NoConditionWorse({t: 0.0 for t in TABLES}))


def test_poker_promotion(tmp_path):
    rng = random.Random(7)
    seeds = (503, 504, 505)
    a, b = run(seeds, {"nit": 8, "maniac": 6, "switcher": 5}, rng)
    ev = evidence(pair(a, b), NormalMeanCI())
    assert set(ev) == {"overall", "stratum:nit", "stratum:maniac", "stratum:switcher"}
    assert RULE.decide(ev).ok

    # better overall, but clearly worse against one style: refused, and the reason names it
    a, b = run(seeds, {"nit": 25, "maniac": 25, "switcher": -15}, rng)
    d = RULE.decide(evidence(pair(a, b), NormalMeanCI()))
    assert not d.ok and "switcher" in d.reason

    # a table missing from the evidence fails; an extra unnamed table fails
    a, b = run(seeds, {"nit": 8, "maniac": 6}, rng, tables=("nit", "maniac"))
    assert not RULE.decide(evidence(pair(a, b), NormalMeanCI())).ok
    a, b = run(seeds, {"nit": 8, "maniac": 6, "switcher": 5, "trapper": 5}, rng,
               tables=TABLES + ("trapper",))
    d = RULE.decide(evidence(pair(a, b), NormalMeanCI()))
    assert not d.ok and "trapper" in d.reason


def test_unnamed_strata_rule_refused():
    with pytest.raises(ValueError):
        NoConditionWorse({})


def test_poker_access_separation(tmp_path):
    final = FinalManifest("poker-final-v1", seeds=tuple(range(900, 910)), conditions=TABLES)
    final.save(str(tmp_path / "final.json"))
    plan = SeedPlan(search=range(1, 500), dev=range(1000, 1003), dev_heldout=range(500, 900), final=final)
    log = AccessLog(str(tmp_path / "access.jsonl"))

    fitter = Grant("opponent-model-fit", frozenset({"search", "dev"}), "fit opponent models")
    selector = Grant("m4-selection", frozenset({"search", "dev", "dev_heldout"}), "generalisation check")
    confirm = Grant("m7-confirm", frozenset({"final"}), "champion/challenger", final.digest)

    assert plan.seeds("dev", fitter) == (1000, 1001, 1002)
    for role in ("dev_heldout", "final"):
        with pytest.raises(HeldoutAccessError):
            plan.seeds(role, fitter, log)
    with pytest.raises(HeldoutAccessError):
        plan.seeds("final", selector, log, candidate="gen7")
    with pytest.raises(HeldoutAccessError):
        plan.seeds("dev_heldout", selector)            # audited roles need a log
    plan.seeds("dev_heldout", selector, log, candidate="gen7")
    plan.seeds("final", confirm, log, candidate="gen7")
    with pytest.raises(HeldoutAccessError):
        plan.seeds("final", confirm, log, candidate="gen7")
    roles = [(r["evaluator"], r["role"]) for r in log.records()]
    assert roles == [("m4-selection", "dev_heldout"), ("m7-confirm", "final")]
    # seeds a lab got from elsewhere can be checked
    with pytest.raises(HeldoutAccessError):
        plan.check("search", [1, 2, 503])
    # overlapping roles are refused at construction
    with pytest.raises(ValueError):
        SeedPlan(search=range(1, 600), dev_heldout=range(500, 900))
    with pytest.raises(ValueError):
        Grant("x", frozenset({"final"}), "no manifest")
