"""Mutual aid as a temporary grain agreement: a separate experiment on the living region. Nothing here is guaranteed:
pools form only by decisions, grain moves only by decisions, and what people believe about contributions may be wrong."""

from collections import Counter

import history_engine.realm.experiments as X
from history_engine.realm.world import load

PACK = load(X.AID_PACK)


def _run(seed=1, var=None):
    return X.region_run(seed, var or {}, PACK)


def test_aid_runs_clean_and_no_aid_has_no_pools():
    w = _run(1)
    assert w.summary()["violations"] == 0
    assert w.liv.aid.pools
    off = _run(1, {"no_aid": True})
    assert off.summary()["violations"] == 0
    assert not off.liv.aid.pools
    assert not [r for r in off.region.ledger if r["kind"].startswith("pool_")]
    # the frozen packs know nothing about pools
    assert X.region_run(1).liv is None and getattr(X.region_run(1, {}, load(X.LIVING_PACK)).liv, "aid", None) is None


def test_every_pool_event_traces_to_a_decision():
    w = _run(2)
    by_id = {r["id"]: r for r in w.region.ledger}
    for r in w.region.ledger:
        if r["kind"] in ("pool_proposed", "pool_joined", "pool_declined", "pool_put_in", "pool_held_back",
                         "pool_refused", "pool_dispute", "keeper_takes"):
            assert r["causes"], r
            c = by_id.get(r["causes"][0])
            assert c is not None and c["kind"] == "decision", (r["kind"], c and c["kind"])


def test_pool_asked_at_most_once_per_household_per_month():
    w = _run(3)
    seen = Counter()
    for r in w.region.ledger:
        if r["kind"] == "pool_asked":
            seen[(w.persons[r["actor"]].household, r["unit"])] += 1
    assert seen and max(seen.values()) == 1


def test_pools_hold_no_grain_out_of_nothing():
    w = _run(4)
    a = w.liv.aid
    for x in a.pools.values():
        put = sum(x.put_in.values())
        out = sum(x.taken.values())
        assert out <= put + 1e-6, x.id
        if x.ended is not None:
            assert w.available(x.store) < 1e-6, x.id


def test_beliefs_about_contributions_can_be_wrong_or_missing():
    acc = {"beliefs_right": 0, "beliefs_wrong": 0, "not_known": 0}
    for s in (1, 2, 3):
        for k, v in _run(s).liv.aid.accuracy().items():
            if k in acc:
                acc[k] += v
    assert acc["beliefs_right"] > 0
    assert acc["beliefs_wrong"] + acc["not_known"] > 0


def test_aid_experiment_reports_paired_outcomes():
    res = X.aid_experiments(seeds=[1, 2])
    assert res["paired"] and "died_hunger" in res["paired"]
    assert res["totals"]["contributed_kg"] > 0
