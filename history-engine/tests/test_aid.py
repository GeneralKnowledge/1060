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
        out = sum(kg for _, kg, *_ in x.takes) + sum(x.returned.values())
        assert out <= put + 1e-6, x.id
        if x.ended is not None:
            assert w.available(x.store) < 1e-6, x.id
            assert x.shareout


def test_beliefs_are_scoped_to_one_pool_and_season():
    w = _run(1)
    a = w.liv.aid
    n = 0
    for obs, bs in a.believe.items():
        for (pid, hid), seasons in bs.items():
            x = a.pools[pid]
            for sea, (put, rec) in seasons.items():
                r = next(r for r in w.region.ledger if r["id"] == rec)
                assert r["pool"] == pid and r["kind"] in ("pool_put_in", "pool_held_back")
                assert (r["kind"] == "pool_put_in") == put
                n += 1
    assert n
    acc = a.accuracy()
    assert acc.get("put_in_known", 0) > 0 and acc.get("put_in_not_known", 0) > 0


def test_accurate_info_variant_lets_members_know_nearly_everything():
    a = _run(1, {"accurate_info": True}).liv.aid.accuracy()
    assert a.get("put_in_not_known", 0) <= 0.1 * a["put_in_known"]


def test_takings_split_by_kind():
    w = _run(2)
    for x in w.liv.aid.pools.values():
        f = w.liv.aid.flows(x)
        assert f["of_which_could_have_put_in"] + f["of_which_never_had_spare"] == f["members_took_without_putting_in"]
        assert {k for *_, k, _ in x.takes} <= {"member", "outsider", "keeper"}


def test_member_priority_serves_no_outsider_from_members_reserve():
    w = _run(1, {"member_priority": True})
    by_terms = [r for r in w.region.ledger if r["kind"] == "pool_refused" and r.get("by_terms")]
    assert by_terms and all(r["causes"] for r in by_terms)


def test_keeper_challenge_goes_through_member_decisions():
    w = _run(1, {"keeper_challenge": True})
    by_id = {r["id"]: r for r in w.region.ledger}
    for r in w.region.ledger:
        if r["kind"] in ("pool_keeper_replaced", "pool_challenge_failed"):
            assert by_id[r["causes"][0]]["kind"] == "pool_dispute"
            assert all(by_id[c]["kind"] == "decision" for c in r["causes"][1:])


def test_aid_experiment_reports_arms():
    res = X.aid_experiments(seeds=[1], arms={"A": {}, "B": {"member_priority": True}})
    for arm in ("A", "B"):
        s = res["arms"][arm]
        assert s["violations"] == 0
        assert "died_hunger" in s["village"] and "grain_end_kg" in s["members"] and "member_mean_kg" in s["net_benefit"]
    assert res["arms"]["B"]["conduct"]["refused_by_terms"] > 0
