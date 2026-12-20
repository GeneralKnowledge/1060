"""Regional Protection and Authority Emergence (history_engine.realm.protection).

No protector is preassigned, no right to payment is automatic, no outcome is guaranteed. These tests check
the mechanism's rules, not a particular history.
"""

import pytest

from history_engine.realm import experiments as X


@pytest.fixture(scope="module")
def nat():
    return {s: X.region_run(s) for s in (1, 2, 3)}


def test_runs_hold_every_invariant(nat):
    for w in nat.values():
        assert w.run_.violations == []


def test_no_protector_at_the_start_and_no_right_to_pay(nat):
    for s in nat:
        w = X.Realm(X.load(X.REGION_PACK), seed=s, weather=X.REGION_WEATHER)
        assert w.security.prots == {}
        assert not any(r.kind == "protection_due" for r in w.rights.values())


def test_protectors_arise_from_decisions(nat):
    for w in nat.values():
        led = {r["id"]: r for r in w.region.ledger}
        for r in w.region.ledger:
            if r["kind"] == "protection_offered":
                cause = led[r["causes"][0]]
                assert cause["kind"] == "decision" and cause["action"] == "organise_watch"


def test_a_claimed_due_is_a_decision_and_recognition_varies(nat):
    seen = 0
    for w in nat.values():
        for r in w.region.ledger:
            if r["kind"] == "right_claimed" and "due" in r["text"]:
                seen += 1
                assert r["causes"][0].startswith("reg:")
        for rid, v in w.exercised().items():
            if "protection_due" in rid and v["recognised_spread"] is not None:
                assert v["recognised_spread"] > 0
    assert seen >= 1


def test_without_protection_more_is_lost():
    a = X.region_summary(X.region_run(2))
    b = X.region_summary(X.region_run(2, {"no_protection": True}))
    assert b["protectors"] == 0 and b["repelled"] == 0
    assert b["oxen_stolen"] > a["oxen_stolen"]


def test_same_world_same_history():
    assert X.region_run(4).region.digest() == X.region_run(4).region.digest()


def test_different_seeds_different_histories(nat):
    hist = {w.security.report()["history"] for w in nat.values()}
    assert len(hist) == len(nat)


def test_a_fellowship_outlives_its_founder_or_ends_by_rule():
    """Kill the founder of a fellowship a year after it claims a due: the captaincy passes to someone of the
    fellowship, or the fellowship ends because no one is left to lead it; never a ghost office."""
    for s in (1, 2):
        base = X.region_summary(X.region_run(s))
        c = next((x for x in base["protections"] if x["claimed_at"] is not None), None)
        if c is None:
            continue

        def kill(ww, pid=c["founder_id"]):
            ww.persons[pid].health = 0.0
        w = X.region_run(s, hooks={c["claimed_at"] + 12: kill})
        x = next(x for x in w.security.report()["protections"] if x["id"] == c["id"])
        assert x["survived_founder"] or x["ended"] is not None
        e = w.entities[f"fellowship:{c['founder_id']}"]
        holder = e.offices["captain"].holder
        assert holder != c["founder_id"]
        return
    pytest.skip("no fellowship claimed a due in seeds 1-2")


def test_exploitative_protector_meets_decisions_not_obedience():
    w = X.region_run(2, persona=(X.key_protection(X.region_summary(X.region_run(2)))["founder_id"], X.EXPLOIT))
    st = [o.status for o in w.orders if o.right.entity and o.right.entity.startswith("fellowship:")]
    assert st and len(set(st)) > 1           # households answer demands in more than one way
