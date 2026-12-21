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


def test_frozen_baselines_unchanged():
    """The asset fix and the first protector results (commit 8b77e93) are frozen: later mechanisms are off
    in these packs and must not change a single record."""
    import json
    from pathlib import Path
    ref = json.loads((Path(__file__).parent / "data" / "realm_baseline.json").read_text())
    for s, v in ref["hundred"].items():
        assert X.Realm(seed=int(s), weather=X.DEARTH).run().region.digest() == v["digest"], s
    for s, v in ref["region"].items():
        assert X.region_summary(X.region_run(int(s)))["digest"] == v["digest"], s


def test_resistance_off_reproduces_frozen_region_runs():
    """The resistance pack with collective action switched off and no protector style is the frozen world:
    the same people and every event the same. Only the recorded requirement lists and the wording of a
    failed requirement differ (the style gate is one more requirement)."""
    from history_engine.realm.world import load
    pack = load(X.RESIST_PACK)

    def strip(ledger):
        return [{k: v for k, v in r.items() if k not in ("requires", "variant", "could_not")} for r in ledger]
    for s in (1, 2):
        assert strip(X.region_run(s).region.ledger) == strip(X.region_run(s, {"no_collective": True}, pack).region.ledger), s


def _resist(seed, var):
    from history_engine.realm.world import load
    return X.region_run(seed, var, load(X.RESIST_PACK))


def test_collective_resistance_only_when_enabled():
    """With an exploitative protector, households form leagues only when collective action is possible; every
    league starts from someone's decision and the run keeps its invariants."""
    on, off = _resist(2, {"style": "exploitative"}), _resist(2, {"style": "exploitative", "no_collective": True})
    assert on.summary()["violations"] == 0 and off.summary()["violations"] == 0
    formed = [r for r in on.region.ledger if r["kind"] == "league_formed"]
    assert formed and not [r for r in off.region.ledger if r["kind"] == "league_formed"]
    by_id = {r["id"]: r for r in on.region.ledger}
    assert all(by_id[r["causes"][0]]["kind"] == "decision" and by_id[r["causes"][0]]["action"] == "call_meeting" for r in formed)
    rep = on.security.report()["resistance"]
    assert rep["leagues"] and all(l["outcome"] for l in rep["leagues"])


def test_styles_change_who_demands():
    vol = X.tyrant_summary(_resist(2, {"style": "voluntary"}))
    exp = X.tyrant_summary(_resist(2, {"style": "exploitative"}))
    assert vol["demands"] == 0 and vol["paid_under_demand_kg"] == 0
    assert exp["demands"] > 10 and exp["paid_under_demand_kg"] > 0


def test_ox_market_is_a_separate_switch():
    on, off = _resist(1, {"ox_market": True}), _resist(1, {})
    assert on.security.res.oxen_bought > 0 and off.security.res.oxen_bought == 0
    assert any(r["kind"] == "ox_bought" for r in on.region.ledger)


def test_successor_never_from_the_dead_captains_household():
    w = _resist(9, {"style": "reciprocal"})
    for r in w.region.ledger:
        if r["kind"] == "protection_passed":
            assert w.persons[r["actor"]].household != w.persons[r["was"]].household or r["actor"] == r["was"]


def test_collective_action_arms_run_clean_and_record_leagues():
    """Every arm keeps the invariants; each league has a dossier; the honest information model never lets an
    organiser betray their own league; a private league is never heard of."""
    from history_engine.realm.world import load
    pack = load(X.RESIST_PACK)
    seen = {}
    for name, var in X.COLLECTIVE_ARMS:
        w = X.region_run(2, {"style": "exploitative", **var}, pack)
        assert w.summary()["violations"] == 0, name
        seen[name] = w.security.res.report()["leagues"]
        for l in seen[name]:
            assert l["joined"] and l["outcome"]
            if var.get("honest_leaks") and l["informer"]:
                assert l["informer"] != l["founder"] and l["informer_was"] in ("member", "approached")
    assert all(l["informer"] is None for l in seen["B_private"])
    assert any(l["informer"] for l in seen["A_baseline"])


def test_league_dossier_compares_with_paired_run():
    from history_engine.realm.world import load
    pack = load(X.RESIST_PACK)
    hooks, off_snaps = X._wealth_tracker(120)
    off = X.region_run(2, {"style": "exploitative", "no_collective": True}, pack, hooks=hooks)
    hooks, snaps = X._wealth_tracker(120)
    w = X.region_run(2, {"style": "exploitative", "honest_leaks": True}, pack, hooks=hooks)
    ds = X.league_dossiers(w, snaps, off_snaps, off)
    assert ds and all({"declined", "approached", "member_responses", "wealth_vs_no_league_kg", "better_off"} <= set(d) for d in ds)
