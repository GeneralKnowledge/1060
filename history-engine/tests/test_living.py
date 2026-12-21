"""The living region (step 4 of the visual prototype): honest whereabouts, decisions by all eligible adults,
buildings that change only through records."""

from collections import Counter

import history_engine.realm.experiments as X
from history_engine.realm.world import HOUSEHOLD_REQUESTS, load

PACK = load(X.LIVING_PACK)


def _run(seed=1, var=None):
    return X.region_run(seed, var or {}, PACK)


def test_living_runs_clean_and_frozen_packs_untouched():
    w = _run(1)
    assert w.summary()["violations"] == 0
    assert X.region_run(1).liv is None and X.region_run(1, {}, load(X.RESIST_PACK)).liv is None


def test_weekly_whereabouts_are_recorded_never_invented():
    w = _run(1)
    by_id = {r["id"]: r for r in w.region.ledger}
    weeks = len(w.liv.weeks)
    assert weeks >= 52 * 10
    for k in range(0, weeks, 37):
        y, wk, _, _ = w.liv.weeks[k]
        for pid in sorted(w.liv.seen):
            v = w.liv.whereabouts(pid, k)
            if v["place"] is None:
                continue
            assert v["basis"] == "residence recorded by the simulation"
            assert v["within_week"].startswith("position, route and hour not simulated")
            if v["activity"] != "not simulated this week":
                for e in v["activity"]:
                    r = by_id[e["record"]]
                    assert (r["year"], r["week"]) == (y, wk)


def test_everyone_represented_has_a_place_every_week():
    w = _run(2)
    ex = w.liv.export()
    for pid, p in ex["people"].items():
        assert p["residence"], pid
        if p["gone"]:
            assert p["gone"]["week"] >= p["residence"][0]["from_week"]


def test_fortification_only_through_decision_labour_and_record():
    w = _run(1)
    by_id = {r["id"]: r for r in w.region.ledger}
    forts = [b for b in w.liv.buildings.values() if b["fortified"]]
    assert forts
    for b in forts:
        kinds = [by_id[h]["kind"] for h in b["history"]]
        assert "fortification_begun" in kinds and "seat_fortified" in kinds
        begun = by_id[b["history"][kinds.index("fortification_begun")]]
        d = by_id[begun["causes"][0]]
        assert d["kind"] == "decision" and d["action"] == "fortify_seat"
        works = [r for r in w.region.ledger if r["kind"] == "works_on_hall" and r["building"] == b["id"]]
        done = by_id[b["history"][kinds.index("seat_fortified")]]
        assert len(works) == done["labour"] >= PACK["living"]["labour_needed"]
        assert all(by_id[r["causes"][0]]["kind"] == "order" for r in works)
    assert not any(b["fortified"] for b in _run(1, {"no_fortify": True}).liv.buildings.values())


def test_a_wall_holds_nothing_without_people():
    w = _run(1)
    b = next(b for b in w.liv.buildings.values() if b["kind"] == "hall")
    hid = b["household"]
    for p in w.members(hid):
        p.health = 0.0                      # nobody able: the hall cannot be held
    w.followers = lambda p: []
    assert w.liv.defenders(b) == []


def test_dependants_decide_and_relief_is_asked_once_per_household():
    w, h = _run(1), _run(1, {"heads_only": True})
    assert w.stats.get("left_alone", 0) >= 1 and h.stats.get("left_alone", 0) == 0
    asks = Counter((w.persons[r["actor"]].household, r["unit"]) for r in w.region.ledger
                   if r["kind"] == "decision" and r.get("action") in HOUSEHOLD_REQUESTS)
    assert asks and max(asks.values()) == 1
    cov, cov_h = w.liv.decision_coverage(), h.liv.decision_coverage()
    assert cov["other adult"]["share"] > cov_h["other adult"]["share"]
