"""Regional Society Test, stage R1: loader, resolution, the six-phase loop and its invariants.

Runs offline on a small made-up Domesday-shaped fixture (no real place data);
one smoke test uses the real records when build/evidence/dom exists.
"""

import json
import os
import re

import pytest

from history_engine.region import Run, load_region
from history_engine.region.load import find_anchor, load_config, read_places
from history_engine.region.run import PHASES, month_of, month_start

HERE = os.path.dirname(__file__)
PKG = os.path.join(HERE, "..", "history_engine", "region")


def _rec(sub, pred, data=None, loc=None, obj=""):
    return {"subject": sub, "predicate": pred, "object": obj, "data": data or {}, "location": loc}


@pytest.fixture
def evidence(tmp_path):
    ents = [
        {"id": "dom:place:1", "name": "Alpha", "county": "AAA", "modern_name": "Alpha", "urban": True},
        {"id": "dom:place:2", "name": "Alpha", "county": "BBB", "modern_name": "Alpha", "urban": False},   # namesake far away
        {"id": "dom:place:3", "name": "[Little] Beta", "county": "AAA", "modern_name": "Beta", "urban": False},
        {"id": "dom:place:4", "name": "Gamma", "county": "AAA", "modern_name": "Gamma", "urban": False},
        {"id": "dom:place:5", "name": "Delta", "county": "AAA", "modern_name": "Delta", "urban": False},
    ]
    recs = [
        _rec("dom:place:1", "located_at", loc={"lon": 0.0, "lat": 51.0}),
        _rec("dom:place:1", "households", {"total": 40, "by_class": {"burgesses": 30, "smallholders": 10}}),
        _rec("dom:place:1", "annual_value", {"value": 1200, "when": "1066"}),
        _rec("dom:place:1", "annual_value", {"value": 600, "when": "1086"}),      # damaged: pre-shock correction
        _rec("dom:place:2", "located_at", loc={"lon": 3.0, "lat": 53.0}),
        _rec("dom:place:2", "households", {"total": 5, "by_class": {"villagers": 5}}),
        _rec("dom:place:3", "located_at", loc={"lon": 0.1, "lat": 51.05}),
        _rec("dom:place:3", "households", {"total": 12, "by_class": {"villagers": 8, "slaves": 4}}),
        _rec("dom:place:4", "located_at", loc={"lon": 0.15, "lat": 51.0}),
        _rec("dom:place:4", "households", {"total": 20, "by_class": {"villagers": 12, "smallholders": 8}}),
        _rec("dom:place:5", "located_at", loc={"lon": 0.05, "lat": 50.95}),        # no figures
    ]
    d = tmp_path / "dom"
    d.mkdir()
    (d / "entities.jsonl").write_text("".join(json.dumps(e) + "\n" for e in ents))
    (d / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    return str(d / "records.jsonl"), str(d / "entities.jsonl")


CFG = {"region": {"id": "test", "start": 1065, "end": 1066, "hinterland_km": 25.0, "hinterland_per_anchor": 2,
                  "max_settlements": 10, "pre_shock_cap": 1.5, "value_before": "1066", "value_after": "1086", "default_resolution": "sampled",
                  "default_full_households": 3},
       "anchor": [{"name": "Alpha", "county": "AAA", "lon": 0.0, "lat": 51.0, "role": "town",
                   "resolution": "sampled", "full_households": 10},
                  {"name": "Delta", "county": "AAA", "lon": 0.05, "lat": 50.95, "role": "village",
                   "resolution": "full", "missing_households": [4, 6, 8], "missing_basis": "test range"}],
       "sources": ["test.toml"]}


def _region(evidence, seed=0, pick="typical"):
    recs, ents = evidence
    return load_region(json.loads(json.dumps(CFG)), recs, ents, seed=seed, pick=pick)


def test_anchor_matches_name_county_and_hint(evidence):
    places = read_places(*evidence)
    assert find_anchor({"name": "Alpha", "county": "AAA", "lon": 0.0, "lat": 51.0}, places) == "dom:place:1"
    assert find_anchor({"name": "Alpha", "lon": 3.0, "lat": 53.0}, places) == "dom:place:2"
    assert find_anchor({"name": "Beta", "lon": 0.1, "lat": 51.05}, places) == "dom:place:3"   # brackets ignored
    assert find_anchor({"name": "Alpha", "lon": 10.0, "lat": 40.0}, places) is None          # too far from the hint


def test_selection_reasons_and_missing_data(evidence):
    reg = _region(evidence)
    reasons = {m["name"]: m["reason"] for m in reg.meta.values()}
    assert reasons["Alpha"].startswith("anchor") and reasons["Delta"].startswith("anchor")
    assert any(r.startswith("hinterland of Alpha") for r in reasons.values())
    assert "Alpha" not in [m["name"] for m in reg.meta.values() if m["dom"] == "dom:place:2"]   # namesake not picked
    delta = next(m for m in reg.meta.values() if m["name"] == "Delta")
    assert delta["status"] == "inferred" and "test range" in delta["basis"][0]
    assert len(reg.economy.settlements[next(k for k, m in reg.meta.items() if m["name"] == "Delta")].households) == 6


def test_pre_shock_correction_is_capped_and_recorded(evidence):
    reg = _region(evidence)
    alpha = reg.economy.settlements["dom:place:1"]
    assert len(alpha.households) == 40 + 20                       # x1.5 cap, not x2
    rec = next(r for r in reg.ledger if r["kind"] == "pre_shock")
    assert rec["causes"][0].startswith("fact:dom:value") and rec["added"] == 20


def test_resolution_full_and_sampled(evidence):
    reg = _region(evidence)
    alpha = reg.economy.settlements["dom:place:1"]
    assert sum(1 for h in alpha.households if h.people) == 10
    for sid, m in reg.meta.items():
        s = reg.economy.settlements[sid]
        if m["resolution"] == "full":
            assert all(h.people for h in s.households if h.members)
    assert all(h.members == int(h.members) for h in reg.households())     # whole people everywhere


def test_promotion_keeps_mouths_and_is_logged(evidence):
    reg = _region(evidence)
    h = next(h for h in reg.households() if not h.people and h.members)
    mouths = h.mouths()
    ids = reg.promote(h.id, "roll:test")
    assert len(ids) == mouths == h.mouths()
    assert reg.ledger[-1]["kind"] == "promote" and reg.ledger[-1]["causes"] == ["roll:test"]
    assert reg.promote(h.id, "roll:again") == ids and reg.ledger[-1]["kind"] == "promote"
    assert sum(r["kind"] == "promote" for r in reg.ledger) == 1
    assert not reg.check()


def test_run_holds_every_invariant(evidence):
    reg = _region(evidence)
    r = Run(reg).run()
    rep = r.report()
    assert rep["violations"] == 0
    assert rep["audits"] == 24                                    # every month end of two years
    assert rep["ledger"]["harvest"] == 2


def test_replay_is_identical_and_seeds_differ(evidence):
    a = Run(_region(evidence, seed=1)).run().report()["digest"]
    b = Run(_region(evidence, seed=1)).run().report()["digest"]
    c = Run(_region(evidence, seed=2)).run().report()["digest"]
    assert a == b and a != c


def test_audit_catches_broken_invariants(evidence):
    reg = _region(evidence)
    h1, h2 = [h for h in reg.households() if h.people][:2]
    h2.people.append(h1.people[0])
    h2.members += 1
    bad = {v["invariant"] for v in reg.check()}
    assert "one_place" in bad
    reg2 = _region(evidence)
    reg2.record("orphan", ["nowhere"])
    assert {v["invariant"] for v in reg2.check()} == {"caused"}


def test_grain_moves_only_in_allowed_phases(evidence):
    def leak(run, ctx):
        next(iter(run.region.households())).store_kg += 1.0
    r = Run(_region(evidence), hooks={"activity": [leak]}).run(1065, 1065)
    assert r.violations and r.violations[0]["invariant"] == "conservation" and r.violations[0]["phase"] == "activity"
    ok = Run(_region(evidence), hooks={"decisions": [leak]}).run(1065, 1065)
    assert not [v for v in ok.violations if v["invariant"] == "conservation"]


def test_phases_run_in_spec_order(evidence):
    seen = []
    hooks = {p: [lambda run, ctx, p=p: seen.append(p)] for p in PHASES}
    Run(_region(evidence), hooks=hooks).run(1065, 1065)
    assert seen[:6] == ["world", "news", "activity", "resources", "decisions", "records"]
    assert len(seen) == 6 * 53


def test_events_release_by_month_and_do_not_change_the_chronicle(evidence):
    chron = [{"id": "e1", "year": 1066, "kind": "succession", "status": "recorded", "text": "x", "month": 10},
             {"id": "e2", "year": 1065, "kind": "death", "status": "recorded", "text": "y"}]
    before = json.dumps(chron, sort_keys=True)
    r = Run(_region(evidence), chronicle=chron).run()
    assert json.dumps(chron, sort_keys=True) == before                   # switch-off: the region changes nothing upstream
    rel = [(e["id"], d) for _, e, d in r.released]
    assert rel == [("e2", 0), ("e1", 365 + month_start(1066, 10))]


def test_calendar():
    assert month_start(1064, 3) == 60 and month_start(1065, 3) == 59
    assert month_of(1065, 271) == 9 and month_of(1065, 273) == 10


def test_core_names_no_place_or_period():
    """Genericity (spec T12): every place, person and date lives in region/data, none in the code."""
    names = set()
    for f in os.listdir(os.path.join(PKG, "data")):
        cfg = load_config(os.path.join(PKG, "data", f))
        names |= {a["name"] for a in cfg["anchor"]}
    names |= {"Hastings", "Harold", "William", "Norman", "1066", "1065", "1067", "England", "Kent", "Sussex"}
    for f in os.listdir(PKG):
        if f.endswith(".py"):
            with open(os.path.join(PKG, f)) as fh:
                src = fh.read()
            code = re.sub(r'""".*?"""', "", src, flags=re.DOTALL)
            code = "\n".join(line.split("#")[0] for line in code.splitlines())
            for cfg_name in os.listdir(os.path.join(PKG, "data")):          # naming a config file is allowed
                code = code.replace(cfg_name[:-5], "")
            for n in names:
                assert n not in code, f"{n} appears in region/{f}"


@pytest.mark.skipif(not os.path.exists("build/evidence/dom/records.jsonl"), reason="needs the Domesday evidence records")
def test_real_region_southern_cluster():
    reg = load_region("hastings_1065")
    rep = Run(reg).run().report()
    assert rep["violations"] == 0
    assert 3000 <= rep["totals"]["simulated_people"] <= 6000              # the spec's population budget
    assert {"London", "Canterbury", "Dover", "Ashford", "Pevensey", "Hastings"} <= {s["name"] for s in rep["settlements"]}
