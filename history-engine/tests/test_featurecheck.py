"""The feature-integration check observes the village without changing it, and its four tests report.

Offline: an empty world feed, a few years. The full check is
`python -m history_engine.people.featurecheck` (needs build/world.json).
"""

from history_engine.people import featurecheck as fc
from history_engine.people.village import Village, load_pack

PACK = load_pack("england_1066")


def records(v):
    return [(r.unit, r.text, r.why, r.action) for r in v.records]


def test_probe_is_passive():
    plain = Village(PACK, 3, 1066, [], end="1063-12").run()
    probe = fc.Probe(cf_every=2)
    with probe.attached():
        watched = Village(PACK, 3, 1066, [], end="1063-12").run()
    assert records(plain) == records(watched)
    assert probe.decisions > 0 and sum(probe.cf_n.values()) > 0
    again = Village(PACK, 3, 1066, [], end="1063-12").run()      # functions restored afterwards
    assert records(again) == records(plain)


def test_counterfactual_traits_change_some_decisions():
    probe = fc.Probe(cf_every=1)
    with probe.attached():
        Village(PACK, 5, 1066, [], end="1064-12").run()
    traits = [k for k in probe.cf_n if k.startswith("trait:")]
    assert traits and sum(probe.cf_changed[k] for k in traits) > 0


def test_report_has_ladder_chains_and_tiers():
    run = fc.run_one(("record", 1, "1064-12", True, 3, None))
    rows = fc.judge([run], PACK, {"labour": fc.probe_labour()}, fc.static_audit(PACK))
    assert {r["test"] for r in rows} >= {"trigger", "consequence", "ladder", "chain", "persistence"}
    assert all(r["status"] in ("PASS", "WARN", "FAIL", "INFO", "SKIP") for r in rows)
    lad = [r for r in rows if r["test"] == "ladder" and r["kind"] != "tier"]
    assert lad and all(0 <= r["level"] <= 6 for r in lad)
    assert {r["tier"] for r in lad} <= {"core", "strong", "situational", "historical"}
    assert any(r["level"] >= 4 for r in lad if r["feature"].startswith("trait:"))
    assert {r["feature"] for r in rows if r["kind"] == "chain"} == {f"chain:{c['id']}" for c in fc.load_chains()}
    assert "Feature-integration check" in fc.markdown(rows, "test")
    kinds = {r["test"] for r in rows}
    assert {"capability", "scenario", "society", "interaction", "belief"} <= kinds
    feats = {r["feature"]: r for r in rows}
    assert feats["society:cohort"]["status"] == "INFO" and "picked when each run starts" in feats["society:cohort"]["measure"]
    assert "belief:truth_blind" in feats and "scenario:wrongly_accused" in feats


def test_flags_count_reads_by_phase_and_not_self_increments():
    probe = fc.Probe()
    d = fc.Watched(probe, "flag")
    d["veteran"] = d.get("veteran", 0) + 1          # a counter raising itself
    assert probe.reads[("flag:veteran", "world")] == 0 and probe.written["flag:veteran"] == 1
    with probe.phased("outcome"):
        assert d.get("veteran") == 1 and "maimed" not in d
    assert probe.reads_true[("flag:veteran", "outcome")] == 1
    assert probe.reads[("flag:maimed", "outcome")] == 1 and probe.reads_true[("flag:maimed", "outcome")] == 0
    d["sit:grief"] = 5                                # bookkeeping is not a feature
    assert d.get("sit:grief") == 5 and not any(k[0].startswith("flag:sit") for k in probe.reads)


def test_chain_needs_cause_links_not_coincidence():
    from history_engine.people.village import Record
    v = Village(PACK, 1, 1066, [], end="1060-01")
    v.records = []
    a = v.add_record(Record("", 1, "economy", "everyday", "The harvest of 1060 is poor."))
    b = v.add_record(Record("", 2, "economy", "everyday", "The household of X runs out of food.", cause=[a.id]))
    v.add_record(Record("", 3, "decision", "everyday", "X borrows.", cause=[b.id], situation="hunger", action="borrow"))
    v.add_record(Record("", 3, "decision", "everyday", "Y borrows.", cause=["roll:x"], situation="hunger", action="borrow"))
    defs = [c for c in fc.load_chains() if c["id"] == "harvest_hunger_borrow"]
    out = fc.chains(v, defs)["harvest_hunger_borrow"]
    assert out["steps"][2] == 2 and out["linked"][2] == 1 and out["complete"] == 1    # Y borrowed by chance: not linked


def test_baseline_compare_reports_level_drop():
    rows = [{"feature": "memory:x", "test": "ladder", "kind": "memory", "status": "PASS", "level": 4, "rate": 0.1,
             "freq": 1.0, "measure": "m"}]
    base = fc.snapshot(rows, "meta", {"c": 1})
    worse = [dict(rows[0], level=2, status="FAIL")]
    c = fc.compare(worse, base, {"c": 1})
    assert c["same_config"] and [k for k, *_ in c["worse"]] == ["ladder|memory:x"] and not c["better"]
    assert "Against the frozen baseline" in fc.compare_markdown(c)


def test_lives_follow_random_residents_and_families():
    v = Village(PACK, 2, 1066, [], end="1100-12").run()
    out = fc.lives(v, n=5)
    assert 0 < len(out["people"]) <= 5
    for x in out["people"]:
        assert 0 <= x["continuity"] <= 1 and x["chain"] >= 0 and len(x["trace"]) <= 14
    assert all(f["generations"] >= 3 and 0 <= f["chain_generations"] <= f["generations"] for f in out["families"])
    assert fc.lives(Village(PACK, 2, 1066, [], end="1100-12").run(), n=5)["people"] == out["people"]   # same seed, same lives


def test_versions_name_what_a_comparison_depends_on():
    ver = fc.versions()
    assert {"commit", "uncommitted", "sim_sha", "pack_sha", "check_sha"} <= set(ver)
    rows = [{"feature": "x", "test": "ladder", "kind": "memory", "status": "PASS", "level": 4, "rate": 0.1, "freq": 1.0,
             "measure": "m"}]
    base = fc.snapshot(rows, "meta", {"c": 1})
    base["versions"]["check_sha"] = "older"
    md = fc.compare_markdown(fc.compare(rows, base, {"c": 1}))
    assert "the check itself" in md and "may come from the measurement" in md


def test_quality_and_personality_rows():
    run = fc.run_one(("record", 1, "1075-12", True, 2, None))
    rows = fc.judge([run], PACK, {}, fc.static_audit(PACK))
    feats, inters = fc.load_expectations()
    q = {r["feature"] for r in rows if r["test"] == "quality"}
    assert {f"quality:{f}" for f in feats} <= q
    assert {f"interaction:{x['a']}*{x['b']}" for x in inters} <= q
    pers = {r["feature"]: r for r in rows if r["test"] == "personality"}
    assert {"personality:explained", "personality:coherence"} <= set(pers)
    for f, e in feats.items():                  # every expected situation and category exists in the pack
        sits = {s["id"] for s in PACK["situation"]} | {"category:" + s["category"] for s in PACK["situation"]}
        assert set(e.get("context", [])) <= sits, f


def test_capability_catalogue_and_scenarios():
    from history_engine.people import featurecheck as fc
    caps = fc.load_capabilities()
    ids = {c["id"] for c in caps}
    assert len({c["area"] for c in caps}) == 13
    assert len(ids) == len(caps)
    for sc in fc.load_capabilities(part="scenario"):
        assert set(sc["needs"]) <= ids, sc["id"]
    pack = {"situation": [{"id": "hunger", "actions": ["steal", "borrow"]}]}
    assert fc._offered({"any": [{"situation": "^hunger$", "action": "^steal$"}]}, pack) is True
    assert fc._offered({"any": [{"action": "^murder$"}]}, pack) is False
    assert fc._offered({"any": [{"text": "murders"}]}, pack) is None


def test_capcheck_block_changes_one_choice_only():
    from history_engine.people import capcheck as cc
    assert cc._div([(1, "a", "b")], [(1, "a", "b")]) == 0.0
    assert cc._div([(1, "a", "b")], [(1, "a", "c")]) == 1.0
    opts = [{"id": "steal"}, {"id": "borrow"}]
    seen = []
    real = cc.mind.decide
    cc.mind.decide = lambda v, a, o, c, k, *x, **y: seen.append([i["id"] for i in o]) or (o[0], [], "")
    try:
        with cc.patched(block=(".", "p1", 5, "^steal")):
            cc.mind.decide(None, None, opts, None, ("hunger", "p1", 5))
            cc.mind.decide(None, None, opts, None, ("hunger", "p2", 5))
    finally:
        cc.mind.decide = real
    assert seen == [["borrow"], ["steal", "borrow"]]
