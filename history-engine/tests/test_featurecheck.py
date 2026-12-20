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


def test_report_has_all_four_tests():
    run = fc.run_one(("record", 1, "1062-12", True, 3, None))
    rows = fc.judge([run], PACK, {"labour": fc.probe_labour()}, fc.static_audit(PACK))
    assert {r["test"] for r in rows} >= {"trigger", "decision", "consequence", "persistence"}
    assert all(r["status"] in ("PASS", "WARN", "FAIL", "INFO", "SKIP") for r in rows)
    assert "Feature-integration check" in fc.markdown(rows, "test")
