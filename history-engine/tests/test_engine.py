"""Replay and branching on a small made-up world (no downloads needed)."""

from history_engine.anchors import build_anchors
from history_engine.engine import Intervention, compare, run


def seg(a, b, area=100):
    return {"from": a, "to": b, "area": area}


def world():
    return {
        "window": [1000, 1099],
        "polities": {
            "alba": {"name": "Alba", "spans": [[seg(1000, 1029), seg(1030, 1059, 150)]],
                     "reigns": [
                         {"person": "Q1", "name": "Ann", "from": 1000, "to": 1020},
                         {"person": "Q2", "name": "Bea", "from": 1020, "to": 1020},
                         {"person": "Q3", "name": "Cat", "from": 1020, "to": 1059},
                     ]},
            "brega": {"name": "Brega", "spans": [[seg(1060, 1099)]],
                      "reigns": [{"person": "Q4", "name": "Dan", "from": 1060, "to": 1080}]},
            "cora": {"name": "Cora", "spans": [[seg(1000, 1099)]],
                     "reigns": [{"person": "Q5", "name": "Eve", "from": 1010, "to": 1050},
                                {"person": "Q6", "name": "Fay", "from": 1040, "to": 1070}]},
        },
        "relations": [{"name": "Union of Alba and Cora", "kind": "personal_union",
                       "components": ["alba", "cora"], "from": 1040, "to": 1090, "source": "test"}],
        "links": [{"kind": "succession", "from_polity": "alba", "to_polity": "brega",
                   "since": 1060, "until": None, "source": "test"}],
    }


def test_untouched_replay_fires_every_anchor():
    w = world()
    anchors, _ = build_anchors(w)
    r = run(anchors, w)
    assert r.released == {}
    assert r.fired == {a.id for a in anchors}
    assert all(e["status"] == "recorded" for e in r.chronicle)
    assert set(r.alive) == {"brega", "cora"}


def test_replay_is_deterministic():
    w = world()
    anchors, _ = build_anchors(w)
    assert run(anchors, w).chronicle == run(anchors, w).chronicle


def test_same_year_reigns_follow_their_requirements():
    w = world()
    anchors, _ = build_anchors(w)
    ids = [e["id"] for e in run(anchors, w).chronicle]
    assert ids.index("alba:reign:Q2:1020:start") < ids.index("alba:reign:Q2:1020:end")
    assert ids.index("alba:reign:Q2:1020:end") < ids.index("alba:reign:Q3:1020:start")


def test_overlapping_reigns_do_not_wait_for_each_other():
    w = world()
    anchors, _ = build_anchors(w)
    fay = next(a for a in anchors if a.id == "cora:reign:Q6:1040:start")
    assert "cora:reign:Q5:1010:end" not in fay.requires


def test_relation_ends_when_a_member_ends():
    w = world()
    anchors, _ = build_anchors(w)
    end = next(a for a in anchors if a.kind == "relation_end")
    assert end.year == 1060


def test_ending_a_polity_releases_only_what_depends_on_it():
    w = world()
    anchors, _ = build_anchors(w)
    base = run(anchors, w)
    alt = run(anchors, w, [Intervention("1", 1030, "end_polity", "alba")])
    diff = compare(base, alt)
    assert diff["first_divergence"] == 1030
    assert diff["untraced_releases"] == []
    assert alt.released
    for aid in alt.released:
        assert alt.trace(aid)[-1] == "iv:1"
    # the successor never appears, the union never forms, Cora is untouched
    assert "brega" not in alt.alive and "brega:start:1060" in alt.released
    assert any(a.startswith("rel:") for a in alt.released)
    cora = [e for e in base.chronicle if e["subject"] == "cora"]
    assert cora == [e for e in alt.chronicle if e["subject"] == "cora"]
    # nothing before the change differs
    assert [e for e in base.chronicle if e["year"] < 1030] == [e for e in alt.chronicle if e["year"] < 1030]


def test_ending_a_reign_early_keeps_the_polity():
    w = world()
    anchors, _ = build_anchors(w)
    alt = run(anchors, w, [Intervention("1", 1030, "end_reign", "alba:reign:Q3:1020:start")])
    assert alt.never_applied == []
    assert alt.released == {"alba:reign:Q3:1020:end": ("ended_early", "iv:1")}
    assert any(e["status"] == "alternative" and e["year"] == 1030 for e in alt.chronicle)
    assert "brega" in alt.alive


def test_blocking_an_anchor():
    w = world()
    anchors, _ = build_anchors(w)
    alt = run(anchors, w, [Intervention("1", 1060, "block", "brega:start:1060")])
    assert set(alt.released) == {"brega:start:1060", "brega:reign:Q4:1060:start", "brega:reign:Q4:1060:end"}
    assert all(alt.trace(a)[-1] == "iv:1" for a in alt.released)


def test_intervention_that_cannot_apply_is_reported():
    w = world()
    anchors, _ = build_anchors(w)
    alt = run(anchors, w, [Intervention("1", 1050, "block", "nowhere:start:1")])
    assert alt.never_applied == ["1"] and alt.released == {}
