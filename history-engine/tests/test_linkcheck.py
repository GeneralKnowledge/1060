"""linkcheck: the link catalogue is well formed and the verdict rule does what it says."""
from history_engine.people.featurecheck import load_capabilities
from history_engine.people.linkcheck import MIN_INSTANCES, judge_link, load_links


def test_links_name_real_scenarios_and_are_unique():
    links = load_links()
    ids = [l["id"] for l in links]
    assert len(ids) == len(set(ids))
    scen = {s["id"] for s in load_capabilities(part="scenario")}
    for l in links:
        assert l["how"] in ("decision", "block", "injure", "unflag", "forget")
        assert l["expect"] in ("less", "more", "change")
        assert set(l["scenarios"]) <= scen, l["id"]


def _rows(pairs, same=True):
    return [{"applied": True, "before_same": same, "f": f, "c": c, "cf": 3, "cc": 3} for f, c in pairs]


def test_shown_needs_enough_instances_direction_and_size():
    link = {"how": "block", "who": "actor", "expect": "less", "effect": [{}]}
    assert judge_link(link, rows=_rows([(4, 0)] * MIN_INSTANCES))["verdict"] == "shown"
    assert judge_link(link, rows=_rows([(4, 0)] * (MIN_INSTANCES - 1)))["verdict"] == "not testable"
    assert judge_link(link, rows=_rows([(4, 3)] * MIN_INSTANCES))["verdict"] != "shown"       # too small
    assert judge_link(link, rows=_rows([(0, 4)] * MIN_INSTANCES))["verdict"] != "shown"       # wrong way


def test_records_before_the_change_must_be_identical():
    link = {"how": "block", "who": "actor", "expect": "less", "effect": [{}]}
    assert judge_link(link, rows=_rows([(4, 0)] * MIN_INSTANCES, same=False))["verdict"] != "shown"


def test_decision_link_direction():
    link = {"how": "decision", "action": "^steal", "expect": "less"}
    pairs = [("hunger", "endure", "steal")] * 5 + [("hunger", "endure", "endure")] * 30
    assert judge_link(link, pairs=pairs)["verdict"] == "shown"
    pairs = [("hunger", "steal", "endure")] * 5 + [("hunger", "endure", "endure")] * 30
    assert judge_link(link, pairs=pairs)["verdict"] != "shown"
