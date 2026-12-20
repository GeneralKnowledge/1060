"""The simulation that takes over released realms."""

import json
import pathlib

import pytest

from history_engine.anchors import apply_overlay, build_anchors
from history_engine.engine import Intervention, compare, run
from history_engine.sim import Succession
from test_engine import world

ROOT = pathlib.Path(__file__).resolve().parents[1]


def people():
    def p(name, birth, death, father=None, sex="m"):
        return {"name": name, "birth": birth, "death": death, "sex": sex, "father": father, "mother": None, "spouses": []}
    return {"Q1": p("Ann", 960, 1020), "Q2": p("Bea", 985, 1020, "Q1"), "Q3": p("Cat", 990, 1059, "Q1"),
            "Q7": p("Dov", 1015, 1080, "Q3"), "Q8": p("Eli", 1045, 1095, "Q7"), "Q9": p("Fen", 1018, 1070, "Q3", "f"),
            "Q5": p("Eve", 980, 1050), "Q6": p("Fay", 1000, 1070, "Q1")}


PRESS = [{"id": "p", "kind": "claim_interest", "person": "Q6", "polity": "alba", "base": "cora", "strength": 0.9,
          "from": 1000, "to": 1099}]


def sim(seed=0):
    return Succession(people(), PRESS, ["alba"], seed)


def test_untouched_world_generates_nothing():
    w = world()
    anchors, _ = build_anchors(w)
    res = run(anchors, w, sim=sim())
    assert res.released == {} and all(e["status"] == "recorded" for e in res.chronicle)


def test_vacancy_is_filled_and_explained():
    w = world()
    anchors, _ = build_anchors(w)
    s = sim()
    res = run(anchors, w, [Intervention("1", 1030, "kill_person", "Q3")], sim=s)
    gen = [e for e in res.chronicle if e["status"] == "generated"]
    kinds = [e["kind"] for e in gen]
    assert "claim" in kinds and "reign_start" in kinds
    first = next(e for e in gen if e["kind"] == "reign_start")
    assert first["year"] == 1030 and "alba" in first["entities"]
    assert "Fen" not in first["text"]                       # the period rule excludes daughters
    assert all(res.trace(e["id"])[-1] == "iv:1" for e in gen)
    assert compare(run(anchors, w), res)["untraced_releases"] == []
    assert s.problems == [] and s.vacant_years == {}
    assert all(e["evidence"]["status"] == "generated" for e in gen)
    # the standing foreign claim leads to a war, whoever wins it
    assert "war_start" in kinds and "battle" in kinds


def test_same_seed_same_history_and_seeds_differ():
    w = world()
    anchors, _ = build_anchors(w)
    iv = [Intervention("1", 1030, "kill_person", "Q3")]
    a = run(anchors, w, iv, sim=sim(3)).chronicle
    assert a == run(anchors, w, iv, sim=sim(3)).chronicle
    texts = {json.dumps([e["text"] for e in run(anchors, w, iv, sim=sim(k)).chronicle if e["status"] == "generated"])
             for k in range(12)}
    assert len(texts) > 1


def test_recorded_reigns_of_a_freed_realm_are_superseded_not_replayed():
    w = world()
    anchors, _ = build_anchors(w)
    res = run(anchors, w, [Intervention("1", 1005, "kill_person", "Q1")], sim=sim())
    assert res.released["alba:reign:Q3:1020:start"][0] == "superseded"
    assert res.trace("alba:reign:Q3:1020:start")[-1] == "iv:1"


@pytest.mark.skipif(not (ROOT / "build" / "world.json").exists(), reason="no build/world.json")
def test_england_runs_itself_after_1060_and_stays_coherent():
    w = json.loads((ROOT / "build" / "world.json").read_text())
    ov = json.loads((ROOT / "history_engine" / "chains" / "england_1066.json").read_text())
    ppl = json.loads((ROOT / "history_engine" / "chains" / "england_1066_people.json").read_text())
    w["people"] = {k: v["name"] for k, v in ppl.items()}
    anchors = apply_overlay(build_anchors(w)[0], ov)
    scope = ["kingdom_of_england", "duchy_of_normandy", "old_kingdom_of_norway"]
    quiet = run(anchors, w, sim=Succession(dict(ppl), ov["pressures"], scope, 0))
    assert quiet.released == {} and not any(e["status"] == "generated" for e in quiet.chronicle)
    base = run(anchors, w, until=1100)
    for seed in range(15):
        s = Succession(dict(ppl), ov["pressures"], scope, seed)
        res = run(anchors, w, [Intervention("1", 1060, "kill_person", "Q130005")], sim=s, until=1100)
        gen = [e for e in res.chronicle if e["status"] == "generated"]
        assert s.problems == [] and s.vacant_years == {}
        assert compare(base, res)["untraced_releases"] == []
        assert all(res.trace(e["id"])[-1] == "iv:1" for e in gen)
        assert any(e["kind"] == "reign_start" and e["year"] == 1060 for e in gen)
        assert res.rulers.get("kingdom_of_england")           # someone rules England in 1100


def test_armies_come_from_population_and_estimates_are_labelled():
    w = world()
    for k, c in (("alba", [0, 50]), ("cora", [2, 50])):
        w["polities"][k]["centroid"] = c
    anchors, _ = build_anchors(w)
    s = sim()
    res = run(anchors, w, [Intervention("1", 1030, "kill_person", "Q3")], sim=s)
    assert s.population("cora", 1030) == (res.alive["cora"] * 10, "generated")   # no estimate: area times a flat density
    assert s.population("kingdom_of_england", 1050) == (1700000, "inferred")
    assert s.armies and all(a["attacker_men"] > 0 and a["defender_men"] > 0 for a in s.armies)
    battles = [e for e in res.chronicle if e["kind"] == "battle"]
    assert battles and "attacker_men" in battles[0]["changes"][0]
    assert all(res.trace(e["id"])[-1] == "iv:1" for e in res.chronicle if e["kind"] == "peace")


def test_a_second_invasion_meets_a_smaller_army():
    press = PRESS + [{"id": "p2", "kind": "claim_interest", "person": "Q5", "polity": "alba", "base": "brega",
                      "strength": 0.9, "from": 1000, "to": 1099}]
    for seed in range(40):
        w = world()
        anchors, _ = build_anchors(w)
        s = Succession(people(), press, ["alba"], seed)
        run(anchors, w, [Intervention("1", 1030, "kill_person", "Q3")], sim=s)
        for a, b in zip(s.armies, s.armies[1:]):
            if a["year"] == b["year"] and a["defender"] == b["defender"]:
                assert b["defender_men"] < a["defender_men"] and b["defender_already_fought"] == 1


def test_version_0_strength_is_still_selectable():
    w = world()
    anchors, _ = build_anchors(w)
    s = Succession(people(), PRESS, ["alba"], 1, {"strength": "area"})
    res = run(anchors, w, [Intervention("1", 1030, "kill_person", "Q3")], sim=s)
    assert s.armies == [] and any(e["kind"] == "battle" for e in res.chronicle)


def test_news_of_a_distant_event_reaches_a_listener_with_a_delay_and_its_cause():
    from history_engine import news
    w = world()
    for i, pid in enumerate(sorted(w["polities"])):
        w["polities"][pid]["centroid"] = [float(3 * i), 50.0]
    anchors, _ = build_anchors(w)
    res = run(anchors, w, [Intervention("1", 1030, "kill_person", "Q3")], sim=sim())
    far = next(p for p in sorted(w["polities"]) if p != "alba")
    heard = news.reaching(res.chronicle, w, far)
    from_alba = [n for n in heard if n["from"] == "alba"]
    assert from_alba and all(n["days"] > 0 and not n["local"] for n in from_alba)
    assert all(res.trace(n["event"])[-1] == "iv:1" for n in heard if n["status"] == "generated")
    assert [n["year"] for n in heard] == sorted(n["year"] for n in heard)
    assert news.reaching(run(anchors, w).chronicle, w, far) == []


def test_travel_follows_routes_when_a_graph_exists_and_says_which_it_used():
    from history_engine.travel import Travel
    w = {"polities": {"a": {"centroid": [0.0, 50.0]}, "b": {"centroid": [2.0, 50.0]}}}
    straight = Travel(None, w).journey("a", "b")
    assert straight["basis"] == "straight_line" and 140 < straight["km"] < 146 and straight["days"] == 3
    graph = {"nodes": {"A": {"lon": 0.0, "lat": 50.0, "polity": "a"}, "P": {"lon": 1.0, "lat": 49.0},
                       "B": {"lon": 2.0, "lat": 50.0, "polity": "b"}},
             "edges": [{"from": "A", "to": "P", "mode": "road", "days": 4, "source": "x"},
                       {"origin": "P", "destination": "B", "mode": "sea", "travel_days": 1, "months": [4, 5, 6, 7, 8, 9]},
                       {"from": "A", "to": "B", "mode": "road", "km": 600, "open": True}]}
    t = Travel(graph, w)
    summer = t.journey("a", "b", month=6)
    assert summer["basis"] == "routes" and summer["days"] == 5 and summer["modes"] == ["road", "sea"]
    assert summer["legs"][0]["source"] == "x"                      # evidence fields ride along
    winter = t.journey("a", "b", month=1)
    assert winter["days"] == 12 and winter["modes"] == ["road"]    # the sea leg is closed
    assert t.journey("a", "b", "army", month=6)["days"] > summer["days"]
    graph["edges"][2]["open"] = False                              # the road is cut
    assert Travel(graph, w).journey("a", "b", month=1)["basis"] == "no_route"


def test_a_router_object_is_asked_directly():
    from history_engine.travel import Travel

    class Router:
        def travel(self, a, b, traveller, year, month, closed=(), **kw):
            return None if "bridge" in closed else {"days": 6.2 if traveller == "army" else 2.4, "km": 180.0,
                                                    "modes": ["road", "ferry"], "path": ["e1", "e2"], "days_low": 2, "days_high": 3}
    w = {"polities": {"a": {"centroid": [0.0, 50.0]}, "b": {"centroid": [2.0, 50.0]}}}
    j = Travel(Router(), w).journey("a", "b", "messenger", month=6, year=1066)
    assert j["basis"] == "routes" and j["days"] == 3 and j["legs"] == ["e1", "e2"] and j["days_high"] == 3
    assert Travel(Router(), w).journey("a", "b", "army", year=1066)["days"] == 7
    assert Travel(Router(), w, closed={"bridge"}).journey("a", "b")["basis"] == "no_route"


def test_an_invasion_lands_at_the_nearest_reachable_coast_not_the_seat():
    from history_engine.travel import Travel

    class Router:
        nodes = {"seat_a": {}, "seat_b": {}, "north_beach": {}, "south_beach": {}}
        days = {"seat_b": 30.0, "north_beach": 12.0, "south_beach": 20.0}

        def node_for_polity(self, pid, centroid=None):
            return "seat_" + pid

        def landings(self, polity, year):
            return ["south_beach", "north_beach"] if polity == "b" and year == 1066 else []

        def travel(self, a, b, traveller, year, month, closed=(), **kw):
            if traveller != "army_by_sea" or b in closed:
                return None
            return {"days": self.days[b], "km": self.days[b] * 40, "modes": ["sea"], "path": [f"sea:{a}:{b}"]}
    w = {"polities": {"a": {"centroid": [0.0, 60.0]}, "b": {"centroid": [0.0, 50.0]}}}
    j = Travel(Router(), w).invasion("a", "b", year=1066)
    assert j["landing"] == "north_beach" and j["days"] == 12 and j["traveller"] == "army_by_sea"
    assert Travel(Router(), w, closed={"north_beach"}).invasion("a", "b", year=1066)["landing"] == "south_beach"
    assert "landing" not in Travel(Router(), w).invasion("a", "b", year=1200)       # no landings known: go to the seat


def test_implausible_claimants_are_left_out():
    w = world()
    anchors, _ = build_anchors(w)
    pp = people()
    p = lambda name, birth, death, father=None, mother=None, sex="m": {"name": name, "birth": birth, "death": death, "sex": sex,
                                                                      "father": father, "mother": mother, "spouses": []}
    pp["QC"] = p("Century", 900, 1000, "Q1")             # dates known only to the century
    pp["QK"] = p("Kid", None, 1101, "Q8")                # no birth date; father born 1045
    pp["QD"] = p("Dot", 1016, 1060, "Q3", sex="f")       # a daughter of Cat
    pp["QG"] = p("Gus", 1036, 1090, None, "QD")          # her son: kin through a woman
    s = Succession(pp, PRESS, ["alba"], 0)
    run(anchors, w, [Intervention("1", 1058, "kill_person", "Q3")], sim=s)
    assert s.death_year("QC") == 980 and not s.exists("QC", 990)
    assert s.birth_year("QK") == 1065 and not s.exists("QK", 1050) and s.exists("QK", 1080)
    assert s.kinship("Q3", "QG") == (2, True) and s.kinship("Q3", "Q8") == (2, False)
    assert s.legitimacy("Q3", "QG") == s.legitimacy("Q3", "Q8") * s.p["through_women"]
