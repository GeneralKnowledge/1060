"""The battle engine: data-driven units, counters, terrain, commanders, dice."""

import copy
import json
import pathlib
import random

import pytest

from history_engine import military as M
from history_engine.anchors import build_anchors
from history_engine.engine import Intervention, run
from history_engine.sim import Succession
from test_engine import world
from test_sim import PRESS, people

ROOT = pathlib.Path(__file__).resolve().parents[1]
PACK = M.load_pack("nw_europe_1000_1100")


def share(make, n=200):
    """Attacker's share of wins over n seeded battles."""
    wins = 0
    for s in range(n):
        a, d, ter = make()
        wins += M.fight(PACK, a, d, ter, random.Random(s))["winner"] == "attacker"
    return wins / n


def army(men=4000, skill=0.5, supply=1.0, culture="default"):
    return M.raise_army(PACK, "x", men, culture, {"skill": skill, "boldness": 0.5}, supply)


def test_the_core_names_no_unit_culture_or_tactic():
    src = (ROOT / "history_engine" / "military.py").read_text().lower()
    for word in list(PACK["units"]) + list(PACK["cultures"]) + list(PACK["tactics"]) + ["hill", "marsh", "woodland"]:
        if word not in ("default", "advance"):
            assert word not in src, word


def test_a_pack_for_another_period_needs_no_code():
    pack = {"id": "toy", "rules": dict(PACK["rules"]),
            "units": {"hoplite": {"attack": 1.0, "toughness": 1.2, "morale": 0.7, "width": 1.0, "exposure": 1.0, "ranged": False, "pursuit": 0.3, "tags": ["foot"]},
                      "peltast": {"attack": 0.8, "toughness": 0.7, "morale": 0.5, "width": 1.0, "exposure": 0.5, "ranged": True, "pursuit": 1.0, "tags": ["light"]}},
            "counters": {"hoplite": {"hoplite": 1.0, "peltast": 0.8}, "peltast": {"hoplite": 1.3, "peltast": 1.0}},
            "tactics": {"phalanx": {"name": "phalanx", "needs": {"foot": 0.5}, "stance": 0.0, "damage_taken": 0.9, "versus": {}},
                        "harass": {"name": "harassment", "needs": {"light": 0.3}, "stance": 0.0, "damage_taken": 1.0, "versus": {"phalanx": 1.2}}},
            "terrains": {"plain": {"name": "a plain", "frontage": 1000, "cover": 1.0, "attacker": {}, "both": {}}},
            "regions": {"default": {"plain": 1.0}},
            "cultures": {"default": {"composition": {"hoplite": 0.8, "peltast": 0.2}}}, "polities": {}}
    assert M.check_pack(pack) == []
    res = M.fight(pack, M.raise_army(pack, "a", 3000, "default"), M.raise_army(pack, "b", 2000, "default"), "plain", random.Random(1))
    assert res["rounds"] and res["winner"] in ("attacker", "defender", None)


def test_an_incomplete_pack_is_refused():
    bad = copy.deepcopy(PACK)
    del bad["counters"]["archers"]["heavy_cavalry"]
    assert M.check_pack(bad)


def test_same_dice_same_battle():
    a = M.fight(PACK, army(), army(), "open", random.Random(5))
    b = M.fight(PACK, army(), army(), "open", random.Random(5))
    assert a == b


def test_every_round_records_the_five_factors():
    res = M.fight(PACK, army(skill=0.8, supply=0.9), army(), "hill", random.Random(2))
    r = res["rounds"][0]["attacker"]
    assert {"tactic", "dice", "B", "R", "T", "C", "S", "D", "lost", "morale"} <= set(r)
    assert r["D"] == pytest.approx(r["B"] * r["R"] * r["T"] * r["C"] * r["S"], rel=0.02)
    assert 2 <= r["dice"] <= 12 and r["C"] > 1 and r["S"] == 0.9


def test_luck_decides_even_fights_but_not_lopsided_ones():
    even = share(lambda: (army(), army(), "open"))
    edge = share(lambda: (army(4800), army(), "open"))
    double = share(lambda: (army(8000), army(), "open"))
    assert 0.4 < even < 0.6
    assert even < edge < double and 0.6 < edge < 0.95 and double > 0.97


def test_a_better_commander_wins_more_but_not_always():
    low = share(lambda: (army(skill=0.2), army(), "open"))
    high = share(lambda: (army(skill=0.8), army(), "open"))
    assert low < 0.4 < 0.6 < high < 0.95 and low > 0.05


def test_hungry_armies_fight_worse():
    assert share(lambda: (army(supply=0.8), army(), "open")) < share(lambda: (army(), army(), "open")) - 0.15


def mixed(extra):
    units = {"levy_infantry": 2800.0}
    units[extra] = units.get(extra, 0) + 1200.0
    return M.Army(extra, units)


def test_counter_relationships_show_in_mixed_armies():
    v = lambda a, d, ter="open": share(lambda: (mixed(a), mixed(d), ter))
    assert v("heavy_infantry", "heavy_cavalry") > 0.7 > 0.3 > v("heavy_cavalry", "heavy_infantry")
    assert v("heavy_cavalry", "archers") > v("archers", "heavy_cavalry")
    # archers pay off where the ground is narrow and they can shoot over the line
    assert v("archers", "heavy_infantry", "marsh") > 0.7
    assert v("heavy_cavalry", "levy_infantry", "open") > v("heavy_cavalry", "levy_infantry", "marsh") + 0.3


def test_the_defender_takes_ground_that_suits_it():
    foot = M.Army("d", {"levy_infantry": 3000.0}, {"skill": 1.0, "boldness": 0.5})
    horse = M.Army("a", {"heavy_cavalry": 3000.0})
    picks = [M.choose_terrain(PACK, "default", foot, horse, random.Random(s)) for s in range(100)]
    assert picks.count("open") < 15


def test_tactics_follow_troops_and_skill():
    foot = M.Army("d", {"levy_infantry": 3000.0})
    assert "charge" not in M.available_tactics(PACK, foot) and "skirmish" not in M.available_tactics(PACK, foot)
    dull = M.Army("a", {"heavy_cavalry": 3000.0}, {"skill": 0.3, "boldness": 0.5})
    assert "feigned_retreat" not in M.available_tactics(PACK, dull)


def units_sim(seed=0):
    return Succession(people(), PRESS, ["alba"], seed, {"strength": "units"})


def test_untouched_world_with_the_battle_engine_generates_nothing():
    w = world()
    anchors, _ = build_anchors(w)
    res = run(anchors, w, sim=units_sim())
    assert res.released == {} and all(e["status"] == "recorded" for e in res.chronicle)


def test_generated_battles_explain_themselves():
    w = world()
    anchors, _ = build_anchors(w)
    s = units_sim(1)
    res = run(anchors, w, [Intervention("1", 1030, "kill_person", "Q3")], sim=s)
    battles = [e for e in res.chronicle if e["status"] == "generated" and e["kind"] == "battle"]
    assert battles and s.problems == []
    b = battles[0]
    rec = b["changes"][0]["battle"]
    assert rec["terrain"] in PACK["terrains"] and rec["rounds"] and "commanders" in b["changes"][0]
    assert b["evidence"]["derived_from"]["model"] == "succession-v2"
    assert res.trace(b["id"])[-1] == "iv:1"
    again = run(anchors, w, [Intervention("1", 1030, "kill_person", "Q3")], sim=units_sim(1))
    assert json.dumps(res.chronicle, sort_keys=True) == json.dumps(again.chronicle, sort_keys=True)


# -- geography: the land decides what ground there is -------------------------

from history_engine.geography import Geography
from history_engine.travel import Travel

GEO = Geography.load()


def one_biome(biome, relief="flat", river=None):
    data = json.loads(json.dumps(GEO.data))
    data["places"] = {"field": {"name": "the field", "lon": 0.0, "lat": 50.0, "relief": {relief: 1.0}, "river": river,
                                "coastal": True, "biomes": {biome: 1.0}, "basis": "test"}}
    return Geography(data)


def test_every_kind_of_land_makes_exactly_one_tactical_terrain():
    assert M.uncovered_sites(PACK, GEO.vocabulary) == []
    site = lambda **k: {"cover": "open", "wet": "dry", "relief": "flat", "water": "none", **k}
    assert M.terrain_for(PACK, site()) == "open"
    assert M.terrain_for(PACK, site(relief="steep")) == "hill"
    assert M.terrain_for(PACK, site(cover="dense", relief="steep")) == "woodland"
    assert M.terrain_for(PACK, site(wet="wet")) == "marsh"
    assert M.terrain_for(PACK, site(wet="wet", water="river")) == "river_crossing"


def test_geography_knows_no_tactics_and_real_places_differ():
    src = (ROOT / "history_engine" / "geography.py").read_text()
    assert "military" not in src.split('"""')[2] and "frontage" not in src
    ground = lambda place: {t: round(sum(s["share"] for s in GEO.sites(place) if M.terrain_for(PACK, s) == t), 2)
                            for t in PACK["terrains"]}
    assert abs(sum(s["share"] for s in GEO.sites("york")) - 1) < 1e-9
    assert ground("pevensey")["marsh"] > 0.4 > ground("caen")["marsh"]
    assert ground("hastings")["woodland"] > 0.5 and ground("york")["river_crossing"] > 0 == ground("pevensey")["river_crossing"]
    assert GEO.evidence("york")["status"] == "inferred" and GEO.near((-1.0, 53.9)) == "york" and GEO.near((20.0, 40.0)) is None


def test_the_same_army_fights_differently_in_forest_marsh_and_open_ground():
    def wins(biome):
        geo = one_biome(biome)
        n = 0
        for s in range(200):
            rng = random.Random(s)
            att = M.raise_army(PACK, "a", 4000, "norman")
            dfd = M.raise_army(PACK, "d", 4000, "norse")
            terrain, site = M.choose_site(PACK, geo.sites("field"), dfd, att, rng)
            assert site["biome"] == biome
            n += M.fight(PACK, att, dfd, terrain, rng)["winner"] == "attacker"
        return n / 200
    open_, wood, marsh = wins("farmland"), wins("woodland"), wins("marsh")
    assert open_ > wood + 0.1 and open_ > marsh + 0.1


class Shore:
    """A stand-in route graph: one landing place in Alba, three weeks from Cora."""
    nodes = {"beach": {"lon": 0.0, "lat": 50.0}, "seat": {"lon": 5.0, "lat": 55.0}}

    def node_for_polity(self, pid, centroid=None):
        return "seat"

    def landings(self, polity, year):
        return ["beach"]

    def travel(self, a, b, traveller, year, month, closed=(), **kw):
        return {"days": 20.0, "km": 400.0, "modes": ["sea"], "path": ["sea:seat:beach"]}


def test_the_land_at_the_landing_place_changes_the_battle_and_who_rules(tmp_path):
    pack = copy.deepcopy(PACK)
    pack["cultures"]["riders"] = {"composition": {"heavy_cavalry": 0.5, "levy_infantry": 0.5}}
    pack["polities"] = {"cora": "riders", "alba": "norse"}
    path = tmp_path / "pack.json"
    path.write_text(json.dumps(pack))
    w = world()
    anchors, _ = build_anchors(w)

    def outcome(biome):
        conquered, grounds = 0, set()
        for seed in range(60):
            s = Succession(people(), PRESS, ["alba"], seed, {"strength": "units", "pack": str(path)},
                           travel=Travel(Shore(), w), geography=one_biome(biome))
            s.population = lambda pid, year: (600000, "generated")      # realistic army sizes for the toy world
            res = run(anchors, w, [Intervention("1", 1030, "kill_person", "Q3")], sim=s)
            assert s.problems == []
            for e in res.chronicle:
                if e["status"] == "generated" and e["kind"] == "battle":
                    g = e["changes"][0]["ground"]
                    grounds.add((g["basis"], g["place"], g["biome"], e["changes"][0]["battle"]["terrain"]))
                    assert g["evidence"]["status"] == "inferred" and "near the field" in e["text"]
            conquered += any(e["status"] == "generated" and "takes by conquest" in e["text"] for e in res.chronicle)
        return conquered, grounds
    open_n, open_g = outcome("farmland")
    marsh_n, marsh_g = outcome("marsh")
    assert open_g == {("geography", "field", "farmland", "open")} and marsh_g == {("geography", "field", "marsh", "marsh")}
    assert open_n > marsh_n + 15           # downstream: the same invasion conquers less often across wet ground


def test_without_routes_the_record_says_the_ground_came_from_regional_weights():
    w = world()
    anchors, _ = build_anchors(w)
    s = Succession(people(), PRESS, ["alba"], 1, {"strength": "units"}, geography=GEO)
    res = run(anchors, w, [Intervention("1", 1030, "kill_person", "Q3")], sim=s)
    grounds = [e["changes"][0]["ground"] for e in res.chronicle if e["status"] == "generated" and e["kind"] == "battle"]
    assert grounds and all(g == {"basis": "regional_weights"} for g in grounds)


def test_a_route_known_only_from_later_evidence_is_flagged():
    w = {"polities": {"a": {"centroid": [0.0, 50.0]}, "b": {"centroid": [2.0, 50.0]}}}
    graph = {"nodes": {"A": {"lon": 0.0, "lat": 50.0, "polity": "a"}, "B": {"lon": 2.0, "lat": 50.0, "polity": "b"}},
             "edges": [{"from": "A", "to": "B", "mode": "road", "days": 3, "evidence_year": 1360}]}
    early = Travel(graph, w).journey("a", "b", year=1066)
    assert early["later_evidence"] and early["evidence_gap_years"] == 294
    assert "later_evidence" not in Travel(graph, w).journey("a", "b", year=1400)
