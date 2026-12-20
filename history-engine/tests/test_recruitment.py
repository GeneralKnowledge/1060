"""Armies raised from settlements: who owes service and what they can afford."""

import json
import random

from history_engine import military as M
from history_engine import recruitment as R
from history_engine.anchors import build_anchors
from history_engine.engine import Intervention, run
from history_engine.sim import Succession
from test_engine import world
from test_sim import PRESS, people

PACK = M.load_pack("nw_europe_1000_1100")


def village(sid, households=40, value=2400, goods_per_household=400, lon=0.0, lat=50.0, holder="lord"):
    return {"id": sid, "name": sid, "holder": holder, "status": "inferred", "households": households,
            "by_class": {"villein": households * 0.5, "free": households * 0.2, "bordar": households * 0.3},
            "goods_kg": households * goods_per_household, "annual_value_pence": value, "lon": lon, "lat": lat}


def test_the_pack_says_who_owes_service_and_the_core_names_no_institution():
    src = open(R.__file__).read().lower()
    for word in ("hide", "fyrd", "knight", "norman", "leidang"):
        assert word not in src, word
    for culture, inst in PACK["institutions"].items():
        if culture == "note":
            continue
        for levy in inst["levies"]:
            assert levy["from"] in ("value", "households") and set(levy["kit"]) <= set(PACK["units"]) and levy["note"]


def test_service_follows_land_value_and_households():
    one = R.muster(PACK, "anglo_saxon", [village("a")], "defence")
    rich = R.muster(PACK, "anglo_saxon", [village("a", value=4800)], "defence")
    big = R.muster(PACK, "anglo_saxon", [village("a", households=80)], "defence")
    assert one["units"]["armoured_levy"] == 2.0                      # one man per 1,200d of annual value
    assert rich["units"]["armoured_levy"] == 4.0 and rich["units"]["levy_infantry"] == one["units"]["levy_infantry"]
    assert big["units"]["levy_infantry"] == 2 * one["units"]["levy_infantry"] and big["units"]["armoured_levy"] == 2.0
    assert abs(sum(c["men"] for c in one["contingents"]) - one["men"]) < 1e-9
    assert {c["holder"] for c in one["contingents"]} == {"lord"} and {c["settlement"] for c in one["contingents"]} == {"a"}


def test_a_local_levy_does_not_go_abroad_and_institutions_differ():
    home = R.muster(PACK, "anglo_saxon", [village("a")], "defence")
    away = R.muster(PACK, "anglo_saxon", [village("a")], "expedition")
    assert "levy_infantry" in home["units"] and "levy_infantry" not in away["units"] and away["men"] < home["men"]
    norman = R.muster(PACK, "norman", [village("a")], "expedition")
    assert norman["units"]["heavy_cavalry"] == 1.0 and "heavy_cavalry" not in home["units"]
    assert norman["units"]["archers"] > home["units"]["archers"]


def test_a_settlement_too_poor_for_a_spear_and_shield_sends_no_levy():
    poor = R.muster(PACK, "anglo_saxon", [village("a", goods_per_household=100)], "defence")
    fine = R.muster(PACK, "anglo_saxon", [village("a")], "defence")
    assert "levy_infantry" not in poor["units"] and poor["too_poor_to_arm"] > 0 and fine["too_poor_to_arm"] == 0
    assert poor["units"]["armoured_levy"] == fine["units"]["armoured_levy"]      # service owed by land is still paid for by land


def test_a_realm_without_records_gets_a_labelled_stand_in():
    rows = R.stand_in(PACK, "somewhere", 450000)
    m = R.muster(PACK, "norse", rows, "expedition")
    assert rows[0]["status"] == "generated" and m["stand_in"] and all(c["stand_in"] for c in m["contingents"])
    assert 0 < m["men"] < 450000 * 0.05


class Villages:
    """A stand-in settlement layer for the toy realm: one village by the landing place, one far away."""
    def __init__(self, **near):
        self.near = near

    def settlements_in(self, polity, year):
        if polity != "alba":
            return []
        return [village("near", **{"households": 4000, "value": 240000, "lon": 0.0, "lat": 50.0, **self.near}),
                village("far", households=4000, value=240000, lon=6.0, lat=56.0)]


class Keeping(Villages):
    """A settlement layer that keeps its people: men killed do not come back."""
    def __init__(self):
        super().__init__()
        self.households = {"near": 4000, "far": 4000}
        self.calls = []

    def settlements_in(self, polity, year):
        return [{**r, "households": self.households[r["id"]],
                 "by_class": {k: v * self.households[r["id"]] / 4000 for k, v in r["by_class"].items()}}
                for r in super().settlements_in(polity, year)]

    def apply(self, action):
        self.calls.append(action)
        self.households[action["settlement"]] -= action["men"]
        return {"men_removed": action["men"], "not_removed": 0}


def test_the_dead_are_written_back_and_the_next_levy_is_smaller():
    from history_engine.travel import Travel
    w = world()
    anchors, _ = build_anchors(w)
    layer = Keeping()
    s = Succession(people(), PRESS, ["alba"], 0, {"strength": "units"}, travel=Travel(Shore(), w), settlements=layer)
    s.population = lambda pid, year: (70000, "generated")
    before = R.muster(PACK, "default", layer.settlements_in("alba", 1030), "defence")["men"]
    res = run(anchors, w, [Intervention("1", 1030, "kill_person", "Q3")], sim=s)
    b = next(e for e in res.chronicle if e["status"] == "generated" and e["kind"] == "battle")
    back = b["changes"][0]["raised"]["defender"]["written_back"]
    assert back and all(x["cause"] == b["id"] and x["result"]["men_removed"] == x["men"] for x in back)
    assert all(c["kind"] == "levy_losses" and c["cause"] == b["id"] for c in layer.calls)
    assert layer.households["near"] < 4000
    assert R.muster(PACK, "default", layer.settlements_in("alba", 1031), "defence")["men"] < before    # downstream: fewer to call on next time


def test_thin_records_are_topped_up_and_labelled():
    class Thin:
        def settlements_in(self, polity, year):
            return [village("only", households=10, value=600)] if polity == "alba" else []
    w = world()
    anchors, _ = build_anchors(w)
    s = Succession(people(), PRESS, ["alba"], 0, {"strength": "units"}, settlements=Thin())
    s.population = lambda pid, year: (70000, "generated")
    run(anchors, w, [Intervention("1", 1030, "kill_person", "Q3")], sim=s)
    rows = s.rows("alba", 1030)
    assert [r["id"] for r in rows] == ["only", "standin:alba:remainder"] and rows[1]["stand_in"]
    assert abs(rows[1]["people"] - (70000 - 45)) < 1


class Shore:
    nodes = {"beach": {"lon": 0.0, "lat": 50.0}, "seat": {"lon": 5.0, "lat": 55.0}}

    def node_for_polity(self, pid, centroid=None):
        return "seat"

    def landings(self, polity, year):
        return ["beach"]

    def travel(self, a, b, traveller, year, month, closed=(), **kw):
        return {"days": 20.0, "km": 400.0, "modes": ["sea"], "path": ["sea:seat:beach"]}


def campaign(seed, **near):
    from history_engine.travel import Travel
    w = world()
    anchors, _ = build_anchors(w)
    s = Succession(people(), PRESS, ["alba"], seed, {"strength": "units"}, travel=Travel(Shore(), w), settlements=Villages(**near))
    s.population = lambda pid, year: (70000 if pid == "cora" else 20000, "generated")   # the attacker is raised from a stand-in row
    res = run(anchors, w, [Intervention("1", 1030, "kill_person", "Q3")], sim=s)
    assert s.problems == [] and all(res.trace(e["id"]) for e in res.chronicle if e["status"] == "generated")
    return s, res


def test_the_local_levy_comes_only_from_settlements_near_the_fighting():
    s, res = campaign(0)
    b = next(e for e in res.chronicle if e["status"] == "generated" and e["kind"] == "battle")
    raised = b["changes"][0]["raised"]
    assert raised["defender"]["basis"] == "settlements" and not raised["defender"]["stand_in"] and raised["attacker"]["stand_in"]
    home = next(m for m in s.musters if m["service"] == "defence")
    both = R.muster(PACK, "default", Villages().settlements_in("alba", 1030), "defence")
    assert 0 < home["by_levy"]["levy"] < 0.6 * sum(c["men"] for c in both["contingents"] if c["levy"] == "levy")
    lost = raised["defender"]["losses_by_settlement"]
    assert set(lost) == {"near", "far"} and lost["near"] > lost["far"] > 0        # the near village sent its levy as well
    total = b["changes"][0]["battle"]["start"]["defender"] - b["changes"][0]["battle"]["end"]["defender"]
    assert abs(sum(lost.values()) - total) <= 2
    # every cohort has an outcome keyed to this battle, and the counts add up
    cohorts, outs = raised["defender"]["cohorts"], raised["defender"]["outcomes"]
    assert {c["id"] for c in cohorts} == {o["cohort"] for o in outs} and all(o["battle"] == b["id"] for o in outs)
    assert {"settlement", "polity", "unit_type", "men", "members", "leader", "raised_month"} <= set(cohorts[0])
    for o in outs:
        assert 0 <= o["loss_share"] <= 1 and o["killed"] + o["wounded"] + o["fled"] <= o["present"] + 0.2
        assert o["ground"] == b["changes"][0]["ground"] and (o["fled"] > 0) == (o["routed"] and o["present"] > o["killed"] + o["wounded"])
    pursuit = b["changes"][0]["battle"]["pursuit_losses"]
    assert abs(sum(o["killed"] + o["wounded"] for o in outs) - total) <= 2 + 0 * pursuit
    assert res.trace(outs[0]["battle"])[-1] == "iv:1"


def test_a_ruined_district_fields_a_weaker_army_and_the_realm_falls_more_often():
    """Downstream: strip the households and goods of the settlements near the
    landing place and nothing else. Fewer men turn out, and the same invasion
    takes the realm more often."""
    def outcome(**near):
        conquered, men = 0, []
        for seed in range(60):
            s, res = campaign(seed, **near)
            men += [m["men"] for m in s.musters if m["service"] == "defence"][:1]
            conquered += any(e["status"] == "generated" and "takes by conquest" in e["text"] for e in res.chronicle)
        return conquered, sum(men) / len(men)
    whole_n, whole_men = outcome()
    ruined_n, ruined_men = outcome(households=1000, goods_per_household=100)
    assert ruined_men < whole_men * 0.9
    assert ruined_n > whole_n + 5


class OnTheRoad(Villages):
    """A third village, far from the landing place but on the way to it from the realm's centre."""
    def settlements_in(self, polity, year):
        rows = super().settlements_in(polity, year)
        return rows + [village("road", households=4000, value=240000, lon=0.0, lat=52.0)] if rows else rows


def test_the_levy_of_a_district_the_host_marches_through_joins_it():
    """Local: a village 220 km from the fighting but on the host's road sends
    its levy when the host gathers on the march, and not when only the
    district by the fighting turns out. Downstream: the bigger host loses the
    realm less often."""
    from history_engine.travel import Travel

    def outcome(gathers):
        conquered, levy, sent = 0, [], set()
        for seed in range(60):
            w = world()
            w["polities"]["alba"]["centroid"] = [0.0, 54.0]
            anchors, _ = build_anchors(w)
            s = Succession(people(), PRESS, ["alba"], seed, {"strength": "units", "levy_gathers": gathers, "calendar": False},
                           travel=Travel(Shore(), w), settlements=OnTheRoad())
            s.population = lambda pid, year: (160000 if pid == "cora" else 20000, "generated")
            res = run(anchors, w, [Intervention("1", 1030, "kill_person", "Q3")], sim=s)
            assert s.problems == []
            levy += [m["by_levy"].get("levy", 0) for m in s.musters if m["service"] == "defence"][:1]
            for e in res.chronicle:
                if e["status"] == "generated" and e["kind"] == "battle":
                    sent |= {c["settlement"] for c in e["changes"][0]["raised"]["defender"]["cohorts"] if c["levy"] == "levy"}
            conquered += any(e["status"] == "generated" and "takes by conquest" in e["text"] for e in res.chronicle)
        return conquered, sum(levy) / len(levy), sent
    fight_n, fight_levy, fight_sent = outcome("fight")
    march_n, march_levy, march_sent = outcome("march")
    assert fight_sent == {"near"} and march_sent == {"near", "road"}       # the far village is off the road either way
    assert march_levy > 1.8 * fight_levy
    assert march_n < fight_n - 5


def test_fractions_of_a_soldier_owed_by_one_holder_are_pooled_into_whole_men():
    """Local: three small places of one lord each owe a fraction; pooled they
    send whole men from the places owing most, and the total is unchanged.
    Downstream: the small village now sends a named-size cohort to a battle."""
    name = next(l["name"] for l in PACK["institutions"]["anglo_saxon"]["levies"] if l.get("pool_by"))
    rows = [village("a", households=20, value=840, holder="Odo"), village("b", households=20, value=900, holder="Odo"),
            village("c", households=20, value=700, holder="Odo"), village("d", households=20, value=700, holder="Hugh"),
            {**village("e", households=20, value=700, holder="Odo"), "stand_in": True}]
    m = R.muster(PACK, "anglo_saxon", rows, "expedition")
    men = {c["settlement"]: c["men"] for c in m["contingents"] if c["levy"] == name}
    per = next(l["per"][1] for l in PACK["institutions"]["anglo_saxon"]["levies"] if l["name"] == name)
    assert abs(sum(men.values()) - (840 + 900 + 700 * 3) / per) < 1e-9          # nothing gained or lost
    assert men["b"] == 1.0 and men["a"] == 1.0 and abs(men["c"] - ((840 + 900 + 700) / per - 2)) < 1e-9
    assert abs(men["d"] - 700 / per) < 1e-9 and abs(men["e"] - 700 / per) < 1e-9   # another lord, and a stand-in row, are not pooled
    plain = json.loads(json.dumps(PACK))
    for l in plain["institutions"]["anglo_saxon"]["levies"]:
        l.pop("pool_by", None)
    before = R.muster(plain, "anglo_saxon", rows, "expedition")
    assert abs(before["men"] - m["men"]) < 1e-9 and before["units"].keys() == m["units"].keys()
    cohorts = R.cohorts(m, "alba", 1030)
    assert any(c["settlement"] == "a" and c["levy"] == name and c["men"] == 1.0 for c in cohorts)
