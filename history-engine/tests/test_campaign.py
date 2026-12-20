"""Stage 5: the calendar of an invasion, supply by days in the field, seasons."""

import copy

from history_engine import campaign as C
from history_engine import military as M
from history_engine import recruitment as R
from history_engine.anchors import build_anchors
from history_engine.engine import Intervention, run
from history_engine.sim import Succession
from history_engine.travel import Travel
from test_engine import world
from test_recruitment import Villages, village
from test_sim import PRESS, people

PACK = M.load_pack("nw_europe_1000_1100")
RULES = PACK["rules"]


class Country(Villages):
    """A village by the beach, one far off, and one 150 km to the side of the road from the centre to the beach."""
    def settlements_in(self, polity, year):
        rows = super().settlements_in(polity, year)
        return rows + [village("aside", households=4000, value=240000, lon=2.2, lat=52.0)] if rows else rows


class Roads:
    """A stand-in route graph: a sea crossing, and a road from the realm's centre to the beach."""
    nodes = {"beach": {"lon": 0.0, "lat": 50.0}, "seat": {"lon": 0.0, "lat": 54.0}}

    def __init__(self, crossing=10.0, road=12.0, winter=1.0):
        self.crossing, self.road, self.winter = crossing, road, winter

    def node_for_polity(self, pid, centroid=None):
        return "seat"

    def landings(self, polity, year):
        return ["beach"]

    def travel(self, a, b, traveller, year, month, closed=(), **kw):
        slow = self.winter if month in (11, 12, 1, 2) else 1.0
        if traveller.startswith("army") and "seat" in (a, b) and a != b and not isinstance(a, tuple):
            return {"days": self.crossing * slow, "km": 400.0, "modes": ["sea"], "path": []}
        days = self.road * slow / (3.0 if traveller == "messenger" else 1.0)
        return {"days": days, "km": 445.0, "modes": ["road"], "path": []}


def calendar(boldness=0.5, month=6, day=None, **roads):
    w = world()
    w["polities"]["alba"]["centroid"] = [0.0, 54.0]
    return C.plan(RULES, Travel(Roads(**roads), w), "cora", "alba", 1030, month, "alba", boldness, day)


def test_the_pack_sets_the_calendar_and_the_core_names_no_month_or_season():
    c = RULES["campaign"]
    assert len(c["forage"]) == len(c["field_work"]) == 12 and all(0 <= x <= 1 for x in c["forage"] + c["field_work"])
    src = open(C.__file__).read().lower()
    assert not any(word in src for word in ("harvest", "winter", "august", "september", "norman", "saxon"))
    assert C.plan({k: v for k, v in RULES.items() if k != "campaign"}, object(), "a", "b", 1030, 6, "b", 0.5) is None


def test_a_cautious_defender_gathers_wider_and_keeps_the_invader_waiting():
    bold, cautious = calendar(0.9), calendar(0.1)
    assert cautious["gather_days"] > bold["gather_days"] and cautious["levy_reach_km"] > 2 * bold["levy_reach_km"]
    assert cautious["attacker_days_in_field"] > bold["attacker_days_in_field"]
    assert cautious["attacker_supply"] <= bold["attacker_supply"]
    for c in (bold, cautious):          # the days add up
        assert abs(c["crossing_days"] + c["news_days"] + c["gather_days"] + c["march_days"] - c["attacker_days_in_field"]) < 0.2


def test_a_slow_road_costs_the_invader_food_and_the_season_matters():
    quick, slow = calendar(road=6.0), calendar(road=40.0)
    assert slow["march_days"] > quick["march_days"] and slow["days_short"] > quick["days_short"]
    assert slow["attacker_supply"] < quick["attacker_supply"] <= 1.0
    assert slow["defender_days_in_field"] > slow["carried_days"] and slow["defender_supply"] < quick["defender_supply"] == 1.0   # the same rule for both sides
    assert slow["defender_supply"] > slow["attacker_supply"]       # but the invader has been out longer
    lean, fat = calendar(road=40.0, month=1), calendar(road=40.0, month=7)    # fought in a lean month, and after the crops are in
    assert lean["forage"] < fat["forage"] and lean["attacker_supply"] < fat["attacker_supply"]
    assert calendar(road=40.0, month=11, winter=2.0)["attacker_days_in_field"] > calendar(road=40.0, month=6, winter=2.0)["attacker_days_in_field"]


def test_field_work_holds_back_household_levies_only():
    by_households, by_value = {"from": "households"}, {"from": "value"}
    busiest = max(range(12), key=lambda m: RULES["campaign"]["field_work"][m]) + 1
    assert C.field_share(RULES, by_households, busiest) == 1 - max(RULES["campaign"]["field_work"]) < 1
    assert C.field_share(RULES, by_value, busiest) == 1.0 and C.field_share(RULES, by_households, None) == 1.0


def campaigns(boldness=0.5, months=None, seeds=60, attackers=160000, tweak=None, layer=None, **roads):
    """The same invasion many times: (times the realm falls, mean levy men, mean invader supply, a battle's calendar)."""
    pack = copy.deepcopy(PACK)
    if months:
        pack["rules"]["campaign"]["months"] = months
    if tweak:
        tweak(pack)
    fell, levy, supply, cal = 0, [], [], None
    for seed in range(seeds):
        w = world()
        w["polities"]["alba"]["centroid"] = [0.0, 54.0]
        anchors, _ = build_anchors(w)
        com = {q: {"skill": 0.5, "boldness": boldness, "status": "generated"} for q in people()}
        s = Succession(people(), PRESS, ["alba"], seed, {"strength": "units"}, com,
                       travel=Travel(Roads(**roads), w), settlements=layer() if layer else Country())
        s.pack = pack
        s.population = lambda pid, year: (attackers if pid == "cora" else 20000, "generated")
        res = run(anchors, w, [Intervention("1", 1030, "kill_person", "Q3")], sim=s)
        assert s.problems == [] and all(res.trace(e["id"]) for e in res.chronicle if e["status"] == "generated")
        levy += [m["by_levy"].get("levy", 0) for m in s.musters if m["service"] == "defence"][:1]
        for e in res.chronicle:
            if e["status"] == "generated" and e["kind"] == "battle":
                cal = e["changes"][0]["calendar"]
                supply.append(cal["attacker_supply"])
                break
        fell += any(e["status"] == "generated" and "takes by conquest" in e["text"] for e in res.chronicle)
    return fell, sum(levy) / len(levy), sum(supply) / len(supply), cal


def test_the_battle_records_its_calendar_and_cohorts_their_month():
    w = world()
    w["polities"]["alba"]["centroid"] = [0.0, 54.0]
    anchors, _ = build_anchors(w)
    s = Succession(people(), PRESS, ["alba"], 0, {"strength": "units"}, travel=Travel(Roads(), w), settlements=Country())
    res = run(anchors, w, [Intervention("1", 1030, "kill_person", "Q3")], sim=s)
    b = next(e for e in res.chronicle if e["status"] == "generated" and e["kind"] == "battle")
    cal = b["changes"][0]["calendar"]
    assert cal["status"] == "generated" and cal["set_out_month"] in RULES["campaign"]["months"] and cal["landing"] == "beach"
    assert {c["raised_month"] for c in b["changes"][0]["raised"]["defender"]["cohorts"]} == {cal["battle_month"]}
    assert b["changes"][0]["battle"]["start"]["attacker"] > 0 and res.trace(b["id"])[-1] == "iv:1"
    # and with the calendar switched off the record carries none
    s = Succession(people(), PRESS, ["alba"], 0, {"strength": "units", "calendar": False}, travel=Travel(Roads(), w), settlements=Country())
    res = run(anchors, w, [Intervention("1", 1030, "kill_person", "Q3")], sim=s)
    assert all("calendar" not in e["changes"][0] for e in res.chronicle if e["status"] == "generated" and e["kind"] == "battle")


def test_downstream_patience_and_a_broken_road_both_save_realms():
    bold_fell, bold_levy, _, _ = campaigns(boldness=0.95)
    slow_fell, slow_levy, _, _ = campaigns(boldness=0.05)
    assert slow_levy > 1.5 * bold_levy and slow_fell < bold_fell - 5
    # a long road wears both hosts, the invader more, since he has been out longer: a smaller effect, so more runs
    quick_fell, _, quick_supply, _ = campaigns(road=6.0, seeds=300)
    long_fell, _, long_supply, _ = campaigns(road=60.0, seeds=300)
    assert long_supply < quick_supply - 0.05 and long_fell < quick_fell - 8


def test_downstream_an_invasion_in_the_busiest_month_meets_a_thinner_levy():
    busiest = max(range(12), key=lambda m: RULES["campaign"]["field_work"][m]) + 1
    idle = min(RULES["campaign"]["months"], key=lambda m: RULES["campaign"]["field_work"][m - 1])
    _, busy_levy, _, cal = campaigns(months=[busiest], crossing=1.0, road=1.0)
    _, idle_levy, _, _ = campaigns(months=[idle], crossing=1.0, road=1.0)
    assert cal["battle_month"] == busiest and busy_levy < 0.8 * idle_levy


def test_a_second_landing_finds_the_host_far_away_and_already_worn():
    """Local: with the host already in the field for an earlier invasion, it
    does not gather again, cannot turn before it is free, and its days in the
    field keep counting, while the second invader waits ashore."""
    first = calendar(0.5, day=150)
    assert not first["host_already_in_field"] and first["host_delayed_days"] == 0
    w = world()
    w["polities"]["alba"]["centroid"] = [0.0, 54.0]
    t = Travel(Roads(), w)
    second = C.plan(RULES, t, "cora", "alba", 1030, 6, "alba", 0.5, 152, first["host_since_day"], first["battle_day"])
    alone = C.plan(RULES, t, "cora", "alba", 1030, 6, "alba", 0.5, 152)
    assert second["host_already_in_field"] and second["gather_days"] == 0 and second["host_delayed_days"] > 0
    assert second["battle_day"] > first["battle_day"] and second["attacker_days_in_field"] > alone["attacker_days_in_field"] - alone["gather_days"]
    assert second["defender_days_in_field"] > alone["defender_days_in_field"] and second["defender_supply"] < alone["defender_supply"]


def test_downstream_two_invaders_in_one_year_meet_in_the_order_they_land():
    """Downstream: with a second claimant abroad, battles in a year follow the
    order of landing on one calendar, the second is fought by a host already
    in the field, and its record says so."""
    press = PRESS + [{"id": "p2", "kind": "claim_interest", "person": "Q5", "polity": "alba", "base": "brega",
                      "strength": 0.9, "from": 1000, "to": 1099}]
    seconds = 0
    for seed in range(40):
        w = world()
        w["polities"]["alba"]["centroid"] = [0.0, 54.0]
        anchors, _ = build_anchors(w)
        s = Succession(people(), press, ["alba"], seed, {"strength": "units"}, travel=Travel(Roads(), w), settlements=Country())
        res = run(anchors, w, [Intervention("1", 1030, "kill_person", "Q3")], sim=s)
        assert s.problems == []
        by_year = {}
        for b in s.battles:
            by_year.setdefault((b["year"], b["defender"]), []).append(b["calendar"])
        for cals in by_year.values():
            assert [c["landed_day"] for c in cals] == sorted(c["landed_day"] for c in cals)
            assert [c["battle_day"] for c in cals] == sorted(c["battle_day"] for c in cals)
            for a, b in zip(cals, cals[1:]):
                seconds += 1
                assert b["host_already_in_field"] and b["host_since_day"] == a["host_since_day"]
                assert b["defender_days_in_field"] >= a["defender_days_in_field"]
    assert seconds > 5


def test_men_past_their_term_drift_home_and_kept_men_stay():
    pack = copy.deepcopy(PACK)
    inst = pack["institutions"]["default"]["levies"]
    termed, kept = inst[1]["name"], inst[0]["name"]
    inst[1]["term_days"] = 20
    host = M.Army("host", {"levy_infantry": 100.0, "heavy_infantry": 50.0})
    host.muster = {"culture": "default", "by_levy": {termed: 100.0, kept: 50.0}, "contingents": [
        {"levy": termed, "unit": "levy_infantry", "men": 100.0, "settlement": "a"},
        {"levy": kept, "unit": "heavy_infantry", "men": 50.0, "settlement": "a"}]}
    assert R.go_home(pack, host, 20) == {} and host.men == 150
    assert R.go_home(pack, host, 30) == {termed: 50.0} and host.units == {"levy_infantry": 50.0, "heavy_infantry": 50.0}
    assert R.go_home(pack, host, 30) == {}                          # asked again on the same day, no one else leaves
    assert abs(R.go_home(pack, host, 35)[termed] - 25.0) < 1e-9 and host.muster["by_levy"][termed] == 25.0
    R.go_home(pack, host, 90)
    assert host.units["levy_infantry"] == 0 and host.units["heavy_infantry"] == 50.0
    # the pack gives terms only where it says why, and the core names none
    terms = [l for c in PACK["institutions"].values() if isinstance(c, dict) for l in c["levies"] if "term_days" in l]
    assert terms and all(l.get("term_note") for l in terms)


def test_downstream_a_short_term_takes_away_what_patience_gained():
    def short(pack):
        pack["institutions"]["default"]["levies"][1]["term_days"] = 20
    kept_fell, kept_levy, _, cal = campaigns(boldness=0.05)
    gone_fell, gone_levy, _, _ = campaigns(boldness=0.05, tweak=short)
    assert cal["defender_days_in_field"] > 20
    assert gone_fell > kept_fell + 5            # the cautious defender's wide levy has partly gone home by the day of battle


class Stores(Country):
    """The same country, keeping grain that can be taken."""
    def __init__(self, kg=2_000_000):
        super().__init__()
        self.store = {"near": kg, "far": kg, "aside": kg}
        self.taken = []

    def settlements_in(self, polity, year):
        return [{**r, "store_kg": self.store[r["id"]]} for r in super().settlements_in(polity, year)]

    def apply(self, action):
        if action["kind"] != "forage":
            return {"men_removed": 0, "not_removed": 0}
        got = min(self.store[action["settlement"]], action["kg"])
        self.store[action["settlement"]] -= got
        self.taken.append(action)
        return {"taken_kg": got, "asked_kg": action["kg"]}


def test_a_waiting_invader_strips_the_places_round_his_landing():
    def one(kg):
        w = world()
        w["polities"]["alba"]["centroid"] = [0.0, 54.0]
        anchors, _ = build_anchors(w)
        layer = Stores(kg)
        s = Succession(people(), PRESS, ["alba"], 0, {"strength": "units"}, travel=Travel(Roads(road=40.0), w), settlements=layer)
        s.population = lambda pid, year: (160000 if pid == "cora" else 20000, "generated")
        res = run(anchors, w, [Intervention("1", 1030, "kill_person", "Q3")], sim=s)
        b = next(e for e in res.chronicle if e["status"] == "generated" and e["kind"] == "battle")
        return layer, b["changes"][0]["calendar"], res
    full, cal, res = one(2_000_000)
    f = cal["foraged"]
    assert cal["days_short"] > 0 and set(f["from"]) == {"near"} and f["found"] == 1.0 and cal["attacker_supply"] == 1.0
    assert abs(full.store["near"] - (2_000_000 - f["taken_kg"])) < 1 and full.store["far"] == 2_000_000       # only the place within reach is stripped
    assert all(res.trace(a["cause"])[-1] == "iv:1" for a in full.taken)                              # and the loss traces to the cause
    bare, cal, _ = one(1000)
    assert cal["foraged"]["found"] < 0.1 and cal["attacker_supply"] < 0.9 and bare.store["near"] == 0


def test_downstream_bare_country_round_the_landing_saves_the_realm_more_often():
    fed, _, fed_supply, _ = campaigns(road=40.0, seeds=200, layer=lambda: Stores(2_000_000))
    hungry, _, hungry_supply, _ = campaigns(road=40.0, seeds=200, layer=lambda: Stores(1000))
    assert hungry_supply < fed_supply - 0.1 and hungry < fed - 8


def test_marching_at_once_leaves_distant_owed_service_behind_but_not_kept_men():
    """Local: men kept by their lord come whatever the haste; men who owe
    service from their land must be summoned and walk in, so a bold commander
    has fewer of them. Downstream: with the realm's best men owed rather than
    kept, a commander who does not wait long loses the realm more often."""
    def owed(pack):
        del pack["institutions"]["default"]["levies"][0]["kept"]
    name = PACK["institutions"]["default"]["levies"][0]["name"]

    def best(boldness, tweak=None):
        pack = copy.deepcopy(PACK)
        if tweak:
            tweak(pack)
        w = world()
        w["polities"]["alba"]["centroid"] = [0.0, 54.0]
        anchors, _ = build_anchors(w)
        com = {q: {"skill": 0.5, "boldness": boldness, "status": "generated"} for q in people()}
        s = Succession(people(), PRESS, ["alba"], 0, {"strength": "units"}, com, travel=Travel(Roads(), w), settlements=Country())
        s.pack = pack
        run(anchors, w, [Intervention("1", 1030, "kill_person", "Q3")], sim=s)
        return next(m for m in s.musters if m["service"] == "defence")["by_levy"][name]
    assert best(0.95) == best(0.05)                                   # kept men: the same either way
    assert best(0.95, owed) < 0.8 * best(0.05, owed)                  # owed service: haste leaves some behind
    kept_fell, _, _, _ = campaigns(boldness=0.5, seeds=200)
    owed_fell, _, _, _ = campaigns(boldness=0.5, tweak=owed, seeds=200)
    assert owed_fell > kept_fell + 8


def test_gathering_speeds_come_from_the_route_graph_when_it_has_them():
    """One source of travel speeds: a graph with its own table sets how far a
    summons reaches, and the record says so; without one the pack's figures stand."""
    assert calendar()["speeds_from"] == "pack"

    class Fast(Roads):
        SPEEDS = {"messenger": {"road": (60, 100, 150)}, "foot": {"road": (20, 27, 32)}}
        SEASON = {"road": {1: 0.5}}
    w = world()
    w["polities"]["alba"]["centroid"] = [0.0, 54.0]
    c = C.plan(RULES, Travel(Fast(), w), "cora", "alba", 1030, 6, "alba", 0.5)
    assert c["speeds_from"] == "route_graph" and c["summons_km_per_day"] == 100 and c["muster_km_per_day"] == 27
    assert c["levy_reach_km"] > calendar()["levy_reach_km"]
    slow = C.plan(RULES, Travel(Fast(), w), "cora", "alba", 1030, 12, "alba", 0.5, 355)     # lands in the slow month
    assert slow["landed_month"] == 1 and slow["muster_km_per_day"] == 13.5 and slow["levy_reach_km"] < c["levy_reach_km"]


def test_a_graph_that_answers_for_its_own_speeds_is_asked_first():
    class Asked(Roads):
        SPEEDS = {"messenger": {"road": (1, 2, 3)}, "foot": {"road": (1, 2, 3)}}

        def speed(self, traveller, mode="road", month=None, which=1):
            return {"messenger": 80.0, "foot": 20.0}.get(traveller)
    w = world()
    w["polities"]["alba"]["centroid"] = [0.0, 54.0]
    c = C.plan(RULES, Travel(Asked(), w), "cora", "alba", 1030, 6, "alba", 0.5)
    assert (c["summons_km_per_day"], c["muster_km_per_day"], c["speeds_from"]) == (80.0, 20.0, "route_graph")
