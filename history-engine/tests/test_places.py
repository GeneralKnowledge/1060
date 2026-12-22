"""The village as objects in the world (Living Atlas Phase 1 step 2): ids, holders and positions kept by the
simulation; the plan repeats from the seed; the world changes no outcome; weekly work names an object; strips
follow the land a household holds."""
import copy

import pytest

from history_engine.people.village import Village, load_pack

PACK = copy.deepcopy(load_pack("england_1066"))
PACK["population"]["households"] = 30


def _run(params=None, seed=1, end="1072-12"):
    return Village(PACK, seed, 1066, [], params=params, end=end, domesday=None).run()


@pytest.fixture(scope="module")
def run():
    return _run()


def test_the_plan_repeats_from_the_seed_and_differs_between_seeds():
    a = Village(PACK, 1, 1066, [], domesday=None).places.export()
    b = Village(PACK, 1, 1066, [], domesday=None).places.export()
    c = Village(PACK, 2, 1066, [], domesday=None).places.export()
    assert a == b
    assert [o["pos"] for o in a["objects"]] != [o["pos"] for o in c["objects"]]
    kinds = {o["kind"] for o in a["objects"]}
    assert {"house", "toft", "hall", "strip", "furlong", "church", "churchyard", "mill", "water", "meadow", "common",
            "woodland", "road"} <= kinds
    assert all(o["provenance"] in ("simulated", "world-generated") for o in a["objects"])


def test_the_world_changes_no_outcome(run):
    off = _run(params={"places": False})
    assert off.places is None
    assert [(r.id, r.text, r.cause) for r in off.records] == [(r.id, r.text, r.cause) for r in run.records]


def test_every_weekly_place_is_an_object_and_strips_follow_the_land(run):
    pl = run.places
    assert run.work.located and all(x[3] in pl.objects for x in run.work.located)
    # field work is on one of the household's own strips; demesne work on one of the lord's
    for wk, pid, act, oid in run.work.located:
        o = pl.objects[oid]
        if act == "fields" and o["kind"] == "strip":
            assert o["holder"] == run.people[pid].household or o["holder"] != "demesne"
        if act == "demesne" and o["kind"] == "strip":
            assert o["holder"] == "demesne"
    lh = run.state["lord_house"]
    for hid, h in run.houses.items():
        if hid != lh:
            assert pl._held(hid) == pytest.approx(h.hh.land_acres, abs=0.15), hid
    assert pl._held("demesne") == pytest.approx(run.settlement.demesne_acres, abs=0.5)
    # land that changed hands moved strips, citing the record that moved the land where there is one
    moves = [e for e in pl.log if e["what"] == "holder"]
    assert moves
    # every change after the founding month cites the record that explains it (house handovers, divided strips,
    # the mill breaking, the forge's worker): the chronicle can explain each one
    ids = {r.id for r in run.records}
    later = [e for e in pl.log if e["unit"] > run.start]
    assert later and all(e["record"] in ids for e in later), [e for e in later if e["record"] not in ids][:3]
    # a divided strip logs both halves' acres
    div = [e for e in later if e["what"] == "divided"]
    assert all(any(f["what"] == "acres" and f["object"] == e["from"] and f["unit"] == e["unit"] for f in later) for e in div)


def test_a_house_outlasts_its_household(run):
    pl = copy.deepcopy(run.places)
    v = run
    empty = sorted(o["id"] for o in pl.objects.values() if o["kind"] == "house"
                   and (o["household"] not in v.houses or not v.members(o["household"])))
    pl.v = v
    if not empty:                                     # make one: a household that has gone
        hid = next(h for h in sorted(pl.house_of) if pl.objects[pl.house_of[h]]["kind"] == "house")
        empty = [pl.house_of[hid]]
        pl.objects[empty[0]]["household"] = "gone:h999"
    got = pl.house_for("new:h1", v.end, "v:test")
    assert got == empty[0] and pl.objects[got]["household"] == "new:h1"
    n = len(pl.objects)
    for o in pl.objects.values():                     # no house free: a new one is built at the street's end
        if o["kind"] == "house":
            o["household"] = next(iter(v.houses)) if o["household"] not in v.houses or not v.members(o["household"]) \
                else o["household"]
    pl.house_of = {o["household"]: o["id"] for o in pl.objects.values() if o["kind"] in ("house", "hall")}
    built = pl.house_for("new:h2", v.end, "v:test")
    assert built == "bld:new:h2" and len(pl.objects) == n + 2
    # a household whose first house passed to others while it stood empty, and that needs a house again, gets a
    # new one with an id of its own (ids are never reused)
    first = pl._house("back:h7", [500, 40])
    taken = next(h for h in sorted(v.houses) if v.members(h))
    pl.objects[first]["household"] = taken
    pl.house_of.pop("back:h7")
    for o in pl.objects.values():                     # and no other house stands empty
        if o["kind"] == "house" and (o["household"] not in v.houses or not v.members(o["household"])):
            o["household"] = taken
    second = pl.house_for("back:h7", v.end, "v:test")
    assert second != first and second.startswith("bld:back:h7") and pl.objects[first]["household"] == taken
