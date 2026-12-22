"""Day plans (Living Atlas Phase 1 step 4): everyone's day as timed spans built from what the simulation settled;
one place at a time; every move a walk along the roads at walking pace or a recorded absence; interruptions from
the month's records, cited; the six feed slots read off the spans; and the plans change nothing in the world."""
import copy

import pytest

from history_engine.people import days as D
from history_engine.people.village import Village, load_pack

PACK = copy.deepcopy(load_pack("england_1066"))
PACK["population"]["households"] = 30


@pytest.fixture(scope="module")
def run():
    seen = {"market": [], "away": [], "walks": []}
    v = Village(PACK, 2, 1066, [], params={"days": True}, end="1068-06", domesday=None)
    orig = v.days.month

    def month(u):
        orig(u)
        for pid, ds in v.days.plans.items():
            for d, spans in enumerate(ds):
                for i, s in enumerate(spans or ()):
                    if s[3] == "market" and s[5]:
                        seen["market"].append((u, pid, d, s, spans[i - 1]))
                    if s[2] == "away":
                        seen["away"].append((u, pid, s))
                    if s[2] == "travelling" and len(seen["walks"]) < 4000:
                        seen["walks"].append(s)
    v.days.month = month
    v.run()
    return v, seen


def test_no_conflicts_and_every_day_covered(run):
    v, _ = run
    assert v.days.days_checked > 50000
    assert v.days.conflicts == []


def test_the_plans_change_nothing():
    a = Village(PACK, 2, 1066, [], params={"days": True}, end="1066-12", domesday=None).run()
    b = Village(PACK, 2, 1066, [], end="1066-12", domesday=None).run()
    assert b.days is None
    assert [(r.id, r.text, r.cause) for r in a.records] == [(r.id, r.text, r.cause) for r in b.records]


def test_walks_take_time_along_the_roads(run):
    v, seen = run
    pl = v.places
    assert seen["walks"]
    for s in seen["walks"]:
        route = s[6]
        _, metres = pl.route(route[0], route[-1])
        assert s[1] - s[0] >= int(metres / D.WALK) and all(x in pl.objects for x in route)
    # a strip in the far field is further than the house next door
    house = next(o for o in pl.objects.values() if o["kind"] == "house")["id"]
    far = max((o for o in pl.objects.values() if o["kind"] == "strip"),
              key=lambda o: abs(o["pos"][0]) + abs(o["pos"][1]))["id"]
    near = min((o for o in pl.objects.values() if o["kind"] == "house" and o["id"] != house),
               key=lambda o: abs(o["pos"][0] - pl.objects[house]["pos"][0]) + abs(o["pos"][1] - pl.objects[house]["pos"][1]))["id"]
    assert pl.route(house, far)[1] > 3 * pl.route(house, near)[1]


def test_interruptions_come_from_records_and_absence_is_recorded(run):
    v, seen = run
    ids = {r.id for r in v.records}
    assert seen["market"], "no market day in the window"
    for u, pid, d, s, before in seen["market"]:
        assert before[2] == "travelling" and before[6][-1] == "market" and "road:east" in before[6]
        assert s[5] in ids or s[5].startswith("v:") or s[5] == "carter"
    for u, pid, s in seen["away"]:
        assert s[5] and s[1] == D.DAY            # away to the day's end (the first day starts with the walk out)


def test_six_slots_read_off_the_spans(run):
    v, _ = run
    pid = next(p for p, ds in sorted(v.days.plans.items()) if ds[0])
    sl = v.days.slots(pid, 0)
    assert [x["slot"] for x in sl] == ["night", "dawn", "morning", "midday", "afternoon", "evening"]
    assert all(x["verb"] in D.VERBS and x["place"] in v.places.objects for x in sl)
    assert sl[0]["verb"] in ("sleeping", "away", "resting")


def test_feed_shape_for_the_atlas():
    v = Village(PACK, 3, 1066, [], params={"days": True, "days_keep": (0, 10 ** 6)}, end="1060-03",
                domesday=None).run()
    kept, ids = v.days.kept, {r.id for r in v.records}
    assert kept and all(k.count(":") == 1 for k in kept)
    for day in kept.values():
        for pid, es in day.items():
            assert pid in v.people and es[0]["start"] == 0 and es[-1]["end"] == 24
            for a, b in zip(es, es[1:]):
                assert a["end"] == b["start"] and a["start"] < a["end"]
            for e in es:
                assert e["verb"] in D.VERBS and e["place"] in v.places.objects
                assert e.get("record", next(iter(ids))) in ids
                if e["verb"] == "travelling":
                    assert e["to"] == e["place"] and all(x in v.places.objects for x in e["route"])
