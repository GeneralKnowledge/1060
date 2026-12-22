"""Standing in the village that changes how others treat you: a newcomer vouched for and counted among the
village, and a prosperous household that buys land and rises in the world."""
import copy

import pytest

from history_engine.people import mind, resolver
from history_engine.people.village import Record, Village, load_pack

PACK = load_pack("england_1066")


@pytest.fixture(scope="module")
def run():
    return Village(PACK, 1, 1066, [], end="1090-12", domesday=None).run()


def test_newcomers_are_vouched_for_on_what_the_villager_knows(run):
    v = run
    vouched = [r for r in v.records if r.action == "vouch_for"]
    wary = [r for r in v.records if r.action == "keep_wary"]
    assert vouched and wary, "no real choice: everyone vouches, or no one does"
    for r in vouched:
        t = v.people[r.target]
        assert t.flags.get("arrived") and t.flags.get("accepted")
        assert not v.people[r.actor].flags.get("arrived")       # the village speaks for the stranger


def test_an_accepted_newcomer_finds_swearers_more_easily(run):
    """The same accused, the same neighbours: counted among the village, more of them will swear for him."""
    u = run.end
    people = [p for p in sorted(run.people.values(), key=lambda q: q.id) if p.present(u) and p.age(u) >= 20]
    a = people[0]
    tot = {"stranger": 0, "accepted": 0}
    for t in people[1:4]:                  # several accused, so one whom everyone would swear for anyway can't hide it
        swore = _swear(run, a, t, u)
        assert swore["accepted"] >= swore["stranger"], swore
        tot = {k: tot[k] + swore[k] for k in tot}
    assert tot["accepted"] > tot["stranger"], tot


def _swear(run, a, t, u):
    swore = {}
    for state in ("stranger", "accepted"):
        v = copy.deepcopy(run)
        v.pack = dict(v.pack, court=dict(v.pack["court"], oath_bond=0.15, oath_max=50))
        tt = v.people[t.id]
        tt.flags["arrived"] = u - 24
        if state == "accepted":
            tt.flags["accepted"] = u
        rec = v.add_record(Record("", u, "decision", "conflict", "accuses (test)", a.id, t.id, ["start"]))
        resolver.moot(v, v.people[a.id], tt, "theft", u, rec)
        part = [x for x in rec.text.split(".") if x.strip().endswith(f"for {tt.name}")]
        swore[state] = len(part[0].split(",")) if part else 0
    return swore


def test_a_prosperous_household_buys_land_and_rises():
    v = copy.deepcopy(Village(PACK, 2, 1066, [], end="1070-12", domesday=None).run())
    u = v.end
    hid = next(h for h in sorted(v.houses) if v.head_of(h) and h != v.state["lord_house"]
               and v.houses[h].hh.cls not in ("slave", "lord"))
    p = v.head_of(hid)
    v.houses[hid].hh.store_kg += 20000
    land, standing, lord = v.houses[hid].hh.land_acres, p.standing, v.houses[v.state["lord_house"]].hh.store_kg
    other = next(h for h in (v.head_of(x) for x in sorted(v.houses)) if h is not None and h.household != hid
                 and h.present(u) and not h.away)
    seen_before = mind.reputation(v.pack, other, p.id, "well_off")[0]
    rec = v.add_record(Record("", u, "decision", "ambition", "buys land (test)", p.id, cause=["start"]))
    resolver.buy_land(v, p, u, rec)
    # the neighbours see the land change hands: each now thinks the buyer well off, on that ground
    view, m = mind.reputation(v.pack, other, p.id, "well_off")
    assert view > seen_before and m.record == rec.id
    assert v.houses[hid].hh.land_acres == pytest.approx(land + v.pack["rise"]["acres"])
    assert p.standing > standing and p.flags.get("risen#rec") == rec.id
    assert v.houses[v.state["lord_house"]].hh.store_kg > lord       # the price goes to the lord
