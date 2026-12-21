"""A carter from a real need: each trip to market costs a household a day's walk; once trips are frequent, a man
with a cart may choose to carry for the neighbours for a fee; a household that thinks him a cheat still walks."""
import copy

import pytest

from history_engine.people import carrier
from history_engine.people.village import Record, Village, load_pack

PACK = load_pack("england_1066")


@pytest.fixture(scope="module")
def base():
    return Village(PACK, 1, 1066, [], end="1070-12", domesday=None).run()


def _heads(v):
    u = v.end
    return [v.head_of(h) for h in sorted(v.houses) if v.head_of(h) and h != v.state["lord_house"]
            and v.houses[h].hh.cls not in ("slave", "lord") and v.head_of(h).present(u)]


def _stage(base):
    v = copy.deepcopy(base)
    v.state.pop("carrier", None)
    hs = _heads(v)
    cart = next(p for p in hs if p.sex == "m")
    v.houses[cart.household].hh.livestock = max(v.houses[cart.household].hh.livestock, 2)
    other = next(p for p in hs if p.household != cart.household)
    v.houses[other.household].hh.store_kg += 500
    return v, cart, other


def _buy(v, who):
    return v.add_record(Record("", v.end, "economy", "everyday", f"{who.name} buys grain (test).", who.id, cause=["start"]))


def test_a_trip_walked_costs_a_day(base):
    v, cart, other = _stage(base)
    store = v.houses[other.household].hh.store_kg
    rec = _buy(v, other)
    assert not carrier.errand(v, other.household, other, v.end, rec, "grain")
    assert "day's walk" in rec.text
    assert v.houses[other.household].hh.store_kg == pytest.approx(store - v.pack["carrier"]["trip_kg"])


def test_the_carter_carries_for_those_who_trust_him(base):
    v, cart, other = _stage(base)
    took = v.add_record(Record("", v.end, "decision", "ambition", "takes up carrying (test).", cart.id, cause=["start"]))
    carrier.take_up(v, cart, took)
    mine = v.houses[cart.household].hh.store_kg
    rec = _buy(v, other)
    assert carrier.errand(v, other.household, other, v.end, rec, "grain")
    assert took.id in rec.cause and "in his cart, for a fee" in rec.text
    assert v.houses[cart.household].hh.store_kg == pytest.approx(mine + v.pack["carrier"]["fee_kg"])
    # one who thinks him a cheat (their own view) walks instead
    v.cons.memory(other, "cheated", cart.id, took.id, 0.9, "short-changed (test)")
    rec2 = _buy(v, other)
    assert not carrier.errand(v, other.household, other, v.end, rec2, "grain")
    assert "will not trust" in rec2.text
    # the carter's own day on the road that month is a cost resting on his taking it up (no record of its own)
    before = v.houses[cart.household].hh.store_kg
    carrier.month(v, v.end)
    assert v.houses[cart.household].hh.store_kg == pytest.approx(before - v.pack["carrier"]["trip_kg"])
    # without beasts to pull the cart, the carrying stops
    v.houses[cart.household].hh.livestock = 0
    carrier.month(v, v.end + 1)
    assert "carrier" not in v.state and any("no longer carries" in r.text for r in v.records)


def test_the_need_seen_offers_a_man_with_a_cart_the_choice(base):
    v, cart, other = _stage(base)
    for _ in range(v.pack["carrier"]["min_trips"]):
        carrier.errand(v, other.household, other, v.end, _buy(v, other), "grain")
    v.state.pop("carrier_asked", None)
    n = len(v.records)
    carrier.month(v, v.end)
    made = [r for r in v.records[n:] if r.situation == "carrying_chance"]
    assert len(made) == 1 and made[0].action in ("take_up_carrying", "keep_to_the_land")
    assert any("buys grain (test)" in r.text for r in v.records if r.id in made[0].cause)
    assert (v.state.get("carrier") == made[0].actor) == (made[0].action == "take_up_carrying")
