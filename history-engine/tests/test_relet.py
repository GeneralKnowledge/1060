"""Vacant holdings let again: land that goes back to the lord with no heir is offered by the reeve at Michaelmas
to landless villagers (their own choice), or to a tenant from elsewhere, instead of swelling the demesne."""
import copy

import pytest

from history_engine.people.village import Record, Village, load_pack

PACK = load_pack("england_1066")


@pytest.fixture(scope="module")
def run():
    """The first of seeds 1-3 in which a villager took up a vacant holding (whether anyone does in a given run
    depends on who is landless when land falls vacant)."""
    for seed in (1, 2, 3):
        v = Village(PACK, seed, 1066, [], end="1095-12", domesday=None).run()
        if any(r.kind == "decision" and r.action == "take_up_holding" for r in v.records):
            return v
    return v


def test_a_taken_holding_cites_the_offer_and_the_vacancy(run):
    v = run
    by = {r.id: r for r in v.records}
    taken = [r for r in v.records if r.kind == "decision" and r.action == "take_up_holding"]
    assert taken, "no one took up a vacant holding"
    for r in taken:
        offers = [by[c] for c in r.cause if c in by and "reeve offers a vacant holding" in by[c].text]
        assert offers, r.text
        # the offer cites the record that made the land vacant (a death with no heir, or a household leaving)
        assert all(c in by for c in offers[0].cause) and offers[0].cause
    last = {r.actor: r.id for r in taken}
    assert all(v.people[a].flags.get("took_holding#rec") == rid for a, rid in last.items())
    refused = [r for r in v.records if r.kind == "decision" and r.situation == "vacant_holding"
               and r.action == "stay_as_before"]
    assert refused, "everyone offered a holding took it: no real choice"


def test_escheated_land_is_let_again():
    pk = copy.deepcopy(PACK)
    pk["relet"]["tenant_chance"] = 1.0            # if no villager takes it, a tenant surely comes
    v = Village(pk, 3, 1066, [], end="1075-12", domesday=None).run()
    u = v.end
    v.state["vacant"] = []
    rec = v.add_record(Record("", u, "economy", "family", "A holding falls vacant (test).", cause=["start"]))
    v.settlement.demesne_acres += 15
    v.vacate(15, rec.id)
    demesne = v.settlement.demesne_acres
    land = {h: v.houses[h].hh.land_acres for h in v.houses}
    v.relet(u)
    assert v.settlement.demesne_acres == pytest.approx(demesne - 15)
    gained = [h for h in v.houses if v.houses[h].hh.land_acres - land.get(h, 0.0) >= 14.9]
    assert len(gained) == 1
    assert not v.state["vacant"]
    lets = [e for e in v.econ.log if e.get("what") == "land" and e.get("household") == gained[0]]
    assert lets and lets[-1]["record"] in {r.id for r in v.records}


def test_without_the_custom_the_land_stays_with_the_lord():
    pk = copy.deepcopy(PACK)
    pk.pop("relet")
    v = Village(pk, 1, 1066, [], end="1095-12", domesday=None).run()
    assert not [r for r in v.records if "reeve offers a vacant holding" in r.text]
    assert not [p for p in v.people.values() if p.flags.get("took_holding")]


def _head(v):
    u = v.end
    for hid in sorted(v.houses):
        p = v.head_of(hid)
        if p and hid != v.state["lord_house"] and v.houses[hid].hh.cls not in ("slave", "lord") and p.age(u) >= 16:
            return hid, p
    raise AssertionError("no head")


def test_an_ox_bought_costs_grain_and_is_logged(run):
    v = copy.deepcopy(run)
    hid, p = _head(v)
    h = v.houses[hid]
    h.hh.store_kg += 2000
    store, oxen = h.hh.store_kg, h.hh.livestock
    rec = v.add_record(Record("", v.end, "decision", "work", "buys an ox (test)", p.id, cause=["start"]))
    assert v.buy_ox(hid, rec.id)
    assert h.hh.livestock == oxen + 1 and h.hh.store_kg < store
    assert any(e.get("what") == "oxen" and e.get("record") == rec.id for e in v.econ.log)
    h.hh.store_kg = 0
    assert not v.buy_ox(hid, rec.id)                       # no grain, no ox


def test_the_reeve_lends_from_the_lords_barn_as_a_debt_to_the_lord(run):
    from history_engine.people import resolver
    v = copy.deepcopy(run)
    hid, p = _head(v)
    v.settlement.lord_store_kg = 20000.0
    v.state.pop("reeve", None)                  # the custom alone (a reeve's own choice is in test_reeve.py)
    store = v.houses[hid].hh.store_kg
    rec = v.add_record(Record("", v.end, "decision", "everyday", "asks the reeve (test)", p.id, cause=["start"]))
    resolver.manor_loan(v, p, v.end, rec)
    assert rec.outcome == "lent"
    assert v.houses[hid].hh.store_kg > store and v.settlement.lord_store_kg < 20000
    assert any(o.kind == "debt" and o.to == v.state["lord_house"] for o in v.econ.household(hid).obligations)
    v.settlement.lord_store_kg = 0.0                        # an empty barn: nothing to lend
    rec2 = v.add_record(Record("", v.end, "decision", "everyday", "asks again (test)", p.id, cause=["start"]))
    resolver.manor_loan(v, p, v.end, rec2)
    assert rec2.outcome == "refused"
