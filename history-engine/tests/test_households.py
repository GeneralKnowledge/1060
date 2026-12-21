"""Households as living units: membership, marriage, splitting, inheritance, and the choices not taken.

Each test runs the generated village (Ashford stand-in, no Domesday) and checks one link: an event changes who
lives in which household, what land and food it has, and the record says why."""
import copy

import pytest

from history_engine.people.village import Record, Village, load_pack

PACK = load_pack("england_1066")


@pytest.fixture(scope="module")
def runs():
    return [Village(PACK, s, 1066, [], end="1090-12", domesday=None).run() for s in (1, 2, 3)]


def _kill(v, p, u):
    rec = v.add_record(Record("", u, "life", "family", f"{p.name} dies (test).", p.id, None, ["start"],
                              involved=[p.id]))
    v.die(p, u, "in the test", rec)
    return rec


def _with_married_child_elsewhere(v, u):
    """A head whose grown child lives in another household of the village."""
    for hid in sorted(v.houses):
        head = v.head_of(hid)
        if head is None or v.houses[hid].hh.land_acres < 2:
            continue
        kids = [v.people[c] for c in head.children if v.people[c].present(u) and v.people[c].age(u) >= 14
                and v.people[c].household != hid and v.people[c].household in v.houses]
        if kids:
            return hid, head
    return None, None


def test_marriage_moves_the_bride(runs):
    n = 0
    for v in runs:
        for r in v.records:
            if " leaves " in r.text and " and moves into " in r.text:
                wife, husband = v.people[r.actor], v.people[r.target]
                n += 1
                assert wife.flags.get("married#rec"), "her marriage is not remembered as the cause of her new life"
                if wife.alive(r.unit + 1) and wife.household == husband.household and wife.present(v.end):
                    assert wife.id in v.houses[wife.household].hh.people
    assert n >= 3


def test_married_sons_set_up_their_own_households(runs):
    splits = [(v, r) for v in runs for r in v.records if r.situation == "crowded_house"
              and (r.action == "seek_own_holding" or r.response == "grant")]
    assert splits, "no married son ever left his father's roof"
    for v, r in splits:
        moved = [e for e in v.econ.log if e.get("record") == r.id]
        assert moved, "the split moved nothing in the economy"
        new = {e.get("to") or e.get("household") for e in moved} - {v.people[r.target].household}
        assert new & set(v.houses), f"{r.id} made no household"


def test_holding_passes_to_an_heir_in_another_household():
    for seed, end in ((3, "1075-12"), (1, "1080-12"), (2, "1080-12"), (4, "1085-12")):
        v = Village(PACK, seed, 1066, [], end=end, domesday=None).run()
        u = v.end
        hid, head = _with_married_child_elsewhere(v, u)
        if hid:
            break
    assert hid, "no head with a grown child elsewhere"
    land = v.houses[hid].hh.land_acres
    for m in [m for m in v.members(hid) if m.age(u) >= 14 and m.id != head.id]:
        _kill(v, m, u)
    death = _kill(v, head, u)
    passed = [r for r in v.records if r.cause and r.cause[0] == death.id and " inherits " in r.text]
    assert len(passed) == 1
    heir = v.people[passed[0].actor]
    assert heir.id in head.children
    assert v.houses[hid].hh.land_acres == 0
    assert v.houses[heir.household].hh.land_acres >= land - 0.01
    if heir.flags.get("married#rec"):
        assert heir.flags["married#rec"] in passed[0].cause       # the marriage that carried the land
    assert all(m.household == heir.household for m in v.members(hid)) or not v.members(hid)


def test_widow_keeps_the_holding():
    v = Village(PACK, 3, 1066, [], end="1075-12", domesday=None).run()
    u = v.end
    for hid in sorted(v.houses):
        head = v.head_of(hid)
        if head and head.sex == "m" and head.spouse and v.people[head.spouse].present(u) \
                and v.people[head.spouse].household == hid and v.houses[hid].hh.land_acres >= 2:
            break
    else:
        pytest.skip("no married head with land")
    land = v.houses[hid].hh.land_acres
    death = _kill(v, head, u)
    assert not [r for r in v.records if r.cause and r.cause[0] == death.id and " inherits " in r.text]
    assert v.houses[hid].hh.land_acres == land
    assert v.people[head.spouse].household == hid               # she stays on the holding (a grown son may head it)


def test_with_no_heir_the_land_goes_back_to_the_lord():
    for seed in (3, 1, 2, 4):           # a seed with a childless head holding land (which seed has one shifts)
        v = Village(PACK, seed, 1066, [], end="1075-12", domesday=None).run()
        u = v.end
        hid = next((h for h in sorted(v.houses) if v.head_of(h) and v.houses[h].hh.land_acres >= 2
                    and not any(v.people[c].alive(u) for c in v.head_of(h).children)), None)
        if hid:
            head = v.head_of(hid)
            break
    else:
        pytest.skip("no childless head with land")
    demesne = v.econ.settlements[v.sid].demesne_acres
    land = v.houses[hid].hh.land_acres
    for m in [m for m in v.members(hid) if m.age(u) >= 14 and m.id != head.id]:
        _kill(v, m, u)
    _kill(v, head, u)
    assert v.houses[hid].hh.land_acres == 0
    assert v.econ.settlements[v.sid].demesne_acres == pytest.approx(demesne + land)


def test_decisions_say_what_was_passed_over_and_why(runs):
    dec = [r for v in runs for r in v.records if r.kind == "decision" and len(r.considered) > 1]
    assert dec
    assert sum(1 for r in dec if r.not_taken) == len(dec)
    assert any("the moment went the other way" in r.not_taken for r in dec)      # chance is named as chance
    assert any(r.could_not for r in dec)                                          # options that were out of reach


def test_leaving_takes_a_mouth_and_hands_from_the_household(runs):
    n = 0
    for v in runs:
        for p in v.people.values():
            if p.away and p.flags.get("left_record") and p.alive(v.end) and p.household in v.houses:
                n += 1
                assert p.id not in v.houses[p.household].hh.people
    assert n >= 1


def test_a_birth_cites_the_marriage_it_depends_on():
    """No marriage, no child: the birth record names the parents' marriage among its causes, typed as social."""
    from history_engine.people import generator
    v = Village(PACK, 1, 1066, [], end="1090-12", domesday=None).run()
    by = {r.id: r for r in v.records}
    births = [r for r in v.records if " have a " in r.text and r.unit > v.start + 12]
    assert births
    cited = [r for r in births if any(c in by and r.actor in by[c].involved for c in r.cause)]
    assert len(cited) >= 0.8 * len(births)
    for r in v.records:
        assert set(r.cause_types.values()) <= set(generator.CAUSE_KINDS)
        assert set(r.cause_types) <= set(r.cause)
