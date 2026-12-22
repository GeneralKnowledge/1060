"""Everyday rumours (rumour.py): what happened, what was said, what is believed and what is done, kept apart.

- a telling is its own entry, citing what the teller's view rests on; it can grow, be half heard (a thief heard as
  a cheat) or be pinned on the wrong one of a household, and the listener's belief is then wrong;
- beliefs, never the truth, move choices: a household is shunned for one of its own, a loan refused to a man
  thought a cheat, a hand leaves a master he has heard is a cheat, a household stays home on word of an empty
  market;
- a household can act on wrong word and pay for it: it stays home while the market has grain, and its food
  thereafter cites that choice;
- all of it repeats from the seed."""
import copy

import pytest

from history_engine.people import generator, mind, rumour
from history_engine.people.village import Ctx, Record, Village, load_pack

PACK = load_pack("england_1066")


def _pack(**rum):
    pk = copy.deepcopy(PACK)
    pk["rumour"].update(rum)
    return pk


@pytest.fixture(scope="module")
def talky():
    """A village where tellings go wrong often, so there are plenty to look at."""
    return Village(_pack(half_heard=0.3, mixed_up=0.3), 1, 1066, [], end="1075-12", domesday=None).run()


@pytest.fixture(scope="module")
def base():
    return Village(PACK, 1, 1066, [], end="1068-12", domesday=None).run()


def _score(v, actor, other, action, response):
    opt = next(r for r in v.pack["action"][action]["response"] if r["id"] == response) | {"id": response}
    _, considered, _ = mind.decide(v, actor, [opt], Ctx(v, v.now, actor, other), ("test",))
    return considered[0][1]


def _find(v, sid, a, t):
    s = next(x for x in v.pack["situation"] if x["id"] == sid)
    c = Ctx(v, v.now, a, t)
    return sum(w * c.num(p) for p, w in s.get("find_weight", {}).items())


def _two_houses(v):
    u = v.end
    hs = [h for h in sorted(v.houses) if h != v.state["lord_house"] and v.houses[h].hh.cls not in ("slave", "lord")
          and len([m for m in v.members(h) if m.present(u) and m.age(u) >= 14]) >= 2 and v.head_of(h)]
    a = v.head_of(hs[0])
    other = next(m for m in v.members(hs[1]) if m is not v.head_of(hs[1]) and m.age(u) >= 14)
    return a, v.head_of(hs[1]), other


def test_what_was_said_is_kept_apart_from_what_happened_and_what_is_believed(talky):
    v = talky
    ids = {r.id: r for r in v.records}
    told = v.rumour.told
    assert {"as heard", "grown", "half heard", "mixed up"} <= {t["change"] for t in told}
    for t in told[:300]:
        # the telling cites what the teller's view rests on (a record of what happened, or an earlier telling)
        assert t["record"] in ids or t["record"] == t["source"]
        if t["record"] in ids and t["record"] != t["source"] and t["source"]:
            assert t["source"] in ids[t["record"]].cause
    half = [t for t in told if t["change"] == "half heard"]
    assert all(t["heard_kind"] == v.pack["rumour"]["half"][t["kind"]] for t in half)
    mixed = [t for t in told if t["change"] == "mixed up"]
    assert all(t["heard_about"] != t["about"] for t in mixed)
    # the misled listener now believes it of the wrong one, and that memory is marked untrue (for reading only)
    wrong = [m for t in mixed for m in v.people[t["listener"]].memories
             if m.record == t["record"] and m.about == t["heard_about"]]
    assert wrong and all(not m.true for m in wrong)
    assert all(f"takes it of {v.people[t['heard_about']].name}" in ids[t["record"]].text for t in mixed)


def test_a_household_is_shunned_for_what_is_heard_of_one_of_its_own(base):
    v = copy.deepcopy(base)
    a, head, other = _two_houses(v)
    before = {s: _find(v, s, a, head) for s in ("hunger", "laid_up", "neighbourly")}
    rec = v.add_record(Record("", v.end, "life", "relationships", "talk (test)", None, a.id, ["start"]))
    v.cons.memory(a, "heard_thief", other.id, rec.id, 0.8, "they say his brother steals")
    v.cons.memory(a, "heard_cheat", other.id, rec.id, 0.8, "and cheats")
    c = Ctx(v, v.end, a, head)
    assert c.num("rep.thief") == 0 and c.num("hrep.thief") > 0          # nothing against the head himself
    assert generator.provenance(v, "hrep.thief", a, head)[0] == rec.id
    for s, b in before.items():
        assert _find(v, s, a, head) < b, s


def test_a_loan_is_refused_to_a_man_thought_a_cheat(base):
    v = copy.deepcopy(base)
    lender, borrower, _ = _two_houses(v)
    clean = _score(v, lender, borrower, "borrow", "lend"), _score(v, lender, borrower, "ask_help", "lend")
    v.cons.memory(lender, "heard_cheat", borrower.id, "start", 0.8, "they say he cheats")
    assert _score(v, lender, borrower, "borrow", "lend") < clean[0]
    assert _score(v, lender, borrower, "ask_help", "lend") < clean[1]


def test_a_hand_leaves_a_master_he_has_heard_is_a_cheat(base):
    v = copy.deepcopy(base)
    master, hand, _ = _two_houses(v)
    stay = _score(v, hand, master, "keep_on_hand", "work_for_him")
    go = _score(v, hand, master, "keep_on_hand", "go_elsewhere")
    assert stay > go                                                   # with nothing heard, he stays
    v.cons.memory(hand, "heard_cheat", master.id, "start", 0.9, "they say he cheats his hands")
    v.cons.memory(hand, "heard_violent", master.id, "start", 0.9, "and beats them")
    assert _score(v, hand, master, "keep_on_hand", "go_elsewhere") > _score(v, hand, master, "keep_on_hand", "work_for_him")


def _hungry(v):
    u = v.end
    h = next(h for h in sorted(v.houses) if h != v.state["lord_house"] and v.houses[h].hh.cls not in ("slave", "lord")
             and v.head_of(h) and v.head_of(h).present(u))
    v.houses[h].hh.goods_kg += 500.0
    return h, v.head_of(h)


def test_word_of_an_empty_market_keeps_a_household_home_while_the_market_has_grain(base):
    v = copy.deepcopy(base)
    v.pack = copy.deepcopy(v.pack)
    v.pack["action"]["keep_from_market"]["base"] = 50.0
    hid, head = _hungry(v)
    mid = rumour.nearest_market(v)
    assert mid
    # without word of the market, a household short of food just goes
    assert not v.market._stays_home(hid, head, mid, v.end)
    told = v.add_record(Record("", v.end, "life", "everyday", "a neighbour says there is no grain (test)", None, head.id, ["start"]))
    v.cons.memory(head, "heard_no_grain", mid, told.id, 0.9, "they say there is no grain")
    assert Ctx(v, v.end, head).num("news.no_grain") > 0
    assert v.market._stays_home(hid, head, mid, v.end)
    dec = v.records[-1]
    assert dec.action == "keep_from_market" and told.id in dec.cause         # what he did rests on what he heard
    act = v.rumour.acted[-1]
    assert act["record"] == dec.id and act["household"] == hid
    # the market has grain all the same: he acted on word that was wrong, and his household's food now cites it
    assert act["market_had_kg"] > 0
    assert generator.provenance(v, "h.food", head, None)[0] == dec.id


def test_a_trip_that_finds_grain_ends_the_rumour_for_the_one_who_went(base):
    v = copy.deepcopy(base)
    hid, head = _hungry(v)
    mid = rumour.nearest_market(v)
    v.cons.memory(head, "heard_no_grain", mid, "start", 0.9, "they say there is no grain")
    rec = v.add_record(Record("", v.end, "economy", "everyday", "buys (test)", head.id, None, ["start"]))
    v.rumour.saw_market(head, mid, rec, {"qty": 20.0}, 1.0)
    assert rumour.news(v, head, mid, "no_grain")[0] == 0
    v.rumour.saw_market(head, mid, rec, {"qty": 3.0, "could_not_afford": True}, 1.0)
    assert rumour.news(v, head, mid, "dear")[0] > 0          # beyond his purse, he calls it dear


def test_tellings_repeat_from_the_seed():
    a = Village(PACK, 2, 1066, [], end="1070-12", domesday=None).run()
    b = Village(PACK, 2, 1066, [], end="1070-12", domesday=None).run()
    assert a.rumour.told == b.rumour.told and a.rumour.acted == b.rumour.acted
    assert a.rumour.told
