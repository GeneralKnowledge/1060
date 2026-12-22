"""Blocked borrowing (credit.py): a refusal shuts that door, as the household knows it.

- refused, the household gets nothing from that answer: no grain, no debt, no other lender stepping in;
- it cannot ask that lender again (borrow / ask_help / ask_the_reeve are not on offer), and its next hungry
  choices are made from what is left, citing the refusal where it weighed;
- the door opens again only on a change the household can see: a harvest with nothing overdue to that lender, a
  kindness from them, a new reeve; the next loan cites what opened it;
- whom to ask is chosen from what the household has seen of a barn, not the barn: a neighbour never seen is
  not asked, and one whose barn has emptied since says he has nothing to spare;
- all of it repeats exactly from the seed."""
import copy

import pytest

from history_engine.people import credit, resolver
from history_engine.people.village import Ctx, Record, Village, load_pack

PACK = load_pack("england_1066")


@pytest.fixture(scope="module")
def base():
    return Village(PACK, 1, 1066, [], end="1068-12", domesday=None).run()


def _pair(v):
    u = v.end
    hs = [v.head_of(h) for h in sorted(v.houses) if v.head_of(h) and h != v.state["lord_house"]
          and v.houses[h].hh.cls not in ("slave", "lord") and v.head_of(h).present(u) and not v.head_of(h).away]
    return hs[0], hs[1]


def _ask(v, a, t, action, response, i=0):
    """a asks t (borrow or ask_help) and t is made to give `response`."""
    v.pack = copy.deepcopy(v.pack)
    v.pack["action"][action]["base"] = 50.0
    for r in v.pack["action"][action]["response"]:
        r["base"] = 50.0 if r["id"] == response else -50.0
    v.houses[t.household].hh.store_kg += 5000.0
    v.credit.seen[(a.household, t.household)] = (v.end, 12, "start")      # and a saw his full barn
    sit = v.work._situation("hunger", a, t, ["h.food"])
    rec = resolver.resolve(v, sit, v.end + i)
    assert rec.action == action and rec.response == response
    return rec


def _debts(v, hid):
    return sorted((o.to, round(o.amount, 1)) for o in v.econ.household(hid).obligations if o.kind == "debt")


def test_refused_means_nothing_from_anyone_and_the_door_is_shut(base):
    v = copy.deepcopy(base)
    a, t = _pair(v)
    store, debts = v.houses[a.household].hh.store_kg, _debts(v, a.household)
    rec = _ask(v, a, t, "borrow", "refuse")
    assert v.houses[a.household].hh.store_kg == store and _debts(v, a.household) == debts   # no silent fallback
    assert v.credit.closed[(a.household, t.household)]["record"] == rec.id
    ctx = Ctx(v, v.end + 1, a, t)
    assert ctx.get("credit.closed") == 1
    # neither asking for a loan nor asking for help is on offer from him now
    sit = v.work._situation("hunger", a, t, ["h.food"])
    offered = {o["id"] for o in sit.options}
    assert not offered & {"borrow", "ask_help"} and offered          # what is left: the reeve, selling, going...
    nxt = resolver.resolve(v, sit, v.end + 2)
    assert nxt.action not in ("borrow", "ask_help")


def test_turned_away_when_asking_for_help_shuts_the_same_door(base):
    v = copy.deepcopy(base)
    a, t = _pair(v)
    _ask(v, a, t, "ask_help", "refuse")
    assert v.credit.is_closed(a.household, t.household, v.end + 1)


def test_the_door_opens_only_on_a_change_the_household_can_see(base):
    v = copy.deepcopy(base)
    a, t = _pair(v)
    ref = _ask(v, a, t, "borrow", "refuse")
    u = v.end + 1
    assert v.credit.is_closed(a.household, t.household, u)                  # nothing has changed
    # an overdue debt to him keeps it shut even after a harvest
    old = v.add_record(Record("", u, "economy", "everyday", "an old loan (test)", t.id, a.id, ["start"]))
    v.cons.obligation(a.household, t.household, "debt", 300.0, old.id, u // 12 - 2)
    hv = v.add_record(Record("", u + 1, "economy", "everyday", "The harvest is in (test).", cause=["start"]))
    v.state["harvest_at"], v.state["harvest#rec"] = u + 1, hv.id
    assert v.credit.is_closed(a.household, t.household, u + 2)
    # paid off: now the harvest opens it, and the log says so
    for o in v.econ.household(a.household).obligations:
        if o.to == t.household:
            o.amount = 0.0
    assert not v.credit.is_closed(a.household, t.household, u + 2)
    last = v.credit.log[-1]
    assert last["what"] == "reopened" and last["record"] == hv.id and ref.id != hv.id
    # and the next loan from him cites what opened the door
    lent = _ask(v, a, t, "borrow", "lend", i=3)
    assert hv.id in lent.cause


def test_a_kindness_since_opens_the_door(base):
    v = copy.deepcopy(base)
    a, t = _pair(v)
    _ask(v, a, t, "borrow", "refuse")
    kind = v.add_record(Record("", v.end + 1, "everyday", "relationships", "a gift (test)", t.id, a.id, ["start"]))
    v.cons.memory(a, "gratitude", t.id, kind.id, 0.6, "helped us")
    a.memories[-1].unit = v.end + 1
    assert not v.credit.is_closed(a.household, t.household, v.end + 1)
    assert v.credit.log[-1]["record"] == kind.id


def test_the_lords_barn_shuts_and_opens_with_a_new_reeve(base):
    v = copy.deepcopy(base)
    a, _ = _pair(v)
    v.settlement.lord_store_kg = 20000.0
    ask = v.add_record(Record("", v.end, "decision", "everyday", "asks the reeve (test)", a.id, cause=["start"]))
    v.state["reeve"] = "gen:test:reeve"
    v.credit.refuse(a.household, credit.MANOR, ask, v.end, "the reeve refused")
    assert Ctx(v, v.end + 1, a, None).get("credit.manor") == 1
    sit = v.work._situation("hunger_alone", a, None, ["h.food"])
    assert sit is None or "ask_the_reeve" not in {o["id"] for o in sit.options}
    v.state["reeve"] = None                                    # the reeve who refused is gone
    assert not v.credit.is_closed(a.household, credit.MANOR, v.end + 1)


def test_the_same_seed_shuts_and_opens_the_same_doors():
    pk = copy.deepcopy(PACK)
    pk["population"]["households"] = 30
    a = Village(pk, 3, 1066, [], end="1072-12", domesday=None).run()
    b = Village(pk, 3, 1066, [], end="1072-12", domesday=None).run()
    assert a.credit.log == b.credit.log and a.credit.log
    assert [(r.id, r.text) for r in a.records] == [(r.id, r.text) for r in b.records]


def test_whom_to_ask_is_what_the_household_has_seen_not_the_barn(base):
    v = copy.deepcopy(base)
    a, t = _pair(v)
    v.houses[t.household].hh.store_kg += 5000.0                  # his barn is full...
    v.credit.seen.pop((a.household, t.household), None)          # ...but no one of a's household has seen it
    ctx = Ctx(v, v.end + 1, a, t)
    assert ctx.get("credit.spare") == 0
    sit = v.work._situation("hunger", a, t, ["h.food"])
    assert not {o["id"] for o in sit.options} & {"borrow", "ask_help"}
    v.credit.seen[(a.household, t.household)] = (v.end, 9, "start")   # once seen, he can be asked
    sit = v.work._situation("hunger", a, t, ["h.food"])
    assert {"borrow", "ask_help"} <= {o["id"] for o in sit.options}


def test_a_stale_view_meets_an_empty_barn(base):
    """a believes t has grain to spare; t's barn has emptied since. t says so (he knows his own barn), a's view
    falls to nothing, no grain or debt passes, no grudge is formed, and the door stays shut until a harvest."""
    v = copy.deepcopy(base)
    a, t = _pair(v)
    v.houses[t.household].hh.store_kg = 0.0
    v.credit.seen[(a.household, t.household)] = (v.end, 8, "start")
    v.pack = copy.deepcopy(v.pack)
    v.pack["action"]["borrow"]["base"] = 50.0
    store, debts = v.houses[a.household].hh.store_kg, _debts(v, a.household)
    grudges = len([m for m in a.memories if m.kind == "grievance"])
    sit = v.work._situation("hunger", a, t, ["h.food"])
    rec = resolver.resolve(v, sit, v.end)
    assert rec.action == "borrow" and rec.response == "nothing_to_spare"
    assert v.houses[a.household].hh.store_kg == store and _debts(v, a.household) == debts
    assert len([m for m in a.memories if m.kind == "grievance"]) == grudges
    assert v.credit.seen[(a.household, t.household)][1:] == (0, rec.id)
    assert v.credit.closed[(a.household, t.household)]["record"] == rec.id
    assert v.credit.log[-1]["why"] == "nothing to spare"
