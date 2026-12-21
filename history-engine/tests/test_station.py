"""Standing that grows out of behaviour: a name in the village (many neighbours, each on their own grounds,
thinking the same), heard by newcomers; a reeve chosen on the lord's own view of the men; a debt paid in full
recorded as a word kept."""
import copy

import pytest

from history_engine.people import resolver
from history_engine.people.village import Record, Village, load_pack, unit

PACK = load_pack("england_1066")


@pytest.fixture(scope="module")
def base():
    return Village(PACK, 1, 1066, [], end="1072-11", domesday=None).run()


def _adults(v):
    u = v.end
    return [p for p in sorted(v.people.values(), key=lambda q: q.id) if p.present(u) and p.age(u) >= 16]


def test_a_name_grows_from_many_views_and_newcomers_hear_it(base):
    v = copy.deepcopy(base)
    u = unit(1072, 12)
    adults = _adults(v)
    q = next(p for p in adults if p.id != v.state["lord"])
    others = [p for p in adults if p is not q]
    need = max(v.pack["names"]["min"], v.pack["names"]["share"] * len(adults))
    work = v.add_record(Record("", u - 3, "economy", "work", "good work (test)", q.id, cause=["start"]))
    # fewer than enough think it: no name
    for p in others[: int(need) - 1]:
        v.cons.memory(p, "good_work", q.id, work.id, 0.6, "did good work (test)")
    q.flags.pop("name:skilled", None)
    v.names(u)
    assert not q.flags.get("name:skilled")
    for p in others[int(need) - 1: int(need) + 2]:
        v.cons.memory(p, "good_work", q.id, work.id, 0.6, "did good work (test)")
    v.names(u)
    rec = next(r for r in v.records if r.target == q.id and "has a name in the village" in r.text
               and "good hand at the work" in r.text)
    assert work.id in rec.cause and q.flags["name:skilled#rec"] == rec.id
    # the lord hears it as it forms; a lord who has not (new to the manor) hears it while the name stands
    lord = v.people[v.state["lord"]]
    assert any(m.kind == "name_skilled" and m.about == q.id and m.record == rec.id for m in lord.memories)
    lord.memories = [m for m in lord.memories if m.about != q.id]
    v.names(u + 12)
    assert any(m.kind == "name_skilled" and m.about == q.id and m.record == rec.id for m in lord.memories)
    # a newcomer arriving later hears it, as hearsay
    arr = v.add_record(Record("", u, "economy", "lordship", "a tenant comes (test)", cause=["start"]))
    p = resolver.incomer(v, "tenant", u, arr, None)
    assert any(m.kind == "name_skilled" and m.about == q.id and m.record == rec.id for m in p.memories)
    # and the name fades when the views behind it fade
    for o in others:
        o.memories = [m for m in o.memories if not (m.about == q.id and m.kind == "good_work")]
    v.names(u + 12)
    assert not q.flags.get("name:skilled")
    assert any("good hand at the work; the name has faded" in r.text and r.target == q.id for r in v.records)


def test_the_lord_asks_the_man_he_thinks_reliable_to_be_reeve(base):
    v = copy.deepcopy(base)
    u = v.end
    v.state.pop("reeve", None)
    lord = v.people[v.state["lord"]]
    heads = [v.head_of(h) for h in sorted(v.houses) if v.head_of(h) and h != v.state["lord_house"]]
    k = v.pack["reeve"]
    x = next(p for p in heads if p.sex == "m" and k["age"][0] <= p.age(u) <= k["age"][1] and p.occupation not in k["not"]
             and p.present(u))
    rank = [c[1].id for c in v.reeve_candidates(u)].index(x.id)
    paid = v.add_record(Record("", u - 6, "decision", "everyday", "repays (test)", x.id, lord.id, ["start"]))
    v.cons.memory(lord, "kept_word", x.id, paid.id, 1.0, "paid back what was owed (test)")
    v.cons.memory(lord, "good_work", x.id, paid.id, 1.0, "good work (test)")
    v.cons.memory(lord, "saw_plenty", x.id, paid.id, 1.0, "a full barn (test)")
    cands = v.reeve_candidates(u)
    assert [c[1].id for c in cands].index(x.id) < rank or rank == 0     # the lord now thinks better of him
    n = len(v.records)
    v.choose_reeve(u)
    offers = [r for r in v.records[n:] if r.situation == "offered_reeve"]
    assert offers and offers[0].actor == cands[0][1].id
    x_offer = [r for r in offers if r.actor == x.id]
    assert cands[0][1].id != x.id or paid.id in x_offer[0].cause    # the lord's reason: what he saw of the man
    assert offers[0].actor == x.id, "the man the lord thinks best is not asked first"
    if offers[0].action == "accept_reeve":
        assert v.state["reeve"] == x.id and "is chosen as reeve" in offers[0].text
        # his own week-work is remitted while he serves
        d = v.work.demands(u, 3)
        assert d.get((x.household, "demesne"), 0.0) == 0.0 or v.houses[x.household].hh.cls in ("bordar", "cottar")
    else:
        assert x.flags.get("declined_reeve") and (len(offers) == 1 or offers[1].actor != x.id)


def test_a_debt_paid_in_full_is_a_word_kept(base):
    v = copy.deepcopy(base)
    u = v.end
    a, t = [v.head_of(h) for h in sorted(v.houses) if v.head_of(h) and h != v.state["lord_house"]][:2]
    loan = v.add_record(Record("", u - 6, "decision", "everyday", "borrows (test)", a.id, t.id, ["start"]))
    resolver.add_debt(v, a.household, t.household, 2 * v.pm, u - 6, loan.id, "loan", 6)
    v.houses[a.household].hh.store_kg += 50 * v.pm
    rec = v.add_record(Record("", u, "decision", "everyday", "pays back (test).", a.id, t.id, [loan.id]))
    resolver.repay(v, a, t, rec)
    assert "keeps" in rec.text and "word" in rec.text
    assert any(m.kind == "kept_word" and m.about == a.id and m.record == rec.id for m in t.memories)
