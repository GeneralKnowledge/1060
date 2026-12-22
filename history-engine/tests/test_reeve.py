"""The reeve's office as decisions with consequences, end to end, each against its counterfactual:
a hungry asker -> the reeve refuses -> no loan, and a grudge against him (no reeve: the custom lends);
week-work missed -> the reeve lets it pass -> no arrears (counted: arrears citing his decision);
the account -> kept back and found -> fined, dismissed, a cheat in the lord's eyes, likelier to leave;
the term ends -> a former reeve with a clean name is weighed for it again."""
import copy

import pytest

from history_engine.people import mind, reeve, resolver
from history_engine.people.village import Record, Village, load_pack

PACK = load_pack("england_1066")


@pytest.fixture(scope="module")
def base():
    return Village(PACK, 1, 1066, [], end="1070-12", domesday=None).run()


def _heads(v):
    u = v.end
    return [v.head_of(h) for h in sorted(v.houses) if v.head_of(h) and h != v.state["lord_house"]
            and v.houses[h].hh.cls not in ("slave", "lord") and v.head_of(h).present(u) and not v.head_of(h).away
            and v.head_of(h).sex == "m"]


def _has(p, kind, about, rid):
    return any(m.kind == kind and m.about == about and m.record == rid for m in p.memories)


def _force(v, action, base=50.0):
    v.pack = copy.deepcopy(v.pack)
    v.pack["action"][action]["base"] = base


def _stage(base):
    v = copy.deepcopy(base)
    hs = _heads(v)
    k = v.pack["manor_loan"]
    r = hs[0]
    other = next(p for p in hs[1:] if v.lord_view(p, k["distrust"])[0] < k["distrust_at"])   # not marked by the lord
    v.state["reeve"] = r.id
    rec = v.add_record(Record("", v.end, "decision", "ambition", "is chosen reeve (test)", r.id, cause=["start"]))
    r.flags["reeve"], r.flags["reeve#rec"] = v.end, rec.id
    v.settlement.lord_store_kg = max(v.settlement.lord_store_kg, 20000)
    for (dh, ch) in list(v.debts):
        if dh == other.household:
            for ob in v.houses[dh].hh.obligations:
                ob.amount = 0.0
    return v, r, other


def _ask(v, p):
    return v.add_record(Record("", v.end, "decision", "everyday", f"{p.name} asks the reeve (test).", p.id, cause=["start"]))


def test_the_reeve_refuses_an_asker_and_is_resented(base):
    v, r, other = _stage(base)
    no_reeve = copy.deepcopy(v)
    no_reeve.state.pop("reeve")
    _force(v, "refuse_the_asker")
    ask = _ask(v, other)
    before = v.houses[other.household].food()
    resolver.manor_loan(v, other, v.end, ask)
    assert ask.outcome == "refused" and v.houses[other.household].food() == pytest.approx(before), ask.text
    recs = v.records if isinstance(v.records, list) else list(v.records.values())
    dec = next(x for x in reversed(recs) if x.situation == "reeve_lends")
    assert ask.id in dec.cause and dec.action == "refuse_the_asker"
    assert _has(other, "grievance", r.id, dec.id)

    ask2 = _ask(no_reeve, other)                       # no reeve: the manor's custom lends
    resolver.manor_loan(no_reeve, other, no_reeve.end, ask2)
    assert ask2.outcome == "lent"


def test_missed_week_work_let_pass_is_not_owed(base):
    v, r, other = _stage(base)
    counted = copy.deepcopy(v)
    _force(v, "let_it_pass")
    dec = reeve.arrears(v, other, 30, ["start"], v.end)
    assert dec.action == "let_it_pass" and _has(other, "gratitude", r.id, dec.id)
    _force(counted, "count_arrears")
    dec2 = reeve.arrears(counted, counted.people[other.id], 30, ["start"], counted.end)
    assert dec2.action == "count_arrears" and _has(counted.people[other.id], "grievance", r.id, dec2.id)


def test_a_short_account_found_puts_him_out(base):
    v, r, other = _stage(base)
    _force(v, "keep_some_back")
    v.pack["reeve"]["find_short"] = 10.0
    lord = v.people[v.state["lord"]]
    store = v.houses[r.household].food()
    r.standing = max(r.standing, 0.5)                  # some standing to lose (the generated man may have none)
    standing = r.standing
    reeve.michaelmas(v, v.end)
    assert v.state.get("reeve") is None and not r.flags.get("reeve") and r.flags.get("dismissed_reeve")
    found = r.flags["dismissed_reeve#rec"]
    assert _has(lord, "cheated", r.id, found)
    assert mind.reputation(v.pack, lord, r.id, "cheat")[0] > 0.3
    assert v.houses[r.household].food() < store and r.standing < standing
    # the lord's view of him, never the truth, now keeps him from the office
    assert r.id not in [p.id for _, p, _ in v.reeve_candidates(v.end)[:3]] or \
        [s for s, p, _ in v.reeve_candidates(v.end) if p.id == r.id][0] < \
        [s for s, p, _ in v.reeve_candidates(v.end)][0]


def test_an_honest_term_ends_and_counts_for_him(base):
    v, r, other = _stage(base)
    _force(v, "render_true")
    lord = v.people[v.state["lord"]]
    r.flags["reeve"] = v.end - v.pack["reeve"]["term"]
    clean = copy.deepcopy(v)
    reeve.michaelmas(v, v.end)
    assert mind.strongest(lord, "served_well", r.id) is not None and mind.reputation(v.pack, lord, r.id, "reliable")[0] > 0.3
    assert v.state.get("reeve") is None and r.flags.get("former_reeve") and not r.flags.get("reeve")
    score = {p.id: s for s, p, _ in v.reeve_candidates(v.end)}
    why = {p.id: w for _, p, w in v.reeve_candidates(v.end)}
    assert r.flags["former_reeve#rec"] in why[r.id]
    clean.state.pop("reeve")                           # counterfactual: the same man, never having served
    clean.people[r.id].flags.pop("reeve", None)
    assert score[r.id] > {p.id: s for s, p, _ in clean.reeve_candidates(clean.end)}[r.id]


def test_a_dismissed_reeve_keeps_away_from_the_lords_barn(base):
    """Put out of the office for a short account, he is slow to go cap in hand to the new reeve for the lord's grain."""
    picks = {False: 0, True: 0}
    hs = _heads(base)[:6]
    for p0, dismissed, i in [(p, d, i) for p in hs for d in (False, True) for i in range(6)]:
        v = copy.deepcopy(base)
        p = v.people[p0.id]
        if dismissed:
            rec = v.add_record(Record("", v.end, "decision", "work", "is put out of the reeve's office (test)", p.id,
                                      cause=["start"]))
            p.flags["dismissed_reeve"], p.flags["dismissed_reeve#rec"] = v.end, rec.id
        sit = v.work._situation("hunger_alone", p, None, ["h.food"])
        if sit is None:
            continue
        rec = resolver.resolve(v, sit, v.end + i)
        picks[dismissed] += rec is not None and rec.action == "ask_the_reeve"
    assert picks[False] > picks[True], picks
