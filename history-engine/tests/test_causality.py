"""The three chains asked for end to end (review of 2026-12-21): an accusation tried at the court and what the
verdict goes on to change; a debt that worsens a household's lot until someone decides to leave and goes; a
poacher caught, whose name then follows him, but only into the minds of those who saw it or were told.

Each test builds the case on a real run of the village, then compares the same people with and without the cause
(a counterfactual on a copy), so a link only counts if the later choice depends on it."""
import copy

import pytest

from history_engine.people import generator, mind, resolver
from history_engine.people.village import Ctx, Record, Village, load_pack

PACK = load_pack("england_1066")


@pytest.fixture(scope="module")
def base():
    return Village(PACK, 1, 1066, [], end="1075-12", domesday=None).run()


def _heads(v):
    u, lord = v.end, v.state.get("lord_house")
    out = []
    for hid in sorted(v.houses):
        p = v.head_of(hid)
        if p and hid != lord and v.houses[hid].hh.cls not in ("slave", "lord") and 18 <= p.age(u) <= 45 \
                and p.present(u):
            out.append(p)
    assert len(out) >= 3, "too few households to stage the case"
    return out


def _scores(v, actor, other, options):
    """The deterministic part of each option's score for `actor` facing `other` (no noise)."""
    _, considered, _ = mind.decide(v, actor, options, Ctx(v, v.end, actor, other), ("test",))
    return dict(considered)


def _responses(v, action):
    return [o for o in v.pack["action"][action]["response"]]


# ---------------------------------------------------------------- 1. accusation -> court -> conviction -> after

def test_accusation_court_conviction_and_what_follows(base):
    v = copy.deepcopy(base)
    v.pack = dict(v.pack, court=dict(v.pack["court"], guilty=0.95))
    u = v.end
    a, t, *_ = _heads(v)
    theft = v.add_record(Record("", u - 2, "decision", "conflict", f"{t.name} takes grain (test).", t.id, a.id, ["start"]))
    t.secrets["theft"] = {"with": a.id, "since": u - 2, "record": theft.id}     # what really happened
    hearers = [m for m in v.members(a.household) if m.age(u) >= 14]
    v.houses[a.household].hh.store_kg += 20000                                 # enough to lend, if they will
    before = copy.deepcopy(v)                                                  # the same village, never tried
    acc = v.add_record(Record("", u, "decision", "conflict", f"{a.name} accuses {t.name} (test).", a.id, t.id,
                              [theft.id], situation="robbed", action="accuse_at_court"))
    resolver.moot(v, a, t, "theft", u, acc)
    # the court process: its judgment is its own record, and it rests on the accusation
    hearing = [r for r in v.records if acc.id in r.cause and "gives judgment" in r.text]
    assert len(hearing) == 1 and hearing[0].cause_types[acc.id] == "institutional"
    # the conviction is the court's sentence, resting on its judgment
    verdict = [r for r in v.records if hearing[0].id in r.cause]
    assert len(verdict) == 1 and verdict[0].cause_types[hearing[0].id] == "institutional"
    verdict = verdict[0]
    assert "guilty" in verdict.text and "fined" in verdict.text, verdict.text
    # the court remembers its own sentence: the next time he is charged, the hearing cites it
    assert v.state["court_roll"][t.id] == [["thief", verdict.id]]
    # the conviction's consequences all cite the judgment
    assert t.flags["thief#rec"] == verdict.id
    assert any(e.get("record") == verdict.id and e.get("kind") == "transfer" for e in v.econ.log), "no fine paid"
    assert t.standing < before.people[t.id].standing
    for m in hearers:
        assert any(x.kind == "thief" and x.about == t.id and x.record == verdict.id for x in m.memories)
    assert any(x.kind == "grievance" and x.about == a.id and x.record == verdict.id for x in t.memories)
    # ...and change later choices: one of the robbed household, asked by the thief for a loan, is less willing
    m = hearers[0]
    after_s = _scores(v, v.people[m.id], v.people[t.id], _responses(v, "borrow"))
    before_s = _scores(before, before.people[m.id], before.people[t.id], _responses(before, "borrow"))
    assert after_s["lend"] < before_s["lend"] and after_s["refuse"] > before_s["refuse"], (before_s, after_s)
    # when the refusal comes, it names the verdict as its reason
    v.p["choice_noise"] = 0.0
    sit = v.work._situation("hunger", v.people[t.id], v.people[m.id], [])
    sit.options = [o for o in sit.options if o["id"] == "borrow"] or pytest.skip("borrowing barred by its requirements")
    resolver.resolve(v, sit, u)
    rec = next(r for r in reversed(v.records) if r.action == "borrow")
    assert rec.response == "refuse", rec.response_why
    assert verdict.id in rec.cause, (rec.cause, rec.response_why)
    # charged again later, the court's hearing rests on its own earlier sentence (its rolls, not the truth)
    acc2 = v.add_record(Record("", u + 1, "decision", "conflict", "accuses again (test)", a.id, t.id, ["start"]))
    resolver.moot(v, a, t, "theft", u + 1, acc2)
    hearing2 = next(r for r in v.records if acc2.id in r.cause and "gives judgment" in r.text)
    assert verdict.id in hearing2.cause


# ---------------------------------------------------------------- 2. debt -> worse off -> decision -> departure

def test_debt_worsens_the_household_and_drives_a_departure(base):
    v = copy.deepcopy(base)
    u = v.end
    hs = _heads(v)
    p = next((x for x in hs if not any(dh == x.household for dh, _ in v.debts)), hs[0])
    lender = next(x for x in hs if x is not p and (p.household, x.household) not in v.debts)
    hid = p.household
    v.houses[hid].hh.store_kg = 0.3 * v.pm * len(v.members(hid))        # a hungry time: little left in the barn
    before = copy.deepcopy(v)                                            # the same hunger, no debt
    loan = v.add_record(Record("", u - 6, "decision", "everyday", f"{p.name} borrows grain (test).", p.id,
                               lender.id, ["start"], situation="hunger", action="borrow"))
    resolver.add_debt(v, hid, lender.household, 24 * v.pm, u - 6, loan.id, "loan", 6)
    # the debt is now part of the household's circumstances, and traceable to the loan
    assert generator.provenance(v, "h.debt", p, None)[0] == loan.id
    assert Ctx(v, u, p, None).num("h.debt") > 0 and Ctx(before, u, before.people[p.id], None).num("h.debt") == 0
    # the decision to leave weighs it: the same man, the same hunger, more inclined to go with the debt on him
    opts = [v.pack["action"][x] | {"id": x} for x in ("migrate", "endure")]
    with_debt = _scores(v, p, None, opts)
    without = _scores(before, before.people[p.id], None, opts)
    assert with_debt["migrate"] - with_debt["endure"] > without["migrate"] - without["endure"], (without, with_debt)
    # the decision, when taken, cites the debt and the departure follows from it
    sit = v.work._situation("hunger_alone", p, None, [generator.provenance(v, "h.debt", p, None)[0]])
    sit.options = [o for o in sit.options if o["id"] == "migrate"] or pytest.skip("migrating barred by its requirements")
    resolver.resolve(v, sit, u)
    rec = next(r for r in reversed(v.records) if r.action == "migrate")
    assert loan.id in rec.cause
    assert p.away == "town" and p.flags["left_record"] == rec.id


# ---------------------------------------------------------------- 3. poaching -> a name -> treated differently

def _catch(v, lord, poacher):
    u = v.end
    hunt = v.add_record(Record("", u, "everyday", "work", f"{poacher.name} hunts in the lord's wood (test).",
                               poacher.id, cause=["start"]))
    v.p["choice_noise"] = 0.0
    sit = v.work._situation("caught_poaching", lord, poacher, [hunt.id])
    resolver.resolve(v, sit, u)
    return next(r for r in reversed(v.records) if r.situation == "caught_poaching")


def test_a_poacher_is_known_by_those_who_saw_or_were_told_and_treated_accordingly(base):
    v = copy.deepcopy(base)
    u = v.end
    lord = v.people[v.state["lord"]]
    poacher, neighbour, other, *_ = _heads(v)
    before = copy.deepcopy(v)
    caught = _catch(v, lord, poacher)
    # the mark is a belief in the lord's mind, resting on what his people saw: not a label read by everyone
    st, m = mind.reputation(v.pack, lord, poacher.id, "poacher")
    assert st >= 0.5 and m.record == caught.id
    assert mind.reputation(v.pack, neighbour, poacher.id, "poacher")[0] == 0.0 or caught.action == "take_poacher_to_court"
    # the lord, catching him again, is harder on him than on a first offender
    opts = [v.pack["action"][x] | {"id": x} for x in v.pack["situation"][
        next(i for i, s in enumerate(v.pack["situation"]) if s["id"] == "caught_poaching")]["actions"]]
    again = _scores(v, lord, poacher, opts)
    first = _scores(before, before.people[lord.id], before.people[poacher.id], opts)
    assert again["let_poacher_off"] - again["fine_poacher"] < first["let_poacher_off"] - first["fine_poacher"]
    # the reeve will not lend from the lord's barn to a man the lord has marked; to the same man unmarked, he does
    for w in (v, before):
        w.settlement.lord_store_kg = 50000.0
        w.state.pop("reeve", None)        # the manor's custom, not a sitting reeve's own grudges, is what is tested
    asked = v.add_record(Record("", u, "decision", "everyday", "asks the reeve (test)", poacher.id, cause=["start"]))
    resolver.manor_loan(v, poacher, u, asked)
    assert asked.outcome == "refused" and caught.id in asked.cause, asked.text
    asked0 = before.add_record(Record("", u, "decision", "everyday", "asks the reeve (test)", poacher.id, cause=["start"]))
    resolver.manor_loan(before, before.people[poacher.id], u, asked0)
    assert asked0.outcome == "lent"
    # a neighbour treats him differently only once told: same neighbour, same request, before and after hearing
    told = copy.deepcopy(v)
    told.cons.memory(told.people[neighbour.id], "heard_poacher", poacher.id, caught.id, 0.9, "the lord's man says so")
    unheard = _scores(v, v.people[neighbour.id], v.people[poacher.id], _responses(v, "borrow"))
    heard = _scores(told, told.people[neighbour.id], told.people[poacher.id], _responses(told, "borrow"))
    assert heard["lend"] < unheard["lend"]
    # the one who has not heard treats him as before the catch
    if caught.action != "take_poacher_to_court":
        unc = _scores(before, before.people[neighbour.id], before.people[poacher.id], _responses(before, "borrow"))
        assert unheard == unc
    # passed over for a vacant holding: the reeve asks others, and the man passed over knows why and resents it
    v.pass_over(poacher, m, u)
    po = next(r for r in reversed(v.records) if "passes over" in r.text)
    assert "passes over" in po.text and po.cause == [caught.id]
    assert any(x.kind == "grievance" and x.about == lord.id and x.record == po.id for x in poacher.memories)
    # and, shut out of the land, he is readier to seek a living elsewhere
    opts = [v.pack["action"][x] | {"id": x} for x in ("migrate", "endure")]
    shut = _scores(v, poacher, None, opts)
    poacher.flags.pop("passed_over")
    open_ = _scores(v, poacher, None, opts)
    assert shut["migrate"] > open_["migrate"]


def test_a_poaching_case_at_court_is_heard_by_the_households(base):
    """Taken to the hundred court, a poacher's case is heard by the heads of households there: they know it
    first-hand, and their view of him rests on that day."""
    v = copy.deepcopy(base)
    u = v.end
    lord = v.people[v.state["lord"]]
    poacher, neighbour, *_ = _heads(v)
    hunt = v.add_record(Record("", u, "everyday", "work", "hunts (test)", poacher.id, cause=["start"]))
    sit = v.work._situation("caught_poaching", lord, poacher, [hunt.id])
    sit.options = [o for o in sit.options if o["id"] == "take_poacher_to_court"]
    resolver.resolve(v, sit, u)
    court = next(r for r in reversed(v.records) if r.situation == "caught_poaching")
    st, m = mind.reputation(v.pack, neighbour, poacher.id, "poacher")
    assert st > 0 and m.record == court.id


# ---------------------------------------------------------------- 4. a theft by night, found out step by step

def test_a_theft_found_watched_for_and_taken_to_court(base):
    """Theft -> the store found short and someone suspected (what was seen, not the truth) -> watching -> caught
    with the goods -> accused -> heard -> sentenced. Each step is its own record resting on the one before."""
    v = copy.deepcopy(base)
    # the chain, not the odds: standing and oath-helpers are switched off (a well-liked thief can be cleared, and
    # whether this one is depends on who the generated village made him)
    v.pack = dict(v.pack, court=dict(v.pack["court"], trail_chance=10.0, watch_catch=10.0, guilty=0.95,
                                     standing=0.0, oath=0.0))
    v.p["choice_noise"] = 0.0
    u = v.end
    victim, thief, *_ = _heads(v)
    theft = v.add_record(Record("", u, "decision", "conflict", f"{thief.name} goes by night to the store (test).",
                                thief.id, victim.id, ["start"], action="steal"))
    thief.secrets["theft"] = {"with": victim.id, "since": u, "record": theft.id}
    victim.flags["robbed"], victim.flags["robbed#rec"] = u, theft.id
    resolver.traces(v, thief, victim, u, theft)
    found = next(r for r in v.records if theft.id in r.cause and "finds grain gone" in r.text)
    assert "suspects" in found.text and victim.flags["robbed#rec"] == found.id
    assert mind.recall(victim, "saw_near_store", thief.id) > 0
    sit = v.work._situation("robbed", victim, thief, [found.id])
    sit.options = [o for o in sit.options if o["id"] == "watch_quietly"]
    resolver.resolve(v, sit, u)
    watched = next(r for r in reversed(v.records) if r.action == "watch_quietly")
    assert found.id in watched.cause
    seen = next(r for r in v.records if watched.id in r.cause and r.text.startswith("Watching,"))
    sit = v.work._situation("robbed", victim, thief, [found.id])
    sit.options = [o for o in sit.options if o["id"] == "accuse_at_court"]
    resolver.resolve(v, sit, u + 1)
    acc = next(r for r in reversed(v.records) if r.action == "accuse_at_court")
    assert seen.id in acc.cause                     # the accusation rests on what the watching turned up
    hearing = next(r for r in v.records if acc.id in r.cause and "gives judgment" in r.text)
    sentence = next(r for r in v.records if hearing.id in r.cause)
    assert "guilty" in sentence.text and thief.flags["thief#rec"] == sentence.id
