"""Borrowing has consequences for the next time: a loan left unpaid past its day closes that lender's door.
The lender knows what he is owed (his own dealings, not hearsay), so an overdue debt weighs against lending
again and for turning the asker away; and the asker, ashamed, is slower to ask the man he already owes. The
refusal cites the old loan."""
import copy

import pytest

from history_engine.people import resolver
from history_engine.people.village import Record, Village, load_pack

PACK = load_pack("england_1066")


@pytest.fixture(scope="module")
def base():
    return Village(PACK, 1, 1066, [], end="1068-12", domesday=None).run()


def _pairs(v, k=6):
    u = v.end
    hs = [v.head_of(h) for h in sorted(v.houses) if v.head_of(h) and h != v.state["lord_house"]
          and v.houses[h].hh.cls not in ("slave", "lord") and v.head_of(h).present(u) and not v.head_of(h).away]
    return [(hs[i], hs[i + 1]) for i in range(0, min(2 * k, len(hs) - 1), 2)]


def _owe(v, asker, lender, overdue_years):
    loan = v.add_record(Record("", v.end, "economy", "everyday", f"{lender.name} lends {asker.name} grain (test).",
                               lender.id, asker.id, ["start"]))
    y = v.end // 12 - overdue_years
    v.cons.obligation(asker.household, lender.household, "debt", 300.0, loan.id, y)
    return loan


def _lends(v, asker, lender, n=8, overdue=0):
    """Ask n times (each a fresh copy, so no ask changes the next), forcing the asker to borrow."""
    out, cited = 0, 0
    for i in range(n):
        w = copy.deepcopy(v)
        a, t = w.people[asker.id], w.people[lender.id]
        w.houses[t.household].hh.store_kg += 5000.0          # a lender with grain to spare
        w.credit.seen[(a.household, t.household)] = (w.end, 12, "start")   # and the asker has seen his barn
        loan = _owe(w, a, t, overdue) if overdue else None
        w.pack = copy.deepcopy(w.pack)
        w.pack["action"]["borrow"]["base"] = 50.0
        sit = w.work._situation("hunger", a, t, ["h.food"])
        rec = resolver.resolve(w, sit, w.end + i)
        assert rec is not None and rec.action == "borrow"
        out += rec.response == "lend"
        if loan and rec.response == "refuse":
            cited += loan.id in rec.cause
    return out, cited


def test_an_unpaid_loan_closes_the_lenders_door(base):
    clean = owed = cited = 0
    for asker, lender in _pairs(base):
        c, _ = _lends(base, asker, lender)
        o, k = _lends(base, asker, lender, overdue=2)
        clean, owed, cited = clean + c, owed + o, cited + k
    assert clean > owed, (clean, owed)
    assert cited > 0                      # the refusal names the loan that was never paid


def test_the_asker_turns_elsewhere_from_a_man_he_owes(base):
    picks = {0: 0, 2: 0}
    for (asker, lender), overdue, i in [(pr, o, i) for pr in _pairs(base) for o in (0, 2) for i in range(8)]:
        w = copy.deepcopy(base)
        a, t = w.people[asker.id], w.people[lender.id]
        w.houses[t.household].hh.store_kg += 5000.0
        w.credit.seen[(a.household, t.household)] = (w.end, 12, "start")
        if overdue:
            _owe(w, a, t, overdue)
        sit = w.work._situation("hunger", a, t, ["h.food"])
        rec = resolver.resolve(w, sit, w.end + i)
        picks[overdue] += rec is not None and rec.action in ("borrow", "ask_help")
    assert picks[0] > picks[2], picks
