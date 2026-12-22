"""Closed doors: who has refused a household credit, as that household knows it.

A refusal is remembered by the household that asked. Until something it can see changes, it does not ask that
lender again (the borrow and ask_help actions require `not credit.closed`; asking the reeve requires
`not credit.manor`), and it is less likely to turn to him at all (find_weight). Nothing else lends in the
refuser's place: other neighbours, the lord's barn, alms and the market are each their own visible decision,
with their own answer, and are open or closed on their own account.

A door opens again only on a change the asker can see (never on the lender's private reasons):
  - neighbour: a harvest has come in since the refusal and the household owes that lender nothing overdue;
    or that lender has since done the household a kindness (a gratitude memory newer than the refusal);
    or that lender's household is gone;
  - the lord's barn: a harvest has come in and the household is no longer deep in the lord's debt; or the reeve
    who refused has been replaced.
The reopening is logged with the record that explains it, and the next loan from that lender cites it."""
from __future__ import annotations

MANOR = "manor"


class Credit:
    def __init__(self, v):
        self.v = v
        self.closed: dict = {}      # (asker household, lender household | "manor") -> {unit, record, reeve, owed}
        self.log: list = []         # {unit, household, lender, what: refused|reopened, record, why}
        self.reopened: dict = {}    # (asker hh, lender) -> record that reopened it (cited by the next loan)

    def refuse(self, hid: str, lender: str, rec, u: int, why: str = ""):
        if not hid or not lender or hid == lender:
            return
        self.closed[(hid, lender)] = {"unit": u, "record": rec.id,
                                      "reeve": self.v.state.get("reeve") if lender == MANOR else None}
        self.reopened.pop((hid, lender), None)
        self.log.append({"unit": u, "household": hid, "lender": lender, "what": "refused", "record": rec.id,
                         "why": why})

    def is_closed(self, hid: str, lender: str, u: int) -> bool:
        e = self.closed.get((hid, lender))
        if e is None:
            return False
        rid, why = self._reopens(hid, lender, e, u)
        if rid is None:
            return True
        del self.closed[(hid, lender)]
        self.reopened[(hid, lender)] = rid
        self.log.append({"unit": u, "household": hid, "lender": lender, "what": "reopened", "record": rid, "why": why})
        return False

    def _reopens(self, hid: str, lender: str, e: dict, u: int):
        v = self.v
        harvest = v.state.get("harvest_at", -1) > e["unit"]
        hrec = v.state.get("harvest#rec")
        if lender == MANOR:
            if e.get("reeve") and v.state.get("reeve") != e["reeve"]:
                new = v.people.get(v.state.get("reeve") or "")
                return (new.flags.get("reeve#rec") if new else None) or e["record"], "a new reeve"
            if harvest:
                lh = v.state.get("lord_house")
                cfg = v.pack["manor_loan"]
                need = max(1.0, _need(v, hid))
                owed = sum(d["amount"] for (dh, ch), d in v.debts.items() if dh == hid and ch == lh)
                if owed < cfg["owed_cap"] * need:
                    return hrec, "the harvest is in and the lord's debt is not too deep"
            return None, ""
        if lender not in v.houses or not v.members(lender):
            return e["record"], "the household that refused is gone"
        head = v.head_of(hid)
        if head is not None:
            kind = next((m for m in head.memories if m.kind == "gratitude" and m.unit > e["unit"]
                         and m.about in {q.id for q in v.members(lender)}), None)
            if kind is not None:
                return kind.record, "a kindness since"
        if harvest and v.debt_attr(hid, lender, "overdue", u) <= 0:
            return hrec, "the harvest is in and nothing is overdue to them"
        return None, ""

    def cite_reopening(self, hid: str, lender: str, rec):
        rid = self.reopened.pop((hid, lender), None)
        if rid and rid not in rec.cause and rid != rec.id:
            rec.cause.append(rid)
            rec.cause_types[rid] = "economic"


def _need(v, hid):
    from . import mind
    return mind.hh_need(v, hid) or 1
