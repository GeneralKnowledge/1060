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
The reopening is logged with the record that explains it, and the next loan from that lender cites it.

Whom to ask is chosen from what the household has seen of a neighbour's barn (`credit.spare`, months to spare
as last seen when someone of the household met someone of theirs, less a month for each month since), never
from the barn itself. A view can be
stale: a neighbour whose barn has emptied since says he has nothing to spare (a response only open to a lender
whose own barn is short), the asker's view drops to nothing, and the door stays shut until the next harvest.
Households in the village at its founding know each other's barns as they stand then; newcomers know none."""
from __future__ import annotations

MANOR = "manor"


class Credit:
    def __init__(self, v):
        self.v = v
        self.closed: dict = {}      # (asker household, lender household | "manor") -> {unit, record, reeve, owed}
        self.log: list = []         # {unit, household, lender, what: refused|reopened, record, why}
        self.reopened: dict = {}    # (asker hh, lender) -> record that reopened it (cited by the next loan)
        self.seen: dict = {}        # (household, other household) -> (unit, months to spare as seen, record)
        self._seeded = False

    def look(self, u: int):
        """What households see of each other's barns this month: whoever met someone of another household (work,
        mill, church) brings home a view of how that household stands, rounded to whole months."""
        v = self.v
        if not self._seeded:
            self._seeded = True
            for a in sorted(v.houses):
                for b in sorted(v.houses):
                    if a != b and v.members(a) and v.members(b):
                        self.seen[(a, b)] = (u, int(v.hattr(b, "surplus")), "start")
        met = getattr(v.work, "met", {}) if v.work is not None else {}
        for pid in sorted(met):
            p = v.people.get(pid)
            if p is None or not p.present(u) or p.age(u) < 14:
                continue
            for qid in sorted(met[pid]):
                q = v.people.get(qid)
                if q is None or q.household == p.household or q.household not in v.houses:
                    continue
                self.seen[(p.household, q.household)] = (u, int(v.hattr(q.household, "surplus")),
                                                        v.houses[q.household]["cause"].get("food", "start"))

    def spare(self, hid: str, other: str, u: int | None = None) -> int:
        """Months to spare as seen, less a month for every month since (a barn is eaten from; the household
        reckons that much for itself)."""
        e = self.seen.get((hid, other))
        if not e:
            return 0
        return max(0, e[1] - max(0, (self.v.now if u is None else u) - e[0]))

    def nothing_to_spare(self, hid: str, lender: str, rec, u: int):
        """The lender says his barn is short: the asker's view of it falls to nothing, and the door shuts until
        the harvest (a harvest reopens it like any other neighbour's refusal)."""
        self.seen[(hid, lender)] = (u, 0, rec.id)
        self.refuse(hid, lender, rec, u, "nothing to spare")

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
