"""Everyday rumours: what happened, what was said, what is believed, and what people do about it, kept apart.

  - what happened is the chronicle's records (a theft, a fight, a trip to market that found no grain);
  - what was said is a telling (Rumours.told): who told whom, what about whom or where, and how the telling
    changed it: passed on as heard, made more of (grown), half heard (a thief heard as a cheat; grain dear heard
    as no grain at all), or pinned on the wrong person (mixed up: another of the same household). The first
    time someone hears a thing it is also a record, citing where the teller's view came from;
  - what is believed is the listener's own memory (heard_<kind>), weighted by how far they trust the teller,
    fading with time; a mixed-up telling leaves a memory marked untrue (Memory.true, for reading the run only:
    no decision ever reads it);
  - what is done is a decision that read the belief (rep.<kind>, hrep.<kind>, news.<kind>) and cites the record
    the belief rests on. Some of it goes wrong: a household stays home on word of an empty market that has
    grain; a neighbour is shunned for what his brother did. Rumours.acted keeps, for each such choice, what the
    market really held (read only by tests and reports, never by a decision).

Talk about people runs in Village.talk (which calls distort and tell here); news of the market is here
(month): those who came back from market with no grain, or found it dear, say so to those they meet."""
from __future__ import annotations

from . import mind


def cfg(v) -> dict:
    return v.pack.get("rumour", {})


class Rumours:
    def __init__(self, v):
        self.v = v
        self.told: list = []       # {unit, teller, listener, kind, about, heard_about, heard_kind, change, source, record}
        self.acted: list = []      # {unit, household, record, belief, market, market_had_kg}

    # ---- talk about people (called from Village.talk)

    def distort(self, teller, listener, kind: str, about: str, u: int):
        """How the listener takes what is said: (kind heard, about whom, change)."""
        v, k = self.v, cfg(self.v)
        change = "as heard"
        if v.roll("half_heard", teller.id, listener.id, about, kind, u) < k.get("half_heard", 0.0):
            other = k.get("half", {}).get(kind)
            if other:
                kind, change = other, "half heard"
        if about in v.people and v.roll("mixed_up", teller.id, listener.id, about, u) < k.get("mixed_up", 0.0):
            p = v.people[about]
            kin = [q for q in v.members(p.household) if q.id not in (p.id, listener.id, teller.id)
                   and q.present(u) and q.age(u) >= 14 and q.sex == p.sex] if p.household in v.houses else []
            if kin:
                q = kin[int(v.roll("mixed_who", teller.id, listener.id, about, u) * len(kin))]
                return kind, q.id, "mixed up"
        return kind, about, change

    def tell(self, u, teller, listener, kind, about, heard_kind, heard_about, change, source, record):
        self.told.append({"unit": u, "teller": teller.id, "listener": listener.id, "kind": kind, "about": about,
                          "heard_kind": heard_kind, "heard_about": heard_about, "change": change,
                          "source": source, "record": record})

    # ---- news of the market

    def month(self, u: int):
        """Those who met this month pass on what they know of the market: no grain there, or grain dear."""
        from .village import Record
        v, k = self.v, cfg(self.v)
        mk = v.market
        met = getattr(v.work, "met", {}) if v.work is not None else {}
        if mk is None or not k or not met:
            return
        near = mk.reach(_year(u))
        if not near:
            return
        mid = near[0][0]
        name = mk.book.markets[mid].name
        kinds = k.get("news", {})
        for pid in sorted(met):
            p = v.people.get(pid)
            if p is None or not p.present(u) or p.age(u) < 14:
                continue
            views = [(news(v, p, mid, kind), kind) for kind in sorted(kinds)]
            views = [(st, kind, m) for (st, m), kind in views if m is not None and st >= k.get("min_news", 0.15)]
            if not views:
                continue
            st, kind, src = max(views, key=lambda x: (x[0], x[1]))
            for qid in sorted(met[pid]):
                q = v.people.get(qid)
                if q is None or q.age(u) < 14 or not q.present(u) or q.household == p.household:
                    continue
                if v.roll("news", p.id, q.id, kind, u) >= k.get("news_chance", 0.3) * (0.5 + p.persona["social"]):
                    continue
                heard = kind
                change = "as heard"
                if v.roll("news_half", p.id, q.id, kind, u) < k.get("half_heard", 0.0) and k.get("half", {}).get(kind):
                    heard, change = k["half"][kind], "half heard"
                trust = v.rel(q.id, p.id).get("trust", 0.0)
                take = max(0.0, min(1.0, k.get("base_belief", 0.5) + trust))
                grown = v.roll("news_grow", p.id, q.id, kind, u) < k.get("grow_chance", 0.2)
                if grown and change == "as heard":
                    change = "grown"
                w = round(min(1.0, st * take * (1.0 + (k.get("grow", 0.3) if grown else 0.0))), 3)
                if w < 0.1:
                    continue
                had, _ = news(v, q, mid, heard)
                rid = src.record
                if had < 0.1:
                    said = kinds[heard].get("said", heard).format(market=name)
                    rec = v.add_record(Record("", u, "life", "everyday",
                                              f"{p.name} tells {q.name} that {said}"
                                              + (", and makes more of it than there was." if change == "grown" else
                                                 f" ({q.name} has half heard: {p.name} spoke of "
                                                 f"{kinds[kind].get('said', kind).format(market=name)})."
                                                 if change == "half heard" else "."),
                                              p.id, q.id, [src.record] if src.record else ["start"],
                                              involved=[p.id, q.id]))
                    rid = rec.id
                v.cons.memory(q, "heard_" + heard, mid, rid, w, f"{p.name} says {heard.replace('_', ' ')}",
                              true=change != "half heard")
                self.tell(u, p, q, kind, mid, heard, mid, change, src.record, rid)

    def saw_market(self, head, mid: str, rec, eff: dict, ratio: float):
        """What a buyer brings home from market: none left, grain dear, or grain to be had (which ends his own
        belief in any rumour of an empty market)."""
        v, k = self.v, cfg(self.v)
        if not k:
            return
        if eff.get("market_ran_out"):
            v.cons.memory(head, "saw_no_grain", mid, rec.id, 0.6, "found no grain at market")
        elif eff.get("could_not_afford"):        # beyond his purse, he calls it dear, whatever the price
            v.cons.memory(head, "saw_dear", mid, rec.id, 0.5, "found grain beyond his purse at market")
        else:
            head.memories = [m for m in head.memories if not (m.about == mid and m.kind in ("heard_no_grain", "saw_no_grain"))]
            if ratio >= v.pack.get("market", {}).get("dear_ratio", 1.25):
                v.cons.memory(head, "saw_dear", mid, rec.id, round(min(0.6, 0.3 * ratio), 2), "found grain dear at market")

    def stays_home(self, hid, head, mid, rec, belief):
        mk = self.v.market
        from .village import ym
        y, mo = ym(self.v.now)
        hy = y if mo >= 10 else y - 1
        self.acted.append({"unit": self.v.now, "household": hid, "person": head.id, "record": rec.id,
                           "belief": belief, "market": mid,
                           "market_had_kg": round(mk.book.stock.get((mid, hy), 0.0), 1)})


def news(v, p, mid: str, kind: str):
    """What p believes of the market `mid` (no_grain, dear): their own trip (saw_<kind>) or what they heard
    (heard_<kind>, discounted). (strength, memory)."""
    spec = cfg(v).get("news", {}).get(kind, {})
    best, mem = 0.0, None
    for m in p.memories:
        if m.about != mid:
            continue
        if m.kind == "saw_" + kind:
            w = m.weight
        elif m.kind == "heard_" + kind:
            w = m.weight * spec.get("hearsay", 0.7)
        else:
            continue
        if w > best:
            best, mem = w, m
    return round(min(1.0, best), 3), mem


def nearest_market(v):
    if v.market is None:
        return None
    near = v.market.reach(_year(v.now))
    return near[0][0] if near else None


def household_view(v, p, hid: str, kind: str):
    """What p believes of anyone in household `hid` (the household is shunned for one of its own). (strength,
    memory)."""
    best, mem = 0.0, None
    for q in v.members(hid):
        if q.id == p.id:
            continue
        st, m = mind.reputation(v.pack, p, q.id, kind)
        if st > best:
            best, mem = st, m
    return best, mem


def _year(u: int) -> int:
    from .village import ym
    return ym(u)[0]
