"""The countryside as working places, not scenery: woodland, the common and the river, with stocks that people
use up and that grow back.

Each resource (pack `[resource.<id>]`) has a place, a stock and a yearly regrowth, a season, what a day of work
there yields (fuel for the hearth, food, or goods to sell), and who has the right to take it. Commoners have a
customary right (estovers: deadwood for the fire, gathering in season) up to a yearly allowance; beyond that, or
where the lord keeps the right (game), taking it is poaching, which the lord's people may catch.

Work at these places is chosen in the weekly work loop like any other activity (pack activities with
`resource = "<id>"`). What it yields comes back here at the end of the month: one record per resource and month
names the households that worked there, and every store it changes cites that record. A household without fuel in
the cold months is cold (`cold` condition, a mortality factor in the pack), and a stock run low yields less to
everyone, so many hands on a small wood is a shared problem. The rates are model values (pack provenance).
"""
from __future__ import annotations

from collections import defaultdict


def specs(v) -> dict:
    return v.pack.get("resource", {})


def found(v):
    """Stocks at the start: full, scaled by the settlement's size (a place with no woodland has none)."""
    pop = v.pack["population"]
    for rid, s in specs(v).items():
        if pop.get("has_" + s["place"], True):
            v.state[f"stock:{rid}"] = float(s["stock"])


def available(v, rid: str) -> float:
    s = specs(v)[rid]
    return v.state.get(f"stock:{rid}", 0.0) / max(1.0, float(s["stock"]))


class Month:
    """The month's work in the countryside, collected from the work loop and settled at the month's end."""

    def __init__(self):
        self.days = defaultdict(float)          # (resource, household, yields) -> days
        self.people = defaultdict(set)          # (resource, household, yields) -> person ids

    def add(self, rid, p, days, yields):
        self.days[(rid, p.household, yields)] += days
        self.people[(rid, p.household, yields)].add(p.id)


def demand(v, hid: str, month: int) -> dict:
    """Days a household needs to spend on the countryside this month: fuel in the cold months, if its hearth
    store is short."""
    out = {}
    for rid, s in specs(v).items():
        if s.get("yields") != "fuel" or month not in s.get("season", range(1, 13)):
            continue
        if v.state.get(f"stock:{rid}") is None:
            continue
        have = v.houses[hid].extra.get("fuel", 0.0)
        need = s.get("need_days", 4) - have
        if need > 0:
            out[rid] = need
    return out


def settle(v, u: int, m: Month):
    """At the month's end: stocks go down by what was taken, households get what they gathered, and what was
    taken beyond the customary right is noted (the poaching situation reads it)."""
    from .village import Record, ym
    month = ym(u)[1]
    by_res = defaultdict(list)
    for (rid, hid, y), d in sorted(m.days.items()):
        by_res[(rid, y)].append((hid, d, y))
    for (rid, yy), rows in sorted(by_res.items()):
        s = specs(v)[rid]
        stock = v.state.get(f"stock:{rid}", 0.0)
        if stock <= 0:
            continue
        rate = s["per_day"] * min(1.0, available(v, rid) / s.get("thin_below", 0.3))   # a thin stock yields less
        total = sum(d for _, d, _ in rows)
        take = min(stock, total * rate)
        scale = take / (total * rate) if total * rate > 0 else 0.0
        names, drove = [], []
        for hid in sorted({r[0] for r in rows}):
            if yy == "food" and hid in v.houses and v.hattr(hid, "food") < s.get("lean_months", 2.0):
                c = v.houses[hid]["cause"].get("food")         # a lean store sent them out: the record cites why
                if c and c not in drove:
                    drove.append(c)
            if hid not in v.houses:
                continue
            head = v.head_of(hid)
            names.append(head.name if head else hid)
        rec = v.add_record(Record("", u, "economy", "work",
                                  f"{s.get(yy + '_verb') or s.get('verb', 'Work')} {s.get('where', 'in the ' + s['place'])}: "
                                  f"{', '.join(names[:4])}{' and others' if len(names) > 4 else ''}"
                                  + (f" ({s.get('thin_text', 'the stock is running low')})." if available(v, rid) < s.get("thin_below", 0.3) else "."),
                                  None, None, [v.state.get(f"stock_record:{rid}", "start")] + drove[:6],
                                  involved=sorted({pid for (r, h, y), ps in m.people.items() if r == rid and y == yy for pid in ps})))
        rec.cause_types[rec.cause[0]] = "environmental"
        for c in drove[:6]:
            rec.cause_types[c] = "economic"
        for hid, d, y in rows:
            if hid not in v.houses:
                continue
            got = d * rate * scale
            h = v.houses[hid]
            if y == "fuel":
                h.extra["fuel"] = round(h.extra.get("fuel", 0.0) + d * scale, 1)
                h.extra["fuel_record"] = rec.id
            elif y == "food":
                lean = v.hattr(hid, "food") < s.get("lean_months", 2.0)
                v.adjust(hid, round(got * s.get("kg", 1.0), 1), "food", rec.id)
                if lean:          # what the lean household lives on now: hunger later goes back through this record
                    v.houses[hid]["cause"]["food"] = rec.id
            elif y in ("charcoal", "timber"):            # materials for a craft (craft.py), kept by the household
                h.extra[y] = round(h.extra.get(y, 0.0) + d * scale * s.get(f"{y}_kg", 1.0), 1)
                h.extra[f"{y}_record"] = rec.id
            elif y == "goods":
                v.adjust(hid, round(got * s.get("sell_kg", s.get("kg", 1.0)), 1), "goods", rec.id)
            used = v.state.setdefault(f"used:{rid}:{ym(u)[0]}", {})
            used[hid] = used.get(hid, 0.0) + d
        v.state[f"stock:{rid}"] = round(stock - take, 2)
        if s.get("lord_right"):
            _caught(v, u, rid, s, m, rec)
    # the hearth: fuel burns in the cold months; a household with none is cold
    for hid, h in v.houses.items():
        if not v.members(hid):
            continue
        for rid, s in specs(v).items():
            if s.get("yields") != "fuel" or month not in s.get("season", ()):
                continue
            have = h.extra.get("fuel", 0.0)
            burn = s.get("need_days", 4)
            h.extra["fuel"] = round(max(0.0, have - burn), 1)
            cold = have < 0.5 * burn
            if cold and not v.cons.has("cold", hid):
                head = v.head_of(hid)
                rec = v.add_record(Record("", u, "life", "everyday", f"{head.name if head else hid}'s household has "
                                          "no wood for the fire and sits in the cold.", head.id if head else None, None,
                                          [h.extra.get("fuel_record", "start")], involved=[x.id for x in v.members(hid)]))
                v.cons.open("cold", hid, rec.id, "no fuel for the fire")
            elif not cold and v.cons.has("cold", hid):
                v.cons.close("cold", hid, h.extra.get("fuel_record", "start"))


def _caught(v, u, rid, s, m, rec):
    """Taking what is the lord's: each day risks being caught by his people (an observation, not the truth
    handed to the lord's mind); the lord then decides what to do with the poacher (pack caught_poaching)."""
    from . import resolver
    lord = v.people.get(v.state.get("lord", ""))
    if lord is None or not lord.alive(u) or getattr(v, "work", None) is None:
        return
    for (r, hid, y), pids in sorted(m.people.items()):
        if r != rid:
            continue
        for pid in sorted(pids):
            days = m.days[(r, hid, y)] / max(1, len(pids))
            if v.roll("poach", rid, pid, u) >= 1 - (1 - s.get("catch_per_day", 0.0)) ** days:
                continue
            p = v.people[pid]
            if not p.alive(u) or p.id == lord.id:
                continue
            sit = v.work._situation("caught_poaching", lord, p, [rec.id])
            if sit is not None:
                resolver.resolve(v, sit, u)


def regrow(v, u: int):
    """Once a year (pack: regrowth a share of what is missing), the wood grows back and the river fills again."""
    from .village import Record, ym
    for rid, s in specs(v).items():
        if f"stock:{rid}" not in v.state:
            continue
        full = float(s["stock"])
        now = v.state[f"stock:{rid}"]
        v.state[f"stock:{rid}"] = round(min(full, now + s.get("regrow", 0.3) * (full - now) + s.get("regrow_abs", 0.0)), 2)
        if now / full < s.get("thin_below", 0.3) and not v.state.get(f"thin_noted:{rid}"):
            rec = v.add_record(Record("", u, "local", "everyday", s.get("thin_record", f"The {s['place']} is worked thin."),
                                      None, None, [v.state.get(f"stock_record:{rid}", "start")]))
            rec.cause_types[rec.cause[0]] = "environmental"
            v.state[f"thin_noted:{rid}"] = 1
            v.state[f"stock_record:{rid}"] = rec.id
        elif now / full >= s.get("thin_below", 0.3):
            v.state.pop(f"thin_noted:{rid}", None)
        for k in [k for k in v.state if k.startswith(f"used:{rid}:") and int(k.split(":")[-1]) < ym(u)[0] - 1]:
            del v.state[k]


def over_right(v, hid: str, rid: str, year: int) -> float:
    """Days this household has taken beyond its customary right this year."""
    s = specs(v)[rid]
    used = v.state.get(f"used:{rid}:{year}", {}).get(hid, 0.0)
    return max(0.0, used - s.get("right_days", 1e9))
