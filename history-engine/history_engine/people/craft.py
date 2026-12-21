"""Production chains: a craft needs its materials as well as its know-how.

Each chain (pack `[chain.<technique>]`) names the materials one piece of work uses (`inputs`, kg), where each
comes from (`made_by`: an activity whose work in the countryside makes it, so charcoal burning thins the wood;
or `bought`: from the market for grain or silver), how much the craftsman keeps in stock, and how the result's
quality follows the worker's proficiency. The smith is the first: mending a ploughshare takes iron, bought at
market, and charcoal, burned from the village's own wood. A well-made share lasts; a rough one wears out sooner
and brings its household back to the smithy. Without iron or charcoal the forge is cold, the share stays blunt,
and the fields go slower: the record says why, and every later effect can trace back to it.

Stocks live in the craftsman's household (`extra["<material>"]`); purchases leave the village through the
economy's log (Village.adjust), so the monthly grain audit still balances. Rates are model values (pack
provenance).
"""
from __future__ import annotations

from . import knowhow


def specs(v) -> dict:
    return v.pack.get("chain", {})


def stock(v, hid: str, what: str) -> float:
    return float(v.houses[hid].extra.get(what, 0.0)) if hid in v.houses else 0.0


def found(v):
    """Craftsmen start with a little of what their work needs (the founding stock, a model value)."""
    for tech, s in specs(v).items():
        job = knowhow.specs(v).get(tech, {}).get("job")
        for p in v.people.values():
            if p.occupation == job and p.household in v.houses:
                h = v.houses[p.household]
                for m, kg in s.get("start", {}).items():
                    h.extra[m] = float(kg)


def missing(v, hid: str, tech: str) -> list[str]:
    """Materials the craftsman's household lacks for one piece of work."""
    s = specs(v).get(tech)
    if not s:
        return []
    return [m for m, kg in sorted(s["inputs"].items()) if stock(v, hid, m) < kg]


def use(v, hid: str, tech: str):
    h = v.houses[hid]
    for m, kg in specs(v)[tech]["inputs"].items():
        h.extra[m] = round(stock(v, hid, m) - kg, 2)


def quality(v, worker, tech: str) -> float:
    """How good the work is: the worker's proficiency, within the chain's range."""
    s = specs(v).get(tech, {})
    lo, hi = s.get("quality", [0.6, 1.0])
    return round(lo + (hi - lo) * knowhow.prof(worker, tech), 2)


def demand(v, u: int) -> dict:
    """Days of countryside work a craftsman's household needs this month to keep its stock of a material that is
    made locally (charcoal): {(household, activity demand): days}."""
    from . import land
    out = {}
    for tech, s in specs(v).items():
        job = knowhow.specs(v).get(tech, {}).get("job")
        for m, src in s.get("made_by", {}).items():
            rid = src["resource"]
            if v.state.get(f"stock:{rid}") is None:
                continue
            for p in v.living(u):
                if p.occupation != job or not p.present(u) or p.household not in v.houses:
                    continue
                short = s["keep"].get(m, 0.0) - stock(v, p.household, m)
                if short > 0:
                    per_day = land.specs(v)[rid].get(f"{m}_kg", 1.0)
                    out[(p.household, src["demand"])] = out.get((p.household, src["demand"]), 0.0) + short / per_day
    return out


def month(v, u: int):
    """Buying what the village cannot make: a craftsman short of a bought material goes to market, if the
    household can pay; if not, the forge goes cold (condition `no_<material>`, cited by the work it stops)."""
    from .village import Record
    C = v.cons
    for tech, s in sorted(specs(v).items()):
        job = knowhow.specs(v).get(tech, {}).get("job")
        for m, b in sorted(s.get("bought", {}).items()):
            for p in sorted(v.living(u), key=lambda q: q.id):
                if p.occupation != job or not p.present(u) or p.household not in v.houses or p.age(u) < 14:
                    continue
                hid = p.household
                if stock(v, hid, m) >= s["inputs"][m]:
                    if C.has(f"no_{m}", hid):
                        C.close(f"no_{m}", hid, v.houses[hid].extra.get(f"{m}_record", "start"))
                    continue
                kg = b["buy_kg"]
                price = kg * b["price_kg"]                 # in grain, kg
                h = v.houses[hid]
                silver = h["silver"] * v.pm
                food = h["food"] * v.pm - 3 * v.work._monthly_kg(hid) if getattr(v, "work", None) else 0.0
                why = [C.current(f"no_{m}", hid).record] if C.has(f"no_{m}", hid) else \
                    [h.extra.get(f"{m}_record", "start")]
                if silver >= price or food >= price:
                    rec = v.add_record(Record("", u, "economy", "work", f"{p.name} buys {kg:g} kg of {m} at "
                                              f"{v.pack.get('market', {}).get('name', 'the market')} for the {s.get('place_word', 'forge')}.",
                                              p.id, None, why, involved=[p.id]))
                    rec.technique = tech
                    v.adjust(hid, -price, "goods" if silver >= price else "food", rec.id)
                    from . import carrier
                    carrier.errand(v, hid, p, u, rec, m)          # walked, or carried by the carter
                    h.extra[m] = round(stock(v, hid, m) + kg, 2)
                    h.extra[f"{m}_record"] = rec.id
                    if C.has(f"no_{m}", hid):
                        C.close(f"no_{m}", hid, rec.id)
                elif not C.has(f"no_{m}", hid):
                    rec = v.add_record(Record("", u, "economy", "work", f"{p.name} has no {m} and cannot pay for more; "
                                              f"the {s.get('place_word', 'forge')} is cold.", p.id, None,
                                              why + [h["cause"].get("food", "start")], involved=[p.id]))
                    rec.technique = tech
                    C.open(f"no_{m}", hid, rec.id, f"no {m} for the work")


def lack_record(v, u, worker, client, tech: str, lacking: list[str]):
    """The work a lack of materials stopped: cites what is missing (the cold forge, or the last stock record)."""
    from .village import Record
    hid = worker.household
    h = v.houses[hid]
    why = []
    for m in lacking:
        c = v.cons.current(f"no_{m}", hid)
        why.append(c.record if c else h.extra.get(f"{m}_record", "start"))
    rec = v.add_record(Record("", u, "economy", "work", f"{worker.name} cannot mend {client.name}'s ploughshare: "
                              f"there is no {' or '.join(lacking)} at the {specs(v)[tech].get('place_word', 'forge')}.",
                              worker.id, client.id, why, involved=[worker.id, client.id]))
    rec.technique = tech
    for c in why:
        rec.cause_types[c] = "economic"
    return rec
