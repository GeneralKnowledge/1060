"""A carter: someone who carries the village's errands to market, because the walk costs every household a day.

A trip to market (grain in a lean month, iron for the forge) costs the one who goes a day's work, there and back
(pack [carrier] trip_kg: the day's work, in grain; a model value). When the village has made enough trips in a
year to see the need (min_trips), a head of household with a cart and beasts to pull it may decide to carry for
the neighbours (situation carrying_chance: his own choice). Once he does, a household that trusts him (it does not
think him a cheat or a thief: its own view, never the truth) sends its errand with him for a fee smaller than the
day it saves; one that does not still walks. The carter pays for his own trip once a month. If his beasts are
gone, or he dies or leaves, the carrying stops.

Every trip, fee and cost is a record or cites one, so a household's saving and the carter's living trace back to
the trips that showed the need and to his choice to take it up.
"""
from __future__ import annotations

from . import mind


def cfg(v) -> dict:
    return v.pack.get("carrier", {})


def carter(v, u: int):
    p = v.people.get(v.state.get("carrier") or "")
    k = cfg(v)
    if p is None or not p.alive(u) or not p.present(u) or p.away or p.household not in v.houses:
        return None
    if v.houses[p.household]["animals"] < k.get("cart_animals", 2):
        return None
    return p


def errand(v, hid: str, person, u: int, rec, what: str) -> bool:
    """One household's trip to market (rec: the buying). Carried by the carter if there is one the household
    trusts (fee to him), else walked (a day's work lost). Returns True if carried."""
    k = cfg(v)
    if not k:
        return False
    v.state.setdefault("trips", []).append([u, rec.id])
    c = carter(v, u)
    head = v.head_of(hid) or person
    trusted = c is not None and c.household != hid and all(
        mind.reputation(v.pack, head, c.id, kind)[0] < k.get("distrust_at", 0.4) for kind in k.get("distrust", ()))
    if trusted:
        fee = k.get("fee_kg", 2.0)
        v.cons.act({"kind": "transfer", "from": hid, "to": c.household, "amount": fee,
                    "note": "the carter's fee"}, rec.id)
        rec.cause.append(c.flags.get("carrier#rec", "start"))
        rec.cause_types[c.flags.get("carrier#rec", "start")] = "economic"
        rec.text += f" {c.name} brings it back in his cart, for a fee."
        rec.involved.append(c.id) if c.id not in rec.involved else None
        v.state.setdefault("carried", {})[c.id] = v.state.get("carried", {}).get(c.id, 0) + 1
        v.state["carried_month"] = u
        return True
    v.adjust(hid, -k.get("trip_kg", 5.0), "food", rec.id)
    if c is not None and c.household != hid:
        rec.text += f" (A day's walk there and back: {person.name} will not trust {c.name}'s cart with it.)"
    else:
        rec.text += " (A day's walk there and back.)"
    return False


def month(v, u: int):
    """End of the month: the carter's own trip, if he carried anything; and, if the village has none, whether
    someone with a cart takes up carrying."""
    from . import resolver
    from .village import Record
    k = cfg(v)
    if not k:
        return
    c = carter(v, u)
    if v.state.get("carrier") and c is None:
        old = v.people.get(v.state["carrier"])
        rec = v.add_record(Record("", u, "economy", "work", f"{old.name if old else 'The carter'} no longer carries "
                                  "for the village.", None, old.id if old else None,
                                  [old.flags.get("carrier#rec", "start") if old else "start"]))
        v.state.pop("carrier", None)
        return
    if c is not None:
        if v.state.get("carried_month") == u:
            rec = v.add_record(Record("", u, "economy", "work", f"{c.name} takes the cart to market with the "
                                      "neighbours' errands.", c.id, None, [c.flags.get("carrier#rec", "start")],
                                      involved=[c.id]))
            v.adjust(c.household, -k.get("trip_kg", 5.0), "food", rec.id)
        return
    trips = [t for t in v.state.get("trips", []) if u - t[0] < 12]
    v.state["trips"] = trips
    if len(trips) < k.get("min_trips", 6) or u - v.state.get("carrier_asked", -10 ** 6) < k.get("ask_every", 12):
        return
    v.state["carrier_asked"] = u
    lo, hi = k.get("age", [20, 55])
    cands = []
    for hid in sorted(v.houses):
        p = v.head_of(hid)
        if p is None or hid == v.state.get("lord_house") or p.sex != "m" or not p.present(u) or p.away \
                or not (lo <= p.age(u) <= hi) or p.occupation in k.get("not", ()) \
                or v.houses[hid]["animals"] < k.get("cart_animals", 2):
            continue
        cands.append(p)
    if not cands:
        return
    p = sorted(cands, key=lambda q: v.roll("carrier", u, q.id))[0]
    sit = v.work._situation("carrying_chance", p, None, [t[1] for t in trips[-3:]])
    if sit is not None:
        resolver.resolve(v, sit, u)


def take_up(v, p, rec):
    """The verb `carrier a`: he begins to carry for the village."""
    v.state["carrier"] = p.id
    p.flags["carrier"], p.flags["carrier#rec"] = v.now, rec.id
    rec.text += f" {p.name} becomes the village's carter, taking the neighbours' errands to market in his cart."
