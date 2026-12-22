"""The village's households live in the shared settlements layer.

`history_engine.settlements` keeps land, oxen, grain stores, goods, rents,
debts and the harvest for every settlement; this module is the thin bridge
that lets the village read and change them in its own units. There is one
economy, not a village copy of it: the village never keeps a second store or
a second debt book.

Units. The settlements layer counts grain in kg; the village talks in
person-months of food (pm = grain need per person per year / 12, from the
layer's PARAMS for the chosen pick). Land is in acres, oxen are head.

Time. The layer steps once a year at Michaelmas and takes the whole year's
eating then. The village eats monthly, so a household's food in hand is its
store at the last harvest minus what it has eaten since; at Michaelmas the
store is corrected so the layer takes what was actually eaten (children eat
less than the layer's flat rate).

What changes the economy, and how it is traced:
- the harvest and rent: `step_harvest`; its signals become village records
  that cite the layer's fact ids (fact:harvest:..., fact:holding:..., ...);
- a person's choice: `apply` (lend, transfer, repay, forgive, seize_*, sell_*,
  forage); the record that made the choice is kept against the action;
- a few outcomes the layer has no action for (ale sold, a court award, silver
  brought home from town): `adjust`, which logs a `village` entry with the
  record id in the layer's own log.

Where a settlement comes from: a Domesday place when the evidence adapter's
records are available (households by class as recorded in 1086, standing for
1066, inferred), otherwise `typical_village`, which says it is not a real
place.
"""

from __future__ import annotations

import os

from .. import settlements as S

# village occupation -> settlements household class (for new households)
CLASS_OF = {"thegn": "lord", "knight": "lord", "ceorl": "villein", "miller": "villein", "cottar": "cottar",
            "smith": "smith", "priest": "priest", "slave": "slave", "retainer": "cottar", "housewife": "cottar",
            "maid": "cottar", "child": "cottar"}


def default_domesday() -> str | None:
    """build/evidence/dom/records.jsonl if the evidence adapter has been run here."""
    here = os.path.join(os.path.dirname(__file__), "..", "..", "build", "evidence", "dom", "records.jsonl")
    if "HE_DOMESDAY" in os.environ:                 # set (even empty) by the caller: use exactly that
        p = os.environ["HE_DOMESDAY"]
        return os.path.abspath(p) if p and os.path.exists(p) else None
    for p in (here,):
        if p and os.path.exists(p):
            return os.path.abspath(p)
    return None


def settlement(pack: dict, world_seed: int, pick: str, domesday: str | None):
    """The village's settlement: from Domesday if the pack names a place and the
    records are here, else a typical village of the pack's size."""
    pk, place = pack["pack"], pack["pack"]["place"]
    if domesday and place.get("domesday"):
        ents = os.path.join(os.path.dirname(domesday), "entities.jsonl")
        got = S.from_domesday(domesday, place_ids=[place["domesday"]], seed=world_seed, pick=pick, year=1066,
                              entities_path=ents if os.path.exists(ents) else None)
        if got:
            s = got[0]
            s.recorded["holder_recorded"] = s.holder
            return s
    s = S.typical_village(pk["village"], place["name"], households=pack["population"]["households"], seed=world_seed)
    s.lon, s.lat = place.get("lon"), place.get("lat")
    return s


class House:
    """The village's view of one shared Household: food in person-months, land in
    acres, oxen, goods (as person-months of grain), plus what the village keeps
    about it (which record last changed its food, its occupation)."""

    def __init__(self, v, hh, occupation: str):
        self.v, self.hh = v, hh
        self.extra = {"cause": {}, "occupation": occupation}
        self.eaten = 0.0                       # person-months eaten since the last harvest

    @property
    def id(self):
        return self.hh.id

    def food(self) -> float:
        if self.hh.cls == "slave":             # fed from the lord's barn (the layer feeds them at Michaelmas)
            return 0.0 if self.v.state.get("lord_short") else 6.0
        return self.hh.store_kg / self.v.pm - self.eaten

    def __getitem__(self, k):
        if k == "food":
            return self.food()
        if k == "land":
            return self.hh.land_acres
        if k == "animals":
            return self.hh.livestock
        if k == "silver":
            return self.hh.goods_kg / self.v.pm
        if k == "id":
            return self.hh.id
        return self.extra[k]

    def get(self, k, d=None):
        try:
            return self[k]
        except KeyError:
            return d

    def __setitem__(self, k, val):
        if k == "food":
            self.v.adjust(self.hh.id, (val - self.food()) * self.v.pm, "food")
        elif k == "silver":
            self.v.adjust(self.hh.id, (val - self["silver"]) * self.v.pm, "goods")
        elif k in ("land", "animals"):
            raise KeyError(f"{k} changes go through the economy's actions")
        else:
            self.extra[k] = val

    def pop(self, k, d=None):
        return self.extra.pop(k, d)

    def __contains__(self, k):
        return k in ("food", "land", "animals", "silver", "id") or k in self.extra


def debts(v) -> dict:
    """(debtor household, creditor household) -> amount (person-months), due unit,
    the record that made it, kind, and the obligations behind it."""
    out: dict = {}
    s = v.econ.settlements[v.sid]
    for h in s.households:
        for ob in h.obligations:
            if ob.kind not in ("debt", "arrears") or ob.amount <= 0.5 * v.pm or ob.to not in v.houses:
                continue
            d = out.setdefault((h.id, ob.to), {"amount": 0.0, "due": 10 ** 9, "record": v.ob_rec.get(ob.id, "start"),
                                               "kind": "rent" if ob.kind == "arrears" else "loan", "obs": []})
            d["amount"] = round(d["amount"] + ob.amount / v.pm, 2)
            if ob.due_year is not None:
                d["due"] = min(d["due"], ob.due_year * 12 + ob.due_month - 1)
            d["obs"].append(ob)
    return out
