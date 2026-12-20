"""Domesday Book (1086) per place, from the Hull Domesday Project as tabulated in
Hotham, "England in 1086, Drawn" (Zenodo 25133458, CC BY-NC-SA 4.0).

Source chain: Domesday Book (the witness, 1086) -> Hull Domesday Project
(Palmer et al., the coded database) -> Hotham 2026 (per-place table). Every
statement therefore has one root, Domesday Book, however many databases repeat it.

What becomes a statement, per place:
  located_at         coordinates of the place (inferred: modern identification by the Hull project)
  in_shire, in_hundred
  households         recorded households by class (villagers, smallholders, slaves ...)
  ploughlands, plough_teams, meadow_acres, mills, geld_units
  annual_value       in pence, one statement for 1066 and one for 1086 (and "later" when given)
  livestock, resources (woodland, fisheries, salt, vines, eels, park, forest)
  holders            lords in 1066, tenants-in-chief and tenants in 1086 (top three per place
                     in the source table, so a long list is cut short)
  dwellings_estimated  for places with no usable figure (inferred, with the source's method)

Figures follow the source's allocation of multi-place entries to places, so
place totals agree with the published study.
"""

from __future__ import annotations

import csv
import os
import re

from ..evidence import Adapter, Assertion
from ..kb import Source
from ._zenodo import fetch_files

RECORD = "25133458"
FILES = ["domesday_places.csv", "estimates.csv", "DATA_GUIDE.md"]
YEAR = (1086, 0, 0)
CAL = "julian"

HOUSEHOLD_CLASSES = ["villagers", "smallholders", "slaves", "cottagers", "freemen", "freeMen", "priests",
                     "burgesses", "ploughmen", "riders", "menAtArms", "frenchmen", "englishmen", "smiths",
                     "swineherds", "beekeepers", "fishermen"]
LIVESTOCK = ["pigs", "sheep", "pastureSheep", "cattle", "cows", "oxen", "goats", "horses", "cobs",
             "wildmares", "beehives"]
RESOURCES = ["woodlandPigs", "wood_ha", "fisheries", "fish_t", "eels", "saltHouses", "salt_t", "vine",
             "vine_arpents", "park", "haia", "forest"]


def _num(v):
    try:
        return float(v) if v not in ("", None) else None
    except ValueError:
        return None


def _slug(s):
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


class DomesdayAdapter(Adapter):
    id = "dom"
    name = "Domesday Book 1086, per place (Hull Domesday Project via Hotham 2026)"
    dimensions = ("economy_demography", "polities", "evidence_quality")
    regions = ("england",)
    period = (1066, 1086)

    def __init__(self, cache: str):
        super().__init__(cache)
        self.dir = os.path.join(cache, "zenodo", "dom1086")

    def fetch(self):
        return fetch_files(RECORD, FILES, self.dir)

    def available(self):
        return os.path.exists(os.path.join(self.dir, "domesday_places.csv"))

    def sources(self):
        return [
            Source("domesday_book", "Domesday Book (1086), The National Archives E 31/2 and E 31/1",
                   "public domain (original)", True, "historical_record",
                   evidence_class="contemporary_document"),
            Source("hull_domesday", "Hull Domesday Project database (J. J. N. Palmer et al.)",
                   "CC BY-NC-SA", True, "reference_dataset", root_source="domesday_book",
                   evidence_class="database", derives_from=("domesday_book",)),
            Source("dom", "Hotham 2026, England in 1086, Drawn (Zenodo 25133458)",
                   "CC BY-NC-SA 4.0", True, "reference_dataset", root_source="domesday_book",
                   evidence_class="database", derives_from=("hull_domesday",)),
        ]

    def _rows(self):
        with open(os.path.join(self.dir, "domesday_places.csv"), newline="") as f:
            yield from csv.DictReader(f)

    def entities(self):
        shires, hundreds, holders = {}, {}, {}
        for r in self._rows():
            pid = r["placeId"]
            yield (f"dom:place:{pid}", "settlement", r["name"],
                   {"county": r["county"], "hundred": r["hundred"], "modern_name": r["modernPlaceName"],
                    "likely_lost": r["likelyLost"] == "True", "urban": r["urban"] == "True"})
            shires[r["county"]] = r["countyName"]
            if r["hundred"]:
                hundreds[(r["county"], r["hundred"])] = r["hundred"]
            for col in ("lords1066", "tenantsInChief", "tenants1086"):
                for n in filter(None, (x.strip() for x in r[col].split(";"))):
                    holders[_slug(n)] = n
        for c, n in shires.items():
            yield (f"dom:shire:{c}", "territory", n, {"kind": "shire"})
        for (c, h), n in hundreds.items():
            yield (f"dom:hundred:{c}:{_slug(h)}", "territory", n, {"kind": "hundred", "shire": c})
        for s, n in holders.items():
            # People and institutions (bishops, abbeys) share one id space until identities are matched.
            yield (f"dom:holder:{s}", "character", n, {"identity": "name only"})

    def assertions(self):
        for r in self._rows():
            yield from self._place(r)
        est = os.path.join(self.dir, "estimates.csv")
        if os.path.exists(est):
            with open(est, newline="") as f:
                for r in csv.DictReader(f):
                    yield Assertion(f"dom:place:{r['placeId']}", "dwellings_estimated", "", "dom",
                                    f"estimates/{r['placeId']}", status="inferred", confidence="low",
                                    valid_from=YEAR, calendar=CAL, evidence_kind="inference",
                                    derivation={"model": "Hotham 2026 dwelling estimate",
                                                "inputs": [r["kind"]], "assumptions": r["method"]},
                                    data={"value": _num(r["dwellings_estimated"])})

    def _place(self, r):
        pid = r["placeId"]
        subj = f"dom:place:{pid}"
        rec = f"places/{pid}"
        ref = f"opendomesday:{r['openDomesdayPath']}" if r["openDomesdayPath"] else ""
        common = dict(source="dom", record=rec, valid_from=YEAR, observed=YEAR, calendar=CAL,
                      wording=ref)

        lat, lng = _num(r["lat"]), _num(r["lng"])
        if lat is not None and lng is not None:
            lost = r["likelyLost"] == "True"
            yield Assertion(subj, "located_at", "", status="inferred", confidence="low" if lost else "high",
                            location={"lon": lng, "lat": lat, "grid_ref": r["gridRef"]},
                            spatial_resolution="settlement (1 km grid reference)", evidence_kind="scholarship",
                            derivation={"model": "Hull Domesday Project place identification",
                                        "inputs": ["Domesday place-name", "modern place"],
                                        "assumptions": "the Domesday vill lies at the modern place"},
                            note="likely lost" if lost else "", **common)
        yield Assertion(subj, "in_shire", f"dom:shire:{r['county']}", **common)
        if r["hundred"]:
            yield Assertion(subj, "in_hundred", f"dom:hundred:{r['county']}:{_slug(r['hundred'])}", **common)

        by_class = {k: _num(r[k]) for k in HOUSEHOLD_CLASSES if _num(r[k])}
        hh = _num(r["households"])
        if hh is not None or by_class:
            yield Assertion(subj, "households", "", data={"total": hh, "by_class": by_class,
                                                          "unit": "recorded heads of household"},
                            note="Domesday counts heads of household, not people", **common)
        for col, pred, unit in (("ploughlands", "ploughlands", "ploughlands"),
                                ("meadowAcres", "meadow_acres", "acres"),
                                ("mills", "mills", "mills"),
                                ("geldUnits", "geld_units", "hides or carucates")):
            v = _num(r[col])
            if v is not None:
                yield Assertion(subj, pred, "", data={"value": v, "unit": unit}, **common)
        teams = {k: _num(r[c]) for k, c in (("total", "ploughTeams"), ("lord", "lordsTeams"),
                                            ("men", "mensTeams")) if _num(r[c]) is not None}
        if teams:
            yield Assertion(subj, "plough_teams", "", data={**teams, "unit": "teams of eight oxen"}, **common)
        for col, year, label in (("value1066", (1066, 0, 0), "1066"), ("valueLater", None, "later"),
                                 ("value1086", YEAR, "1086")):
            v = _num(r[col])
            if v is None:
                continue
            kw = dict(common)
            if year:
                kw["valid_from"] = year
            else:
                kw["valid_from"], kw["resolution"] = (1066, 0, 0), "interval"
                kw["valid_to"] = YEAR
            yield Assertion(subj, "annual_value", "", data={"value": v, "unit": "pence", "when": label},
                            alternatives=f"{subj}:value:{label}", **kw)
        stock = {k: _num(r[k]) for k in LIVESTOCK if _num(r[k])}
        if stock:
            yield Assertion(subj, "livestock", "", data={"counts": stock,
                                                         "note": "mainly Little Domesday and Exon detail"},
                            **common)
        res = {k: _num(r[k]) for k in RESOURCES if _num(r[k])}
        if res:
            yield Assertion(subj, "resources", "", data=res, **common)
        flags = {k: int(_num(r[c]) or 0) for k, c in (("church", "church_entries"), ("castle", "castle_entries"),
                                                     ("market", "market_entries"), ("waste", "waste_entries"))
                 if _num(r[c])}
        if flags:
            yield Assertion(subj, "recorded_features", "", data={"entries": flags}, **common)
        for col, pred, year in (("lords1066", "held_by", (1066, 0, 0)),
                                ("tenantsInChief", "tenant_in_chief", YEAR),
                                ("tenants1086", "tenant", YEAR)):
            names = [x.strip() for x in r[col].split(";") if x.strip()]
            for i, n in enumerate(names):
                kw = dict(common)
                kw["valid_from"] = year
                yield Assertion(subj, pred, f"dom:holder:{_slug(n)}",
                                data={"rank_in_place": i + 1, "list_cut_at": 3}, **kw)
