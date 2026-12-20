"""Fill places that have no economic record with estimates borrowed from places that do.

Domesday describes about 14,000 English places in 1086. Scotland, Wales beyond
the March, Normandy and the rest of the first world have nothing like it. For
such a place this adapter takes the nearest Domesday places that recorded
households (rural places only, so no town makes a village look rich) and gives
the place their spread: the median as the value, the 10th to 90th percentile
as the range.

Every value is a labelled analogue, never a record:
  status inferred, confidence low, evidence kind inference, source dom_analogue
  (derives from dom, so its root is still Domesday Book: it adds no independent
  evidence), a derivation naming the donor places and their distance, and an
  `alternatives` key shared with the real record, so a real figure found later
  sits beside the estimate and wins.

A place that already has a documented value for a predicate is skipped.

Targets come from another adapter's output (default: PoMS places with
coordinates) or from `extra_targets` [(id, name, lon, lat)].
"""

from __future__ import annotations

import json
import math
import os

from ..evidence import Adapter, Assertion
from ..kb import Source

# Predicates borrowed from Domesday, the field read from each, and its unit.
FIELDS = {
    "households": ("total", "recorded heads of household"),
    "ploughlands": ("value", "ploughlands"),
    "plough_teams": ("total", "teams of eight oxen"),
    "meadow_acres": ("value", "acres"),
    "mills": ("value", "mills"),
    "annual_value": ("value", "pence"),
}
# Domesday names mills and meadow where they exist; a place that names none had none recorded.
ZERO_IF_ABSENT = ("mills", "meadow_acres")
K = 25                 # donor places per target
SKIP_KM = 2.0          # a target this close to a Domesday place is that place: not filled
FAR_KM = 60.0          # beyond this the median donor is far: say so


def _km(a, b):
    lon1, lat1, lon2, lat2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * math.asin(math.sqrt(h))


def _q(xs, p):
    xs = sorted(xs)
    if not xs:
        return None
    i = (len(xs) - 1) * p
    lo, hi = math.floor(i), math.ceil(i)
    return xs[lo] + (xs[hi] - xs[lo]) * (i - lo)


def load_donors(dom_dir):
    """Rural Domesday places with recorded households: {place: {lon, lat, households, ...}}."""
    places: dict = {}
    urban = set()
    with open(os.path.join(dom_dir, "entities.jsonl")) as f:
        for line in f:
            e = json.loads(line)
            if e.get("urban"):
                urban.add(e["id"])
    with open(os.path.join(dom_dir, "records.jsonl")) as f:
        for line in f:
            r = json.loads(line)
            s, p = r["subject"], r["predicate"]
            if s in urban or r["status"] != "verified" and p != "located_at":
                continue
            d = places.setdefault(s, {})
            if p == "located_at" and r["confidence"] != "low":
                d["lon"], d["lat"] = r["location"]["lon"], r["location"]["lat"]
            elif p == "annual_value":
                if r["data"].get("when") == "1086":
                    d[p] = r["data"]["value"]
            elif p in FIELDS:
                v = r["data"].get(FIELDS[p][0])
                if v is not None:
                    d[p] = v
    out = {k: v for k, v in places.items() if "lon" in v and v.get("households")}
    for v in out.values():
        for z in ZERO_IF_ABSENT:
            v.setdefault(z, 0)
    return out


def poms_targets(poms_dir):
    """PoMS places (not counties) with coordinates: [(id, name, lon, lat)]."""
    names, out = {}, []
    with open(os.path.join(poms_dir, "entities.jsonl")) as f:
        for line in f:
            e = json.loads(line)
            if e["type"] == "settlement":
                names[e["id"]] = e["name"]
    with open(os.path.join(poms_dir, "records.jsonl")) as f:
        for line in f:
            r = json.loads(line)
            if r["predicate"] == "located_at" and r["subject"] in names:
                out.append((r["subject"], names[r["subject"]], r["location"]["lon"], r["location"]["lat"]))
    return out


class AnalogueAdapter(Adapter):
    id = "analogue"
    name = "Domesday analogue estimates for places with no economic record (this project)"
    dimensions = ("economy_demography",)
    regions = ("scotland", "wales", "northern_england", "normandy")
    period = (1066, 1086)
    writes = ("dom_analogue",)

    def __init__(self, cache: str, build: str = "build/evidence", targets=None, extra_targets=(), kb=None):
        super().__init__(cache)
        self.build = build
        self.targets = targets
        self.extra = list(extra_targets)
        self.kb = kb
        self.filled: list = []

    def available(self):
        return os.path.exists(os.path.join(self.build, "dom", "records.jsonl"))

    def fetch(self):
        raise RuntimeError("run `evidence --source dom` (and poms for its places) first")

    def sources(self):
        from .domesday import DomesdayAdapter
        return DomesdayAdapter(self.cache).sources() + [Source("dom_analogue", "Domesday analogue estimates (nearest rural Domesday places)",
                       "derived; inputs CC BY-NC-SA 4.0", True, "derived", root_source="domesday_book",
                       evidence_class="derived", derives_from=("dom",))]

    def _targets(self):
        t = list(self.targets) if self.targets is not None else []
        if self.targets is None and os.path.exists(os.path.join(self.build, "poms", "records.jsonl")):
            t = poms_targets(os.path.join(self.build, "poms"))
        return t + self.extra

    def _documented(self, subject, predicate):
        if self.kb is None:
            return False
        return any(s.status in ("verified", "corroborated") for s in self.kb.find(predicate, subject=subject))

    def assertions(self):
        donors = load_donors(os.path.join(self.build, "dom"))
        pts = [(v["lon"], v["lat"], k) for k, v in donors.items()]
        for tid, name, lon, lat in self._targets():
            near = sorted((_km((lon, lat), (x, y)), k) for x, y, k in pts)
            if not near or near[0][0] < SKIP_KM:
                continue
            use = near[:K]
            dist = _q([d for d, _ in use], 0.5)
            self.filled.append(tid)
            for pred, (_, unit) in FIELDS.items():
                if self._documented(tid, pred):
                    continue
                xs = [donors[k][pred] for _, k in use if donors[k].get(pred) is not None]
                if len(xs) < 5:
                    continue
                lo, mid, hi = _q(xs, 0.1), _q(xs, 0.5), _q(xs, 0.9)
                yield Assertion(
                    tid, pred, "", "dom_analogue", f"{tid}:{pred}", status="inferred", confidence="low",
                    valid_from=(1086, 0, 0), calendar="julian", evidence_kind="inference",
                    alternatives=f"{tid}:value:1086" if pred == "annual_value" else f"{tid}:{pred}",
                    derivation={"model": "nearest rural Domesday places (median, 10th-90th percentile)",
                                "inputs": [k for _, k in use],
                                "assumptions": "the place resembled the nearest recorded English places in "
                                               "1086; no local record exists"},
                    note="borrowed from England in 1086, not a record of this place"
                         + ("; donors far away (median %.0f km)" % dist if dist > FAR_KM else ""),
                    data={"value": round(mid, 1), "range": [round(lo, 1), round(hi, 1)], "unit": unit,
                          "donors": len(xs), "donor_median_km": round(dist, 1),
                          "place_name": name, "basis": "England 1086 (Domesday), nearest rural places", "when": "1086" if pred == "annual_value" else None})
