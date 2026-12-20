"""Places and polities for Atlas events.

A location is its own record, never fixed to one polity:

    loc id        "loc:wd:Q…" (a Wikidata place) or "loc:atlas:<event>" (the event's own point)
    names         label plus Pleiades names where one is matched
    lonlat        representative point (Wikidata P625, or Pleiades)
    pleiades      Pleiades place id within 10 km whose name matches, for events before 700 CE
    control       dated spans of the Cliopatria polities whose shapes contain the point:
                  [{polity: clio slug, name, qid, from, to, source, status}]
    events        Atlas events at this location

Control is `inferred`: a point inside a coarse historical map shape says who
probably held the place, not that a source says so. A place can pass between
polities and back; every change is its own span.

The same pass joins Atlas `p:` participants to Cliopatria polities through their
Wikidata ids (`polities`), which is what lets an event depend on a state existing.

Inputs (data_cache/, not committed): Cliopatria GeoJSON (fetched as the engine
does), Pleiades places.csv and names.csv (github.com/isawnyu/pleiades.datasets,
CC BY 3.0). Output: ../places.json (committed; Wikidata CC0 points, Pleiades ids,
Cliopatria-derived spans, CC BY 4.0, attribution in SOURCES.md).
"""

from __future__ import annotations

import csv
import json
import math
import sys
import time
from collections import defaultdict

from .catalogue import ROOT, load_events, load_wikidata_links
from .wikidata import _post

PLACES = ROOT / "places.json"
CACHE = ROOT / "data_cache"
CELL = 5.0  # degrees, spatial index cell


# --- geometry ---------------------------------------------------------------

def _rings(geom: dict):
    polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
    for poly in polys:
        yield poly


def _in_ring(x: float, y: float, ring) -> bool:
    inside = False
    j = len(ring) - 1
    for i in range(len(ring)):
        xi, yi = ring[i][0], ring[i][1]
        xj, yj = ring[j][0], ring[j][1]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-12) + xi:
            inside = not inside
        j = i
    return inside


def _contains(geom: dict, x: float, y: float) -> bool:
    for poly in _rings(geom):
        if poly and _in_ring(x, y, poly[0]) and not any(_in_ring(x, y, h) for h in poly[1:]):
            return True
    return False


class ShapeIndex:
    """Cliopatria polity shapes bucketed by grid cell for point lookups."""

    def __init__(self, path):
        from history_engine.build import slug
        with open(path, encoding="utf-8") as f:
            feats = json.load(f)["features"]
        self.feats = []
        self.grid = defaultdict(list)
        for ft in feats:
            p = ft["properties"]
            if p["Type"] != "POLITY" or p["Name"].startswith("(") or not ft.get("geometry"):
                continue
            xs = [c[0] for poly in _rings(ft["geometry"]) for c in poly[0]]
            ys = [c[1] for poly in _rings(ft["geometry"]) for c in poly[0]]
            if not xs:
                continue
            bbox = (min(xs), min(ys), max(xs), max(ys))
            k = len(self.feats)
            self.feats.append({"slug": slug(p["Name"]), "name": p["Name"], "qid": p.get("Wikidata") or None,
                               "from": p["FromYear"], "to": p["ToYear"], "bbox": bbox, "geom": ft["geometry"]})
            for gx in range(math.floor(bbox[0] / CELL), math.floor(bbox[2] / CELL) + 1):
                for gy in range(math.floor(bbox[1] / CELL), math.floor(bbox[3] / CELL) + 1):
                    self.grid[(gx, gy)].append(k)

    def at(self, x: float, y: float, year: int | None = None) -> list[dict]:
        out = []
        for k in self.grid.get((math.floor(x / CELL), math.floor(y / CELL)), []):
            f = self.feats[k]
            if year is not None and not f["from"] <= year <= f["to"]:
                continue
            b = f["bbox"]
            if b[0] <= x <= b[2] and b[1] <= y <= b[3] and _contains(f["geom"], x, y):
                out.append(f)
        return out

    def history(self, x: float, y: float) -> list[dict]:
        """Dated control spans at a point, adjacent shapes of one polity merged."""
        spans = sorted(((f["slug"], f["name"], f["qid"], f["from"], f["to"]) for f in self.at(x, y)),
                       key=lambda s: (s[0], s[3]))
        merged: list[list] = []
        for s in spans:
            if merged and merged[-1][0] == s[0] and s[3] <= merged[-1][4] + 1:
                merged[-1][4] = max(merged[-1][4], s[4])
            else:
                merged.append(list(s))
        return [{"polity": m[0], "name": m[1], "qid": m[2], "from": m[3], "to": m[4],
                 "source": "cliopatria", "status": "inferred"}
                for m in sorted(merged, key=lambda m: (m[3], m[0]))]


# --- Pleiades -----------------------------------------------------------------

def load_pleiades():
    places, names = {}, defaultdict(set)
    with open(CACHE / "pleiades" / "places.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            try:
                places[r["id"]] = (float(r["representative_longitude"]), float(r["representative_latitude"]), r["title"])
            except ValueError:
                continue
    with open(CACHE / "pleiades" / "names.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            for k in ("romanized_form_1", "romanized_form_2", "romanized_form_3", "title"):
                if r.get(k):
                    names[r["place_id"]].add(r[k].strip().lower())
    return places, names


def _km(a, b) -> float:
    dx = (a[0] - b[0]) * math.cos(math.radians((a[1] + b[1]) / 2))
    return 111.2 * math.hypot(dx, a[1] - b[1])


# --- Wikidata place lookup --------------------------------------------------

def _geocode(labels: dict[str, str]) -> dict[str, dict]:
    """key -> {qid, label, lonlat} for the best-ranked Wikidata hit that has coordinates."""
    out = {}
    items = list(labels.items())
    for i in range(0, len(items), 40):
        chunk = items[i:i + 40]
        values = " ".join('("%s" "%s")' % (k, v.replace('"', "")) for k, v in chunk)
        q = """SELECT ?key ?item ?itemLabel ?ord ?coord WHERE {
          VALUES (?key ?label) { %s }
          SERVICE wikibase:mwapi { bd:serviceParam wikibase:endpoint "www.wikidata.org";
            wikibase:api "EntitySearch"; mwapi:search ?label; mwapi:language "en".
            ?item wikibase:apiOutputItem mwapi:item. ?ord wikibase:apiOrdinal true. }
          FILTER(?ord < 5)
          ?item wdt:P625 ?coord .
          SERVICE wikibase:label { bd:serviceParam wikibase:language "en". } }""" % values
        best = {}
        for b in _post(q):
            k, o = b["key"]["value"], int(b["ord"]["value"])
            w = b["coord"]["value"]
            if not w.startswith("Point(") or (k in best and best[k][0] <= o):
                continue
            lon, lat = map(float, w[6:-1].split())
            best[k] = (o, {"qid": b["item"]["value"].rsplit("/", 1)[1],
                           "label": b.get("itemLabel", {}).get("value", ""), "lonlat": [lon, lat]})
        out.update({k: v for k, (_, v) in best.items()})
        time.sleep(1)
    return out


def _point(wkt: str):
    if wkt.startswith("Point("):
        lon, lat = map(float, wkt[6:-1].split())
        return [lon, lat]
    return None


def _fits_region(pt, e) -> bool:
    """A searched place must fall in one of the event's own regions (rough boxes), or it
    is a wrong hit (a guesthouse, a modern district, a namesake elsewhere)."""
    from .candidates import region_of
    regions = e.raw["region"] if isinstance(e.raw["region"], list) else [e.raw["region"]]
    return region_of(*pt) in regions


def build(network: bool = True) -> dict:
    sys.path.insert(0, str(ROOT.parent))
    events = load_events()
    links = load_wikidata_links()
    raw = json.loads((ROOT / "build" / "wikidata_events.json").read_text(encoding="utf-8")) \
        if (ROOT / "build" / "wikidata_events.json").exists() else {}
    by_title = {v: k for k, v in ((e.id, e.enwiki) for e in events)}
    event_point = {}
    for title, r in raw.items():
        pts = [p for p in (_point(c) for c in r.get("coord", [])) if p]
        if pts and title in by_title:
            event_point[by_title[title]] = pts[0]
    # geocode the first named place of events that have no point of their own
    todo = {e.id: e.raw.get("place", "").split(",")[0].split(" and ")[0].strip()
            for e in events if e.id not in event_point and e.raw.get("place")}
    geo = _geocode({k: v for k, v in todo.items() if v}) if network else {}

    pl_places, pl_names = load_pleiades()
    pl_grid = defaultdict(list)
    for pid, (x, y, _) in pl_places.items():
        pl_grid[(math.floor(x), math.floor(y))].append(pid)

    def pleiades_near(pt, name, km=10.0):
        cands = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for pid in pl_grid.get((math.floor(pt[0]) + dx, math.floor(pt[1]) + dy), []):
                    d = _km(pt, pl_places[pid][:2])
                    if d <= km and name and name.lower() in pl_names[pid] | {pl_places[pid][2].lower()}:
                        cands.append((d, pid))
        return min(cands)[1] if cands else None

    index = ShapeIndex(CACHE / "cliopatria.geojson")
    locs: dict[str, dict] = {}
    event_loc = {}
    for e in events:
        if e.id in event_point:
            lid, pt, label, qid, how = f"loc:atlas:{e.id}", event_point[e.id], e.raw.get("place", ""), None, "event_item"
        elif e.id in geo and _fits_region(geo[e.id]["lonlat"], e):
            g = geo[e.id]
            lid, pt, label, qid, how = f"loc:wd:{g['qid']}", g["lonlat"], g["label"], g["qid"], "place_search"
        else:
            continue
        pt = [round(pt[0], 4), round(pt[1], 4)]
        rec = locs.setdefault(lid, {"id": lid, "names": [label] if label else [], "lonlat": pt,
                                    "wikidata": qid, "pleiades": None, "how": how,
                                    "control": index.history(*pt), "events": []})
        rec["events"].append(e.id)
        if e.start.year < 700 and not rec["pleiades"]:
            name = todo.get(e.id) or e.raw.get("place", "").split(",")[0].strip()
            pid = pleiades_near(pt, name)
            if pid:
                rec["pleiades"] = pid
                rec["names"] = sorted(set(rec["names"]) | {pl_places[pid][2]})
        event_loc[e.id] = lid

    # Atlas polities -> Cliopatria polities by Wikidata id
    ents = json.loads((ROOT / "entities.json").read_text(encoding="utf-8"))
    clio_by_q = defaultdict(set)
    for f in index.feats:
        if f["qid"]:
            clio_by_q[f["qid"]].add(f["slug"])
    polities = {s: sorted(clio_by_q[v["qid"]]) for s, v in ents.items()
                if s.startswith("p:") and v.get("qid") and clio_by_q.get(v["qid"])}

    out = {"note": __doc__.split("\n\n")[1].strip(), "locations": sorted(locs.values(), key=lambda r: r["id"]),
           "event_location": event_loc, "polities": polities}
    PLACES.write_text(json.dumps(out, indent=1, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    return out


def load() -> dict:
    return json.loads(PLACES.read_text(encoding="utf-8")) if PLACES.exists() else {
        "locations": [], "event_location": {}, "polities": {}}


def holder(loc: dict, year: int) -> list[str]:
    """Cliopatria polities that held a location in a year (more than one where shapes overlap)."""
    return [c["polity"] for c in loc["control"] if c["from"] <= year <= c["to"]]


def tag_candidates(cands: list[dict], index: ShapeIndex | None = None) -> list[dict]:
    """Add `held_by`: the Cliopatria polities whose shapes contain each candidate in its year."""
    index = index or ShapeIndex(CACHE / "cliopatria.geojson")
    for c in cands:
        c["held_by"] = sorted({f["slug"] for f in index.at(*c["lonlat"], c["year"])}) if c["lonlat"] else []
    return cands
