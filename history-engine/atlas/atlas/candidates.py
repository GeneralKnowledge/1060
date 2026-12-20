"""Harvest Wikidata events as unconfirmed candidates for the Atlas.

The curated catalogue holds a few hundred turning points. This layer adds
thousands more from Wikidata (battles, sieges, wars, treaties, revolts,
coups, invasions, campaigns, massacres, earthquakes, famines, epidemics,
expeditions), each labelled as a candidate:

- `status: "unknown"`: nobody has reviewed it; Wikidata is one source.
- never mixed into catalogue/*.toml; promotion to a curated record is a
  separate, deliberate step.
- joined to the curated Atlas where Wikidata itself says so: the candidate is
  `part of` (P361) an Atlas event, or one of its participants is an Atlas
  participant. Those joins are `basis: documented` (a Wikidata statement),
  never the curator's reading.

Region comes from the item's own coordinates, else its location's, else its
country's, mapped onto the Atlas regions by rough boxes. Thin regions (outside
Europe) are listed first in the queue for review.

Wikidata is CC0, so candidates.json.gz is committed (one JSON object per line).
"""

from __future__ import annotations

import gzip
import json
import time
from collections import Counter

from .catalogue import ROOT, load_events, load_wikidata_links, VALIDATION_PERIODS
from .wikidata import _post, _year

CANDIDATES = ROOT / "candidates.json.gz"
FIRST, LAST = -800, 1900

# Wikidata class -> Atlas family. Direct P31 only: subclass walks time out.
CLASSES = {
    "Q178561": ("battle", "battle"), "Q188055": ("battle", "siege"),
    "Q198": ("campaign", "war"), "Q8465": ("campaign", "civil_war"),
    "Q831663": ("campaign", "military_campaign"), "Q467011": ("campaign", "invasion"),
    "Q131569": ("treaty", "treaty"), "Q625298": ("treaty", "peace_treaty"),
    "Q10931": ("revolution", "revolution"), "Q124734": ("revolution", "rebellion"),
    "Q45382": ("succession", "coup"), "Q3199915": ("social", "massacre"),
    "Q7944": ("disaster", "earthquake"), "Q168247": ("disaster", "famine"),
    "Q44512": ("disaster", "epidemic"), "Q2401485": ("exploration", "expedition"),
    "Q49773": ("social", "social_movement"), "Q1006311": ("campaign", "war_of_national_liberation"),
}
# Classes big enough to split into year windows so WDQS does not time out.
SPLIT = {"Q178561": 100, "Q188055": 200}

QUERY = """
SELECT ?item (SAMPLE(?lab) AS ?label) (MIN(?d) AS ?date) (MAX(?e) AS ?end)
       (SAMPLE(?c) AS ?coord) (SAMPLE(?lc) AS ?loccoord) (SAMPLE(?cc) AS ?ccoord)
       (SAMPLE(?sl) AS ?sitelinks) (SAMPLE(?art) AS ?article)
       (GROUP_CONCAT(DISTINCT STRAFTER(STR(?p), "entity/")) AS ?parts)
       (GROUP_CONCAT(DISTINCT STRAFTER(STR(?w), "entity/")) AS ?winners)
       (GROUP_CONCAT(DISTINCT STRAFTER(STR(?po), "entity/")) AS ?partof) WHERE {
  ?item wdt:P31 wd:%(cls)s .
  { ?item wdt:P585 ?d } UNION { ?item wdt:P580 ?d }
  FILTER(YEAR(?d) >= %(lo)d && YEAR(?d) < %(hi)d)
  OPTIONAL { ?item rdfs:label ?lab FILTER(LANG(?lab) = "en") }
  OPTIONAL { ?item wdt:P582 ?e }
  OPTIONAL { ?item wdt:P625 ?c }
  OPTIONAL { ?item wdt:P276 ?loc . ?loc wdt:P625 ?lc }
  OPTIONAL { ?item wdt:P17 ?cty . ?cty wdt:P625 ?cc }
  OPTIONAL { ?item wikibase:sitelinks ?sl }
  OPTIONAL { ?art schema:about ?item ; schema:isPartOf <https://en.wikipedia.org/> }
  OPTIONAL { ?item wdt:P710 ?p }
  OPTIONAL { ?item wdt:P1346 ?w }
  OPTIONAL { ?item wdt:P361 ?po }
} GROUP BY ?item"""

# (region, lon_min, lon_max, lat_min, lat_max); first match wins, so order matters.
BOXES = [
    ("british_isles", -11, 1.8, 49.9, 61), ("europe_north", 4, 32, 54.5, 72),
    ("europe_north", -25, -12, 62, 67),
    ("mediterranean", 12.3, 15.7, 35.7, 38.4),   # Sicily and Malta before North Africa
    ("japan_korea", 124, 146, 30, 46), ("china", 73, 135, 18, 54),
    ("southeast_asia", 92, 141, -11, 28), ("south_asia", 60, 97, 5, 37),
    ("europe_east", 22, 60, 46, 70),             # Russia and Ukraine before the steppe
    ("iran", 46, 63, 25, 40), ("central_asia_steppe", 46, 120, 37, 56),
    ("balkans_anatolia", 19, 45, 35.5, 46.5), ("balkans_anatolia", 13.5, 19, 42, 46.5),
    ("middle_east", 32, 60, 12, 37.5),
    ("africa_north", -10, 35, 19, 37.5),
    ("europe_central", 5, 25, 45, 55),
    ("europe_west", -10, 8, 42, 51.5), ("mediterranean", -10, 36, 30, 45),
    ("africa_west", -18, 16, 0, 19), ("africa_east", 22, 52, -12, 19),
    ("africa_central_south", 8, 52, -35, 0), ("africa_central_south", 16, 22, 0, 19),
    ("americas_north", -170, -50, 24, 72), ("americas_meso", -118, -59, 7, 24),
    ("americas_andes", -82, -63, -40, 7), ("americas_south", -75, -30, -56, 7),
    ("oceania", 110, 180, -50, -11), ("oceania", -180, -130, -50, 25),
]
EUROPE = {"british_isles", "europe_west", "europe_central", "europe_east", "europe_north",
          "mediterranean", "balkans_anatolia"}


def region_of(lon: float, lat: float) -> str | None:
    for name, x0, x1, y0, y1 in BOXES:
        if x0 <= lon <= x1 and y0 <= lat <= y1:
            return name
    return None


def _point(wkt: str | None):
    if not wkt or not wkt.startswith("Point("):
        return None
    lon, lat = wkt[6:-1].split()
    return float(lon), float(lat)


def _yr(v: str | None):
    """Year from a WDQS date; None for 'unknown value' and other non-dates."""
    try:
        return _year(v) if v else None
    except ValueError:
        return None


def _windows(cls: str):
    step = SPLIT.get(cls)
    if not step:
        yield FIRST, LAST + 1
        return
    lo = FIRST
    while lo <= LAST:
        yield lo, min(lo + step, LAST + 1)
        lo += step


def harvest(pause: float = 1.0) -> list[dict]:
    rows: dict[str, dict] = {}
    for cls, (family, sub) in CLASSES.items():
        for lo, hi in _windows(cls):
            # WDQS YEAR() is astronomical; the filter bounds are close enough here.
            for b in _post(QUERY % {"cls": cls, "lo": lo, "hi": hi}):
                qid = b["item"]["value"].rsplit("/", 1)[1]
                if qid in rows:
                    continue
                v = {k: b[k]["value"] for k in b}
                if _yr(v.get("date")) is None:
                    continue
                pt, where = None, None
                for key, label in (("coord", "item"), ("loccoord", "location"), ("ccoord", "country")):
                    pt = _point(v.get(key))
                    if pt:
                        where = label
                        break
                rows[qid] = {
                    "qid": qid, "label": v.get("label", ""), "family": family, "sub": sub,
                    "year": _yr(v["date"]), "end": _yr(v.get("end")),
                    "lonlat": [round(pt[0], 3), round(pt[1], 3)] if pt else None, "coord_from": where,
                    "region": region_of(*pt) if pt else None,
                    "sitelinks": int(v.get("sitelinks", 0)),
                    "enwiki": v["article"].rsplit("/wiki/", 1)[1] if v.get("article") else None,
                    "participants": v.get("parts", "").split(),
                    "winners": v.get("winners", "").split(),
                    "part_of": v.get("partof", "").split(),
                }
            time.sleep(pause)
    return sorted(rows.values(), key=lambda r: (r["year"], r["qid"]))


def join(cands: list[dict]) -> list[dict]:
    """Attach Wikidata-stated links to the curated Atlas; drop items it already holds."""
    links = load_wikidata_links()
    atlas_q = {v["qid"]: k for k, v in links.items() if v.get("qid")}
    ents = json.loads((ROOT / "entities.json").read_text(encoding="utf-8"))
    start = {e.id: e.start.year for e in load_events()}
    ent_q = {v["qid"]: k for k, v in ents.items() if v.get("qid")}
    out = []
    for c in cands:
        if c["qid"] in atlas_q:
            continue  # already a curated record
        c["status"] = "unknown"
        c["source"] = "wikidata"
        c["atlas_parent"] = sorted(atlas_q[q] for q in c["part_of"] if q in atlas_q)
        # Wikidata dates a part before the whole we curated: keep the link, flag it,
        # and do not make it a requirement (it would release in an untouched replay).
        c["parent_date_conflict"] = [p for p in c["atlas_parent"] if c["year"] < start[p]]
        c["atlas_participants"] = sorted(ent_q[q] for q in c["participants"] if q in ent_q)
        c["period"] = _period(c["year"]) if _period(c["year"]) != "other" else None
        out.append(c)
    return out


def _period(year: int) -> str:
    return next((f"{a}..{b}" for a, b in VALIDATION_PERIODS if a <= year <= b), "other")


WEIGHTS = {"region": 3.0, "period": 2.0, "family": 1.5, "sources": 1.0, "connectivity": 1.0}


def score_parts(c: dict, have: dict) -> dict:
    """Why a candidate is worth reviewing next, each part in 0..1.

    region / period / family: how thin the curated Atlas is there (1 = nothing yet).
    sources: how much there is to review it from (Wikipedia article, coordinates,
             participants), not how famous it is.
    connectivity: how far it would tie into the existing causal network
             (part of a curated event, shares participants with it).
    Sitelink counts are deliberately left out: they measure digital attention, not
    historical importance. Importance is a separate, human judgement (`importance`)."""
    def deficit(kind, key):
        top = max(have[kind].values(), default=1) or 1
        return 1 - min(have[kind].get(key, 0), top) / top
    return {
        "region": deficit("region", c["region"]) if c["region"] else 0.0,
        "period": deficit("period", _period(c["year"])),
        "family": deficit("family", c["family"]),
        "sources": (bool(c["enwiki"]) + bool(c["lonlat"]) + bool(c["participants"])) / 3,
        "connectivity": min(1.0, 0.5 * bool(c["atlas_parent"]) + 0.25 * min(2, len(c["atlas_participants"]))),
    }


def review_queue(cands: list[dict], n: int = 50, events=None) -> list[dict]:
    """Next candidates to review, chosen greedily: after each pick the curated
    counts are updated, so the queue spreads across regions, periods and families
    instead of filling one gap with the same kind of event."""
    events = events if events is not None else load_events()
    have = {"region": Counter(), "period": Counter(), "family": Counter()}
    for e in events:
        for r in e.raw["region"] if isinstance(e.raw["region"], list) else [e.raw["region"]]:
            have["region"][r] += 1
        have["period"][_period(e.start.year)] += 1
        have["family"][e.raw["family"]] += 1
    pool = [c for c in cands if c["region"]]
    out = []
    for _ in range(min(n, len(pool))):
        best, best_s, best_parts = None, -1.0, None
        for c in pool:
            parts = score_parts(c, have)
            s = sum(WEIGHTS[k] * v for k, v in parts.items())
            if s > best_s:
                best, best_s, best_parts = c, s, parts
        pool.remove(best)
        out.append({**best, "score": round(best_s, 2), "why": {k: round(v, 2) for k, v in best_parts.items()}})
        have["region"][best["region"]] += 1
        have["period"][_period(best["year"])] += 1
        have["family"][best["family"]] += 1
    return out


def summary(cands: list[dict]) -> dict:
    return {
        "candidates": len(cands),
        "family": Counter(c["family"] for c in cands).most_common(),
        "region": Counter(c["region"] or "unplaced" for c in cands).most_common(),
        "period": Counter(c["period"] or "other" for c in cands).most_common(),
        "with_coordinates": sum(1 for c in cands if c["lonlat"]),
        "coord_from": Counter(c["coord_from"] or "none" for c in cands).most_common(),
        "with_participants": sum(1 for c in cands if c["participants"]),
        "with_winner": sum(1 for c in cands if c["winners"]),
        "parent_date_conflict": sum(1 for c in cands if c.get("parent_date_conflict")),
        "part_of_atlas_event": sum(1 for c in cands if c["atlas_parent"]),
        "shares_atlas_participant": sum(1 for c in cands if c["atlas_participants"]),
        "outside_europe": sum(1 for c in cands if c["region"] and c["region"] not in EUROPE),
    }


def load() -> list[dict]:
    if not CANDIDATES.exists():
        return []
    with gzip.open(CANDIDATES, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def run() -> dict:
    cands = join(harvest())
    from .places import CACHE, tag_candidates
    if (CACHE / "cliopatria.geojson").exists():
        tag_candidates(cands)
    # mtime=0 keeps the file byte-identical across reruns with the same data
    with gzip.GzipFile(CANDIDATES, "wb", mtime=0) as f:
        f.write("".join(json.dumps(c, ensure_ascii=False, sort_keys=True) + "\n"
                        for c in cands).encode("utf-8"))
    return summary(cands)


def to_overlay(cands: list[dict] | None = None) -> dict:
    """Candidates as engine anchors. Only Wikidata's own `part of` links to the
    Atlas become requirements (a battle needs its war); the rest stand alone."""
    cands = cands if cands is not None else load()
    anchors = []
    for c in cands:
        anchors.append({
            "id": f"wd:{c['qid']}", "year": c["year"],
            "kind": "battle" if c["family"] == "battle" else "event",
            "subject": f"wd:{c['qid']}", "text": c["label"] or c["qid"], "persons": [],
            "requires": [{"anchor": f"atlas:{p}", "type": "necessary", "basis": "documented",
                          "note": "Wikidata P361 part of"} for p in c["atlas_parent"] if p not in c.get("parent_date_conflict", [])],
            "evidence": {"source": "wikidata", "status": "unknown", "resolution": "year",
                         "independent": False, "candidate": True},
            "data": {"family": c["family"], "sub": c["sub"], "region": c["region"],
                     "participants": [f"wd:{q}" for q in c["participants"]],
                     "winner": [f"wd:{q}" for q in c["winners"]]},
        })
    return {"id": "world_events_atlas_candidates",
            "title": "World Events Atlas: unreviewed Wikidata candidates",
            "note": "Unreviewed. status unknown. Never treat as curated history.",
            "anchors": anchors}
