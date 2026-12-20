"""World coverage: the whole Cliopatria record, every region and period, and an
honest count of what the knowledge base knows, proposes and lacks there.

This is separate from the Europe 1000-1499 build (which stays the frozen
baseline). It reuses the same readers with a worldwide window, assigns each
polity to a macro-region by the centroid of its first border, and measures
per region and period:

  polities, polity-years            what Cliopatria maps
  ruler years (independent)         years with a dated ruler on Wikidata
  undated rulers                    rulers Wikidata names without reign dates
  game proposals                    years a Crusader Kings III title held by a
                                    mapped character could fill (private, local
                                    comparison only; never verified)
  Atlas events                      curated World Events Atlas records

Regions use the World Events Atlas vocabulary. Assignment is by a lon/lat rule
on one point, so it is approximate for large or moving polities.
"""

from __future__ import annotations

import json
import os
from collections import Counter, defaultdict

from .build import Window, build_world

WORLD = (-180.0, -90.0, 180.0, 90.0)
WORLD_WINDOW = Window(-3400, 2024, WORLD)

REGIONS = ("british_isles", "europe_west", "europe_central", "mediterranean", "europe_north", "europe_east",
           "balkans_anatolia", "middle_east", "iran", "central_asia_steppe", "south_asia", "china",
           "japan_korea", "southeast_asia", "africa_north", "africa_west", "africa_east",
           "africa_central_south", "americas_north", "americas_meso", "americas_andes", "americas_south",
           "oceania")
REGION_GROUP = {"british_isles": "Europe", "europe_west": "Europe", "europe_central": "Europe",
                "mediterranean": "Europe", "europe_north": "Europe", "europe_east": "Europe",
                "balkans_anatolia": "West Asia", "middle_east": "West Asia", "iran": "West Asia",
                "central_asia_steppe": "Central Asia", "south_asia": "South Asia", "china": "East Asia",
                "japan_korea": "East Asia", "southeast_asia": "Southeast Asia", "africa_north": "Africa",
                "africa_west": "Africa", "africa_east": "Africa", "africa_central_south": "Africa",
                "americas_north": "Americas", "americas_meso": "Americas", "americas_andes": "Americas",
                "americas_south": "Americas", "oceania": "Oceania"}
PERIODS = ((-3400, -1001), (-1000, -501), (-500, 199), (200, 599), (600, 999), (1000, 1299),
           (1300, 1599), (1600, 1899), (1900, 2024))


def period_label(p: tuple) -> str:
    def y(v):
        return f"{-v} BCE" if v < 0 else f"{v}"
    return f"{y(p[0])} to {y(p[1])}"


def region_of(lon: float, lat: float) -> str:
    """Macro-region of one point (approximate, see module notes)."""
    x, y = lon, lat
    if x < -140 or x >= 160 or (x >= 110 and y < -10) or (x >= 130 and y < 0):
        return "oceania"
    if x < -30:
        if y >= 23:
            return "americas_north"
        if y >= 7 and x < -60:
            return "americas_meso"
        if -35 <= y < 7 and x < -68:
            return "americas_andes"
        return "americas_south"
    if -11 <= x <= 2 and 49.8 <= y <= 61:
        return "british_isles"
    # Africa: south of the Mediterranean and west of Sinai, plus the Horn.
    if ((x <= 33.5 and (y < 33.5 or (x < 11.5 and y < 36))) or (y < 12.5 and x <= 52)
            or (33.5 < x < 42.5 and y < 18)):
        if y >= 19.5:
            return "africa_north"
        if x >= 30 and y >= -12:
            return "africa_east"
        if x < 16 and y >= -5:
            return "africa_west"
        return "africa_central_south"
    if y >= 33.5 and x <= 45 and not (x > 33.5 and y < 36):
        if x >= 26 and y < 42.5:
            return "balkans_anatolia"
        if 13.5 <= x < 30 and y < 46.5 and not (x < 19 and y < 44.8 and (x < 16 or y < 42)):
            return "balkans_anatolia"
        if y >= 54.5 and x <= 32:
            return "europe_north"
        if x >= 24 or (x >= 20 and y >= 46.5):
            return "europe_east"
        if 6.5 < x < 19 and y < 44.8:
            return "mediterranean"
        if x <= 7.5:
            return "europe_west"
        return "europe_central"
    if y >= 40 and x <= 50:
        return "europe_east"
    if 33.5 < x < 48 and 12 <= y < 40:
        return "middle_east"
    if 44 <= x < 67 and 24 <= y < 40:
        return "iran"
    if x < 60 and y < 30:
        return "middle_east"
    if 60 <= x < 97 and y < 37 and not (x >= 92 and y < 23.5):
        return "south_asia"
    if x >= 124 and y >= 33 and (x >= 129 or y < 43):
        return "japan_korea"
    if x >= 92 and y < 23.5 and not (x >= 105 and y >= 21.5):
        return "southeast_asia"
    if x >= 97 or (78 <= x < 97 and 27 <= y < 37):
        return "china" if (y < 42 or x >= 118) else "central_asia_steppe"
    return "central_asia_steppe"


def _ring_centroid(ring: list) -> tuple[float, float, float]:
    """Area and centroid of one polygon ring (shoelace, degrees)."""
    a = cx = cy = 0.0
    for (x0, y0), (x1, y1) in zip(ring, ring[1:] + ring[:1]):
        f = x0 * y1 - x1 * y0
        a += f
        cx += (x0 + x1) * f
        cy += (y0 + y1) * f
    if abs(a) < 1e-12:
        xs, ys = [p[0] for p in ring], [p[1] for p in ring]
        return 0.0, sum(xs) / len(xs), sum(ys) / len(ys)
    return abs(a) / 2, cx / (3 * a), cy / (3 * a)


def main_point(geom: dict) -> tuple[float, float]:
    """Centroid of the largest polygon of a (multi)polygon: a point inside the
    core of a scattered empire rather than the middle of its bounding box."""
    polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
    best = max((_ring_centroid([tuple(p[:2]) for p in poly[0]]) for poly in polys), key=lambda t: t[0])
    return round(best[1], 2), round(best[2], 2)


def polity_regions(cliopatria: str) -> dict:
    """slug -> region where the polity spent most of its mapped years (by the
    main point of each dated border)."""
    from .build import slug
    with open(cliopatria) as f:
        feats = json.load(f)["features"]
    votes: dict = defaultdict(Counter)
    for ft in feats:
        p = ft["properties"]
        if p["Type"] == "RELATION" or p["Name"].startswith("("):
            continue
        votes[slug(p["Name"])][region_of(*main_point(ft["geometry"]))] += p["ToYear"] - p["FromYear"] + 1
    return {k: v.most_common(1)[0][0] for k, v in votes.items()}


def fetch_rulers_extra(qids: list[str], cache: str, batch: int = 20) -> str:
    """Rulers the three strict routes (fetch.fetch_rulers) miss, by two looser ones:

      citizen   a citizen of the polity (P27) holding a monarch or head-of-state
                office, with dates on that office. Wikidata often files emperors
                and kings this way (Song, Ming, Khmer, Goryeo). It can also pick
                up a neighbour's ruler who is recorded as a citizen, so it is
                kept apart and counted separately.
      title     the polity's own office (P1906) held as a noble title (P97).

    Writes qid -> [[who, label, start, end, route]]."""
    from . import fetch
    out = os.path.join(cache, "wikidata_rulers_extra.json")
    if os.path.exists(out):
        return out
    rows: dict = {}
    for i in range(0, len(qids), batch):
        vals = " ".join("wd:" + q for q in qids[i:i + batch])
        q = f"""SELECT ?pol ?who ?whoLabel ?s ?e ?route WHERE {{ VALUES ?pol {{{vals}}}
          {{ ?who wdt:P27 ?pol; p:P39 ?st. ?st ps:P39 ?off. ?st pq:P580 ?s. OPTIONAL{{?st pq:P582 ?e}}
             FILTER EXISTS {{ ?off (wdt:P31|wdt:P279)/wdt:P279* ?cls. VALUES ?cls {{wd:Q116 wd:Q48352}} }}
             BIND("citizen" AS ?route) }}
          UNION {{ ?pol wdt:P1906 ?off. ?who p:P97 ?st. ?st ps:P97 ?off.
             OPTIONAL{{?st pq:P580 ?s}} OPTIONAL{{?st pq:P582 ?e}} BIND("title" AS ?route) }}
          OPTIONAL {{ ?who rdfs:label ?whoLabel. FILTER(lang(?whoLabel)="en") }} }}"""
        for b in fetch.sparql(q):
            pol = b["pol"]["value"].rsplit("/", 1)[1]
            who = b["who"]["value"].rsplit("/", 1)[1]
            rows.setdefault(pol, []).append([who, b.get("whoLabel", {}).get("value", who), fetch._year(b, "s"),
                                             fetch._year(b, "e"), b["route"]["value"]])
    os.makedirs(cache, exist_ok=True)
    with open(out, "w") as f:
        json.dump(rows, f)
    return out


def merge_rulers(strict: str, extra: str, out: str) -> str:
    """One rulers file in fetch.fetch_rulers' shape: strict routes plus the looser ones."""
    with open(strict) as f:
        a = json.load(f)
    with open(extra) as f:
        b = json.load(f)
    for q, rows in b.items():
        a.setdefault(q, []).extend(r[:4] for r in rows)
    with open(out, "w") as f:
        json.dump(a, f)
    return out


def build_global(cliopatria: str, rulers: str | None) -> dict:
    world = build_world(cliopatria, rulers, None, WORLD_WINDOW)
    regions = polity_regions(cliopatria)
    for pid, p in world["polities"].items():
        p["region"] = regions.get(pid) or region_of(*p["centroid"])
    return world


def undated_rulers(rulers_path: str) -> dict:
    """qid -> number of distinct rulers Wikidata names without usable reign dates."""
    with open(rulers_path) as f:
        raw = json.load(f)
    out = {}
    for q, rows in raw.items():
        dated = {r[0] for r in rows if r[2] is not None and r[3] is not None and r[3] >= r[2]}
        out[q] = len({r[0] for r in rows} - dated)
    return out


def _years(p: dict) -> set:
    return {y for sp in p["spans"] for y in range(sp[0]["from"], sp[-1]["to"] + 1)}


def coverage(world: dict, undated: dict | None = None, proposals: dict | None = None,
             events: list | None = None, candidates: list | None = None) -> dict:
    """Region x period table. `proposals`: polity -> set of years a game title could fill.
    `events`: [(region, year)] from the Atlas."""
    cells: dict = defaultdict(Counter)
    ruler_names: dict = defaultdict(set)
    for pid, p in world["polities"].items():
        years = _years(p)
        ruled = {y for r in p["reigns"] for y in range(r["from"], r["to"] + 1)} & years
        prop = (proposals or {}).get(pid, set()) & (years - ruled)
        for per in PERIODS:
            ys = {y for y in years if per[0] <= y <= per[1]}
            if not ys:
                continue
            c = cells[(p["region"], per)]
            c["polities"] += 1
            c["polity_years"] += len(ys)
            c["ruler_years"] += len(ruled & ys)
            c["proposal_years"] += len(prop & ys)
            if not any(per[0] <= r["to"] and r["from"] <= per[1] for r in p["reigns"]):
                c["polities_with_no_dated_ruler"] += 1
                if undated and undated.get(p["qid"] or "", 0):
                    c["of_which_undated_rulers_known"] += 1
            for r in p["reigns"]:
                if per[0] <= r["to"] and r["from"] <= per[1]:
                    ruler_names[(p["region"], per)].add(r["person"])
    for (reg, per), people in ruler_names.items():
        cells[(reg, per)]["distinct_rulers"] = len(people)
    for key, evs in (("atlas_events", events), ("atlas_candidates", candidates)):
        for reg, y in evs or []:
            for per in PERIODS:
                if per[0] <= y <= per[1]:
                    cells[(reg, per)][key] += 1
    rows = []
    for reg in REGIONS:
        for per in PERIODS:
            c = cells.get((reg, per), Counter())
            rows.append({"region": reg, "group": REGION_GROUP[reg], "period": list(per), **c})
    return {"regions": list(REGIONS), "periods": [list(p) for p in PERIODS], "cells": rows}


def atlas_events(catalogue_dir: str) -> list:
    """[(region, start year)] from the World Events Atlas TOML catalogue, if present."""
    import glob
    import tomllib
    out = []
    for f in sorted(glob.glob(os.path.join(catalogue_dir, "*.toml"))):
        with open(f, "rb") as fh:
            for e in tomllib.load(fh).get("event", []):
                y = int(str(e["start"]).lstrip("-").split("-")[0]) * (-1 if str(e["start"]).startswith("-") else 1)
                for r in e.get("region", []):
                    if r in REGION_GROUP:
                        out.append((r, y))
    return out


def atlas_candidates(path: str) -> list:
    """[(region, year)] from the Atlas's unreviewed Wikidata candidates
    (candidates.json.gz, one JSON object per line, status unknown)."""
    import gzip
    out = []
    with gzip.open(path, "rt") as f:
        for line in f:
            if not line.strip():
                continue
            e = json.loads(line)
            reg = e.get("region") or (region_of(*e["lonlat"]) if e.get("lonlat") else None)
            if reg in REGION_GROUP and isinstance(e.get("year"), int):
                out.append((reg, e["year"]))
    return out


def rulers_outside_map(world: dict, rulers_path: str) -> Counter:
    """(region, period) -> dated ruler-years Wikidata gives a polity in years
    Cliopatria does not map it. A sign of missing borders (or of a ruler
    attached to the wrong item), not of missing people."""
    with open(rulers_path) as f:
        raw = json.load(f)
    out: Counter = Counter()
    for p in world["polities"].values():
        ys, seen = _years(p), set()
        for who, _, s, e in raw.get(p["qid"] or "", []):
            if s is None or e is None or e < s or (who, s) in seen:
                continue
            seen.add((who, s))
            for y in range(max(s, PERIODS[0][0]), min(e, PERIODS[-1][1]) + 1):
                if y not in ys:
                    for per in PERIODS:
                        if per[0] <= y <= per[1]:
                            out[(p["region"], per)] += 1
    return out


def summary_by(cov: dict, key: str) -> dict:
    """Collapse the cell table by 'group', 'region' or 'period'."""
    out: dict = defaultdict(Counter)
    for c in cov["cells"]:
        k = c[key] if key != "period" else period_label(tuple(c["period"]))
        for f, v in c.items():
            if isinstance(v, int):
                out[k][f] += v
    return {k: dict(v) for k, v in out.items()}


# --- Readiness: separate dimensions, never one score ----------------------------

LEVEL_RULE = "none = nothing loaded; thin < 25%; partial 25-60%; usable >= 60% (events: per 1,000 polity-years, thin < 2, partial 2-10, usable >= 10)"


def _level(v, events=False):
    if not v:
        return "none"
    lo, hi = (2, 10) if events else (25, 60)
    return "thin" if v < lo else "partial" if v < hi else "usable"


def succession(world: dict, people: dict) -> Counter:
    """(region, period) -> counts over changes of ruler (Wikidata only): changes,
    successor with a recorded parent, successor related to the predecessor
    (child, parent or sibling by recorded parents)."""
    out: Counter = Counter()
    for p in world["polities"].values():
        seq = []
        for r in sorted(p["reigns"], key=lambda r: (r["from"], r["to"])):
            if not seq or seq[-1]["person"] != r["person"]:
                seq.append(r)
        for a, b in zip(seq, seq[1:]):
            per = next((x for x in PERIODS if x[0] <= b["from"] <= x[1]), None)
            if per is None:
                continue
            pa, pb = people.get(a["person"], {}), people.get(b["person"], {})
            par_b = {pb.get("father"), pb.get("mother")} - {None}
            par_a = {pa.get("father"), pa.get("mother")} - {None}
            k = (p["region"], per)
            out[k + ("changes",)] += 1
            out[k + ("parent_known",)] += bool(par_b)
            out[k + ("kin",)] += bool(a["person"] in par_b or b["person"] in par_a or (par_a & par_b))
    return out


def atlas_causes(catalogue_dir: str) -> Counter:
    """(region, start year) -> number of causal links recorded on curated Atlas events."""
    import glob
    import tomllib
    out: Counter = Counter()
    for f in sorted(glob.glob(os.path.join(catalogue_dir, "*.toml"))):
        with open(f, "rb") as fh:
            for e in tomllib.load(fh).get("event", []):
                st = str(e["start"])
                y = int(st.lstrip("-").split("-")[0]) * (-1 if st.startswith("-") else 1)
                for r in e.get("region", []):
                    out[(r, y)] += len(e.get("causes", []))
    return out


# Sources the catalogue thread has audited but the engine has not loaded, for
# 1000-1300 (catalogue frozen 2026-12-20). Region lists are coarse.
_EU = ("british_isles", "europe_west", "europe_central", "mediterranean", "europe_north", "europe_east")
CATALOGUED = {
    "economy": [("Domesday 1086", ("british_isles",)), ("BAHS crop yields 1211+", ("british_isles",)),
                ("British Economic Growth 1270+", ("british_isles",)), ("Clark/Allen prices", ("british_isles", "europe_west")),
                ("Buringh city estimates", _EU + ("balkans_anatolia",)), ("HYDE population grid", REGIONS),
                ("KK10 land use", REGIONS)],
    "routes": [("Inland navigation before 1348", ("british_isles",)), ("Gough Map roads c.1360", ("british_isles",)),
               ("Markets gazetteer to 1516", ("british_isles",)),
               ("DARMC Roman roads and ports", ("british_isles", "europe_west", "europe_central", "mediterranean",
                                                "balkans_anatolia", "middle_east", "africa_north"))],
    "environment": [("Old World Drought Atlas", _EU + ("balkans_anatolia", "middle_east")), ("PHYDA", REGIONS),
                    ("eVolv2k volcanic forcing", REGIONS), ("Euro-Climhist", ("europe_central", "europe_west"))],
    "institutions": [("Dioceses atlas 1200+", _EU), ("Wikidata religious houses", ("british_isles",)),
                     ("Germania Sacra", ("europe_central",))],
}


def route_cells(graph=None, valid=(1000, 1150)) -> Counter:
    """(region, period) -> transport-graph edges whose midpoint lies in the
    region, for periods overlapping the graph's validity."""
    out: Counter = Counter()
    if graph is None:
        return out
    for e in graph.edges.values():
        na, nb = graph.nodes[e.a], graph.nodes[e.b]
        reg = region_of((na["lon"] + nb["lon"]) / 2, (na["lat"] + nb["lat"]) / 2)
        lo = e.valid_from or valid[0]
        d = e.data or {}
        hi = e.valid_to or max(valid[1], d.get("source_year") or 0, (d.get("evidence_period") or [0, 0])[1] or 0)
        for per in PERIODS:
            if per[0] <= hi and lo <= per[1]:
                out[(reg, per)] += 1
    return out


EVIDENCE_REGIONS = {"england": "british_isles", "wales": "british_isles", "scotland": "british_isles",
                    "ireland": "british_isles", "normandy": "europe_west", "france": "europe_west"}


def evidence_loaded(evdir: str | None) -> dict:
    """(region, period) -> sources loaded through the evidence adapter
    (build/evidence/<id>/report.json): dimensions, regions it names, its
    period, and its roots. A source counts in a period only if its own dates
    fall there; using it for other years is inference and is not counted."""
    out: dict = {}
    if not evdir or not os.path.isdir(evdir):
        return out
    for name in sorted(os.listdir(evdir)):
        p = os.path.join(evdir, name, "report.json")
        if not os.path.exists(p):
            continue
        with open(p) as f:
            r = json.load(f)
        lo, hi = r.get("period") or (None, None)
        regs = sorted({EVIDENCE_REGIONS.get(x, x) for x in r.get("regions", [])})
        for reg in regs:
            for per in PERIODS:
                if lo is not None and per[0] <= hi and lo <= per[1]:
                    out.setdefault((reg, per), []).append(
                        {"adapter": r["adapter"], "dimensions": r.get("dimensions", []), "regions": r.get("regions", []),
                         "period": [lo, hi], "roots": r.get("roots", {}), "statements": r.get("statements", 0),
                         "independent": bool(r.get("independent_evidence"))})
    return out


def readiness(world: dict, cov: dict, people: dict, causes: Counter | None = None,
              population: dict | None = None, routes: Counter | None = None, evidence: dict | None = None) -> list:
    """One row per region and period with each dimension measured on its own
    and given a level. Game proposals are a separate column, never counted as
    coverage. Economy and routes show only what the engine has loaded."""
    succ = succession(world, people)
    cause_cells: Counter = Counter()
    for (reg, y), n in (causes or {}).items():
        for per in PERIODS:
            if per[0] <= y <= per[1]:
                cause_cells[(reg, per)] += n
    pops = set((population or {}).get("polities", {}))
    segs: Counter = Counter()
    rel: Counter = Counter()
    popc: Counter = Counter()
    for pid, p in world["polities"].items():
        for sp in p["spans"]:
            for seg in sp:
                for per in PERIODS:
                    if per[0] <= seg["from"] <= per[1]:
                        segs[(p["region"], per)] += 1
        if pid in pops:
            for per in PERIODS:
                if any(per[0] <= y <= per[1] for y in _years(p)):
                    popc[(p["region"], per)] += 1
    for r in world["relations"]:
        p0 = world["polities"].get(r["components"][0])
        if p0:
            for per in PERIODS:
                if per[0] <= r["to"] and r["from"] <= per[1]:
                    rel[(p0["region"], per)] += 1
    rows = []
    for c in cov["cells"]:
        k = (c["region"], tuple(c["period"]))
        n = c.get("polity_years", 0)
        if not n:
            continue
        ch = succ[k + ("changes",)]
        strict = 100 * c.get("ruler_years_strict", c.get("ruler_years", 0)) / n
        allr = 100 * c.get("ruler_years", 0) / n
        kin = 100 * succ[k + ("kin",)] / ch if ch else 0
        ev = 1000 * c.get("atlas_events", 0) / n
        loaded = (evidence or {}).get(k, [])

        def has(dim):
            return [s for s in loaded if dim in s["dimensions"] and "contemporary_document" in s["roots"].values()]
        roots = sorted({rt for s in loaded if s["independent"] for rt, kind in s["roots"].items()
                        if kind == "contemporary_document"})
        econ = "partial" if has("economy_demography") else "thin" if popc[k] else "none"
        rts = "partial" if has("routes") else "thin" if (routes or {}).get(k) else "none"
        rows.append({
            "region": c["region"], "group": c["group"], "period": c["period"],
            "polities": c.get("polities", 0), "polity_years": n,
            "border_changes": segs[k], "relations": rel[k],
            "rulers_strict_pct": round(strict, 1), "rulers_inferred_pct": round(allr - strict, 1),
            "game_proposal_pct": round(100 * c.get("proposal_years", 0) / n, 1),
            "ruler_changes": ch, "successor_parent_known_pct": round(100 * succ[k + ("parent_known",)] / ch, 1) if ch else 0,
            "successor_kin_pct": round(kin, 1),
            "polities_with_population": popc[k],
            "atlas_events": c.get("atlas_events", 0), "atlas_causal_links": cause_cells[k],
            "atlas_candidates": c.get("atlas_candidates", 0),
            "routes_loaded": (routes or {}).get(k, 0),
            "catalogued_not_loaded": {dim: [n for n, regs in srcs if c["region"] in regs]
                                      for dim, srcs in CATALOGUED.items()} if c["period"][1] >= 1000 and c["period"][0] <= 1300 else {},
            "rulers_corroborated_years": 0,
            "sources_loaded": [{"adapter": s["adapter"], "regions": s["regions"], "period": s["period"],
                                "dimensions": s["dimensions"]} for s in loaded],
            "contemporary_roots": roots, "contemporary_roots_n": len(roots),
            "level": {"polities": "partial" if c.get("polities", 0) >= 10 else "thin",
                      "rulers": _level(allr), "succession": _level(kin) if ch else "none",
                      "economy": econ,
                      "events": _level(ev, events=True),
                      "routes": rts, "evidence": "partial" if len(roots) >= 2 else "thin"},
        })
    return rows


# --- Crusader Kings III titles as private proposals, worldwide ----------------

_GENERIC = {"kingdom", "of", "the", "empire", "sultanate", "emirate", "caliphate", "dynasty", "republic",
            "duchy", "principality", "khanate", "county", "state", "realm", "grand", "khaganate", "confederation",
            "great", "first", "second", "third", "early", "late", "later", "imperial", "polity", "period",
            "chiefdom", "kingdoms", "and", "tsardom", "shogunate", "despotate", "beylik", "taifa", "margraviate"}


def _name_key(s: str) -> str:
    from .enrich import norm
    toks = [t for t in norm(s).split() if t not in _GENERIC]
    return " ".join(toks)


def _localised_titles(game: str) -> dict:
    """title key -> English name, from the game's localisation files if present."""
    import glob
    import re
    out = {}
    for f in glob.glob(os.path.join(game, "localization", "english", "**", "*titles*_l_english.yml"), recursive=True):
        with open(f, encoding="utf-8-sig", errors="replace") as fh:
            for line in fh:
                m = re.match(r'\s*([ekd]_[a-z0-9_]+):\d*\s+"([^"]*)"', line)
                if m and not m.group(1).endswith(("_adj", "_pre", "_article")):
                    out.setdefault(m.group(1), m.group(2))
    return out


# Name variants beyond the English and Welsh list in enrich.py: the game spells
# names in the ruler's own language, Wikidata labels are mostly English.
WORLD_ALIASES = [
    {"henry", "heinrich", "enrique", "henrique", "henryk", "jindrich", "hendrik", "arrigo", "enric"},
    {"frederick", "friedrich", "federico", "fryderyk", "frederik"}, {"conrad", "konrad", "corrado"},
    {"louis", "ludwig", "luis", "lodewijk", "ludovico", "lluis", "lajos"},
    {"charles", "karl", "carlos", "carlo", "karel", "carles", "karoly"},
    {"otto", "otton", "odo", "eudes"}, {"lothair", "lothar", "lothaire", "lotario"},
    {"basil", "basileios", "vasily", "vasiliy", "vasili"}, {"constantine", "konstantinos", "konstantin"},
    {"john", "ioannes", "juan", "joao", "giovanni", "jan", "janos", "ivan", "johann", "jean", "joan", "hovhannes"},
    {"alexios", "alexius", "aleksey", "alexis"}, {"michael", "michael", "mikhail", "michal", "mihail"},
    {"manuel", "manouel"}, {"andronikos", "andronicus"}, {"isaac", "isaakios"}, {"romanos", "romanus", "roman"},
    {"leo", "leon", "lev"}, {"nikephoros", "nicephorus"}, {"theodore", "theodoros", "fyodor", "teodor"},
    {"stephen", "istvan", "stefan", "esteban", "stephanos", "stepan", "etienne", "stjepan"},
    {"ladislaus", "laszlo", "wladyslaw", "vladislav", "ladislav"}, {"andrew", "andras", "andrei", "andrzej"},
    {"coloman", "kalman"}, {"emeric", "imre"}, {"bela", "bela"}, {"geza", "geysa"},
    {"olaf", "olav", "olof", "oleif"}, {"haakon", "hakon"}, {"eystein", "oystein"},
    {"valdemar", "waldemar", "voldemar"}, {"eric", "erik", "eirik"}, {"magnus", "mangus"},
    {"yaroslav", "jaroslav", "jaroslaw"}, {"vladimir", "volodymyr", "wlodzimierz"},
    {"sviatoslav", "svyatoslav"}, {"vsevolod", "wsewolod"}, {"yury", "yuri", "georgy", "george", "giorgi", "jorge", "georgios", "gyorgy"},
    {"peter", "pedro", "pietro", "pyotr", "petar", "piotr", "pere", "petrus"},
    {"alfonso", "alphonse", "afonso", "alfons", "ildefonsus"}, {"ferdinand", "fernando", "ferran", "fernao"},
    {"james", "jaime", "jaume", "giacomo", "jacob", "jakub"}, {"raymond", "ramon", "raimon", "raimondo"},
    {"william", "guillem", "guglielmo", "willem", "guillermo", "vilhelm"}, {"baldwin", "baudouin", "boudewijn"},
    {"amalric", "amaury", "aimery"}, {"fulk", "foulques", "fulco"}, {"guy", "gui", "guido", "guido"},
    {"bohemond", "bohemund", "boemondo"}, {"tancred", "tancredi"}, {"roger", "ruggero", "rogerius"},
    {"robert", "roberto", "rupert", "ruprecht"}, {"boleslaw", "boleslav", "boleslaus"},
    {"casimir", "kazimierz", "kazimir"}, {"mieszko", "mesko"}, {"przemysl", "premysl", "ottokar", "otakar"},
    {"wenceslaus", "vaclav", "waclaw", "wenzel"}, {"sigismund", "zygmunt", "zsigmond"},
    {"muhammad", "mehmed", "mohammed", "muhammed", "mehmet", "mohammad"}, {"ahmad", "ahmed"},
    {"mahmud", "mahmoud"}, {"masud", "masoud", "mesud"}, {"sulayman", "suleiman", "suleyman", "sulaiman"},
    {"kaykhusraw", "kaikhosrow", "keyhusrev", "kaykhusrau"}, {"kayqubad", "kaykubad", "keykubad"},
    {"kaykaus", "keykavus", "kaikaus"}, {"kilij", "kilic", "qilij"}, {"umar", "omar", "omer"},
    {"uthman", "osman", "othman", "usman"}, {"ali", "aly"}, {"husayn", "hussein", "husain", "huseyin"},
    {"hasan", "hassan"}, {"yusuf", "yousef", "joseph", "josef", "yosef"}, {"ibrahim", "abraham"},
    {"ismail", "ismael", "isma'il"}, {"abd", "abdul", "abdal"}, {"tughril", "toghrul", "tugrul"},
    {"malik", "melik"}, {"ghazan", "gazan"}, {"timur", "temur", "tamerlane"},
    {"genghis", "chinggis", "temujin"}, {"ogedei", "ogodei", "ugedei"}, {"mongke", "mongke", "mangu"},
    {"kublai", "khubilai", "qubilai"}, {"hulagu", "hulegu"}, {"batu", "bato"},
    {"david", "davit", "dawit"}, {"tamar", "tamara"}, {"bagrat", "pankrati"}, {"ashot", "ashut"},
    {"gagik", "khachik"}, {"levon", "leo", "leon"}, {"thoros", "toros"}, {"hethum", "hetoum", "hayton"},
]


def _with_world_aliases(fn, *args):
    """Run fn with enrich's name matcher seeing WORLD_ALIASES too, then restore
    it, so the England and Wales enrichment keeps its own behaviour."""
    from . import enrich
    saved = enrich._ALIAS
    merged = dict(saved)
    base = max(saved.values(), default=0) + 1
    for i, group in enumerate(WORLD_ALIASES):
        ids = {saved[n] for n in group if n in saved}
        gid = min(ids) if ids else base + i
        for n in group:
            merged.setdefault(n, gid)
    enrich._ALIAS = merged
    try:
        return fn(*args)
    finally:
        enrich._ALIAS = saved


class _TopTitles:
    """Stand-in for ck3.title_tree's roots: every empire, kingdom and duchy."""
    def __contains__(self, k):
        return isinstance(k, str) and k[:2] in ("e_", "k_", "d_")


def game_proposals(world: dict, game: str, people: dict) -> tuple[dict, dict, list]:
    """Map CK3 empire/kingdom/duchy titles to Cliopatria polities, year by year,
    through rulers both records name; then propose game holders for polity-years
    with no independent ruler.

    Returns (proposals: polity -> {year: (holder id, person known?)},
             report, links: [(title, polity, basis, first, last, years)]).
    Everything here is game-derived: status unknown, never verified."""
    from . import ck3
    from .enrich import reconcile_people

    tree = {t: up for t, up in ck3.title_tree(game, _TopTitles()).items() if t[0] in "ekd"}
    hist = ck3.title_history(game, set(tree))
    chars = ck3.characters(game)
    names = _localised_titles(game)
    last = max((d[0] for rows in hist.values() for d, _ in rows), default=1453)
    spans = {}
    for t in tree:
        cut = []
        # A holder stays until the next entry or their own death; with no death
        # recorded, the tenure stops at the files' last dated entry.
        for a, b, h in ck3.holder_spans(hist.get(t, []), 1600):
            death = chars.get(h, {}).get("death")
            b = min(b, death) if death else min(b, (last, 12, 31))
            if b > a:
                cut.append((a, b, h))
        spans[t] = cut
    holders = {h for ss in spans.values() for _, _, h in ss}
    match = _with_world_aliases(reconcile_people, chars, people, holders & set(chars))

    holder_year: dict = defaultdict(dict)
    for t, ss in spans.items():
        for a, b, h in ss:
            for y in range(a[0], b[0] + 1):
                holder_year[t][y] = h
    # Keep only the years in which a title heads a realm: its holder holds no
    # higher title, and it has no dated liege who holds anything that year. A
    # king's own duchies, and vassal dukes, then never stand for the kingdom.
    held = defaultdict(set)
    for t, hy in holder_year.items():
        for y, h in hy.items():
            held[(h, y)].add(t)
    rank = {"e": 0, "k": 1, "d": 2}

    def liege(t, y):
        best = None
        for d, r in hist.get(t, []):
            if "liege" in r and d[0] <= y:
                best = r["liege"]
        return None if best in (None, "0") else best

    realm: dict = defaultdict(dict)
    for t, hy in holder_year.items():
        for y, h in hy.items():
            if any(rank[x[0]] < rank[t[0]] for x in held[(h, y)]):
                continue
            lg = liege(t, y)
            if lg and holder_year.get(lg, {}).get(y) not in (None, h):
                continue
            realm[t][y] = h
    holder_year = realm
    starts = sorted(a[0] for ss in spans.values() for a, _, _ in ss)
    first = starts[len(starts) // 100] if starts else 867       # ignore a few stray early dates

    ruler_year = defaultdict(set)
    exists = {}
    for pid, p in world["polities"].items():
        exists[pid] = _years(p)
        for r in p["reigns"]:
            for y in range(r["from"], r["to"] + 1):
                ruler_year[(r["person"], y)].add(pid)

    # 1. links by shared rulers
    agree: dict = defaultdict(Counter)                 # title -> polity -> years
    for t, hy in holder_year.items():
        for y, h in hy.items():
            q = match.get(h, (None,))[0]
            for pid in ruler_year.get((q, y), ()) if q else ():
                agree[t][pid] += 1
    links = []
    linked: dict = defaultdict(set)                    # polity -> titles
    for t, c in agree.items():
        top = max(c.values())
        for pid, n in c.items():
            if n >= 5 and n >= 0.25 * top:
                linked[pid].add(t)
                links.append((t, pid, "same ruler", n))
    # 2. name-only links for polities no title reached through rulers
    by_name = defaultdict(list)
    for t in tree:
        k = _name_key(names.get(t, ""))
        if k:
            by_name[k].append(t)
    for pid, p in world["polities"].items():
        if linked.get(pid) or not (exists[pid] & set(range(first, last + 1))):
            continue
        for t in by_name.get(_name_key(p["name"]), []):
            if t[0] in "ek" or len(by_name[_name_key(p["name"])]) == 1:
                linked[pid].add(t)
                links.append((t, pid, "name only", 0))

    # 3. proposals where the independent record has no ruler
    proposals: dict = {}
    for pid, ts in linked.items():
        ruled = {y for r in world["polities"][pid]["reigns"] for y in range(r["from"], r["to"] + 1)}
        out = {}
        for y in sorted(exists[pid] - ruled):
            for t in sorted(ts, key=lambda t: "ekd".index(t[0])):
                h = holder_year[t].get(y)
                if h:
                    out[y] = (h, h in match, t)
                    break
        if out:
            proposals[pid] = out

    # 4. measurements
    rep: dict = {"game_years": [first, last], "titles": dict(Counter(ck3.TIERS[t[0]] for t in tree)),
                 "titles_with_holders": sum(1 for t in tree if spans[t]),
                 "distinct_holders": len(holders), "holders_matched_to_a_wikidata_ruler": len(holders & set(match)),
                 "title_polity_links": dict(Counter(b for _, _, b, _ in links)),
                 "polities_linked": len(linked)}
    reg_match: dict = defaultdict(Counter)
    title_region = {}
    for t, pid, _, _ in links:
        title_region.setdefault(t, world["polities"][pid]["region"])
    for t in tree:
        r = title_region.get(t, "unmapped")
        for h in {h for _, _, h in spans[t]}:
            reg_match[r]["holders"] += 1
            reg_match[r]["matched"] += h in match
    rep["holders_by_region"] = {k: dict(v) for k, v in sorted(reg_match.items())}
    # crown agreement where both name a ruler, by region
    # by polity-year: co-rulers and regents on either side count once
    crown: dict = defaultdict(Counter)
    by_pol: dict = defaultdict(Counter)
    for pid, ts in linked.items():
        reg = world["polities"][pid]["region"]
        ind = defaultdict(set)
        for r in world["polities"][pid]["reigns"]:
            for y in range(max(r["from"], first), min(r["to"], last) + 1):
                ind[y].add(r["person"])
        for y, who in ind.items():
            hs = [holder_year[t].get(y) for t in ts if holder_year[t].get(y)]
            if not hs:
                k = "independent ruler, game has none"
            elif any(match.get(h, (None,))[0] in who for h in hs):
                k = "agree"
            elif all(h not in match for h in hs):
                k = "differ, game holder not on Wikidata"
            else:
                k = "differ, both named"
            crown[reg][k] += 1
            by_pol[pid][k] += 1
    rep["ruler_agreement_by_region"] = {k: dict(v) for k, v in sorted(crown.items())}
    rep["ruler_agreement_by_polity"] = {k: dict(v) for k, v in sorted(by_pol.items())}
    fam: dict = defaultdict(Counter)
    for cid, (q, _, _) in match.items():
        for role in ("father", "mother"):
            pc, pq = chars[cid].get(role), people[q].get(role)
            if pc and pq:
                fam[role]["agree" if match.get(pc, (None,))[0] == pq else
                          "differ" if pc in match else "game parent not among Wikidata rulers"] += 1
            elif pc:
                fam[role]["only the game names one"] += 1
            elif pq:
                fam[role]["only Wikidata names one"] += 1
    rep["parents_of_matched_holders"] = {k: dict(v) for k, v in fam.items()}
    out_links = []
    for t, pid, basis, n in links:
        ys = sorted(y for y in holder_year[t] if y in exists[pid])
        if ys:
            out_links.append((t, pid, basis, ys[0], ys[-1], n))
    return proposals, rep, out_links


# --- knowledge base and command line -----------------------------------------

def to_kb(world: dict, links: list, proposals: dict, strict: dict | None = None):
    """strict: the strict-route rulers file (qid -> rows); reigns found only by
    the looser routes are stored as inferred, not verified."""
    from .kb import KB, Source
    kb = KB()
    kb.add_source(Source("cliopatria", "Cliopatria v0.2.2", "CC BY 4.0", True, "map_dataset",
                         root_source="Seshat / Wikipedia-derived polity lists"))
    kb.add_source(Source("wikidata", "Wikidata", "CC0", True, "reference_dataset", root_source="wikidata"))
    kb.add_source(Source("ck3", "Crusader Kings III history files", "Paradox, all rights reserved", False,
                         "game_files", visibility="private", root_source="ck3"))
    kb.add_source(Source("derived", "this engine", "-", True, "derived"))
    for pid, p in world["polities"].items():
        kb.add_entity("clio:" + pid, "political_entity", p["name"], wikidata=p["qid"], region=p["region"])
        for sp in p["spans"]:
            kb.say("clio:" + pid, "exists", "", "cliopatria", "verified",
                   valid_from=(sp[0]["from"], 0, 0), valid_to=(sp[-1]["to"], 0, 0))
        firm = {row[0] for row in (strict or {}).get(p["qid"] or "", [])} if strict is not None else None
        for r in p["reigns"]:
            kb.add_entity("wd:" + r["person"], "character", r["name"])
            loose = firm is not None and r["person"] not in firm
            kb.say("wd:" + r["person"], "ruler_of", "clio:" + pid, "wikidata", "inferred" if loose else "verified",
                   valid_from=(r["from"], 0, 0), valid_to=(r["to"], 0, 0),
                   note="looser route: citizenship plus monarch office, or office held as a noble title"
                   if loose else "")
    for t, pid, basis, a, b, _ in links:
        kb.add_entity("ck3:" + t, "title", t, tier={"e": "empire", "k": "kingdom", "d": "duchy"}[t[0]])
        kb.say("ck3:" + t, "same_realm_as", "clio:" + pid, "derived", "inferred",
               valid_from=(a, 0, 0), valid_to=(b, 0, 0),
               confidence="low" if basis == "name only" else "medium", note=basis, data={"private_basis": "ck3"})
    for pid, years in proposals.items():
        run = None
        for y, (h, known, t) in sorted(years.items()) + [(None, (None, None, None))]:
            if run and (y != run[1] + 1 or h != run[2]):
                kb.say("ck3:char:" + run[2], "ruler_of", "clio:" + pid, "ck3", "unknown",
                       valid_from=(run[0], 0, 0), valid_to=(run[1], 0, 0),
                       confidence="medium" if run[3] else "low",
                       note=f"proposal via {run[4]}; " + ("person on Wikidata" if run[3] else "game only"))
                run = None
            if y is None:
                break
            run = [run[0], y, h, known, t] if run else [y, y, h, known, t]
    return kb


def markdown(cov: dict) -> str:
    """Region by period table of ruler coverage, for the docs."""
    pers = [tuple(p) for p in cov["periods"]]
    cell = {(c["region"], tuple(c["period"])): c for c in cov["cells"]}
    lines = ["| Region | " + " | ".join(period_label(p) for p in pers) + " |",
             "|---|" + "---|" * len(pers)]
    for reg in cov["regions"]:
        row = []
        for p in pers:
            c = cell[(reg, p)]
            n = c.get("polity_years", 0)
            row.append("." if not n else f"{c.get('polities', 0)} / {100 * c.get('ruler_years', 0) // n}%")
        lines.append(f"| {reg} | " + " | ".join(row) + " |")
    return "\n".join(lines)


DIMENSIONS = ("polities", "rulers", "succession", "economy", "events", "routes", "evidence")
_LEVELS = ("none", "thin", "partial", "usable")
# The measured number behind each level, for before/after reports.
_MEASURE = {"polities": "polities", "rulers": "rulers_strict_pct", "succession": "successor_kin_pct",
            "economy": "polities_with_population", "events": "atlas_events", "routes": "routes_loaded",
            "evidence": "contemporary_roots_n"}


def snapshot(rows: list) -> dict:
    """Readiness rows -> {"region|period start": {dimension: [level, measure]}} for saving."""
    out = {}
    for r in rows:
        k = f"{r['region']}|{r['period'][0]}"
        out[k] = {d: [r["level"][d], r.get(_MEASURE[d], 0)] for d in DIMENSIONS}
        out[k]["game_proposal_pct"] = r.get("game_proposal_pct", 0)
        out[k]["rulers_inferred_pct"] = r.get("rulers_inferred_pct", 0)
    return out


def compare(before: dict, after: dict) -> dict:
    """What an integration changed: per dimension, the cells whose level or
    measure moved, and a count of cells improved or worsened. Game proposals
    are reported apart and never count as an improvement."""
    rep: dict = {"improved": Counter(), "worsened": Counter(), "changes": [], "game_proposal_cells_changed": 0}
    for k in sorted(set(before) | set(after)):
        b, a = before.get(k, {}), after.get(k, {})
        for d in DIMENSIONS:
            lb, mb = b.get(d, ["none", 0])
            la, ma = a.get(d, ["none", 0])
            if (lb, mb) == (la, ma):
                continue
            better = _LEVELS.index(la) - _LEVELS.index(lb)
            if better > 0 or (better == 0 and ma > mb):
                rep["improved"][d] += 1
            elif better < 0 or ma < mb:
                rep["worsened"][d] += 1
            rep["changes"].append({"cell": k, "dimension": d, "before": [lb, mb], "after": [la, ma]})
        if b.get("game_proposal_pct") != a.get("game_proposal_pct"):
            rep["game_proposal_cells_changed"] += 1
    rep["improved"], rep["worsened"] = dict(rep["improved"]), dict(rep["worsened"])
    return rep


def _routes_graph(evdir: str | None = None):
    try:
        from .routes import Graph
        g = Graph.load()
    except FileNotFoundError:
        return None
    tg = os.path.join(evdir, "gough", "travel_graph.json") if evdir else None
    if tg and os.path.exists(tg):
        g.add_gough(tg)
    rg = os.path.join(evdir, "inland", "river_graph.json") if evdir else None
    if rg and os.path.exists(rg):
        rec = os.path.join(evdir, "inland", "records.jsonl")
        g.add_rivers(rg, records=rec if os.path.exists(rec) else None)
    return g


def main(argv=None):
    import argparse
    from . import fetch
    ap = argparse.ArgumentParser(prog="python -m history_engine.world",
                                 description="Worldwide build and coverage report (separate from the Europe baseline).")
    ap.add_argument("--cache", default="data_cache")
    ap.add_argument("--ck3", help="local game folder (holds history/ and common/); private comparison only")
    ap.add_argument("--atlas", help="World Events Atlas catalogue folder (atlas/catalogue)")
    ap.add_argument("--candidates", help="Atlas candidates.json.gz (unreviewed Wikidata events)")
    ap.add_argument("--out", default="build")
    ap.add_argument("--evidence", help="evidence adapter output folder (build/evidence): sources loaded, Gough roads merged")
    ap.add_argument("--snapshot", help="write the readiness snapshot here (e.g. baseline/readiness-YYYY-MM-DD.json)")
    ap.add_argument("--compare", help="report readiness changes against a saved snapshot; exit 1 if any dimension got worse")
    a = ap.parse_args(argv)
    clio = fetch.fetch_cliopatria(a.cache)
    world = build_global(clio, None)
    qids = sorted({p["qid"] for p in world["polities"].values() if p["qid"]})
    wcache = os.path.join(a.cache, "world")
    strict = fetch.fetch_rulers(qids, wcache)
    rulers = merge_rulers(strict, fetch_rulers_extra(qids, wcache), os.path.join(wcache, "rulers_all.json"))
    strict_cov = coverage(build_global(clio, strict))
    world = build_global(clio, rulers)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "world_global.json"), "w") as f:
        json.dump(world, f)
    proposals, game_rep, links = {}, None, []
    if a.ck3:
        rq = sorted({r["person"] for p in world["polities"].values() for r in p["reigns"]})
        people = json.load(open(fetch.fetch_people_by_id(rq, wcache)))
        found, game_rep, links = game_proposals(world, a.ck3, people)
        proposals = {pid: set(v) for pid, v in found.items()}
        known = {pid: {y for y, v in ys.items() if v[1]} for pid, ys in found.items()}
        cov_known = coverage(world, None, known)
        game_rep["proposal_years_person_on_wikidata"] = sum(c.get("proposal_years", 0) for c in cov_known["cells"])
    events = atlas_events(a.atlas) if a.atlas else []
    cands = atlas_candidates(a.candidates) if a.candidates else []
    cov = coverage(world, undated_rulers(rulers), proposals, events, cands)
    outside = rulers_outside_map(world, rulers)
    for c, sc in zip(cov["cells"], strict_cov["cells"]):
        c["ruler_years_strict"] = sc.get("ruler_years", 0)
        c["ruler_years_outside_map"] = outside.get((c["region"], tuple(c["period"])), 0)
    cov["stats"] = world["stats"]
    cov["ck3"] = game_rep
    cov["by_group"] = summary_by(cov, "group")
    cov["by_period"] = summary_by(cov, "period")
    with open(rulers) as f:
        rq = sorted({r["person"] for p in world["polities"].values() for r in p["reigns"]})
    people_all = json.load(open(fetch.fetch_people_by_id(rq, wcache)))
    pop_path = os.path.join(os.path.dirname(__file__), "data", "population_estimates.json")
    cov["readiness"] = readiness(world, cov, people_all, atlas_causes(a.atlas) if a.atlas else None,
                                 json.load(open(pop_path)) if os.path.exists(pop_path) else None,
                                 route_cells(_routes_graph(a.evidence)), evidence_loaded(a.evidence))
    cov["readiness_levels"] = LEVEL_RULE
    with open(os.path.join(a.out, "world_coverage.json"), "w") as f:
        json.dump(cov, f, indent=1)
    with open(strict) as f:
        kb = to_kb(world, links, found if a.ck3 else {}, json.load(f))
    kb.save(os.path.join(a.out, "kb_world.jsonl"))
    kb.save(os.path.join(a.out, "kb_world_public.jsonl"), public_only=True)
    print(json.dumps({"stats": world["stats"], "by_group": cov["by_group"], "ck3": game_rep}, indent=1))
    print(markdown(cov))
    snap = snapshot(cov["readiness"])
    if a.snapshot:
        with open(a.snapshot, "w") as f:
            json.dump({"levels": LEVEL_RULE, "cells": snap}, f, indent=0, sort_keys=True)
    if a.compare:
        with open(a.compare) as f:
            rep = compare(json.load(f)["cells"], snap)
        print("readiness vs", a.compare, json.dumps({k: v for k, v in rep.items() if k != "changes"}))
        for c in rep["changes"][:60]:
            print(f"  {c['cell']:28s} {c['dimension']:11s} {c['before']} -> {c['after']}")
        return 1 if rep["worsened"] else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
