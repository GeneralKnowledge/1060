"""Join the sources into one world file for a region and period.

The world file holds no geometry: per polity the dated spans in which it
exists, its area in each border segment, its dated rulers, and the dated links
between polities. Everything is keyed by a stable polity id.
"""

from __future__ import annotations

import glob
import json
import os
import re
import unicodedata
from dataclasses import dataclass

EUROPE = (-25.0, 34.0, 45.0, 72.0)  # lon0, lat0, lon1, lat1


@dataclass(frozen=True)
class Window:
    start: int = 1000
    end: int = 1499
    bbox: tuple = EUROPE


def slug(name: str) -> str:
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "_", s).strip("_")


def _bbox(geom: dict) -> tuple:
    xs, ys = [], []

    def walk(c):
        if isinstance(c[0], (int, float)):
            xs.append(c[0])
            ys.append(c[1])
        else:
            for x in c:
                walk(x)

    walk(geom["coordinates"])
    return min(xs), min(ys), max(xs), max(ys)


def _relation_kind(name: str) -> str:
    n = name.lower()
    for word, kind in (("personal union", "personal_union"), ("alliance", "alliance"),
                       ("nominally subject", "nominal_subject"), ("subject to", "subject")):
        if word in n:
            return kind
    return "relation"


def _spans(segments: list[dict]) -> list[list[dict]]:
    """Group border segments into spans of unbroken existence."""
    out: list[list[dict]] = []
    for s in sorted(segments, key=lambda s: s["from"]):
        if out and s["from"] <= out[-1][-1]["to"] + 1:
            if s["from"] > out[-1][-1]["from"]:
                out[-1].append(s)
        else:
            out.append([s])
    return out


def read_cliopatria(path: str, w: Window) -> tuple[dict, list]:
    with open(path) as f:
        feats = json.load(f)["features"]
    polities: dict[str, dict] = {}
    relations: dict[str, dict] = {}
    for ft in feats:
        p = ft["properties"]
        if p["ToYear"] < w.start or p["FromYear"] > w.end:
            continue
        x0, y0, x1, y1 = _bbox(ft["geometry"])
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        if not (w.bbox[0] <= cx <= w.bbox[2] and w.bbox[1] <= cy <= w.bbox[3]):
            continue
        seg = {"from": max(p["FromYear"], w.start), "to": min(p["ToYear"], w.end),
               "area": round(p["Area"])}
        if p["Type"] == "RELATION":
            r = relations.setdefault(p["Name"], {
                "name": p["Name"].strip("()"), "kind": _relation_kind(p["Name"]),
                "components": [slug(c) for c in p["Components"].split(";") if c], "segments": []})
            r["segments"].append(seg)
        elif not p["Name"].startswith("("):
            d = polities.setdefault(slug(p["Name"]), {
                "name": p["Name"], "qid": p.get("Wikidata") or None,
                "wikipedia": p.get("Wikipedia") or None,
                "centroid": [round(cx, 2), round(cy, 2)], "segments": []})
            if p.get("MemberOf"):
                seg["member_of"] = p["MemberOf"].strip("()")
            d["segments"].append(seg)
    for d in polities.values():
        d["spans"] = [[{k: v for k, v in s.items()} for s in sp] for sp in _spans(d.pop("segments"))]
    rels = []
    for r in relations.values():
        comps = [c for c in r["components"] if c in polities]
        if len(comps) < 2:
            continue
        for sp in _spans(r["segments"]):
            rels.append({"name": r["name"], "kind": r["kind"], "components": comps,
                         "from": sp[0]["from"], "to": sp[-1]["to"], "source": "cliopatria"})
    return polities, rels


def _alive(polity: dict, year: int) -> bool:
    return any(sp[0]["from"] <= year <= sp[-1]["to"] for sp in polity["spans"])


def add_rulers(polities: dict, rulers_path: str, w: Window) -> dict:
    """Attach dated reigns, clipped to the years the polity exists on the map."""
    with open(rulers_path) as f:
        raw = json.load(f)
    stats = {"reigns": 0, "undated": 0, "outside_polity_span": 0}
    for pid, p in polities.items():
        seen, reigns = set(), []
        for who, label, s, e in raw.get(p["qid"] or "", []):
            if s is None or e is None or e < s:
                stats["undated"] += 1
                continue
            if e < w.start or s > w.end:
                continue
            for sp in p["spans"]:
                a, b = max(s, sp[0]["from"]), min(e, sp[-1]["to"])
                if a <= b and (who, a) not in seen:
                    seen.add((who, a))
                    reigns.append({"person": who, "name": label, "from": a, "to": b,
                                   "recorded": [s, e]})
                    break
            else:
                stats["outside_polity_span"] += 1
        p["reigns"] = sorted(reigns, key=lambda r: (r["from"], r["to"], r["person"]))
        stats["reigns"] += len(reigns)
    return stats


def read_invadergis(data_dir: str, polities: dict, w: Window) -> tuple[list, dict]:
    """Links between polities, matched to Cliopatria polities by name."""
    names: dict[str, str] = {}
    for f in glob.glob(os.path.join(data_dir, "entities", "*.json")):
        with open(f) as fh:
            e = json.load(fh)
        if not isinstance(e, dict) or e.get("kind") != "polity":
            continue
        for n in [e.get("name_primary") or ""] + list(e.get("name_variants") or []):
            if slug(n) in polities:
                names[e["id"]] = slug(n)
                break
    links, stats = [], {"read": 0, "matched": 0}
    roles = {"predecessor": 0, "parent": 0, "suzerain": 0, "hegemon": 0}
    for f in sorted(glob.glob(os.path.join(data_dir, "relationships", "*.json"))):
        with open(f) as fh:
            r = json.load(fh)
        if not isinstance(r, dict) or r.get("kind") != "relationship":
            continue
        stats["read"] += 1
        ps = r.get("participants") or []
        if len(ps) != 2 or not isinstance(r.get("since"), int):
            continue
        ps = sorted(ps, key=lambda p: roles.get(p.get("role"), 1))
        a, b = names.get(ps[0].get("entity_id")), names.get(ps[1].get("entity_id"))
        if not a or not b or a == b:
            continue
        until = r.get("until") if isinstance(r.get("until"), int) else r["since"]
        if until < w.start or r["since"] > w.end:
            continue
        stats["matched"] += 1
        links.append({"kind": r.get("type"), "from_polity": a, "to_polity": b,
                      "since": r["since"], "until": until, "source": "invadergis:" + r["id"]})
    return links, stats


def build_world(cliopatria: str, rulers: str | None = None, invadergis: str | None = None,
                window: Window = Window()) -> dict:
    polities, relations = read_cliopatria(cliopatria, window)
    stats: dict = {"polities": len(polities), "relations": len(relations)}
    if rulers:
        stats["rulers"] = add_rulers(polities, rulers, window)
    else:
        for p in polities.values():
            p["reigns"] = []
    links: list = []
    if invadergis:
        links, stats["links"] = read_invadergis(invadergis, polities, window)
    years = sum(sp[-1]["to"] - sp[0]["from"] + 1 for p in polities.values() for sp in p["spans"])
    ruled = sum(sum(1 for y in range(sp[0]["from"], sp[-1]["to"] + 1)
                    if any(r["from"] <= y <= r["to"] for r in p["reigns"]))
                for p in polities.values() for sp in p["spans"])
    stats["polity_years"] = years
    stats["polity_years_with_ruler"] = ruled
    return {"window": [window.start, window.end], "bbox": list(window.bbox),
            "polities": polities, "relations": relations, "links": links, "stats": stats}
