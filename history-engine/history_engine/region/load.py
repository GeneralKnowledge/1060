"""Build a region from a config and the evidence adapter's Domesday records (spec section 2).

Generic: the config names anchor places (with a lon/lat hint to tell
namesakes apart) and the numbers that drive the selection rule. The loader adds:

  1. hinterland: the largest Domesday places within `hinterland_km` of each
     anchor (`hinterland_per_anchor` of them);
  2. waypoints: Domesday places within `waypoint_km` of a route-graph place on
     the fastest foot route between two anchors;

up to `max_settlements`, and prints each place with the reason it is there.

Data rules kept here:
  - Domesday is 1086 standing for 1066, labelled so (settlements.from_domesday).
  - A place worth more in 1066 than in 1086 was damaged in between; its
    households are scaled up by that ratio, capped at `pre_shock_cap`, and the
    scaling is an inferred estimate with its basis (pre-shock correction).
  - A missing household figure comes from the config's low/typical/high range
    (`missing_households`, or `override_households` where the Domesday row is
    known not to cover the place) and says it is a placeholder estimate.
  - Head counts are rounded to whole people (a draw on the fraction), so a
    household holds the same mouths whether it is full or aggregate.
"""

from __future__ import annotations

import json
import os
import re

import tomllib

from .. import settlements as S
from ..routes import km_between
from .state import Region

HERE = os.path.dirname(__file__)
PICK_INDEX = {"low": 0, "lean": 0, "typical": 1, "high": 2, "easy": 2}


def load_config(names) -> dict:
    """One or more region configs (a name in region/data/ or a path), merged: the first gives [region],
    later ones add anchors."""
    if isinstance(names, str):
        names = [names]
    cfg = None
    for n in names:
        path = n if os.path.exists(n) else os.path.join(HERE, "data", f"{n}.toml")
        with open(path, "rb") as f:
            c = tomllib.load(f)
        if cfg is None:
            cfg = {"region": dict(c.get("region", {})), "anchor": list(c.get("anchor", [])), "sources": [path]}
        else:
            cfg["anchor"] += c.get("anchor", [])
            if "max_settlements" in c.get("region", {}):
                cfg["region"]["max_settlements"] = c["region"]["max_settlements"]
            cfg["sources"].append(path)
    return cfg


def _norm(name: str | None) -> str:
    if not name:
        return ""
    name = re.sub(r"\[[^\]]*\]", " ", name)
    return re.sub(r"[^a-z ]", "", name.lower()).strip()


def read_places(records_path: str, entities_path: str | None) -> dict:
    """dom:place id -> {name, county, modern, urban, lon, lat, households, values}."""
    places: dict = {}
    if entities_path and os.path.exists(entities_path):
        with open(entities_path) as f:
            for line in f:
                e = json.loads(line)
                if e.get("id", "").startswith("dom:place:"):
                    places[e["id"]] = {"name": e.get("name"), "county": e.get("county"), "modern": e.get("modern_name"),
                                       "urban": e.get("urban", False)}
    with open(records_path) as f:
        for line in f:
            r = json.loads(line)
            sub = r.get("subject", "")
            if not sub.startswith("dom:place:"):
                continue
            p = places.setdefault(sub, {"name": sub})
            pr = r.get("predicate")
            if pr == "located_at":
                loc = r.get("location") or {}
                p["lon"], p["lat"] = loc.get("lon"), loc.get("lat")
            elif pr == "households":
                p["households"] = (r.get("data") or {}).get("total")
            elif pr == "dwellings_estimated":
                p.setdefault("households", (r.get("data") or {}).get("value"))
                p["estimated"] = True
            elif pr == "annual_value":
                d = r.get("data") or {}
                p.setdefault("values", {})[d.get("when")] = d.get("value")
    return places


def find_anchor(a: dict, places: dict, within_km: float = 20.0) -> str | None:
    """The Domesday place for an anchor: same county if given, within `within_km` of the hint; a place whose
    own name matches (brackets ignored) beats one whose modern name matches, then the nearest wins."""
    want = _norm(a["name"])
    hint = (a["lon"], a["lat"])
    best = None
    for pid, p in places.items():
        if a.get("county") and p.get("county") and p["county"] != a["county"]:
            continue
        if p.get("lon") is None:
            continue
        if want == _norm(p.get("name")):
            rank = 0
        elif want == _norm(p.get("modern")):
            rank = 1
        else:
            continue
        d = km_between(hint, (p["lon"], p["lat"]))
        if d <= within_km and (best is None or (rank, d) < best[0]):
            best = ((rank, d), pid)
    return best and best[1]


def choose(cfg: dict, places: dict, graph=None) -> list[dict]:
    """The settlements of the region, each with its reason. Anchors first."""
    rc = cfg["region"]
    year, month = rc["start"], 6
    chosen: dict = {}
    for a in cfg["anchor"]:
        pid = find_anchor(a, places)
        key = pid or f"region:{_norm(a['name']).replace(' ', '_')}"
        chosen[key] = {"id": key, "dom": pid, "anchor": a["name"], "reason": f"anchor: {a.get('role', '')}",
                       "config": a}
    limit = rc.get("max_settlements", 24)
    # 1. hinterland of each anchor
    for a in list(chosen.values()):
        c = a["config"]
        near = []
        for pid, p in places.items():
            if pid in chosen or p.get("lon") is None or not p.get("households") or p.get("estimated"):
                continue
            d = km_between((c["lon"], c["lat"]), (p["lon"], p["lat"]))
            if d <= rc.get("hinterland_km", 25.0):
                near.append((-p["households"], d, pid))
        for _, d, pid in sorted(near)[: rc.get("hinterland_per_anchor", 2)]:
            if len(chosen) >= limit:
                break
            chosen[pid] = {"id": pid, "dom": pid, "anchor": None,
                           "reason": f"hinterland of {a['anchor']}: {places[pid]['households']:g} households, {d:.0f} km"}
    # 2. waypoints on the foot routes between anchors
    if graph is not None:
        anchors = [a for a in chosen.values() if a["anchor"]]
        for i, a in enumerate(anchors):
            for b in anchors[i + 1:]:
                ca, cb = a["config"], b["config"]
                j = graph.travel((ca["lon"], ca["lat"]), (cb["lon"], cb["lat"]), "foot", year, month)
                if not j:
                    continue
                nodes = []
                for eid in j["path"]:
                    e = graph.edges[eid]
                    nodes += [e.a, e.b]
                for n in dict.fromkeys(nodes):
                    v = graph.nodes[n]
                    if v.get("river"):
                        continue
                    best = None
                    for pid, p in places.items():
                        if p.get("lon") is None or not p.get("households") or p.get("estimated"):
                            continue
                        d = km_between((v["lon"], v["lat"]), (p["lon"], p["lat"]))
                        if d <= rc.get("waypoint_km", 8.0) and (best is None or (-p["households"], d) < best[0]):
                            best = ((-p["households"], d), pid)
                    if best and best[1] not in chosen and len(chosen) < limit:
                        chosen[best[1]] = {"id": best[1], "dom": best[1], "anchor": None,
                                           "reason": f"waypoint on the foot route {a['anchor']}-{b['anchor']} "
                                                     f"(near route place {n})"}
    return list(chosen.values())


def main_component(graph, cfg: dict) -> set:
    """Route-graph places a messenger and a walker can both reach from the first anchor in the start year.
    Some Gough stations are linked by nothing usable then (a dead end for every journey), so settlements
    are placed on this part only."""
    rc, a = cfg["region"], cfg["anchor"][0]
    start = graph.nearest(a["lon"], a["lat"])
    got = None
    for who in ("messenger", "foot"):
        r = set(graph.reach(start, who, rc["start"], 6, days=365))
        got = r if got is None else got & r
    return got or set(graph.nodes)


def place_node(graph, comp: set, lon, lat):
    pool = [n for n in comp if not graph.nodes[n].get("river")] or list(comp)
    return min(pool, key=lambda n: km_between((lon, lat), (graph.nodes[n]["lon"], graph.nodes[n]["lat"])))


def _pick_val(rng3, pick):
    return float(rng3[PICK_INDEX.get(pick, 1)])


def load_region(config="hastings_1065", records_path: str | None = None, entities_path: str | None = None,
                graph=None, seed: int = 0, pick: str = "typical") -> Region:
    cfg = load_config(config) if not isinstance(config, dict) else config
    rc = cfg["region"]
    evdir = os.environ.get("HISTORY_EVIDENCE") or "build/evidence"
    records_path = records_path or os.path.join(evdir, "dom", "records.jsonl")
    entities_path = entities_path or os.path.join(evdir, "dom", "entities.jsonl")
    places = read_places(records_path, entities_path)
    picks = choose(cfg, places, graph)
    eco = S.Economy(seed=seed, graph=graph, pick=pick)
    reg = Region(eco, cfg, seed)
    comp = main_component(graph, cfg) if graph is not None else set()
    built = {s.id: s for s in S.from_domesday(records_path, [p["dom"] for p in picks if p["dom"]], graph=graph,
                                               seed=seed, pick=pick, year=rc["start"], entities_path=entities_path)}
    for p in picks:
        c = p.get("config") or {}
        s = built.get(p["dom"]) if p["dom"] else None
        basis = []
        override = c.get("override_households")
        if s is None or override:
            rng3 = override or c.get("missing_households")
            if not rng3:
                print(f"region: {p['id']} has no Domesday households and no range in the config; skipped")
                continue
            n = round(_pick_val(rng3, pick))
            hint = (c.get("lon"), c.get("lat"))
            ns = S.typical_village(p["id"], c.get("name", p["id"]), n, seed=seed,
                                   node=graph.nearest(*hint) if graph is not None and hint[0] is not None else None,
                                   holder=(s.holder if s else None) or "lord")
            ns.lon, ns.lat = (s.lon, s.lat) if s else hint
            if s:
                ns.recorded = dict(s.recorded)
            ns.status = "inferred"
            ns.note = f"{n} households from the config range {list(rng3)} ({pick}): {c.get('missing_basis', 'placeholder')}"
            basis.append(ns.note)
            s = ns
        s.name = c.get("name") or s.name
        if comp and s.lon is not None:
            s.node = place_node(graph, comp, s.lon, s.lat)
        eco.add(s)
        # pre-shock correction
        vals = places.get(p["dom"] or "", {}).get("values") or {}
        before, after = rc.get("value_before", "before"), rc.get("value_after", "after")
        v66, v86 = vals.get(before), vals.get(after)
        if v66 and v86 and v66 > v86 and not basis and p["dom"]:
            f = min(rc.get("pre_shock_cap", 2.0), v66 / v86)
            extra = round(len(s.households) * (f - 1))
            if extra:
                rng = reg.rng("preshock", s.id)
                mix = [h.cls for h in s.households]
                for k in range(extra):
                    cls = mix[rng.randrange(len(mix))]
                    h = S._household(s, len(s.households) + 1, cls, rng, pick)
                    h.status, h.basis = "inferred", h.basis + "; added by the pre-shock correction"
                    s.households.append(h)
                eco._hh_counter[s.id] = len(s.households)
                note = (f"worth {v66:g}d in {before} and {v86:g}d in {after}: households scaled x{f:.2f} "
                        f"(+{extra}, capped at {rc.get('pre_shock_cap', 2.0)}; inferred)")
                basis.append(note)
                reg.record("pre_shock", [f"fact:dom:value:{p['dom']}", "config:pre_shock_cap"],
                           settlement=s.id, added=extra, factor=round(f, 3), text=note)
        # whole people
        rng = reg.rng("members", s.id)
        for h in s.households:
            fl = int(h.members)
            h.members = float(fl + (1 if rng.random() < h.members - fl else 0))
            h.store_kg = round(h.mouths() * S.param("grain_need_kg_per_person", pick) / 2, 1)
        # resolution
        res = c.get("resolution") or rc.get("default_resolution", "full")
        if res == "sampled":
            k = min(int(c.get("full_households") or rc.get("default_full_households", 40)), len(s.households))
            full = set(reg.rng("sample", s.id).sample(range(len(s.households)), k))
        else:
            res, full = "full", set(range(len(s.households)))
        for i, h in enumerate(s.households):
            if i in full:
                reg.add_people(h, "start")
        reg.meta[s.id] = {"name": s.name, "anchor": p["anchor"], "reason": p["reason"], "resolution": res,
                          "dom": p["dom"], "status": s.status, "basis": basis, "note": s.note,
                          "urban": bool(places.get(p["dom"] or "", {}).get("urban")),
                          "lon": s.lon, "lat": s.lat, "node": s.node}
    reg.record("region_built", ["start", *[f"config:{os.path.basename(x)}" for x in cfg.get("sources", [])]],
               settlements=len(eco.settlements), pick=pick, seed=seed)
    return reg
