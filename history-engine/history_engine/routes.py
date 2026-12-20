"""Transport graph: places joined by road, river, sea and coastal links, with
travel times for different travellers by season.

Nodes and edges carry source and evidence status like every other record.
The graph itself is stateless: a broken bridge, a blockade or an unsafe road
is passed in as `closed` edge ids by whoever owns that event (the engine).

Speeds are not recorded facts. Each traveller has a low/typical/high daily
distance per mode, chosen from general accounts of medieval travel and the
documented marches and crossings of 1066, and every answer carries the range
and its basis. See SPEED_BASIS.

    g = Graph.load()                       # the seed graph (data/routes_seed.json)
    g.travel("london", "york", "army", 1066, 9, size=5000)
    g.reach("pevensey", "messenger", 1066, 9, days=5)
"""

from __future__ import annotations

import heapq
import json
import math
import os
from dataclasses import dataclass, field

DATA = os.path.join(os.path.dirname(__file__), "data", "routes_seed.json")

# km per day: (low, typical, high). None = this traveller cannot use the mode.
SPEEDS = {
    "foot":          {"road": (20, 27, 32), "river": None, "sea": None, "coastal": None, "ferry": (20, 27, 32)},
    "messenger":     {"road": (60, 100, 150), "river": None, "sea": (60, 110, 160), "coastal": (50, 90, 130), "ferry": (45, 60, 80)},
    "merchant_cart": {"road": (15, 20, 25), "river": (20, 35, 50), "sea": (60, 100, 150), "coastal": (50, 80, 120), "ferry": (15, 20, 25)},
    "ship":          {"road": None, "river": (20, 35, 55), "sea": (70, 120, 170), "coastal": (50, 90, 130), "ferry": None},
    "army":          {"road": (15, 22, 30), "river": None, "sea": None, "coastal": None, "ferry": (10, 15, 20)},
    "army_forced":   {"road": (40, 55, 70), "river": None, "sea": None, "coastal": None, "ferry": (10, 15, 20)},
    "army_by_sea":   {"road": (15, 22, 30), "river": (20, 30, 45), "sea": (60, 100, 150), "coastal": (45, 80, 120), "ferry": (10, 15, 20)},
}
SPEED_BASIS = {
    "foot": "a day's walk of 6-8 hours; general medieval travel estimates",
    "messenger": "mounted riders changing horses; set so news of William's landing (28 Sept 1066) reaches Harold at York in about 3-5 days, so that case cannot test it",
    "merchant_cart": "ox or horse carts on unmetalled roads",
    "ship": "oared and sailing ships, fair weather; waiting for wind is in the high bound",
    "army": "infantry with baggage",
    "army_forced": "mounted or forced march; set so Harold's march London to Tadcaster (Sept 1066, about 5-6 days) falls in range, so that case cannot test it",
    "army_by_sea": "an army with its own fleet (Hardrada 1066, William 1066)",
}
# Months -> multiplier on speed (slower is smaller). Winter roads are mud;
# winter seas are often closed.
SEASON = {"road": {12: .7, 1: .7, 2: .7, 3: .85, 11: .8},
          "river": {12: .8, 1: .7, 2: .7},
          "sea": {11: .5, 12: .4, 1: .4, 2: .5, 3: .8},
          "coastal": {11: .6, 12: .5, 1: .5, 2: .6}}
# Extra days of waiting for a fair wind before an open-sea crossing: (low, typical, high).
SEA_WAIT = (0, 2, 14)
# Path length over straight-line distance, by mode (inferred).
# Going up a river (against the current, by oar, pole or towing) is slower than going down.
# Inferred: general estimates for medieval river craft; no source gives a ratio.
UPSTREAM = 0.6
SINUOSITY = {"road": 1.2, "river": 1.3, "sea": 1.1, "coastal": 1.25, "ferry": 1.0}
# Seats used to find a polity's node (basis: the usual royal or ducal seat c.1066).
SEATS = {"kingdom_of_england": "winchester", "norman_england": "london", "duchy_of_normandy": "rouen",
         "old_kingdom_of_norway": "nidaros", "kingdom_of_france": "paris", "county_of_flanders": "bruges",
         "kingdom_of_denmark": "ribe", "county_of_boulogne": "boulogne"}


def km_between(a: tuple, b: tuple) -> float:
    (x1, y1), (x2, y2) = a, b
    p1, p2 = math.radians(y1), math.radians(y2)
    dp, dl = p2 - p1, math.radians(x2 - x1)
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 6371 * math.asin(math.sqrt(h))


@dataclass
class Edge:
    id: str
    a: str
    b: str
    mode: str
    km: float
    basis: str = ""
    source: str = "curator"
    status: str = "inferred"
    confidence: str = "medium"
    valid_from: int | None = None
    valid_to: int | None = None
    capacity: str = ""
    risk: float = 0.0          # chance per crossing of loss or turning back (inferred)
    cost: float = 0.0          # relative cost per traveller-day (inferred)
    data: dict = field(default_factory=dict)


class Graph:
    def __init__(self, nodes: dict, edges: list[Edge]):
        self.nodes = nodes
        self.edges = {e.id: e for e in edges}
        self.adj: dict[str, list[tuple[str, str]]] = {n: [] for n in nodes}
        for e in edges:
            self.adj[e.a].append((e.b, e.id))
            self.adj[e.b].append((e.a, e.id))

    @classmethod
    def load(cls, path: str = DATA) -> "Graph":
        with open(path) as f:
            raw = json.load(f)
        nodes = raw["nodes"]
        edges, seen = [], {}
        for r in raw["edges"]:
            base = f"{r['mode']}:{min(r['a'], r['b'])}:{max(r['a'], r['b'])}"
            seen[base] = seen.get(base, 0) + 1
            eid = base if seen[base] == 1 else f"{base}:{seen[base]}"
            km = km_between((nodes[r["a"]]["lon"], nodes[r["a"]]["lat"]),
                            (nodes[r["b"]]["lon"], nodes[r["b"]]["lat"])) * SINUOSITY[r["mode"]]
            edges.append(Edge(eid, r["a"], r["b"], r["mode"], round(km, 1), r.get("basis", ""),
                              r.get("source", "curator"), r.get("status", "inferred"), r.get("confidence", "medium"),
                              r.get("valid_from"), r.get("valid_to"), r.get("capacity", ""),
                              r.get("risk", 0.05 if r["mode"] == "sea" else 0.0), r.get("cost", 0.0)))
        return cls(nodes, edges)

    def add_gough(self, path: str, snap_km: float = 4.0) -> dict:
        """Merge the Gough Map roads (c.1360) from the evidence adapter's
        travel_graph.json. A road with a `from_year` (1360 unless most of its
        line is Roman or pre-Domesday) is closed before that year. A station within `snap_km` of an existing place is
        that place; others become new places, taking their realm spans from
        the nearest existing place (inferred). Roads keep the adapter's km along
        the traced line. Roads open before 1360 are inferred from their Roman
        or pre-Domesday line (medium confidence); the rest are low. Returns counts."""
        with open(path) as f:
            raw = json.load(f)
        old = dict(self.nodes)
        alias, added, snapped = {}, 0, 0
        for gid, n in raw["nodes"].items():
            near = min(old, key=lambda k: km_between((n["lon"], n["lat"]), (old[k]["lon"], old[k]["lat"])))
            if km_between((n["lon"], n["lat"]), (old[near]["lon"], old[near]["lat"])) <= snap_km:
                alias[gid] = near
                self.nodes[near].setdefault("also", []).append(gid)
                snapped += 1
                continue
            alias[gid] = gid
            self.nodes[gid] = {"name": n.get("name", gid), "lon": n["lon"], "lat": n["lat"], "source": "gough",
                               "realm": [dict(r, basis=f"from nearest place {near}") for r in old[near].get("realm", [])],
                               "coastal": False}
            self.adj[gid] = []
            added += 1
        n_edges = 0
        for r in raw["edges"]:
            a, b = alias[r["from"]], alias[r["to"]]
            if a == b:
                continue
            base = f"{r['mode']}:{min(a, b)}:{max(a, b)}"
            eid, k = base, 1
            while eid in self.edges:
                k += 1
                eid = f"{base}:{k}"
            early = "from_year" not in r and r.get("main_period") == "roman" or "from_year" in r and not r["from_year"]
            e = Edge(eid, a, b, r["mode"], float(r["km"]),
                     f"Gough Map red line {r.get('record')} ({r.get('main_period') or 'period unknown'} road; "
                     f"{r.get('written_miles')} miles written on the map), c.{r.get('year', 1360)}",
                     "gough", "inferred", "medium" if early else "low", valid_from=r.get("from_year") or None,
                     data={"pre_1066_share": r.get("pre_1066_share"),"record": r.get("record"), "status_at_source": r.get("status"), "source_year": r.get("year"),
                           "root_source": r.get("root_source"), "licence": r.get("licence")})
            self.edges[eid] = e
            self.adj[a].append((b, eid))
            self.adj[b].append((a, eid))
            n_edges += 1
        return {"stations": len(raw["nodes"]), "snapped": snapped, "added_places": added, "roads": n_edges}

    def add_rivers(self, path: str, transfer_km: float = 5.0, mouth_km: float = 12.0) -> dict:
        """Merge navigable rivers before 1348 (evidence adapter's river_graph.json).

        Each navigable stretch keeps its km, class and status. Added here, all
        inferred: a transfer edge (by road) from each existing place to the
        nearest river point within `transfer_km`; an estuary link (coastal)
        from each river system's seaward end to the nearest coastal place
        within `mouth_km`; and which end of each stretch is downstream (the end
        nearer that mouth along the river), so going upstream is slower."""
        with open(path) as f:
            raw = json.load(f)
        places = {n: v for n, v in self.nodes.items()}
        coastal = [n for n, v in places.items() if v.get("coastal")]

        def nearest(pt, among):
            best = min(among, key=lambda k: km_between(pt, (self.nodes[k]["lon"], self.nodes[k]["lat"])))
            return best, km_between(pt, (self.nodes[best]["lon"], self.nodes[best]["lat"]))
        for nid, n in raw["nodes"].items():
            near, _ = nearest((n["lon"], n["lat"]), list(places))
            self.nodes[nid] = {"name": n.get("name", nid), "lon": n["lon"], "lat": n["lat"], "source": "inland",
                               "realm": [dict(r, basis=f"from nearest place {near}") for r in places[near].get("realm", [])],
                               "coastal": False, "river": True}
            self.adj[nid] = []
        conf = {"direct_evidence": "medium", "known_bulk": "medium", "indirect_evidence": "low"}
        rivers = []
        for r in raw["edges"]:
            a, b = r["from"], r["to"]
            base = f"river:{min(a, b)}:{max(a, b)}"
            eid, k = base, 1
            while eid in self.edges:
                k += 1
                eid = f"{base}:{k}"
            e = Edge(eid, a, b, "river", float(r["km"]),
                     f"{r.get('waterway') or 'river'} navigable before 1348 ({r.get('class')}), {r.get('record')}",
                     "inland", r.get("status", "inferred"), conf.get(r.get("class"), "low"),
                     valid_from=r.get("from_year") or None,
                     data={"class": r.get("class"), "waterway": r.get("waterway"), "evidence_period": r.get("evidence_period"),
                           "root_source": r.get("root_source"), "licence": r.get("licence"), "record": r.get("record")})
            self._link(e)
            rivers.append(e)
        # river systems
        comp: dict = {}
        for nid in raw["nodes"]:
            if nid in comp:
                continue
            stack, members = [nid], []
            comp[nid] = nid
            while stack:
                x = stack.pop()
                members.append(x)
                for y, eid in self.adj[x]:
                    if self.edges[eid].source == "inland" and y not in comp:
                        comp[y] = nid
                        stack.append(y)
            comp[nid] = (nid, members)
        systems = [v for v in comp.values() if isinstance(v, tuple)]
        mouths = 0
        for root, members in systems:
            end, d = min(((m, nearest((self.nodes[m]["lon"], self.nodes[m]["lat"]), coastal)) for m in members),
                         key=lambda x: x[1][1]) if coastal else (None, (None, 1e9))
            if end is None:
                continue
            port, dist = d
            if dist <= mouth_km:
                self._link(Edge(f"coastal:{end}:{port}", end, port, "coastal", round(max(dist, 0.5) * SINUOSITY["coastal"], 1),
                                f"estuary link from the seaward end of a river system to {port} (inferred)",
                                "curator", "inferred", "low"))
                mouths += 1
            # downstream = the end nearer the mouth along the river
            dist_to = {end: 0.0}
            pq = [(0.0, end)]
            while pq:
                dd, x = heapq.heappop(pq)
                if dd > dist_to[x]:
                    continue
                for y, eid in self.adj[x]:
                    e = self.edges[eid]
                    if e.source != "inland":
                        continue
                    nd = dd + e.km
                    if y not in dist_to or nd < dist_to[y]:
                        dist_to[y] = nd
                        heapq.heappush(pq, (nd, y))
            for x in members:
                for y, eid in self.adj[x]:
                    e = self.edges[eid]
                    if e.source == "inland" and x in dist_to and y in dist_to:
                        e.data["down"] = e.a if dist_to[e.a] < dist_to[e.b] else e.b
        transfers = 0
        river_nodes = list(raw["nodes"])
        for p in places:
            near, dist = nearest((self.nodes[p]["lon"], self.nodes[p]["lat"]), river_nodes)
            if dist <= transfer_km:
                self._link(Edge(f"road:{p}:{near}:transfer", p, near, "road", round(max(dist, 0.5), 1),
                                f"transfer between {p} and the river (inferred)", "curator", "inferred", "medium"))
                transfers += 1
        return {"river_points": len(raw["nodes"]), "river_stretches": len(rivers), "systems": len(systems),
                "estuary_links": mouths, "transfers": transfers}

    def _link(self, e: Edge):
        self.edges[e.id] = e
        self.adj[e.a].append((e.b, e.id))
        self.adj[e.b].append((e.a, e.id))

    # -- lookup -----------------------------------------------------------
    def nearest(self, lon: float, lat: float) -> str:
        return min(self.nodes, key=lambda n: km_between((lon, lat), (self.nodes[n]["lon"], self.nodes[n]["lat"])))

    def node_for_polity(self, polity: str, centroid: tuple | None = None) -> str | None:
        """The node standing for a polity: its seat if known, else the nearest
        node to the centroid given."""
        if polity in SEATS and SEATS[polity] in self.nodes:
            return SEATS[polity]
        return self.nearest(*centroid) if centroid else None

    def realm(self, node: str, year: int) -> list[str]:
        """Polities whose Cliopatria border holds this place in `year` (derived,
        inferred; can be several where borders overlap)."""
        return [r["polity"] for r in self.nodes[node].get("realm", []) if r["from"] <= year <= r["to"]]

    def landings(self, polity: str, year: int) -> list[str]:
        """Coastal places inside a polity in `year`: candidate landing points
        for an invasion by sea."""
        return [n for n, d in self.nodes.items() if d.get("coastal") and polity in self.realm(n, year)]

    def _node(self, x) -> str:
        if isinstance(x, str):
            return x
        return self.nearest(*x)

    # -- travel -----------------------------------------------------------
    def _cost(self, e: Edge, traveller: str, month: int, size: int | None, to: str | None = None) -> tuple | None:
        sp = SPEEDS[traveller].get(e.mode)
        if sp is None:
            return None
        f = SEASON.get(e.mode, {}).get(month, 1.0)
        down = (e.data or {}).get("down")
        if e.mode == "river" and down and to is not None and to != down:
            f *= UPSTREAM
        if traveller.startswith("army") and size and e.mode == "road":
            f *= 1.0 if size <= 2000 else 0.85 if size <= 8000 else 0.7
        lo, mid, hi = (e.km / (s * f) for s in (sp[2], sp[1], sp[0]))
        if e.mode == "sea":
            w = SEA_WAIT if month in (4, 5, 6, 7, 8, 9) else (1, 5, 30)
            lo, mid, hi = lo + w[0], mid + w[1], hi + w[2]
        return lo, mid, hi

    def _search(self, a: str, traveller: str, year: int, month: int, closed=(), size=None, limit=None):
        best = {a: (0.0, 0.0, 0.0, None, None)}
        pq = [(0.0, a)]
        while pq:
            d, n = heapq.heappop(pq)
            if d > best[n][1] or (limit is not None and d > limit):
                continue
            for m, eid in self.adj[n]:
                e = self.edges[eid]
                if eid in closed or (e.valid_from and year < e.valid_from) or (e.valid_to and year > e.valid_to):
                    continue
                c = self._cost(e, traveller, month, size, m)
                if c is None:
                    continue
                nd = d + c[1]
                if m not in best or nd < best[m][1]:
                    best[m] = (best[n][0] + c[0], nd, best[n][2] + c[2], n, eid)
                    heapq.heappush(pq, (nd, m))
        return best

    def travel(self, a, b, traveller: str, year: int, month: int, closed=(), size: int | None = None) -> dict | None:
        """Fastest route by typical time. Returns days (float) with low and high
        bounds, the edge path, modes, km and the basis of each step; None if
        no route is open."""
        if traveller not in SPEEDS:
            raise ValueError(f"unknown traveller {traveller!r}; one of {sorted(SPEEDS)}")
        a, b = self._node(a), self._node(b)
        best = self._search(a, traveller, year, month, set(closed), size)
        if b not in best:
            return None
        path, n = [], b
        while best[n][4]:
            path.append(best[n][4])
            n = best[n][3]
        path.reverse()
        es = [self.edges[p] for p in path]
        return {"from": a, "to": b, "traveller": traveller, "days": round(best[b][1], 2),
                "days_low": round(best[b][0], 2), "days_high": round(best[b][2], 2),
                "km": round(sum(e.km for e in es), 1), "path": path,
                "modes": sorted({e.mode for e in es}),
                "evidence_year": max([y for y in ((e.data or {}).get("source_year") or e.data.get("evidence_year")
                                                  for e in es) if y] or [None]) if es else None,
                "causes": [f"{e.id}: {e.basis or 'no basis recorded'} ({e.status})" for e in es]
                + [f"speed: {SPEED_BASIS[traveller]} (inferred)"],
                "status": "inferred"}

    def reach(self, a, traveller: str, year: int, month: int, days: float, closed=(), size=None) -> dict:
        """node -> typical days, for every node reachable within `days`."""
        a = self._node(a)
        best = self._search(a, traveller, year, month, set(closed), size, limit=days)
        return {n: round(v[1], 2) for n, v in best.items() if v[1] <= days}

    def stats(self) -> dict:
        from collections import Counter
        return {"nodes": len(self.nodes), "edges": len(self.edges),
                "by_mode": dict(Counter(e.mode for e in self.edges.values())),
                "by_status": dict(Counter(e.status for e in self.edges.values())),
                "km": round(sum(e.km for e in self.edges.values()))}


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog="python -m history_engine.routes")
    ap.add_argument("a", nargs="?")
    ap.add_argument("b", nargs="?")
    ap.add_argument("--traveller", default="messenger", choices=sorted(SPEEDS))
    ap.add_argument("--year", type=int, default=1066)
    ap.add_argument("--month", type=int, default=9)
    ap.add_argument("--size", type=int)
    ap.add_argument("--closed", nargs="*", default=[])
    ap.add_argument("--gough", help="merge the Gough Map travel_graph.json from the evidence adapter")
    ap.add_argument("--rivers", help="merge navigable rivers (river_graph.json from the evidence adapter)")
    ap.add_argument("--reach", type=float, help="list places reachable from A within this many days")
    a = ap.parse_args(argv)
    g = Graph.load()
    if a.gough:
        print(json.dumps(g.add_gough(a.gough)))
    if a.rivers:
        print(json.dumps(g.add_rivers(a.rivers)))
    if not a.a:
        print(json.dumps(g.stats(), indent=1))
        return 0
    if a.reach is not None:
        for n, d in sorted(g.reach(a.a, a.traveller, a.year, a.month, a.reach, a.closed, a.size).items(), key=lambda kv: kv[1]):
            print(f"{d:6.1f}  {g.nodes[n]['name']}")
        return 0
    r = g.travel(a.a, a.b, a.traveller, a.year, a.month, a.closed, a.size)
    print(json.dumps(r, indent=1, ensure_ascii=False))
    return 0 if r else 1


if __name__ == "__main__":
    raise SystemExit(main())
