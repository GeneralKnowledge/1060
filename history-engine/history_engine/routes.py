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
import re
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
    "barge":         {"road": None, "river": (20, 35, 50), "sea": None, "coastal": None, "ferry": None},
}
SPEED_BASIS = {
    "foot": "a day's walk of 6-8 hours; general medieval travel estimates",
    "messenger": "mounted riders changing horses; set so news of William's landing (28 Sept 1066) reaches Harold at York in about 3-5 days, so that case cannot test it",
    "merchant_cart": "ox or horse carts on unmetalled roads",
    "ship": "oared and sailing ships, fair weather; waiting for wind is in the high bound",
    "army": "infantry with baggage",
    "army_forced": "mounted or forced march; set so Harold's march London to Tadcaster (Sept 1066, about 5-6 days) falls in range, so that case cannot test it",
    "army_by_sea": "an army with its own fleet (Hardrada 1066, William 1066)",
    "barge": "a river barge, rowed, poled or towed; downstream speed",
}
# Where each speed comes from: "calibrated" = fitted to 1066 itself (so 1066 cannot test it),
# "model" = general estimate, "period evidence" = taken from medieval records.
SPEED_KIND = {"foot": "model", "messenger": "calibrated", "merchant_cart": "model", "ship": "model", "army": "model",
              "army_forced": "calibrated", "army_by_sea": "model", "barge": "model"}
# Months -> multiplier on speed (slower is smaller). Winter roads are mud;
# winter seas are often closed.
SEASON = {"road": {12: .7, 1: .7, 2: .7, 3: .85, 11: .8},
          "river": {12: .8, 1: .7, 2: .7},
          "sea": {11: .5, 12: .4, 1: .4, 2: .5, 3: .8},
          "coastal": {11: .6, 12: .5, 1: .5, 2: .6}}
# Extra days of waiting for a fair wind before an open-sea crossing: (low, typical, high).
SEA_WAIT = (0, 2, 14)
# Path length over straight-line distance, by mode (inferred).
# River reaches. Each river stretch is classed by where it lies on its river:
# tidal (near the sea: the tide helps both ways, sea-going ships can reach it),
# middle, or upper (near the head of navigation, the strongest current, low
# water in late summer). Upstream speed is a multiplier on the traveller's
# river speed (low, typical, high). All MODEL ESTIMATES: no gradient or flow
# data is loaded, so position on the river stands in for current.
TIDAL_KM = 25.0
REACH = {
    "tidal":  {"up": (0.8, 0.9, 1.0), "vessels": ("seagoing", "barge"), "season": {}},
    "middle": {"up": (0.5, 0.65, 0.8), "vessels": ("barge",), "season": {}},
    "upper":  {"up": (0.35, 0.5, 0.65), "vessels": ("barge",), "season": {7: 0.7, 8: None, 9: 0.7}},
}
REACH_BASIS = ("model estimate: upstream speed falls away from the tide; upper reaches close in August low water; "
               "sea-going ships only on tidal reaches; no period evidence for these numbers")
# What each traveller sails in on rivers (None: cannot use rivers).
VESSEL = {"ship": "seagoing", "army_by_sea": "seagoing", "merchant_cart": "barge", "barge": "barge"}
# A recorded weir or other obstruction: barges tranship or are hauled past (days
# added, low/typical/high); sea-going ships cannot pass. Delay is a model estimate.
OBSTRUCTION_DAYS = (0.25, 0.5, 1.0)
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

    def add_rivers(self, path: str, transfer_km: float = 5.0, mouth_km: float = 12.0, records: str | None = None,
                   join_km: float = 3.0) -> dict:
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
        # join river ends that stop just short of another river (confluences,
        # the source's segments do not always meet): inferred junctions
        joins = 0
        deg: dict = {}
        for e in rivers:
            deg[e.a] = deg.get(e.a, 0) + 1
            deg[e.b] = deg.get(e.b, 0) + 1
        ends = [n for n, k in deg.items() if k == 1]
        allr = list(raw["nodes"])
        for x in ends:
            px = (self.nodes[x]["lon"], self.nodes[x]["lat"])
            linked = {y for y, _ in self.adj[x]}
            cands = [(km_between(px, (self.nodes[y]["lon"], self.nodes[y]["lat"])), y) for y in allr if y != x and y not in linked]
            dist, y = min(cands) if cands else (1e9, None)
            if y is not None and dist <= join_km and f"river:{min(x, y)}:{max(x, y)}:join" not in self.edges:
                e = Edge(f"river:{min(x, y)}:{max(x, y)}:join", x, y, "river", round(max(dist, 0.1), 2),
                         f"junction: river ends {dist:.1f} km from another navigable stretch (inferred)",
                         "curator", "inferred", "low", data={"class": "junction"})
                self._link(e)
                rivers.append(e)
                joins += 1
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
                    if self.edges[eid].mode == "river" and (self.edges[eid].source == "inland" or
                                                             self.edges[eid].data.get("class") == "junction") and y not in comp:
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
                    if e.source != "inland" and e.data.get("class") != "junction":
                        continue
                    nd = dd + e.km
                    if y not in dist_to or nd < dist_to[y]:
                        dist_to[y] = nd
                        heapq.heappush(pq, (nd, y))
            far = max(dist_to.values()) if dist_to else 0.0
            tidal_ok = dist <= mouth_km
            for x in members:
                for y, eid in self.adj[x]:
                    e = self.edges[eid]
                    if (e.source == "inland" or e.data.get("class") == "junction") and x in dist_to and y in dist_to:
                        e.data["down"] = e.a if dist_to[e.a] < dist_to[e.b] else e.b
                        mid_km = (dist_to[e.a] + dist_to[e.b]) / 2
                        if tidal_ok and mid_km <= TIDAL_KM:
                            e.data["reach"] = "tidal"
                        elif e.data.get("class") == "indirect_evidence" or (far > 0 and mid_km >= 0.8 * far):
                            e.data["reach"] = "upper"
                        else:
                            e.data["reach"] = "middle"
                        e.data["reach_basis"] = REACH_BASIS
        obstructed = self._obstructions(records, raw) if records else 0
        transfers = 0
        sys_of = {m: root for root, members in systems for m in members}
        for p in places:
            pp = (self.nodes[p]["lon"], self.nodes[p]["lat"])
            best: dict = {}
            for y in raw["nodes"]:
                dd = km_between(pp, (self.nodes[y]["lon"], self.nodes[y]["lat"]))
                s = sys_of.get(y)
                if dd <= transfer_km and (s not in best or dd < best[s][0]):
                    best[s] = (dd, y)
            for dd, y in sorted(best.values())[:2]:
                self._link(Edge(f"road:{p}:{y}:transfer", p, y, "road", round(max(dd, 0.5), 1),
                                f"transfer between {p} and the river (inferred)", "curator", "inferred", "medium"))
                transfers += 1
        return {"river_points": len(raw["nodes"]), "river_stretches": len(rivers), "systems": len(systems),
                "estuary_links": mouths, "transfers": transfers, "junctions": joins, "obstructed_stretches": obstructed,
                "reaches": dict(__import__("collections").Counter(e.data.get("reach") for e in rivers))}

    def _mark_near(self, r: dict, pt: tuple, within_km: float, key: str, value):
        """Tag the inland stretches of a record's waterway within `within_km` of a point."""
        water = (r.get("object") or "").rsplit(":", 1)[-1]
        for e in self.edges.values():
            if e.source != "inland":
                continue
            ww = re.sub(r"[^a-z0-9]+", "_", (e.data.get("waterway") or "").lower()).strip("_")
            if water and ww and not (ww.startswith(water) or water.startswith(ww)):
                continue
            na, nb = self.nodes[e.a], self.nodes[e.b]
            if min(km_between(pt, (na["lon"], na["lat"])), km_between(pt, (nb["lon"], nb["lat"]))) <= within_km:
                e.data[key] = value

    def _obstructions(self, records: str, raw: dict, within_km: float = 3.0) -> int:
        """Recorded obstructions (heads_of_navigation with an obstructions note,
        evidence adapter records.jsonl): river stretches of that waterway within
        `within_km` of the head are obstructed from the first year the note gives
        (a century word counts as its middle). The date and wording are kept."""
        n = 0
        words = {"eleventh": 1050, "twelfth": 1150, "thirteenth": 1250, "fourteenth": 1350}
        with open(records) as f:
            for line in f:
                r = json.loads(line)
                if r.get("predicate") != "head_of_navigation":
                    continue
                note = ((r.get("data") or {}).get("obstructions") or "").strip()
                loc = r.get("location") or {}
                if loc.get("lon") is None:
                    continue
                last = (r.get("data") or {}).get("last_use_year")
                if isinstance(last, int):
                    self._mark_near(r, (loc["lon"], loc["lat"]), within_km, "last_recorded_use", last)
                if not note:
                    continue
                m = re.search(r"\b(1[0-4]\d\d)\b", note)
                year = int(m.group(1)) if m else next((y for w, y in words.items() if w in note.lower()), None)
                if year is None:
                    continue
                water = (r.get("object") or "").rsplit(":", 1)[-1]
                pt = (loc["lon"], loc["lat"])
                for e in self.edges.values():
                    if e.source != "inland":
                        continue
                    ww = re.sub(r"[^a-z0-9]+", "_", (e.data.get("waterway") or "").lower()).strip("_")
                    if water and ww and not (ww.startswith(water) or water.startswith(ww)):
                        continue
                    na, nb = self.nodes[e.a], self.nodes[e.b]
                    if min(km_between(pt, (na["lon"], na["lat"])), km_between(pt, (nb["lon"], nb["lat"]))) <= within_km:
                        if e.data.get("obstructed_from") is None or year < e.data["obstructed_from"]:
                            e.data["obstructed_from"] = year
                            e.data["obstruction"] = {"note": note[:200], "record": (r.get("data") or {}).get("record"),
                                                     "place": (r.get("data") or {}).get("place"), "status": r.get("status")}
                            n += 1
        return n

    def _link(self, e: Edge):
        self.edges[e.id] = e
        self.adj[e.a].append((e.b, e.id))
        self.adj[e.b].append((e.a, e.id))

    @classmethod
    def shared(cls, evidence_dir: str | None = None) -> "Graph":
        """The one road-and-river map every simulation travels on: the curated
        seed plus whatever the evidence adapter has built (Gough roads,
        navigable rivers with their obstruction records). `evidence_dir`
        defaults to $HISTORY_EVIDENCE or build/evidence. `g.loaded` lists the
        layers that went in, so a run can say what map it used."""
        evdir = evidence_dir or os.environ.get("HISTORY_EVIDENCE") or "build/evidence"
        g = cls.load()
        g.loaded = ["seed"]
        tg = os.path.join(evdir, "gough", "travel_graph.json")
        if os.path.exists(tg):
            g.add_gough(tg)
            g.loaded.append("gough")
        rg = os.path.join(evdir, "inland", "river_graph.json")
        if os.path.exists(rg):
            rec = os.path.join(evdir, "inland", "records.jsonl")
            g.add_rivers(rg, records=rec if os.path.exists(rec) else None)
            g.loaded.append("rivers")
        return g

    # -- lookup -----------------------------------------------------------
    def nearest(self, lon: float, lat: float, land: bool = True) -> str:
        """Nearest place. With land=True (default) river points are skipped:
        settlements and markets sit at places, which link to rivers by transfers."""
        pool = [n for n, v in self.nodes.items() if not (land and v.get("river"))] or list(self.nodes)
        return min(pool, key=lambda n: km_between((lon, lat), (self.nodes[n]["lon"], self.nodes[n]["lat"])))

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
    def _cost(self, e: Edge, traveller: str, month: int, size: int | None, to: str | None = None,
              year: int | None = None) -> tuple | None:
        sp = SPEEDS[traveller].get(e.mode)
        if sp is None:
            return None
        f = SEASON.get(e.mode, {}).get(month, 1.0)
        d = e.data or {}
        extra = (0.0, 0.0, 0.0)
        up = (1.0, 1.0, 1.0)
        if e.mode == "river" and d.get("reach"):
            r = REACH[d["reach"]]
            vessel = VESSEL.get(traveller)
            if vessel is None or vessel not in r["vessels"]:
                return None
            if month in r["season"]:
                if r["season"][month] is None:
                    return None
                f *= r["season"][month]
            if d.get("down") and to is not None and to != d["down"]:
                up = r["up"]
            ob = d.get("obstructed_from")
            if ob is not None and (year is None or year >= ob):
                if vessel != "barge":
                    return None
                extra = OBSTRUCTION_DAYS
        if traveller.startswith("army") and size and e.mode == "road":
            f *= 1.0 if size <= 2000 else 0.85 if size <= 8000 else 0.7
        lo, mid, hi = (e.km / (s * f * u) for s, u in ((sp[2], up[2]), (sp[1], up[1]), (sp[0], up[0])))
        lo, mid, hi = lo + extra[0], mid + extra[1], hi + extra[2]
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
                c = self._cost(e, traveller, month, size, m, year)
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
                "speed_basis": {"traveller": SPEED_BASIS[traveller], "kind": SPEED_KIND.get(traveller, "model"),
                                "river_reaches": REACH_BASIS if any(e.data.get("reach") for e in es) else None,
                                "obstructions": [e.data["obstruction"] for e in es if e.data.get("obstructed_from") is not None
                                                 and year >= e.data["obstructed_from"]],
                                # navigation is NOT closed after the last recorded use (absence of record is not
                                # absence of use); the journey only says it relies on a stretch past that date
                                "past_last_recorded_use": sorted({(e.data.get("waterway"), e.data["last_recorded_use"]) for e in es
                                                                 if e.data.get("last_recorded_use") and year > e.data["last_recorded_use"]})},
                "status": "inferred"}

    def speed(self, traveller: str, mode: str = "road", month: int | None = None, which: int = 1) -> float | None:
        """km a day along the path for `traveller` on `mode` in `month` (which: 0 low, 1 typical,
        2 high), from SPEEDS x SEASON: the single table every caller should read."""
        v = (SPEEDS.get(traveller) or {}).get(mode)
        if v is None:
            return None
        return v[which] * (SEASON.get(mode, {}).get(month, 1.0) if month else 1.0)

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


BENCH = os.path.join(os.path.dirname(__file__), "data", "route_benchmarks.json")


def bench(g: "Graph", path: str = BENCH) -> dict:
    """Run the permanent benchmark journeys and their checks. A journey whose
    places are not in the graph (its source not loaded) is reported missing
    and its checks are skipped, not failed."""
    with open(path) as f:
        spec = json.load(f)
    names = {v.get("name"): k for k, v in g.nodes.items()}
    rows = {}
    for j in spec["journeys"]:
        a, b = (x if x in g.nodes else names.get(x) for x in (j["from"], j["to"]))
        if a is None or b is None:
            rows[j["id"]] = {"id": j["id"], "missing": True, "about": j["about"]}
            continue
        closed = [e.id for e in g.edges.values() if e.mode in j.get("close_modes", [])]
        r = g.travel(a, b, j["traveller"], j["year"], j["month"], closed=closed)
        rows[j["id"]] = {"id": j["id"], "about": j["about"], "traveller": j["traveller"], "year": j["year"], "month": j["month"],
                         "days": r["days"] if r else None, "days_low": r["days_low"] if r else None,
                         "days_high": r["days_high"] if r else None, "km": r["km"] if r else None,
                         "modes": r["modes"] if r else [], "speed_kind": SPEED_KIND.get(j["traveller"], "model"),
                         "speed_basis": r["speed_basis"] if r else None}
    checks = []
    for c in spec["checks"]:
        x, y = rows.get(c["a"], {}), rows.get(c.get("b"), {}) if c.get("b") else {}
        if x.get("missing") or y.get("missing"):
            checks.append({**c, "result": "skipped"})
            continue
        dx, dy = x.get("days"), y.get("days")
        inf = float("inf")
        fx, fy = (inf if dx is None else dx), (inf if dy is None else dy)
        ok = {"<": lambda: fx < fy,
              "<=": lambda: fx <= fy + 1e-9,
              ">": lambda: fx > fy,
              "~": lambda: dx is not None and dy is not None and abs(dx - dy) <= c.get("tolerance", 0.1) * max(dx, dy),
              "none": lambda: dx is None}[c["op"]]()
        checks.append({**c, "result": "pass" if ok else "fail", "a_days": dx, "b_days": dy})
    return {"journeys": list(rows.values()), "checks": checks}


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
    ap.add_argument("--evidence", help="evidence adapter folder: load the shared map (seed + Gough + rivers) from it")
    ap.add_argument("--bench", action="store_true", help="run the permanent benchmark journeys")
    ap.add_argument("--reach", type=float, help="list places reachable from A within this many days")
    a = ap.parse_args(argv)
    g = Graph.shared(a.evidence) if a.evidence else Graph.load()
    if a.gough:
        print(json.dumps(g.add_gough(a.gough)))
    if a.rivers:
        rec = os.path.join(os.path.dirname(a.rivers), "records.jsonl")
        print(json.dumps(g.add_rivers(a.rivers, records=rec if os.path.exists(rec) else None)))
    if a.bench:
        rep = bench(g)
        for j in rep["journeys"]:
            if j.get("missing"):
                print(f"  {j['id']:<20} not in graph (source not loaded)")
            else:
                d = "closed" if j["days"] is None else f"{j['days']:6.2f} d ({j['days_low']:.1f}-{j['days_high']:.1f}), {j['km']} km, {'+'.join(j['modes'])}"
                print(f"  {j['id']:<20} {d}; speed {j['speed_kind']}")
        for c in rep["checks"]:
            print(f"  [{c['result']}] {c['a']} {c['op']} {c.get('b', '')}: {c['why']}")
        return 0 if all(c["result"] != "fail" for c in rep["checks"]) else 1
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
