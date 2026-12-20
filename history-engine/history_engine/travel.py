"""Travel between places: over a transport graph when there is one, otherwise
in a straight line.

The graph is data from outside this module (the transport-graph work). This
file fixes only the shape it reads, so armies and news can switch to real
routes without another code change:

  {"nodes": {id: {"lon": .., "lat": .., "polity": optional polity id}},
   "edges": [{"from": id, "to": id, "mode": "road" | "river" | "sea" | "coastal" | ...,
              "days": travel time for a messenger, or "km" to derive it,
              "months": optional list of months 1-12 when it is usable,
              "open": optional false = destroyed, blockaded or unsafe,
              "one_way": optional true, plus any evidence fields}]}

`origin`/`destination` and `travel_days` are accepted as other spellings.
Everything else on an edge (capacity, cost, risk, source) is carried through
on the legs of a journey for whoever needs it. An edge may give
`evidence_year`, the date of the evidence that the route existed; a journey
made before that date is marked `later_evidence` with the gap in years.

A `routes.Graph` object is also accepted: anything with
`travel(a, b, traveller, year, month, closed=())` returning days, km, modes and
path is asked directly, with points as (lon, lat).

Without a graph the answer is the great-circle distance at one speed, and it
says so (`basis: straight_line`), so a result built on the placeholder can be
told from one built on routes.
"""

from __future__ import annotations

import heapq
import math

# Placeholders, not measured figures: km per day for a messenger by mode.
SPEED = {"road": 50, "river": 60, "sea": 120, "coastal": 90, "default": 50}
ROUTER_PARTIES = {"army": ("army", "army_by_sea")}              # what to ask a routes.Graph for, in order
DEFAULT_MONTH = 6               # when the caller has no month: early summer, the campaigning season
PARTY = {"messenger": 1.0, "traveller": 0.6, "army": 0.35}     # share of messenger speed


def km(a, b) -> float:
    lon1, lat1, lon2, lat2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * math.asin(math.sqrt(h))


def _later(evidence_year, year) -> dict:
    """A route known only from evidence later than the journey (a road first
    drawn on a map of about 1360, used for 1066) is flagged, not hidden."""
    if evidence_year is not None and year is not None and evidence_year > year:
        return {"later_evidence": True, "evidence_gap_years": evidence_year - year}
    return {}


class Travel:
    def __init__(self, graph=None, world: dict | None = None, closed=()):
        self.world, self.closed = world, set(closed)
        # A routes.Graph object (anything with a travel() method) answers for itself.
        self.router = graph if hasattr(graph, "travel") else None
        graph = None if self.router else graph
        self.graph = graph
        self.nodes = (graph or {}).get("nodes", {})
        self.out: dict[str, list] = {}
        for e in (graph or {}).get("edges", []):
            a, b = e.get("from", e.get("origin")), e.get("to", e.get("destination"))
            assert a in self.nodes and b in self.nodes, f"edge names an unknown node: {a} -> {b}"
            self.out.setdefault(a, []).append((b, e))
            if not e.get("one_way"):
                self.out.setdefault(b, []).append((a, e))

    # -- places ---------------------------------------------------------------
    def point(self, place):
        """(lon, lat) of a node id, a polity id or a point."""
        if isinstance(place, str):
            for nodes in (self.nodes, getattr(self.router, "nodes", {}) or {}):
                if place in nodes:
                    return (nodes[place]["lon"], nodes[place]["lat"])
            c = ((self.world or {}).get("polities", {}).get(place) or {}).get("centroid")
            return tuple(c) if c else None
        return tuple(place)

    def node(self, place):
        """The graph node for a place: itself, a node tagged with the polity, or the nearest."""
        if isinstance(place, str) and place in self.nodes:
            return place
        if isinstance(place, str):
            tagged = sorted(n for n, v in self.nodes.items() if v.get("polity") == place)
            if tagged:
                return tagged[0]
        p = self.point(place)
        if p is None or not self.nodes:
            return None
        return min(sorted(self.nodes), key=lambda n: km(p, (self.nodes[n]["lon"], self.nodes[n]["lat"])))

    def _router_place(self, place):
        """A polity becomes its seat node when the router knows one; otherwise a point."""
        if isinstance(place, str) and hasattr(self.router, "node_for_polity"):
            c = ((self.world or {}).get("polities", {}).get(place) or {}).get("centroid")
            if c or place not in getattr(self.router, "nodes", {}):
                try:
                    return self.router.node_for_polity(place, tuple(c) if c else None)
                except Exception:
                    pass
            return place
        return self.point(place)

    def speed(self, party: str, month: int | None = None) -> float | None:
        """Typical km a day by road for a kind of traveller, from the route
        graph's own speed table (and its seasons) when it has one, so that
        nothing else in the engine keeps a second set of speeds. None when the
        graph has no such table; the caller then says where its figure came from."""
        if hasattr(self.router, "speed"):               # the graph's own answer first
            try:
                return self.router.speed(party, "road", month)
            except (KeyError, TypeError):
                return None
        import sys
        mod = sys.modules.get(type(self.router).__module__) if self.router is not None else None
        table = getattr(self.router, "SPEEDS", None) or getattr(mod, "SPEEDS", None)
        road = ((table or {}).get(party) or {}).get("road")
        if not road:
            return None
        typical = road[1] if isinstance(road, (tuple, list)) else road
        season = getattr(self.router, "SEASON", None) or getattr(mod, "SEASON", None) or {}
        return typical * season.get("road", {}).get(month, 1.0)

    def invasion(self, base, target, year: int | None = None, month: int | None = None, size: int | None = None) -> dict | None:
        """An army going from one realm into another. With a routes graph that
        knows landing places, the attacker goes to the landing in the target
        realm it can reach soonest, not to the realm's seat. Otherwise this is
        an ordinary army journey between the two realms."""
        if self.router and year is not None and hasattr(self.router, "landings"):
            best = None
            for node in sorted(self.router.landings(target, year)):
                j = self.journey(base, node, "army", month, year, size)
                if j and j["days"] is not None and (best is None or (j["days"], j["km"]) < (best["days"], best["km"])):
                    best = {**j, "landing": node}
            if best:
                return best
        return self.journey(base, target, "army", month, year, size)

    # -- journeys ---------------------------------------------------------------
    @staticmethod
    def _days(e):
        d = e.get("days", e.get("travel_days"))
        return d if d is not None else e["km"] / SPEED.get(e.get("mode"), SPEED["default"])

    def journey(self, a, b, party: str = "messenger", month: int | None = None, year: int | None = None,
                size: int | None = None) -> dict | None:
        """Fastest way from a to b. None when neither a route nor a position exists."""
        if self.router:
            pa, pb = self._router_place(a), self._router_place(b)
            if pa == pb:
                return {"basis": "routes", "days": 0, "km": 0, "modes": [], "legs": [], "from": pa, "to": pb, "traveller": party}
            if pa is None or pb is None:
                return None
            # An army that cannot march there may still sail: try each way of moving in turn.
            r, used = None, party
            for used in ROUTER_PARTIES.get(party, (party,)):
                r = self.router.travel(pa, pb, used, year or 0, month or DEFAULT_MONTH, closed=self.closed, **({"size": size} if size else {}))
                if r and r.get("days") is not None:
                    break
            if not r or r.get("days") is None:
                return {"basis": "no_route", "days": None, "km": None, "modes": [], "legs": [], "from": a, "to": b}
            return {"basis": "routes", "days": math.ceil(r["days"]), "km": round(r["km"]), "modes": sorted(r.get("modes", [])),
                    "legs": r.get("path", []), "from": pa, "to": pb, "traveller": used,
                    **{k: r[k] for k in ("days_low", "days_high", "causes", "status", "evidence_year") if k in r},
                    **_later(r.get("evidence_year"), year)}
        slow = 1 / PARTY[party]
        na, nb = (self.node(a), self.node(b)) if self.out else (None, None)
        if na is not None and nb is not None:
            best, prev, heap = {na: 0.0}, {}, [(0.0, na)]
            while heap:
                d, cur = heapq.heappop(heap)
                if cur == nb:
                    break
                if d > best.get(cur, math.inf):
                    continue
                for nxt, e in self.out.get(cur, []):
                    if e.get("open") is False or (month and e.get("months") and month not in e["months"]):
                        continue
                    nd = d + self._days(e)
                    if nd < best.get(nxt, math.inf):
                        best[nxt], prev[nxt] = nd, (cur, e)
                        heapq.heappush(heap, (nd, nxt))
            if nb in best:
                legs, cur = [], nb
                while cur != na:
                    cur, e = prev[cur]
                    legs.append(e)
                legs.reverse()
                dist = sum(e.get("km") or km(self.point(e.get("from", e.get("origin"))), self.point(e.get("to", e.get("destination"))))
                           for e in legs)
                dated = [e["evidence_year"] for e in legs if e.get("evidence_year") is not None]
                return {"basis": "routes", "days": math.ceil(best[nb] * slow), "km": round(dist),
                        "modes": sorted({e.get("mode", "default") for e in legs}), "legs": legs, "from": na, "to": nb,
                        **({"evidence_year": max(dated)} if dated else {}), **_later(max(dated) if dated else None, year)}
            if self.out.get(na) or self.out.get(nb):
                return {"basis": "no_route", "days": None, "km": None, "modes": [], "legs": [], "from": na, "to": nb}
        pa, pb = self.point(a), self.point(b)
        if pa is None or pb is None:
            return None
        d = km(pa, pb)
        return {"basis": "straight_line", "days": math.ceil(d / SPEED["default"] * slow), "km": round(d),
                "modes": [], "legs": [], "from": a, "to": b}
