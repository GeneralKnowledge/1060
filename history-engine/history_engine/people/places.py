"""The village as things in the world: every house, toft, strip, building, road, the stream, the common, the meadow
and the wood is an object the simulation keeps, with a lasting id, a position, its physical state, and who holds
or uses it. Living Atlas Phase 1 step 2 (history-engine/docs/living-atlas-architecture.md, branch 8w1d7z).

What is simulated and what is generated:
- Holders and users come from the simulation: a strip is held by the household whose acres it is (or the lord's
  demesne), and moves when land changes hands; a house belongs to the household living in it, and outlasts it (an
  empty house is taken by the next new household, or a new one is built at the end of the street); the mill and
  forge are worked by whoever is miller or smith; conditions (a failing house, a broken mill, a cold forge) are the
  simulation's own conditions.
- The plan is generated once, at founding, from the village's seed: a street village with a church at one end and
  the hall at the other, tofts on both sides, three open fields of strips in furlongs, a stream to the south with
  the mill, meadow and common beside it, and the wood beyond the fields. Positions are metres from the street's
  middle. The plan repeats exactly from the seed and is drawn from its own random source, so it never changes a
  roll the people's lives depend on; and no decision reads a position. Geometry is not a cause of anything.

Weekly work names an object (Work.located): a household's field work is on one of its own strips, demesne work on
one of the lord's, the mill, forge, church, common, wood and stream are their objects, work at home is the house.

Every object carries provenance (simulated: the simulation decides its holder or state; world-generated: the
plan placed it) and a coverage note, as the atlas feed requires.
"""
from __future__ import annotations

import math
import zlib

from .personality import stable_rng

FIELDS = ("west", "north", "east")
SIDE = 30.0                     # metres from the street's middle line to a house front
TOFT_W = 36.0                   # frontage of one toft along the street
SITES = {"mill": "bld:mill", "mill_works": "bld:mill", "smithy": "bld:smithy", "church": "bld:church",
         "common": "common", "woodland": "wood", "river": "stream"}     # work.Work place keys -> objects


def _obj(oid, kind, pos, provenance="world-generated", note="", **k) -> dict:
    o = {"id": oid, "kind": kind, "pos": [round(pos[0], 1), round(pos[1], 1)], "provenance": provenance}
    if note:
        o["coverage_note"] = note
    o.update(k)
    return o


class Places:
    def __init__(self, v):
        self.v = v
        self.rng = stable_rng(v.pack["pack"]["id"], v.seed, "places")   # its own source: never the people's rolls
        self.objects: dict[str, dict] = {}
        self.house_of: dict[str, str] = {}          # household -> its house object
        self.log: list[dict] = []                   # changes of holder or state: unit, object, what, from, to, record
        self.n_strip = 0
        self.n_toft = 0
        self._land_rec: dict = {}                   # household -> record of its latest change of land
        self._seen_log = 0
        self._gone: dict = {}                       # mill|smithy -> a record to cite when its worker is gone
        self._last: dict = {}                       # mill|smithy -> the last person seen working it
        self._plan()

    # ---- the plan, made once

    def add(self, o: dict) -> dict:
        assert o["id"] not in self.objects, o["id"]
        self.objects[o["id"]] = o
        return o

    def _plan(self):
        v, r = self.v, self.rng
        pop = v.pack.get("population", {})
        lh = v.state.get("lord_house")
        homes = sorted(h for h in v.houses if h != lh)
        r.shuffle(homes)
        n = max(len(homes), 2)
        length = TOFT_W * (n + 1) / 2 + 40
        self.length = length
        self.add(_obj("village", "place", (0, 0), "simulated", name=(v.pack["pack"].get("place") or {}).get("name", "the village"),
                      note="the households and people are simulated; the plan of the village is generated from its seed"))
        self.add(_obj("road:street", "road", (0, 0), points=[[-length / 2 - 80, 0], [length / 2 + 80, 0]], width=8))
        self.add(_obj("road:west", "road", (-length / 2 - 600, 0), points=[[-length / 2 - 80, 0], [-length / 2 - 1400, r.uniform(-120, 120)]],
                      width=5, leads_to="the next village west"))
        self.add(_obj("road:east", "road", (length / 2 + 600, 0), points=[[length / 2 + 80, 0], [length / 2 + 1400, r.uniform(-120, 120)]],
                      width=5, leads_to="the market town"))
        self.add(_obj("market", "market_town", (length / 2 + 1400, 0), "world-generated", users="the village's buying and selling",
                      note="the market town down the east road: where trips to market go (a day there and back); not simulated inside"))
        self.add(_obj("moot", "meeting_place", (-length / 2 - 1400, 0), "world-generated", users="the hundred court",
                      note="where the hundred court meets, down the west road; the court's hearings are simulated"))
        self.add(_obj("green", "green", (0, 0), size=[60, 40], users="the village",
                      note="open ground in the middle of the street"))
        # church and churchyard at the west end, the hall at the east
        self.add(_obj("bld:church", "church", (-length / 2 - 40, SIDE + 10), "simulated", size=[16, 8], holder="church",
                      note="the parish church: worship, alms and the priest are simulated; its shape is generated"))
        self.add(_obj("churchyard", "churchyard", (-length / 2 - 40, SIDE + 25), size=[50, 40], holder="church",
                      note="where the village's dead are buried"))
        if lh is not None:
            self._house(lh, (length / 2 + 60, 0), kind="hall")
        for i, hid in enumerate(homes):
            x = -length / 2 + 40 + TOFT_W * (i // 2) + (TOFT_W / 2 if i % 2 else 0)
            self._house(hid, (x, SIDE if i % 2 == 0 else -SIDE))
        # the stream to the south; the mill on it, the meadow along it, the common beyond
        sy = -r.uniform(260, 340)
        bend = r.uniform(20, 60)
        pts = [[x, round(sy + bend * math.sin(x / 400.0 + r.uniform(0, 0.1)), 1)] for x in range(-1600, 1601, 200)]
        self.stream_y = sy
        self.add(_obj("stream", "water", (0, sy), points=pts, width=6, users="the village (fishing, water, the mill)",
                      note="fish in it are a simulated stock; its course is generated"))
        if pop.get("has_mill", True):
            mx = r.uniform(-length / 3, length / 3)
            self.add(_obj("bld:mill", "mill", (mx, sy + 12), "simulated", size=[12, 8], holder=lh, worked_by=None,
                          condition="working", note="the mill's work, its miller and its breakdowns are simulated"))
            self.add(_obj("lane:mill", "road", ((mx) / 2, sy / 2), points=[[mx * 0.3, 0], [mx, sy + 12]], width=4))
        self.add(_obj("meadow", "meadow", (r.uniform(-300, 300), sy + 60), "world-generated", size=[900, 80],
                      holder=lh, users="the village's hay", note="hay meadow by the stream (not yet simulated as its own crop)"))
        self.add(_obj("common", "common", (length / 2 + 400, sy + 90), "simulated", size=[500, 160],
                      users="every household with common rights", note="wild food is a simulated stock; its bounds are generated"))
        # the three open fields, in furlongs, round the village
        self.furlongs: dict[str, list] = {f: [] for f in FIELDS}
        for f in FIELDS:
            for k in range(8):
                if f == "west":
                    c = (-length / 2 - 250 - 180 * (k // 2), 120 * (k % 2) - 40)
                elif f == "east":
                    c = (length / 2 + 250 + 180 * (k // 2), 120 * (k % 2) + 40)
                else:
                    c = (-200 + 200 * (k % 3), 180 + 160 * (k // 3))
                fid = f"furlong:{f}:{k + 1}"
                self.add(_obj(fid, "furlong", c, field=f"{f} field", size=[170, 150]))
                self.furlongs[f].append([fid, 0.0])
            self.add(_obj(f"lane:{f}field", "road", (0, 0), points=[[0, 0], list(self.objects[self.furlongs[f][0][0]]["pos"])],
                          width=3, leads_to=f"the {f} field"))
        top = max(o["pos"][1] for o in self.objects.values() if o["kind"] == "furlong")
        wy = top + r.uniform(500, 800)
        if pop.get("has_woodland", True):
            self.add(_obj("wood", "woodland", (r.uniform(-300, 300), wy), "simulated", size=[1600, 600], holder=lh,
                          users="the village's firewood (by custom); the lord's game",
                          note="wood and game are simulated stocks; poaching is the lord's to punish; its bounds are generated"))
            self.add(_obj("path:wood", "road", (0, wy / 2), points=[[0, 0], [0, wy - 300]], width=2, leads_to="the wood"))
        # strips: each holding lies a third in each field, in strips of an acre or two; the demesne in wider ones
        holds = [(h, v.houses[h].hh.land_acres) for h in sorted(v.houses) if h != lh and v.houses[h].hh.land_acres > 0]
        items = {f: [] for f in FIELDS}
        for h, acres in holds:
            for f in FIELDS:
                left = acres / 3
                while left > 0.05:
                    a = min(left, r.choice([1.0, 1.0, 1.5, 2.0]))
                    items[f].append((h, round(a, 2)))
                    left -= a
        for f in FIELDS:
            left = v.settlement.demesne_acres / 3
            while left > 0.05:
                a = min(left, 3.0)
                items[f].append(("demesne", round(a, 2)))
                left -= a
            r.shuffle(items[f])
            for h, a in items[f]:
                self._strip(f, h, a)

    def _house(self, hid, pos, kind="house"):
        self.n_toft += 1
        bid, tid = (f"bld:{hid}", f"toft:{hid}")
        k = 1
        while bid in self.objects or tid in self.objects:   # its first house passed to others while it stood empty
            k += 1
            bid, tid = f"bld:{hid}:{k}", f"toft:{hid}:{k}"
        self.add(_obj(bid, kind, pos, "simulated", size=[18, 9] if kind == "hall" else [11, 6], household=hid, toft=tid,
                      condition="sound", note="who lives here and whether it is failing are simulated; its place is generated"))
        self.add(_obj(tid, "toft", (pos[0], pos[1] + (12 if pos[1] >= 0 else -12)), "simulated", size=[TOFT_W - 4, 30],
                      household=hid, house=bid, note="the yard and garden behind the house"))
        self.house_of[hid] = bid
        return bid

    def _strip(self, field, holder, acres, assart=False):
        fur = min(self.furlongs[field], key=lambda x: (x[1], x[0]))     # the least full furlong of the field
        self.n_strip += 1
        sid = f"strip:{self.n_strip:04d}"
        c = self.objects[fur[0]]["pos"]
        k = int(fur[1] / 1.5)
        pos = (c[0] - 75 + 12 * (k % 12), c[1] - 60 + 40 * (k // 12))
        fur[1] += acres
        self.add(_obj(sid, "strip", pos, "simulated", field=f"{field} field", furlong=fur[0], acres=acres,
                      holder=holder, assart=assart or None,
                      note="the acres, who holds them and the work on them are simulated; the strip's place is generated"))
        return sid

    # ---- following the simulation

    def strips(self, holder: str) -> list[str]:
        return sorted(o["id"] for o in self.objects.values() if o["kind"] == "strip" and o["holder"] == holder)

    def _held(self, holder: str) -> float:
        return sum(self.objects[s]["acres"] for s in self.strips(holder))

    def _set(self, oid, key, val, u, rid=None):
        o = self.objects[oid]
        if o.get(key) != val:
            self.log.append({"unit": u, "object": oid, "what": key, "from": o.get(key), "to": val, "record": rid})
            o[key] = val

    def _split(self, sid: str, part: float, u: int, rid=None) -> str:
        """Divide a strip: `part` acres become a strip of their own beside it (returned); the rest keeps the id."""
        o = self.objects[sid]
        self.n_strip += 1
        nid = f"strip:{self.n_strip:04d}"
        self.log.append({"unit": u, "object": sid, "what": "acres", "from": o["acres"],
                         "to": round(o["acres"] - part, 2), "record": rid})
        o["acres"] = round(o["acres"] - part, 2)
        self.add(dict(o, id=nid, acres=part, pos=[o["pos"][0] + 6, o["pos"][1]], divided_from=sid))
        self.log.append({"unit": u, "object": nid, "what": "divided", "from": sid, "to": o["holder"], "record": rid})
        return nid

    def cite(self, hid: str, u: int, rid: str) -> None:
        """Give this month's uncited changes to a household's house and toft the record that explains them."""
        bid = self.house_of.get(hid)
        for e in self.log:
            if e["unit"] == u and e["record"] is None and bid and e["object"] in (bid, self.objects[bid].get("toft")):
                e["record"] = rid

    def house_for(self, hid: str, u: int, rid: str | None = None) -> str:
        """A new household's house: an empty one in the village if there is one, else a new toft at the street's end."""
        v = self.v
        if hid in self.house_of:
            return self.house_of[hid]
        empty = sorted(o["id"] for o in self.objects.values() if o["kind"] == "house"
                       and (o["household"] not in v.houses or not v.members(o["household"])))
        if empty:
            bid = empty[0]
            old = self.objects[bid]["household"]
            self.house_of.pop(old, None)
            self._set(bid, "household", hid, u, rid)
            self._set(self.objects[bid]["toft"], "household", hid, u, rid)
            self.house_of[hid] = bid
            return bid
        i = self.n_toft
        x = self.length / 2 + 20 + TOFT_W * (i // 2)
        bid = self._house(hid, (x if i % 2 else -x, SIDE if i % 2 == 0 else -SIDE))
        self.log.append({"unit": u, "object": bid, "what": "built", "from": None, "to": hid, "record": rid})
        return bid

    def month(self, u: int):
        """Bring holders and conditions in line with the simulation: strips follow each household's acres (and the
        demesne's), the mill and forge their workers, houses their condition."""
        v = self.v
        lh = v.state.get("lord_house")
        for hid in sorted(v.houses):
            if hid not in self.house_of and v.members(hid):
                self.house_for(hid, u, v.houses[hid]["cause"].get("land"))
        want = {h: v.houses[h].hh.land_acres for h in sorted(v.houses) if h != lh}
        # the record behind each household's latest change of land, from the shared economy's log
        for e in v.econ.log[self._seen_log:]:
            if e.get("kind") == "seize_land" or (e.get("kind") == "village" and e.get("what") == "land"):
                for h in (e.get("household"), e.get("to")):
                    if h and e.get("record"):
                        self._land_rec[h] = e["record"]
        self._seen_log = len(v.econ.log)
        # give back: acres beyond what a household now holds go to the demesne (its newest strips first; a strip is
        # divided when only part of it goes)
        for h in sorted({o["holder"] for o in self.objects.values() if o["kind"] == "strip"} - {"demesne"}):
            rid = self._land_rec.get(h)
            for s in sorted(self.strips(h), reverse=True):
                over = self._held(h) - want.get(h, 0.0)
                if over < 0.1:
                    break
                if self.objects[s]["acres"] > over + 0.1:
                    s = self._split(s, round(over, 2), u, rid)
                self._set(s, "holder", "demesne", u, rid)
        # take up: a household short of its acres takes demesne strips, a field at a time, dividing one if need be;
        # new ground is broken (assarted) only when the demesne has none left in that field
        for h, acres in want.items():
            rid = self._land_rec.get(h)
            k = 0
            while acres - self._held(h) > 0.1 and k < 300:
                short = acres - self._held(h)
                f = FIELDS[k % 3]
                k += 1
                pool = [s for s in self.strips("demesne") if self.objects[s]["field"] == f"{f} field"]
                if pool:
                    s = pool[0]
                    if self.objects[s]["acres"] > min(short, 1.5) + 0.1:
                        s = self._split(s, round(min(short, 1.5), 2), u, rid)
                elif not self.strips("demesne"):
                    s = self._strip(f, "demesne", round(min(1.5, short), 2), assart=True)
                    self.log.append({"unit": u, "object": s, "what": "assarted", "from": None, "to": "demesne", "record": rid})
                else:
                    continue
                self._set(s, "holder", h, u, rid)
        if "bld:mill" in self.objects:
            miller = next((p for p in sorted(v.living(u), key=lambda q: q.id) if p.occupation == "miller"
                           and p.present(u) and not p.away), None)
            self._set("bld:mill", "worked_by", miller.household if miller else None, u,
                      self._why(miller, "milling") if miller else self._gone_why("mill"))
            broke = v.cons.current("mill_broken", "mill") if v.cons.has("mill_broken", "mill") else None
            self._set("bld:mill", "condition", "broken" if broke else "working", u,
                      broke.record if broke else self.objects["bld:mill"].get("_broke"))
            self.objects["bld:mill"]["_broke"] = broke.record if broke else None
        smith = next((p for p in sorted(v.living(u), key=lambda q: q.id) if p.occupation == "smith"
                      and p.present(u) and not p.away), None)
        if smith is not None and "bld:smithy" not in self.objects:
            hpos = self.objects[self.house_for(smith.household, u)]["pos"]
            self.add(_obj("bld:smithy", "smithy", (hpos[0] + 10, hpos[1]), "simulated", size=[8, 6],
                          worked_by=smith.household, condition="working",
                          note="the forge's work, iron and charcoal are simulated; its place is generated"))
            self.log.append({"unit": u, "object": "bld:smithy", "what": "built", "from": None, "to": smith.household,
                             "record": self._why(smith, "smithing")})
        if "bld:smithy" in self.objects:
            why = self._why(smith, "smithing") if smith else self._gone_why("smithy")
            self._set("bld:smithy", "worked_by", smith.household if smith else None, u, why)
            self._set("bld:smithy", "condition", "working" if smith else "cold", u, why)
        for hid, bid in sorted(self.house_of.items()):
            if bid in self.objects and self.objects[bid]["kind"] == "house":
                fail = v.cons.current("house_failing", hid) if v.cons.has("house_failing", hid) else None
                self._set(bid, "condition", "failing" if fail else "sound", u,
                          fail.record if fail else self.objects[bid].get("_fail"))
                self.objects[bid]["_fail"] = fail.record if fail else None

    def _gone_why(self, place: str):
        """Why the mill or forge has no one at it: the last worker's death, leaving or being away, as recorded."""
        p = self.v.people.get(self._last.get(place) or "")
        if p is not None:
            rid = p.flags.get("died#rec") or p.flags.get("left_record") or p.flags.get("away#rec") \
                or p.flags.get("levy#rec")
            if rid and rid != "start":
                return rid
        return self._gone.get(place)

    def _why(self, p, tech: str):
        """The record behind someone working the mill or forge: their taking up the trade, else how they came."""
        if p is None:
            return None
        self._last["smithy" if tech == "smithing" else "mill"] = p.id
        rid = p.flags.get(f"took_up:{tech}#rec") or (p.techniques.get(tech) or {}).get("record") or p.flags.get("arrived#rec")
        if rid and rid != "start":
            self._gone["smithy" if tech == "smithing" else "mill"] = p.flags.get("left_record") or p.flags.get("died#rec") or rid
        return rid if rid and rid != "start" else None

    # ---- where a week's work is

    def at(self, key: str, p, u: int, wk: int) -> str:
        """The object a weekly place names (work.Work._place keys)."""
        kind, _, owner = key.partition(":")
        if kind == "holding":
            ss = self.strips(owner)
            return ss[(u * 4 + wk + zlib.crc32(p.id.encode())) % len(ss)] if ss else f"toft:{owner}"
        if kind == "house":
            return self.house_of.get(owner, "village")
        if kind == "demesne":
            ss = self.strips("demesne")
            lh = self.v.state.get("lord_house")
            return ss[(u * 4 + wk + zlib.crc32(p.id.encode())) % len(ss)] if ss else self.house_of.get(lh, "village")
        oid = SITES.get(kind, "village")
        return oid if oid in self.objects else "village"

    # ---- getting about: which road each object is reached from, and how far

    def connector(self, oid: str) -> str:
        o = self.objects[oid]
        k = o["kind"]
        if k in ("strip", "furlong"):
            return f"lane:{o['field'].split()[0]}field"
        if oid in ("bld:mill", "stream", "meadow") and "lane:mill" in self.objects:
            return "lane:mill"
        if oid in ("common", "market"):
            return "road:east"
        if oid == "moot":
            return "road:west"
        if oid == "wood" and "path:wood" in self.objects:
            return "path:wood"
        if k == "road":
            return oid
        return "road:street"

    def _entry(self, road: str, pos) -> list:
        pts = self.objects[road].get("points") or [self.objects[road]["pos"]]
        return min(pts, key=lambda q: math.hypot(q[0] - pos[0], q[1] - pos[1]))

    def route(self, a: str, b: str) -> tuple[list, float]:
        """The way from a to b along the village's roads: the objects passed, and the distance in metres."""
        if a == b:
            return [a], 0.0
        pa, pb = self.objects[a]["pos"], self.objects[b]["pos"]
        ca, cb = self.connector(a), self.connector(b)
        ea, eb = self._entry(ca, pa), self._entry(cb, pb)
        if ca == cb:
            path = [a, ca, b]
            d = math.hypot(pa[0] - ea[0], pa[1] - ea[1]) + math.hypot(ea[0] - eb[0], ea[1] - eb[1]) + \
                math.hypot(eb[0] - pb[0], eb[1] - pb[1])
        else:
            sa = self._entry("road:street", ea) if ca != "road:street" else ea
            sb = self._entry("road:street", eb) if cb != "road:street" else eb
            path = [a] + [x for x in (ca, "road:street", cb) if x] + [b]
            path = [x for i, x in enumerate(path) if i == 0 or x != path[i - 1]]
            d = sum(math.hypot(p[0] - q[0], p[1] - q[1]) for p, q in zip([pa, ea, sa, sb, eb], [ea, sa, sb, eb, pb]))
        return path, round(d, 1)

    def export(self) -> dict:
        return {"objects": [{k: x for k, x in self.objects[o].items() if not k.startswith("_")} for o in sorted(self.objects)],
                "log": list(self.log)}
