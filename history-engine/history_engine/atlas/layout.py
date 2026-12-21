"""Seeded layout for a realm region: where things are, generated once and kept as world data.

`generate(realm, seed)` reads only what the realm holds at its founding (settlements, routes and their
wildness, households, land parcels) and returns positions for them, plus the geography around them (terrain,
river, woodland, crossings). The renderer draws this; it never places anything itself.

Two labels on every object (see the spec "Regional visual prototype"):
- provenance: who says the thing exists (simulated, world-generated, real-world evidence, renderer-only);
  `placed_by` says who chose its position.
- coverage: how much of its meaning the simulation models (fully causal, partially causal, visual-only,
  not yet implemented), with `coverage_note` saying what is and isn't modelled.
"""
from __future__ import annotations

import base64
import math
import random


PROVENANCE = ("simulated", "world-generated", "real-world evidence", "renderer-only")
COVERAGE = ("fully causal", "partially causal", "visual-only", "not yet implemented")

W, H, CELL = 6000.0, 4500.0, 25.0          # metres; terrain cells are CELL x CELL
NX, NY = int(W / CELL), int(H / CELL)
ACRE = 4046.86
SCHEMA = "atlas-world/1"

# ground codes in the terrain grid
GROUND = {"g": "grass and waste", "f": "woodland", "a": "arable", "w": "water", "s": "village ground", "m": "market place"}

FOOTPRINT = {"lordship": (18, 9), "virgate": (12, 6), "half_virgate": (10, 5), "cottage": (7, 5),
             "landless": (6, 4), "trade": (12, 7), "store": (14, 7)}


def _rng(seed, *key) -> random.Random:
    return random.Random(":".join(str(k) for k in (seed, "atlas") + key))


def _noise(seed, key, step: float) -> list:
    """Value noise on the terrain grid (rows of floats, 0..1), smooth over `step` cells."""
    r = _rng(seed, "noise", key)
    gx, gy = int(NX / step) + 2, int(NY / step) + 2
    lat = [[r.random() for _ in range(gx)] for _ in range(gy)]
    out = []
    for j in range(NY):
        ys = j / step
        y0 = int(ys)
        fy = ys - y0
        sy = fy * fy * (3 - 2 * fy)
        row = []
        for i in range(NX):
            xs = i / step
            x0 = int(xs)
            fx = xs - x0
            sx = fx * fx * (3 - 2 * fx)
            a, b, c, d = lat[y0][x0], lat[y0][x0 + 1], lat[y0 + 1][x0], lat[y0 + 1][x0 + 1]
            row.append(a + (b - a) * sx + (c - a) * sy + (a - b - c + d) * sx * sy)
        out.append(row)
    return out


def _grid(val):
    return [[val] * NX for _ in range(NY)]


def building_id(realm, hid: str) -> str:
    """The simulation's own building id when it keeps buildings (the living region), else `bld:<household>`."""
    liv = getattr(realm, "liv", None)
    if liv is not None and hid in liv.by_household:
        return liv.by_household[hid]
    return f"bld:{hid}"


def market_id(realm, sid: str) -> str:
    liv = getattr(realm, "liv", None)
    if liv is not None:
        for b in liv.buildings.values():
            if b["kind"] == "market_place" and b["settlement"] == sid:
                return b["id"]
    return f"atlas:market_place:{sid}"


def _obj(oid, kind, provenance, coverage, source, note="", **k) -> dict:
    assert provenance in PROVENANCE and coverage in COVERAGE, (provenance, coverage)
    o = {"id": oid, "kind": kind, "provenance": provenance, "coverage": coverage, "source": source}
    if note:
        o["coverage_note"] = note
    o.update(k)
    return o


def _cell(x, y):
    return int(min(NX - 1, max(0, x // CELL))), int(min(NY - 1, max(0, y // CELL)))


def _sample(points, step=20.0):
    out = [points[0]]
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        n = max(1, int(math.hypot(x1 - x0, y1 - y0) / step))
        out += [(x0 + (x1 - x0) * i / n, y0 + (y1 - y0) * i / n) for i in range(1, n + 1)]
    return out


def _seg_x(p, q, r, s):
    """Intersection point of segments p-q and r-s, or None."""
    d = (q[0] - p[0]) * (s[1] - r[1]) - (q[1] - p[1]) * (s[0] - r[0])
    if abs(d) < 1e-9:
        return None
    t = ((r[0] - p[0]) * (s[1] - r[1]) - (r[1] - p[1]) * (s[0] - r[0])) / d
    u = ((r[0] - p[0]) * (q[1] - p[1]) - (r[1] - p[1]) * (q[0] - p[0])) / d
    if 0 <= t <= 1 and 0 <= u <= 1:
        return (p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1]))
    return None


def _disc(mask, x, y, r, val):
    cx, cy = _cell(x, y)
    rc = int(r / CELL) + 1
    for j in range(max(0, cy - rc), min(NY, cy + rc + 1)):
        for i in range(max(0, cx - rc), min(NX, cx + rc + 1)):
            if math.hypot((i + 0.5) * CELL - x, (j + 0.5) * CELL - y) <= r:
                mask[j][i] = val


def _rect_corners(cx, cy, w, l, ang):
    """Rectangle w (across) x l (along `ang`) centred on cx, cy."""
    ux, uy = math.cos(ang), math.sin(ang)
    nx, ny = -uy, ux
    return [(round(cx + sx * ux * l / 2 + sy * nx * w / 2, 1), round(cy + sx * uy * l / 2 + sy * ny * w / 2, 1))
            for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]


def _fill_poly(mask, pts, val):
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    i0, j0 = _cell(min(xs), min(ys))
    i1, j1 = _cell(max(xs), max(ys))
    for j in range(j0, j1 + 1):
        for i in range(i0, i1 + 1):
            x, y = (i + 0.5) * CELL, (j + 0.5) * CELL
            inside = False
            for (ax, ay), (bx, by) in zip(pts, pts[1:] + pts[:1]):
                if (ay > y) != (by > y) and x < ax + (y - ay) * (bx - ax) / (by - ay):
                    inside = not inside
            if inside:
                mask[j][i] = val


def _rle(row) -> str:
    out, prev, n = [], None, 0
    for c in row:
        if c == prev:
            n += 1
        else:
            if prev is not None:
                out.append(f"{prev}{n}")
            prev, n = c, 1
    out.append(f"{prev}{n}")
    return "".join(out)


def _footprint(kind, acres):
    if kind == "freehold":
        return (12, 6) if acres >= 20 else (10, 5) if acres >= 12 else (8, 5)
    return FOOTPRINT.get(kind, (8, 5))


def founding(realm) -> dict:
    """What the realm holds at its founding that has a place on the map. Read-only."""
    world = realm.pack.get("world", {})
    places = [dict(id=v["id"], name=v.get("name", v["id"]), kind="village", manor=bool(v.get("manor")))
              for v in world.get("villages", [])]
    m = world.get("market")
    if m:
        places.append(dict(id=m["id"], name=m.get("name", m["id"]), kind="market", manor=False))
    routes = list(realm.security.routes.values()) if realm.security is not None else []
    exposure = dict(world.get("exposure", {}))
    households = []
    for s in realm.eco.settlements.values():
        for h in s.households:
            kind = realm.kinds.get(h.id, "")
            head = realm.heads.get(h.id)
            households.append(dict(id=h.id, settlement=h.id.split(":")[0], kind=kind, head=head,
                                   members=sorted(p.id for p in realm.members(h.id)) if kind != "store" else []))
    parcels = [dict(id=a.id, inventory=a.inventory, settlement=a.inventory.split(":")[0], owner=a.owner,
                    possessor=a.possessor, tenure=a.tenure, acres=a.acres, record=a.record)
               for a in realm.assets.values() if a.kind == "land"]
    return dict(places=places, routes=routes, exposure=exposure, households=households, parcels=parcels)


def generate(realm, seed: int | None = None) -> dict:
    """The world file's layout for `realm` (call before `realm.run()`, or on a fresh realm of the same seed).
    `seed` is the layout's own seed (default: the realm's). Ids never depend on it: a house is `bld:<household>`,
    a field is its land asset's id, a road its route id, so another layout seed moves things, never renames them."""
    seed = realm.seed if seed is None else seed
    f = founding(realm)
    objs: list[dict] = []
    r = _rng(seed, "places")

    # ---------------------------------------------------------------- terrain height
    n1, n2, n3 = _noise(seed, "h1", 40), _noise(seed, "h2", 12), _noise(seed, "h3", 4)
    height = [[0.6 * a + 0.3 * b + 0.1 * c for a, b, c in zip(r1, r2, r3)] for r1, r2, r3 in zip(n1, n2, n3)]

    # ---------------------------------------------------------------- places
    market = next((p for p in f["places"] if p["kind"] == "market"), None)
    centre = (W / 2 + r.uniform(-300, 300), H / 2 + r.uniform(-200, 200))
    pos = {}
    if market:
        pos[market["id"]] = centre
    routes = sorted(f["routes"], key=lambda x: x["id"])
    base = r.uniform(0, 2 * math.pi)
    for i, rt in enumerate(routes):
        v = rt["a"] if rt["b"] == (market or {}).get("id") else rt["b"]
        ang = base + i * 2 * math.pi / max(1, len(routes)) + r.uniform(-0.35, 0.35)
        dist = 1300 + 1300 * rt["wild"] + r.uniform(-150, 150)
        x = min(W - 700, max(700, centre[0] + math.cos(ang) * dist))
        y = min(H - 700, max(700, centre[1] + math.sin(ang) * dist))
        pos[v] = (x, y)
    for p in f["places"]:                                 # a place with no route: put it somewhere open
        if p["id"] not in pos:
            pos[p["id"]] = (r.uniform(400, W - 400), r.uniform(400, H - 400))

    # ---------------------------------------------------------------- river
    rr = _rng(seed, "river")
    river = None
    for _ in range(60):
        phi = rr.uniform(0, math.pi)
        off = rr.uniform(-1300, 1300)
        dx, dy = math.cos(phi), math.sin(phi)
        nx_, ny_ = -dy, dx
        p1, p2 = rr.uniform(0, 6.3), rr.uniform(0, 6.3)
        pts = []
        for k in range(-250, 251):
            t = k * 30.0
            lat = off + 140 * math.sin(t / 320 + p1) + 60 * math.sin(t / 97 + p2)
            x, y = centre[0] + dx * t + nx_ * lat, centre[1] + dy * t + ny_ * lat
            if -50 <= x <= W + 50 and -50 <= y <= H + 50:
                pts.append((round(x, 1), round(y, 1)))
        if len(pts) < 20:
            continue
        if all(min(math.hypot(px - x, py - y) for x, y in pts) > 240 for px, py in pos.values()):
            river = pts
            break

    # ---------------------------------------------------------------- roads
    roads = {}
    for rt in routes:
        a, b = pos[rt["a"]], pos[rt["b"]]
        rq = _rng(seed, "road", rt["id"])
        L = math.hypot(b[0] - a[0], b[1] - a[1])
        ux, uy = (b[0] - a[0]) / L, (b[1] - a[1]) / L
        amp = 40 + 160 * rt["wild"]
        q1, q2 = rq.uniform(0, 6.3), rq.uniform(0, 6.3)
        pts = []
        for k in range(0, 41):
            t = k / 40
            env = math.sin(math.pi * t)
            lat = amp * env * (math.sin(t * 5.0 + q1) * 0.7 + math.sin(t * 11.0 + q2) * 0.3)
            pts.append((round(a[0] + ux * L * t - uy * lat, 1), round(a[1] + uy * L * t + ux * lat, 1)))
        roads[rt["id"]] = pts

    # ---------------------------------------------------------------- settlements: crofts, buildings, fields
    protect = _grid(False)                               # no woodland here
    ground = _grid("g")
    by_settlement: dict[str, list] = {}
    for h in f["households"]:
        by_settlement.setdefault(h["settlement"], []).append(h)
    parcels_by = {}
    for pc in f["parcels"]:
        parcels_by.setdefault(pc["settlement"], []).append(pc)
    acres_of = {pc["inventory"]: pc["acres"] for pc in f["parcels"]}

    for place in f["places"]:
        sid = place["id"]
        cx, cy = pos[sid]
        rs = _rng(seed, "settlement", sid)
        mx, my = centre if sid != (market or {}).get("id") else (cx + 1, cy)
        to_m = math.atan2(my - cy, mx - cx)
        ux, uy = math.cos(to_m), math.sin(to_m)
        nx_, ny_ = -uy, ux
        hh = sorted(by_settlement.get(sid, []), key=lambda h: h["id"])
        if place["kind"] == "market":
            sq = _rect_corners(cx, cy, 50, 70, to_m)
            objs.append(_obj(market_id(realm, sid), "market_place", "simulated", "partially causal",
                             f"place {sid}", "trade, prices, trips to market and the court are simulated; stalls are not",
                             placed_by="layout", polygon=sq, place=sid))
            _fill_poly(ground, sq, "m")
        _disc(protect, cx, cy, 190, True)
        _disc(ground, cx, cy, 110, "s")
        objs.append(_obj(sid, "place", "simulated", "partially causal", f"pack world {sid}",
                         "households, raids by exposure and the road to market are simulated; the village plan is "
                         "generated", placed_by="layout", name=place["name"], place_kind=place["kind"],
                         manor=place["manor"], exposure=f["exposure"].get(sid), pos=[round(cx, 1), round(cy, 1)]))
        # crofts along a street that runs toward the market; the lord's hall and the store at the far end
        street = [h for h in hh if h["kind"] not in ("store", "lordship")]
        rs.shuffle(street)
        slots = []
        for k in range(len(street)):
            along = (k // 2) * 34 - 60 + rs.uniform(-4, 4)
            side = 1 if k % 2 == 0 else -1
            slots.append((cx + ux * along + nx_ * side * 26, cy + uy * along + ny_ * side * 26, side))
        for h, (x, y, side) in zip(street, slots):
            w_, l_ = _footprint(h["kind"], acres_of.get(h["id"], 0))
            ang = to_m + (math.pi / 2 if rs.random() < 0.7 else 0) + rs.uniform(-0.08, 0.08)
            objs.append(_obj(building_id(realm, h['id']), "house", "world-generated", "partially causal", f"household {h['id']}",
                             "the household is simulated (members, land, grain, fate); the house itself has no "
                             "simulated state: empty is derived from occupancy, damage and repair need records",
                             placed_by="layout", household=h["id"], household_kind=h["kind"], place=sid,
                             pos=[round(x, 1), round(y, 1)], size=[w_, l_], angle=round(ang, 3),
                             seed=rs.randrange(1 << 30)))
        back = (cx - ux * 95, cy - uy * 95)
        for h in [h for h in hh if h["kind"] == "lordship"]:
            w_, l_ = FOOTPRINT["lordship"]
            objs.append(_obj(building_id(realm, h['id']), "hall", "world-generated", "partially causal", f"household {h['id']}",
                             ("the lord's seat: fortification is simulated (his decision, tenants' labour, grain, a "
                              "completion record); a fortified hall holds only through the people in it. No garrison, "
                              "no castle" if getattr(realm, "liv", None) is not None else
                              "the lordship household and its rights are simulated; the hall is not a castle: "
                              "fortification and a garrison need simulated records"), placed_by="layout",
                             household=h["id"], household_kind=h["kind"], place=sid,
                             pos=[round(back[0], 1), round(back[1], 1)], size=[w_, l_], angle=round(to_m, 3),
                             seed=rs.randrange(1 << 30)))
        for h in [h for h in hh if h["kind"] == "store"]:
            sx, sy = cx + nx_ * 55 - ux * 40, cy + ny_ * 55 - uy * 40
            objs.append(_obj(f"bld:{h['id']}", "store", "world-generated", "visual-only", f"inventory {h['id']}",
                             "the settlement's store is simulated as an inventory; this barn is only where it is drawn",
                             placed_by="layout", household=h["id"], place=sid,
                             pos=[round(sx, 1), round(sy, 1)], size=list(FOOTPRINT["store"]), angle=round(to_m, 3),
                             seed=rs.randrange(1 << 30)))
        # fields: parcels packed in rows behind the village, facing away from the market
        def room(a):                                  # open ground for a field block in direction a
            bx, by = cx + math.cos(a) * 550, cy + math.sin(a) * 550
            edge = min(bx, W - bx, by, H - by)
            near = min([math.hypot(bx - x, by - y) for k, (x, y) in pos.items() if k != sid] or [9e9])
            wet = sum(1 for x, y in (river or [])[::4] if math.hypot(bx - x, by - y) < 520)
            return min(edge, near - 300) - 250 * max(0.0, math.cos(a - to_m)) - 120 * wet + rs.uniform(0, 30)
        fang = max((k * math.pi / 8 for k in range(16)), key=room) + rs.uniform(-0.15, 0.15)
        fu, fv = math.cos(fang), math.sin(fang)
        fn, fm = -fv, fu
        row_d, row_w, used, rowmax = 170.0, 0.0, 0.0, 0.0
        for pc in sorted(parcels_by.get(sid, []), key=lambda p: (-p["acres"], p["id"])):
            area = pc["acres"] * ACRE
            pw = max(60.0, math.sqrt(area) * 0.55)
            pl = area / pw
            if used + pw > 760:
                row_d += rowmax + 14
                used, rowmax = 0.0, 0.0
            off = used + pw / 2 - 380
            used += pw + 10
            rowmax = max(rowmax, pl)
            pcx, pcy = cx + fu * (row_d + pl / 2) + fn * off, cy + fv * (row_d + pl / 2) + fm * off
            poly = _rect_corners(pcx, pcy, pw, pl, fang)
            _fill_poly(ground, poly, "a")
            _fill_poly(protect, poly, True)
            objs.append(_obj(pc["id"], "parcel", "simulated", "partially causal", pc["record"],
                             "acres, owner, possessor and harvest are simulated; the shape and position are generated "
                             "and the crop rows inside are renderer-only", placed_by="layout", place=sid,
                             acres=pc["acres"], owner=pc["owner"], possessor=pc["possessor"], tenure=pc["tenure"],
                             polygon=poly))

    # ---------------------------------------------------------------- river, woodland, crossings
    if river:
        for x, y in _sample(river, 10):
            _disc(ground, x, y, 14, "w")
            _disc(protect, x, y, 20, True)
        objs.append(_obj("atlas:river:1", "river", "world-generated", "not yet implemented", "layout rule: river",
                         "the river exists with a route and width; flooding, fishing, milling and crossing effects are "
                         "not simulated; ripples are renderer-only", placed_by="layout", points=river, width=14))
    w1, w2 = _noise(seed, "wood", 20), _noise(seed, "wood2", 6)
    wv = [[0.8 * a + 0.2 * b for a, b in zip(r1, r2)] for r1, r2 in zip(w1, w2)]
    thr = sorted(v for row in wv for v in row)[int(0.76 * NX * NY)]
    wood = [[v > thr and not pr for v, pr in zip(row, prow)] for row, prow in zip(wv, protect)]

    def unprotect():
        for j in range(NY):
            for i in range(NX):
                if protect[j][i]:
                    wood[j][i] = False
    road_share = {}
    for rt in routes:
        pts = _sample(roads[rt["id"]], 20)
        a, b = pos[rt["a"]], pos[rt["b"]]
        mid = [p for p in pts if min(math.hypot(p[0] - a[0], p[1] - a[1]), math.hypot(p[0] - b[0], p[1] - b[1])) > 230]
        rw = _rng(seed, "roadwood", rt["id"])
        target = rt["wild"]

        def share():
            return sum(wood[_cell(*p)[1]][_cell(*p)[0]] for p in mid) / max(1, len(mid))
        for _ in range(300):
            s = share()
            if s < target - 0.05 and mid:
                x, y = rw.choice([p for p in mid if not wood[_cell(*p)[1]][_cell(*p)[0]]] or mid)
                _disc(wood, x, y, rw.uniform(80, 170), True)
                unprotect()
            elif s > target + 0.05 and mid:
                x, y = rw.choice([p for p in mid if wood[_cell(*p)[1]][_cell(*p)[0]]])
                _disc(wood, x, y, rw.uniform(40, 90), False)
            else:
                break
        road_share[rt["id"]] = round(float(share()), 3)
    for j in range(NY):
        for i in range(NX):
            if wood[j][i] and ground[j][i] == "g":
                ground[j][i] = "f"
    if river:
        for x, y in _sample(river, 10):
            _disc(ground, x, y, 14, "w")
    for rt in routes:
        rid = rt["id"]
        cross = []
        if river:
            for p, q in zip(roads[rid], roads[rid][1:]):
                for s_, t_ in zip(river, river[1:]):
                    x = _seg_x(p, q, s_, t_)
                    if x:
                        cross.append(x)
        for k, (x, y) in enumerate(cross):
            objs.append(_obj(f"atlas:crossing:{rid}:{k + 1}", "ford", "world-generated", "not yet implemented",
                             "layout rule: road meets river", "crossing a river has no simulated effect yet",
                             placed_by="layout", road=rid, pos=[round(x, 1), round(y, 1)]))
        objs.append(_obj(rid, "road", "simulated", "partially causal", f"route {rid}",
                         "the road and its wildness are simulated (robbery chance, fear, market trips); the path is "
                         "generated, and woodland along it was grown to match the wildness", placed_by="layout",
                         a=rt["a"], b=rt["b"], wild=rt["wild"], wood_share=road_share[rid], points=roads[rid]))

    # ---------------------------------------------------------------- a site reserved for a seat (not a castle)
    for place in f["places"]:
        if not place["manor"]:
            continue
        cx, cy = pos[place["id"]]
        best = None
        for j in range(NY):
            for i in range(NX):
                x, y = (i + 0.5) * CELL, (j + 0.5) * CELL
                d = math.hypot(x - cx, y - cy)
                if 280 < d < 650 and ground[j][i] in ("g", "f") and not protect[j][i]:
                    if best is None or height[j][i] > best[0]:
                        best = (float(height[j][i]), x, y)
        if best and getattr(realm, "liv", None) is None:   # the living region fortifies the hall itself
            objs.append(_obj(f"atlas:seat_site:{place['id']}", "seat_site", "world-generated", "not yet implemented",
                             "layout rule: highest open ground near a manor",
                             "a site reserved for a future seat; nothing is built here. Fortification needs a "
                             "decision, resources, construction and a record; a garrison needs people put there",
                             placed_by="layout", place=place["id"], pos=[round(best[1], 1), round(best[2], 1)]))

    hq = bytes(min(255, max(0, int(v * 255))) for row in height for v in row)
    return {
        "schema": SCHEMA,
        "seed": seed,
        "realm_seed": realm.seed,
        "pack": realm.pack.get("pack", {}).get("id"),
        "size": [W, H],
        "labels": {"provenance": list(PROVENANCE), "coverage": list(COVERAGE)},
        "terrain": _obj("atlas:terrain", "terrain", "world-generated", "visual-only", "layout rule: terrain",
                        "ground types and height are drawn, not simulated (woodland is not a resource here)",
                        cell=CELL, nx=NX, ny=NY, legend=GROUND, ground=[_rle(row) for row in ground],
                        height_u8=base64.b64encode(hq).decode()),
        "objects": objs,
    }
