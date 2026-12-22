"""One village for the living atlas: the village simulation's generated village, laid out and exported in the
atlas format (world.json, months.json, weeks.json), so the Godot client can draw it.

What comes from the simulation: every household (class, land, animals, members), every person (name, sex, birth,
household, death, leaving), every record, and each adult's place and work for every week (the weekly work loop's
own choice: holding, demesne, mill, woodland, common, river, home).

What the layout generates (world-generated, seeded, persistent ids): the ground and its height, the stream, the
green and lanes, where each house stands, the open fields and their strips, the woods. The simulation has no map,
so none of these positions is simulated; every object says so in its provenance and coverage.

    python -m history_engine.atlas village --seed 1 --year 1075 --out atlas_client/data
"""
from __future__ import annotations

import base64
import json
import math
import os
import random
import zlib
from collections import defaultdict

SCHEMA = "atlas-village/1"
W, H, CELL = 3200.0, 2600.0, 12.5
NX, NY = int(W / CELL), int(H / CELL)
ACRE = 4046.9                      # m2
STRIP_DEPTH = 200.0                # a furlong's length: strips run 200 m
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

# household class -> the house the renderer draws (household_kind in the atlas client)
KIND = {"lord": "lordship", "villein": "virgate", "free": "freehold", "bordar": "half_virgate",
        "cottar": "cottage", "slave": "landless"}
TOFT = {"lord": 0, "villein": 30.0, "free": 30.0, "bordar": 24.0, "cottar": 18.0, "slave": 14.0}

PLACE_NOTE = {
    "holding": "working their own strips (the week's work, simulated); which strip and where in it is the renderer's",
    "demesne": "working the lord's demesne (simulated); where on the demesne is the renderer's",
    "mill": "at the mill (simulated)",
    "mill_works": "repairing the mill (simulated)",
    "woodland": "in the woods: fuel, foraging or hunting (simulated); where in the woods is the renderer's",
    "common": "on the common with the animals (simulated); where on it is the renderer's",
    "river": "at the stream fishing (simulated); where along it is the renderer's",
}


def unit_of(when: str) -> int:
    m, y = when.split()
    return int(y) * 12 + MONTHS.index(m)


def _smooth_noise(rng: random.Random, n: int = 6):
    """A few random low-frequency waves: smooth rolling ground."""
    waves = [(rng.uniform(0.6, 2.4) / W, rng.uniform(0.6, 2.4) / H, rng.uniform(0, 6.3), rng.uniform(0.4, 1.0))
             for _ in range(n)]
    return lambda x, y: sum(a * math.sin(2 * math.pi * (fx * x + fy * y) + ph) for fx, fy, ph, a in
                            [(w[0], w[1], w[2], w[3]) for w in waves]) / n


class Layout:
    def __init__(self, seed: int):
        self.rng = random.Random(f"village-layout-{seed}")
        r = self.rng
        self.noise = _smooth_noise(r)
        self.wood_noise = _smooth_noise(r, 8)
        a, f, ph = r.uniform(60, 120), r.uniform(1.2, 2.0), r.uniform(0, 6.3)
        self.stream_y0 = H * r.uniform(0.28, 0.33)
        self.stream = lambda x: self.stream_y0 + a * math.sin(2 * math.pi * f * x / W + ph)
        self.objects: list = []
        self.ground = [["g"] * NX for _ in range(NY)]

    # ---- ground
    def height(self, x, y) -> float:
        d = abs(y - self.stream(x))
        valley = 1.0 - math.exp(-(d / 260.0) ** 2)         # the stream cuts a shallow valley
        return 0.55 * valley + 0.35 * (self.noise(x, y) + 1) / 2 + 0.10 * y / H

    def paint_disc(self, cx, cy, r, code):
        for j in range(max(0, int((cy - r) / CELL)), min(NY, int((cy + r) / CELL) + 1)):
            for i in range(max(0, int((cx - r) / CELL)), min(NX, int((cx + r) / CELL) + 1)):
                if math.hypot((i + 0.5) * CELL - cx, (j + 0.5) * CELL - cy) <= r:
                    self.ground[j][i] = code

    def paint_poly(self, poly, code):
        xs, ys = [p[0] for p in poly], [p[1] for p in poly]
        for j in range(max(0, int(min(ys) / CELL)), min(NY, int(max(ys) / CELL) + 1)):
            for i in range(max(0, int(min(xs) / CELL)), min(NX, int(max(xs) / CELL) + 1)):
                if _inside(((i + 0.5) * CELL, (j + 0.5) * CELL), poly):
                    self.ground[j][i] = code

    def obj(self, **o) -> dict:
        self.objects.append(o)
        return o


def _inside(p, poly) -> bool:
    x, y = p
    c = False
    for i in range(len(poly)):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % len(poly)]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1 + 1e-9) + x1:
            c = not c
    return c


def _rle(row) -> str:
    out, prev, n = [], row[0], 0
    for c in row:
        if c == prev:
            n += 1
        else:
            out.append(f"{prev}{n}")
            prev, n = c, 1
    out.append(f"{prev}{n}")
    return "".join(out)


def _rect(cx, cy, w, d, ang):
    """Corners of a w x d rectangle centred at (cx, cy), w along angle ang."""
    ux, uy = math.cos(ang), math.sin(ang)
    vx, vy = -uy, ux
    return [[round(cx + sx * ux * w / 2 + sy * vx * d / 2, 1), round(cy + sx * uy * w / 2 + sy * vy * d / 2, 1)]
            for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]


def _street(L: Layout, cx, cy, length):
    """A gently winding street through the village, roughly along the contour above the stream."""
    r = L.rng
    a0 = r.uniform(-0.25, 0.25)
    bend, ph = r.uniform(18, 40), r.uniform(0, 6.3)
    pts = []
    n = 24
    for k in range(n + 1):
        s = (k / n - 0.5) * length
        x = cx + s * math.cos(a0)
        y = cy + s * math.sin(a0) + bend * math.sin(2 * math.pi * k / n + ph)
        pts.append((x, y))
    return pts


def _along(pts, d):
    """Point and unit direction at distance d along a polyline."""
    for k in range(len(pts) - 1):
        (x1, y1), (x2, y2) = pts[k], pts[k + 1]
        seg = math.hypot(x2 - x1, y2 - y1)
        if d <= seg or k == len(pts) - 2:
            t = min(1.0, d / seg)
            return (x1 + (x2 - x1) * t, y1 + (y2 - y1) * t), ((x2 - x1) / seg, (y2 - y1) / seg)
        d -= seg
    return pts[-1], (1.0, 0.0)


def _plen(pts):
    return sum(math.hypot(pts[k + 1][0] - pts[k][0], pts[k + 1][1] - pts[k][1]) for k in range(len(pts) - 1))


def layout(exp: dict, seed: int) -> tuple[Layout, dict]:
    """Place the exported village: a street village with a green and church, the lord's hall at one end, tofts
    and crofts on both sides, three open fields of strips round it, meadow and common down to the stream.
    Returns the layout and where each weekly place stands (place -> object id)."""
    L = Layout(seed)
    r = L.rng
    houses = exp["months"][0]["houses"]
    cx = W * r.uniform(0.46, 0.54)
    cy = L.stream(cx) + r.uniform(240, 290)
    L.obj(id="village", kind="place", name=exp["meta"]["settlement_name"], place_kind="village",
          pos=[round(cx, 1), round(cy, 1)], provenance="simulated", coverage="partially causal",
          source="village simulation " + exp["meta"]["village"],
          coverage_note="the households, people and their weekly work are simulated; the plan of the village is generated",
          placed_by="layout")
    order = sorted(houses.values(), key=lambda h: h["id"])
    lord = next((h for h in order if h["class"] == "lord"), None)
    rest = [h for h in order if h["class"] != "lord"]
    r.shuffle(rest)
    # neighbours tend to be of a kind: villeins and free men on the big tofts near the green, cottars toward the ends
    rest.sort(key=lambda h: ({"free": 0, "villein": 0, "bordar": 1, "cottar": 2, "slave": 2}[h["class"]], r.random()))
    need = sum(TOFT[h["class"]] + 4 for h in rest) / 2 + 140          # two sides, plus the green
    street = _street(L, cx, cy, need + 60)
    slen = _plen(street)
    L.obj(id="road:street", kind="road", points=[[round(x, 1), round(y, 1)] for x, y in street], wild=0.0,
          provenance="world-generated", coverage="visual-only",
          coverage_note="the village street: generated; nobody's way along it is simulated", placed_by="layout")
    # the road runs on out of the village both ways
    for end, sgn in ((street[0], -1), (street[-1], 1)):
        (x0, y0) = end
        pts = [[round(x0, 1), round(y0, 1)]]
        x, y = x0, y0
        ang = math.atan2(street[-1][1] - street[0][1], street[-1][0] - street[0][0]) + (0 if sgn > 0 else math.pi)
        for k in range(14):
            ang += r.uniform(-0.18, 0.18)
            x, y = x + 90 * math.cos(ang), y + 90 * math.sin(ang)
            pts.append([round(x, 1), round(y, 1)])
        L.obj(id=f"road:{'east' if sgn > 0 else 'west'}", kind="road", points=pts, wild=0.5,
              provenance="world-generated", coverage="visual-only",
              coverage_note="the road out of the village: generated; journeys along it are not simulated here",
              placed_by="layout")
    # the green in the middle of the street, north side, with the church on it
    (gx, gy), (dx, dy) = _along(street, slen / 2)
    nx_, ny_ = -dy, dx                                       # the street's left-hand side (north when it runs east)
    if ny_ < 0:
        nx_, ny_ = -nx_, -ny_
    green_c = (gx + nx_ * 45, gy + ny_ * 45)
    green = [[round(green_c[0] + 52 * math.cos(t) * dx + 34 * math.sin(t) * nx_, 1),
              round(green_c[1] + 52 * math.cos(t) * dy + 34 * math.sin(t) * ny_, 1)]
             for t in [2 * math.pi * k / 20 for k in range(20)]]
    L.obj(id="green", kind="green", polygon=green, provenance="world-generated", coverage="visual-only",
          coverage_note="the village green: generated open ground", placed_by="layout")
    ch = (green_c[0] - nx_ * 10, green_c[1] - ny_ * 10)
    L.obj(id="bld:church", kind="church", place="village", pos=[round(ch[0], 1), round(ch[1], 1)], size=[16, 8],
          angle=round(-math.atan2(dy, dx), 3), seed=r.randrange(1 << 30), provenance="world-generated",
          coverage="partially causal", source="village church",
          coverage_note="going to church and the priest's work are simulated; the building's place and look are generated",
          placed_by="layout")
    L.paint_disc(ch[0], ch[1], 20, "s")
    gap = (slen / 2 - 70, slen / 2 + 70)                    # no tofts on the green's side of the street there
    # tofts both sides, set back by a varying amount, each a little askew
    side_d = {1: 30.0, -1: 30.0}
    place_of = {}
    for h in rest:
        side = 1 if side_d[1] <= side_d[-1] else -1
        d = side_d[side]
        w = TOFT[h["class"]] * r.uniform(0.9, 1.15)
        if side == 1 and gap[0] < d + w and d < gap[1]:
            d = gap[1]
        if d + w > slen - 20:
            side = -side
            d = side_d[side]
        (px, py), (tx, ty) = _along(street, d + w / 2)
        nx2, ny2 = -ty * side, tx * side
        if ny_ * ny2 + nx_ * nx2 < 0 and side == 1:
            nx2, ny2 = -nx2, -ny2
        back = r.uniform(14, 24)
        x, y = px + nx2 * back, py + ny2 * back
        face = math.atan2(-ny2, -nx2)                         # the house faces the street
        kind = "trade" if h["id"] in exp.get("_trade_households", ()) else KIND[h["class"]]
        L.obj(id=f"bld:{h['id']}", kind="house", household=h["id"], household_kind=kind, place="village",
              pos=[round(x, 1), round(y, 1)], size=[12 if kind in ("virgate", "freehold") else 9, 6],
              angle=round(-face + math.pi / 2 + r.uniform(-0.12, 0.12), 3), seed=r.randrange(1 << 30),
              provenance="world-generated", coverage="partially causal", source="household " + h["id"],
              coverage_note="the household is simulated (members, land, animals, food, debts); where its house stands and how it looks are generated",
              placed_by="layout")
        L.paint_disc(x, y, 10, "s")
        side_d[side] = d + w + r.uniform(2, 10) + (r.uniform(10, 30) if r.random() < 0.12 else 0)
    # the hall at the west end, set back in its own yard
    if lord:
        (ex, ey), (tx, ty) = _along(street, 8)
        hx, hy = ex - tx * 40 + nx_ * 30, ey - ty * 40 + ny_ * 30
        L.obj(id=f"bld:{lord['id']}", kind="hall", household=lord["id"], household_kind="lordship", place="village",
              pos=[round(hx, 1), round(hy, 1)], size=[18, 9], angle=round(-math.atan2(ty, tx), 3),
              seed=r.randrange(1 << 30), provenance="world-generated", coverage="partially causal",
              source="household " + lord["id"],
              coverage_note="the lord's household, its stores and its decisions are simulated; the hall's place and look are generated",
              placed_by="layout")
        L.paint_disc(hx, hy, 32, "s")
    # the mill on the stream below the green, a lane down to it
    mx = gx + r.uniform(-120, 120)
    my = L.stream(mx)
    L.obj(id="bld:mill", kind="mill", place="village", pos=[round(mx + 12, 1), round(my + 14, 1)], size=[12, 8],
          angle=0.0, seed=r.randrange(1 << 30), provenance="world-generated", coverage="partially causal",
          source="village mill",
          coverage_note="the mill's work, queue and breakdowns are simulated; its place and look are generated",
          placed_by="layout")
    L.obj(id="lane:mill", kind="road", wild=0.2,
          points=[[round(gx, 1), round(gy, 1)], [round((gx + mx) / 2 + 15, 1), round((gy + my) / 2, 1)],
                  [round(mx + 12, 1), round(my + 26, 1)]],
          provenance="world-generated", coverage="visual-only", coverage_note="lane to the mill: generated",
          placed_by="layout")
    place_of["mill"] = place_of["mill_works"] = "bld:mill"
    # the stream, its meadow and the common
    pts = [[round(x, 1), round(L.stream(x), 1)] for x in [k * W / 80 for k in range(81)]]
    L.obj(id="stream", kind="river", points=pts, width=6, provenance="world-generated", coverage="partially causal",
          coverage_note="fishing in it is simulated; its course is generated", placed_by="layout")
    for x, y in pts:
        L.paint_disc(x, y, 5, "w")
    fx = gx + r.uniform(-400, 400)
    L.obj(id="stream:bank", kind="spot", pos=[round(fx, 1), round(L.stream(fx) + 9, 1)],
          provenance="world-generated", coverage="visual-only",
          coverage_note="where people fish: a spot chosen by the renderer", placed_by="layout")
    place_of["river"] = "stream:bank"
    com = [[gx - 520, L.stream(gx - 520) + 30], [gx + 520, L.stream(gx + 520) + 30],
           [gx + 480, L.stream(gx + 480) + 170], [gx - 480, L.stream(gx - 480) + 170]]
    com = [[round(a, 1), round(b, 1)] for a, b in com]
    L.obj(id="common", kind="common", polygon=com, provenance="world-generated", coverage="partially causal",
          coverage_note="grazing animals on the common is simulated; its bounds are generated", placed_by="layout")
    place_of["common"] = "common"
    # three open fields round the north of the village: furlongs of strips, the households' strips scattered
    holders = [h for h in order if h["land"] > 0 and h["class"] != "lord"]
    demesne_acres = round(0.35 * sum(h["land"] for h in holders))
    per_field = [[] for _ in range(3)]
    for h in holders:                                        # each holding lies a third in each field, in 1-2 acre strips
        for k in range(3):
            left = h["land"] / 3
            while left > 0.05:
                a = min(left, r.choice([1.0, 1.0, 1.5, 2.0]))
                per_field[k].append((h["id"], a))
                left -= a
    for k in range(3):
        left = demesne_acres / 3
        while left > 0.05:
            a = min(left, 3.0)                               # the demesne lies in wider strips among the tenants
            per_field[k].append(("demesne", a))
            left -= a
        r.shuffle(per_field[k])
    # furlongs on a grid in the street's own frame (u along the street, v away from it to the north), nearest first
    ux, uy = (street[-1][0] - street[0][0]) / slen, (street[-1][1] - street[0][1]) / slen
    n0 = math.hypot(ux, uy)
    ux, uy = ux / n0, uy / n0
    vx, vy = -uy, ux
    if vx * nx_ + vy * ny_ < 0:
        vx, vy = -vx, -vy
    mx0, my0 = _along(street, slen / 2)[0]
    # furlongs: bands away from the street, each cut into blocks of uneven width, packed edge to edge with
    # narrow headlands between, so the fields read as one patchwork rather than tiles
    cells = []
    v = 70.0
    while v < 2400:
        fv = r.uniform(150, 270)
        u = -1900 + r.uniform(0, 120)
        while u < 1900:
            fu = r.uniform(140, 310)
            cu, cv = u + fu / 2, v + fv / 2
            corners = [(mx0 + (cu + du) * ux + (cv + dv) * vx, my0 + (cu + du) * uy + (cv + dv) * vy)
                       for du in (-fu / 2, fu / 2) for dv in (-fv / 2, fv / 2)]
            x, y = mx0 + cu * ux + cv * vx, my0 + cu * uy + cv * vy
            u += fu
            if not all(30 < a < W - 30 and 30 < b < H - 30 for a, b in corners):
                continue
            if abs(cu) < slen / 2 + 60 + fu / 2 and cv - fv / 2 < 150:
                continue                                    # the village itself
            if any(b < L.stream(a) + 50 or _inside((a, b), com) for a, b in corners + [(x, y)]):
                continue                                    # the stream, its meadow and the common
            field = 0 if cu < -slen / 4 else (2 if cu > slen / 4 else 1)
            cells.append((math.hypot(cu, cv * 1.2) + r.uniform(0, 60), field, cu, cv, fu, fv))
        v += fv
    cells.sort()
    strip_of, demesne_ids = defaultdict(list), []
    n_strip = 0
    left_items = [list(per_field[k]) for k in range(3)]
    for _, k, u, v, FU, FV in cells:
        if not left_items[k]:
            if all(not x for x in left_items):
                break
            k = max(range(3), key=lambda q: len(left_items[q]))   # a field with strips still to place takes the cell
        cxf, cyf = mx0 + u * ux + v * vx, my0 + u * uy + v * vy
        rot = r.uniform(-0.03, 0.03)
        across = r.random() < 0.5                           # strips run along the furlong's u or its v
        ca, sa = math.cos(rot), math.sin(rot)
        eu = (ux * ca - uy * sa, ux * sa + uy * ca)
        ev = (-eu[1], eu[0])
        if ev[0] * vx + ev[1] * vy < 0:
            ev = (-ev[0], -ev[1])
        long_v, short_u = (FV - 7, FU - 7) if not across else (FU - 7, FV - 7)
        dir_long, dir_short = (ev, eu) if not across else (eu, ev)
        area = long_v * short_u
        used, t = 0.0, 0.0
        while left_items[k] and used + left_items[k][0][1] * ACRE <= area * 1.03:
            hid, ac = left_items[k].pop(0)
            w = ac * ACRE / long_v
            c = t + w / 2 - short_u / 2
            px, py = cxf + dir_short[0] * c, cyf + dir_short[1] * c
            poly = []
            for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                poly.append([round(px + dir_short[0] * su * (w - 0.8) / 2 + dir_long[0] * sv * long_v / 2, 1),
                             round(py + dir_short[1] * su * (w - 0.8) / 2 + dir_long[1] * sv * long_v / 2, 1)])
            n_strip += 1
            demesne = hid == "demesne"
            o = L.obj(id=f"strip:{n_strip:04d}", kind="parcel", polygon=poly, acres=round(ac, 2), place="village",
                      possessor=(lord["id"] if lord else "lord") if demesne else hid,
                      field=["west field", "north field", "east field"][k],
                      provenance="world-generated" if demesne else "simulated", coverage="partially causal",
                      coverage_note=("the lord's demesne: work on it is simulated; its acres and strips are the layout's guess"
                                     if demesne else
                                     "the household's acres and the work done on them are simulated; this strip's shape and place are generated"),
                      placed_by="layout")
            L.paint_poly(poly, "a")
            (demesne_ids if demesne else strip_of[hid]).append(o["id"])
            used += ac * ACRE
            t += w
    # woods on the far ground, never over fields, village or stream
    for j in range(NY):
        for i in range(NX):
            x, y = (i + 0.5) * CELL, (j + 0.5) * CELL
            edge = min(x, W - x, y, H - y)
            if L.ground[j][i] == "g" and not _inside((x, y), com) and math.hypot(x - cx, y - cy) > 450 and \
                    L.wood_noise(x, y) + 0.6 * math.exp(-edge / 300.0) > 0.12:
                L.ground[j][i] = "f"
    wood = min(((i + 0.5) * CELL, (j + 0.5) * CELL) for j in range(NY) for i in range(NX) if L.ground[j][i] == "f") \
        if False else min((((i + 0.5) * CELL, (j + 0.5) * CELL) for j in range(NY) for i in range(NX)
                           if L.ground[j][i] == "f"), key=lambda q: math.hypot(q[0] - cx, q[1] - cy))
    L.obj(id="woods:edge", kind="spot", pos=[round(wood[0], 1), round(wood[1], 1)], provenance="world-generated",
          coverage="visual-only",
          coverage_note="the edge of the woods nearest the village, where people are drawn when the week takes them to the woods",
          placed_by="layout")
    place_of["woodland"] = "woods:edge"
    place_of["_strips"] = strip_of
    place_of["_demesne"] = demesne_ids
    return L, place_of


# ---- the simulation's own world objects (Living Atlas Phase 1 step 2: people/places.py) ----

ROAD_WILD = {"road:street": 0.0, "road:west": 0.5, "road:east": 0.5}
AREA_GROUND = {"green": "s", "churchyard": "s", "toft": "s", "common": "g", "meadow": "g", "furlong": None,
               "woodland": "f"}
WEALTH = {"free": "middling", "villein": "middling", "bordar": "poor", "cottar": "poor", "slave": "unfree"}
SERVANTS = {"maid", "retainer", "slave"}
AGE_BANDS = ((12, "child"), (18, "youth"), (50, "adult"), (62, "older"), (999, "elder"))
STATE_FIELDS = ("holder", "acres", "household", "worked_by", "condition")   # what the simulation changes on an object
SIM_NOTE = "kept by the simulation: its holder, users and condition change only by the simulation"


def _poly_rect(cx, cy, w, d):
    return [[round(cx - w / 2, 1), round(cy - d / 2, 1)], [round(cx + w / 2, 1), round(cy - d / 2, 1)],
            [round(cx + w / 2, 1), round(cy + d / 2, 1)], [round(cx - w / 2, 1), round(cy + d / 2, 1)]]


def sim_world(exp: dict, seed: int) -> tuple[Layout, list, dict]:
    """The village's world objects as the simulation keeps them, in atlas form.

    What comes from the simulation: every object, its id, position (metres from the street's middle), size, kind,
    holder, users and state, and when each appeared. What the atlas adds (renderer-derived, labelled): the shift
    of the simulation's metres onto the map, polygons drawn round positions and sizes, the ground (grass, height,
    the stream's valley), which way a house faces the street, and the seeds that vary thatch and wall wash."""
    wk_units = {w["unit"] for w in exp["weeks"]}
    snaps = [m for m in exp["months"] if m.get("places") and m["unit"] in wk_units]
    first: dict = {}
    for m in snaps:                                           # every object that existed in the window, as first seen
        for o in m["places"]:
            first.setdefault(o["id"], (m["unit"], o))
    u_first = snaps[0]["unit"]
    lord = exp["months"][0].get("lord_house") or next(
        (h["id"] for h in exp["months"][0]["houses"].values() if h["class"] == "lord"), None)
    # the simulation's metres onto the map: centred, north up (the map's y grows southward)
    xs, ys = [], []
    for _, o in first.values():
        if o["kind"] in ("road", "water"):
            continue
        w, d = (o.get("size") or [0, 0])
        xs += [o["pos"][0] - w / 2, o["pos"][0] + w / 2]
        ys += [o["pos"][1] - d / 2, o["pos"][1] + d / 2]
    ox, oy = W / 2 - (min(xs) + max(xs)) / 2, H / 2 + (min(ys) + max(ys)) / 2

    def P(x, y):
        return [round(ox + x, 1), round(oy - y, 1)]

    L = Layout(seed)
    r = L.rng
    stream = next((o for _, o in first.values() if o["kind"] == "water"), None)
    if stream:
        pts = sorted(P(*q) for q in stream["points"])
        L.stream = lambda x, pts=pts: next((a[1] + (b[1] - a[1]) * (x - a[0]) / (b[0] - a[0] + 1e-9)
                                            for a, b in zip(pts, pts[1:]) if a[0] <= x <= b[0]),
                                           pts[0][1] if x < pts[0][0] else pts[-1][1])
    hclass = {h["id"]: h["class"] for m in exp["months"] for h in m["houses"].values()}
    out = []
    for oid in sorted(first):
        u_seen, o = first[oid]
        kind = o["kind"]
        base = {"id": oid, "provenance": o["provenance"],
                "coverage": "partially causal" if o["provenance"] == "simulated" else "visual-only",
                "coverage_note": o.get("coverage_note") or (SIM_NOTE if o["provenance"] == "simulated" else
                                                            "placed by the village's plan at founding; nothing in the simulation uses it yet"),
                "placed_by": "simulation plan", "source": "village simulation (people/places.py)",
                "sim_kind": kind, "sim_pos": o["pos"]}
        if u_seen > u_first:
            base["appears"] = u_seen
        for k in ("holder", "users", "household", "worked_by", "condition", "field", "furlong", "divided_from",
                  "assart", "leads_to", "name", "toft", "house"):
            if o.get(k) is not None:
                base[k] = o[k]
        x, y = o["pos"]
        size = o.get("size")
        if kind == "place":
            out.append(dict(base, kind="place", pos=P(x, y), place_kind="village", name=exp["meta"]["settlement_name"]))
        elif kind == "road":
            out.append(dict(base, kind="road", points=[P(*q) for q in o["points"]], width=o.get("width", 4),
                            wild=ROAD_WILD.get(oid, 0.3 if oid.startswith("lane:") else 0.7)))
        elif kind == "water":
            out.append(dict(base, kind="river", points=[P(*q) for q in o["points"]], width=o.get("width", 6)))
            for q in o["points"]:
                L.paint_disc(*P(*q), 5, "w")
        elif kind in ("house", "hall"):
            hid = o["household"]
            hk = "lordship" if kind == "hall" else KIND.get(hclass.get(hid, ""), "cottage")   # the forge is its own object
            ang = (0.0 if y >= 0 else math.pi) + r.uniform(-0.12, 0.12)
            out.append(dict(base, kind=kind, household_kind=hk, place="village", pos=P(x, y), size=size,
                            angle=round(ang, 3), seed=r.randrange(1 << 30)))
            L.paint_disc(*P(x, y), 14 if kind == "hall" else 9, "s")
        elif kind in ("church", "mill", "smithy"):
            out.append(dict(base, kind=kind, place="village", pos=P(x, y), size=size, angle=0.0,
                            seed=r.randrange(1 << 30)))
            L.paint_disc(*P(x, y), 12, "s")
        elif kind == "strip":
            w = 5.0 if o.get("divided_from") else 10.5
            poly = _poly_rect(*P(x, y), w, 38.0)
            holder = o.get("holder")
            out.append(dict(base, kind="parcel", polygon=poly, acres=o["acres"], place="village",
                            possessor=lord if holder == "demesne" else holder, pos=P(x, y)))
            L.paint_poly(poly, "a")
        else:                                                   # areas: green, churchyard, toft, common, meadow, furlong, wood
            poly = _poly_rect(*P(x, y), *(size or [20, 20]))
            out.append(dict(base, kind=kind, polygon=poly, pos=P(x, y)))
            code = AREA_GROUND.get(kind)
            if code:
                L.paint_poly(poly, code)
    return L, out, {"lord": lord}


def _terrain(L: Layout) -> dict:
    hs = [L.height((i + 0.5) * CELL, (j + 0.5) * CELL) for j in range(NY) for i in range(NX)]
    lo, hi = min(hs), max(hs)
    hb = bytes(int(255 * (h - lo) / (hi - lo + 1e-9)) for h in hs)
    return {"id": "atlas:terrain", "kind": "terrain", "provenance": "world-generated", "coverage": "visual-only",
            "source": "layout", "coverage_note": "ground types and height are generated, not simulated",
            "cell": CELL, "nx": NX, "ny": NY,
            "legend": {"g": "grass and waste", "f": "woodland", "a": "arable", "w": "water", "s": "village ground"},
            "ground": [_rle(row) for row in L.ground], "height_u8": base64.b64encode(hb).decode()}


def build(exp: dict, seed: int) -> tuple[dict, dict, dict]:
    sim = any(m.get("places") for m in exp["months"])
    if sim:                                    # the simulation's own world objects (Phase 1 step 2)
        L, objects, _ = sim_world(exp, seed)
        place_of = {}
    else:                                      # older runs: the atlas lays the village out itself
        L, place_of = layout(exp, seed)
        objects = L.objects
    by_id = {o["id"]: o for o in objects}
    house_at = {}                              # (unit, household) -> its house object, from the simulation
    for m in exp["months"]:
        for o in m.get("places", []):
            if o["kind"] in ("house", "hall"):
                house_at[(m["unit"], o["household"])] = o["id"]

    def building(u, hid):
        """The house a household lived in at month u: none once it has broken up and its house passed on."""
        if not sim:
            return f"bld:{hid}"
        if (u, hid) in house_at:
            return house_at[(u, hid)]
        return None
    packed = exp.get("objs", [])

    def _flags(p: dict) -> dict:                 # the export keeps repeated values once (visual.Intern)
        f = p.get("flags", {})
        return packed[f] if isinstance(f, int) and f < len(packed) else (f if isinstance(f, dict) else {})

    hclass_at = {(m["unit"], hid): h["class"] for m in exp["months"] for hid, h in m["houses"].items()}

    def appearance(pid: str, p: dict, u: int) -> dict:
        """The look recipe from simulated facts at month u: the seed is the person, never the household, so a
        person keeps their colouring and build through marriage, moves and inheritance; the rest follows the run."""
        age = (u - unit_of(p["born"])) / 12
        cls = hclass_at.get((u, p["household"]))
        occ = p.get("occupation")
        if cls == "lord":
            wealth = "unfree" if occ == "slave" else ("lordly" if occ not in SERVANTS else "middling")
        else:
            wealth = WEALTH.get(cls, "poor")
        return {"identity_seed": pid, "sex": p["sex"], "occupation": occ, "wealth_band": wealth,
                "office": "reeve" if "reeve" in _flags(p) else None,
                "age_band": next(b for lim, b in AGE_BANDS if age < lim)}

    wk_units = {w["unit"] for w in exp["weeks"]}
    months_in = [m for m in exp["months"] if m["unit"] in wk_units]   # the snapshot before the window is dropped
    u0, u1 = months_in[0]["unit"], months_in[-1]["unit"]
    people, seen = [], set()
    for mo in months_in:
        for pid, p in mo["people"].items():
            if pid not in seen:
                seen.add(pid)
                people.append({"id": pid, "name": p["name"], "sex": p["sex"], "born": unit_of(p["born"]),
                               "household": p["household"], "first_household": p["household"],
                               "origin": "incomer" if p.get("incomer") else "generated", "incomer": bool(p.get("incomer")),
                               "occupation": p.get("occupation"), "appearance": appearance(pid, p, mo["unit"])})
    hh = {}
    for mo in months_in:
        for hid, h in mo["houses"].items():
            if hid in hh and hh[hid]["building"] is None:
                hh[hid]["building"] = building(mo["unit"], hid)
            hh.setdefault(hid, {"id": hid, "kind": KIND.get(h["class"], "cottage"), "class": h["class"],
                                "settlement": "village", "building": building(mo["unit"], hid),
                                "head_at_start": h.get("head")})
    # records by month, shown in the month's first week (the village keeps its records by month)
    recs = defaultdict(list)
    for r in exp["records"]:
        if u0 <= r["unit"] <= u1:
            recs[r["unit"]].append({"id": r["id"], "kind": r["kind"], "text": r["text"], "causes": r["cause"], "week": 1,
                                    "actor": r["actor"], "target": r["target"], "category": r["category"]})
    months, prev = {}, {}
    prev_obj = {o["id"]: o for o in (months_in[0].get("places") or [])}
    for mo in months_in:
        st_people = {}
        for pid, p in mo["people"].items():
            cur = {"dead": not p["alive"], "away": bool(p["away"]), "household": p["household"],
                   "health": p["health"], "appearance": appearance(pid, p, mo["unit"])}
            if prev.get(pid) != cur:
                st_people[pid] = cur
            prev[pid] = cur
        bld = {}
        for hid, h in mo["houses"].items():
            if building(mo["unit"], hid) is None:
                continue
            bld[building(mo["unit"], hid)] = {"occupancy": "lived in" if h["members"] else "empty", "at_home": len(h["members"]),
                                 "land": h["land"], "animals": h["animals"], "food_pm": h["food_pm"]}
        changes = defaultdict(dict)            # the month's changes to world objects, each with its cause record
        cause = {(e["object"], e["what"]): e["record"] for e in mo.get("places_log", [])}
        now = {o["id"]: o for o in mo.get("places", [])}
        for oid, o in now.items():
            was = prev_obj.get(oid)
            if was is None or oid not in by_id:
                continue
            for f in STATE_FIELDS:
                if was.get(f) != o.get(f):
                    changes[oid][f] = {"from": was.get(f), "to": o.get(f), "record": cause.get((oid, f))}
        prev_obj.update(now)
        months[str(mo["unit"])] = {"records": recs.get(mo["unit"], []), "located": [],
                                   "state": {"people": st_people, "buildings": bld, "parcels": {}, "beliefs": {},
                                             "watches": [], "objects": dict(changes)}}
    # weeks: every adult's place each week, from the work loop
    weeks, activity, gone = [], {}, {}
    strips, dem = place_of.get("_strips", {}), place_of.get("_demesne", [])
    located = {}                                # (unit, week 1-4, person) -> (activity, object), from the simulation
    for m in exp["months"]:
        for wk, pid, act, oid in m.get("located", []):
            located[(m["unit"], wk + 1, pid)] = (act, oid)
    for k, w in enumerate(exp["weeks"]):
        weeks.append({"index": k, "year": w["unit"] // 12, "week": w["week"], "unit": w["unit"]})
        acts = []
        for pid, pls in sorted(w["where"].items()):
            pl = pls[0]
            kind, _, owner = pl.partition(":")
            act = w["activity"].get(pid, kind)
            if sim:
                act2, obj = located.get((w["unit"], w["week"], pid), (act, None))
                if obj is None or by_id.get(obj, {}).get("kind") in ("house", "hall", "toft", None):
                    continue                                # at home (drawn at their house), or not located
                acts.append([pid, f"wk:{w['unit']}:{w['week']}:{act2}", act2, obj,
                             "the week's work and its place are simulated; where inside the place is the renderer's"])
                continue
            if kind == "house":
                continue                                    # at home: drawn at their house
            if kind == "holding":
                ss = strips.get(owner) or []
                if not ss:
                    continue
                obj = ss[(w["unit"] * 4 + w["week"]) % len(ss)]
            elif kind == "demesne":
                obj = dem[(w["unit"] * 4 + w["week"] + zlib.crc32(pid.encode()) % 7) % len(dem)] if dem else None
            else:
                obj = place_of.get(kind)
            if obj:
                acts.append([pid, f"wk:{w['unit']}:{w['week']}:{act}", act, obj, PLACE_NOTE.get(kind, kind)])
        activity[str(k)] = acts
    for mo in months_in:
        first = next(i for i, w in enumerate(weeks) if w["unit"] == mo["unit"])
        for pid, p in mo["people"].items():
            if (not p["alive"] or p["away"]) and pid not in gone:
                gone[pid] = [first]
    residence = {p["id"]: [[0, "village"]] for p in people}
    labels = {"provenance": ["simulated", "world-generated", "real-world evidence", "renderer-only"],
              "coverage": ["fully causal", "partially causal", "visual-only", "not yet implemented"]}
    world = {"schema": SCHEMA, "seed": exp["meta"]["seed"], "realm_seed": exp["meta"]["seed"], "pack": exp["meta"]["pack"],
             "size": [W, H], "labels": labels, "terrain": _terrain(L), "objects": objects, "people": people,
             "households": list(hh.values()), "start_records": [],
             "meta": {"village_seed": exp["meta"]["seed"], "layout_seed": seed, "pack": exp["meta"]["pack"],
                      "units": [u0, u1], "weeks": True, "source": "village simulation",
                      "time_step": "month for records and state; week for each adult's place and work",
                      "missing": MISSING_SIM if sim else MISSING,
                      "renderer_derived": RENDERER_SIM if sim else RENDERER,
                      "world_objects": "simulation (people/places.py)" if sim else "atlas layout"}}
    weeks_doc = {"schema": SCHEMA, "realm_seed": exp["meta"]["seed"], "weeks": weeks, "residence": residence,
                 "gone": gone, "activity": activity,
                 "coverage": {"residence": "everyone lives in the one village", "activity":
                              "every adult's place and work, every week (the village's weekly work loop)",
                              "within_week": "not simulated: no positions inside a place, days or hours",
                              "house": "one per household, placed by the layout; occupancy from its members"}}
    months_doc = {"schema": SCHEMA, "realm_seed": exp["meta"]["seed"], "layout_seed": seed, "months": months}
    if exp.get("days") and exp["days"]["kept"]:
        weeks_doc["day_plans"] = day_plans(exp["days"], weeks, {o["id"] for o in objects} | {p["id"] for p in people})
        sun = exp["days"].get("sun", {})
        weeks_doc["daylight"] = {key: [round(m / 60, 3) for m in sun[int(weeks[int(key.split(":")[0])]["unit"]) % 12 + 1]]
                                 for key in weeks_doc["day_plans"] if sun}
    return world, months_doc, weeks_doc


def day_plans(days: dict, weeks: list, ids: set | None = None) -> dict:
    """The simulation's day plans (people/days.py), re-keyed to this feed's weeks: "<week index>:<day 0-6>". The
    simulation counts weeks from its run's first month, four a month, seven days each; a day outside the feed's
    weeks is dropped."""
    index = {(w["unit"], w["week"]): w["index"] for w in weeks}
    out = {}
    for key, plans in days["kept"].items():
        rw, d = (int(x) for x in key.split(":"))
        k = index.get((days["start"] + rw // 4, rw % 4 + 1))
        if k is None:
            continue
        if ids is not None:                     # a target that names no person or object is the activity's name
            plans = {pid: [dict({k2: v2 for k2, v2 in e.items() if k2 != "target"}, activity=e["target"])
                           if "target" in e and e["target"] not in ids else e for e in es] for pid, es in plans.items()}
        out[f"{k}:{d}"] = plans
    return out


MISSING = [
    ["positions, routes and hours within a week", "the simulation records each adult's place and work each week; where inside the place, on which day and which way they walked are not simulated", "not planned"],
    ["the village plan", "the simulation has no map: houses, lanes, fields and woods are placed by the layout generator", "layout"],
    ["house condition and repair", "houses are lived in or empty (from their household); wear and repair are not simulated", "village thread"],
    ["what each strip grows", "a household's acres and work are simulated; crops per strip are not", "village thread"],
    ["where animals are kept", "animals per household are simulated; byres and pens are not", "village thread"],
    ["records within the month", "the village keeps records by month; they show in the month's first week", "by design"],
]
MISSING = [{"what": w, "now": n, "owner": o} for w, n, o in MISSING]
MISSING_SIM = [{"what": w, "now": n, "owner": o} for w, n, o in [
    ["positions, routes and hours within a week", "each adult's weekly place is a simulated world object; where inside it, on which day and which way they walked are not simulated yet", "village thread (Phase 1 step 4, day plans)"],
    ["what each strip grows", "a strip's holder and acres are simulated; its crop is not", "village thread"],
    ["records within the month", "the village keeps records by month; they show in the month's first week", "by design"],
    ["objects that appear mid-window", "a strip divided or a forge built during the window is drawn from the start (its 'appears' month is in the feed)", "atlas client"],
]]
RENDERER_SIM = ["the shift of the simulation's metres onto the map", "polygons drawn round each object's position and size",
                "the ground: grass, height, the stream's valley", "which way each house faces and its thatch, wall wash and exact look (seeded)",
                "positions inside a field, the woods, the common or the yard", "trees, crop rows, water ripples, light, season colour",
                "chimney smoke (shown only for a house with people in it)", "people drawn about twice life size so they can be seen beside the houses"]
RENDERER = ["the church's shape (a plain stone nave, chancel and tower: the kit has no church yet)", "positions inside a field, the woods, the common or the yard", "which of a household's strips a person is drawn on",
            "trees, crop rows, water ripples, light, season colour",
            "hedges, trodden yards, kitchen gardens, river banks (the simulation has none of these)",
            "each house's thatch, wall wash and exact size (seeded from its id)",
            "chimney smoke (shown only for a house with people in it)",
            "people drawn about twice life size so they can be seen beside the houses",
            ]


def write(out: str, seed: int = 1, year: int = 1075, months: int = 12, households: int = 30,
          day_months: int = 1, day_start: int = 1) -> dict:
    """day_months: how many months (from the window's start) carry day plans; about 2 MB of JSON per month at
    30 households, so the default keeps one. 0 = none."""
    from ..people import visual
    d0 = year * 12 + day_start - 1               # day_start: the first month (1-12) that keeps day plans
    params = {"days": True, "days_keep": (d0, d0 + day_months - 1)} if day_months else None
    exp = visual.export(offline=True, households=households, seed=seed, start=f"{year}-01", months=months,
                        end=f"{year + (months - 1) // 12}-{(months - 1) % 12 + 1:02d}", tests=0, domesday=None,
                        horizon=0, params=params)
    exp["_trade_households"] = {p["household"] for p in exp["months"][1]["people"].values() if p["occupation"] == "smith"}
    world, months_doc, weeks_doc = build(exp, seed)
    os.makedirs(out, exist_ok=True)
    days_doc = {"schema": SCHEMA, "day_plans": weeks_doc.pop("day_plans", {}), "daylight": weeks_doc.pop("daylight", {}),
                "coverage": "each person's day, hour by hour, planned by the simulation (people/days.py); walks are "
                            "simulated with their route, the line drawn along it is the renderer's"}
    for name, doc in (("world.json", world), ("months.json", months_doc), ("weeks.json", weeks_doc),
                      ("days.json", days_doc)):
        with open(os.path.join(out, name), "w") as f:
            json.dump(doc, f, separators=(",", ":"), sort_keys=True)
    return {"people": len(world["people"]), "households": len(world["households"]),
            "objects": len(world["objects"]), "weeks": len(weeks_doc["weeks"]),
            "week_activities": sum(len(a) for a in weeks_doc["activity"].values()),
            "plan_days": len(days_doc["day_plans"])}
