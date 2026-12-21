"""Export a realm run as atlas files: what the simulation genuinely knows, with gaps explicit.

`world` = the layout (layout.generate) + people + households, written once. `months` = for each month unit:
the records of that month (each tied to the map objects it touches), whereabouts the records state or imply,
building occupancy (derived), parcel holders, watches, and changes in each person's beliefs.

Three kinds of output, kept apart (spec: "Exports say what is known and nothing more"):
- available now: everything below, read from the realm's ledger and state, never invented;
- after realm changes: weekly whereabouts for everyone, decisions by all adults (listed in `meta.missing`);
- renderer-derived: anything the client draws between known facts (it must label it so).
The realm's finest step is a month; `week` on records is the regional clock's week of the year.

With the living region (`region_living.toml`, realm step 4, now the default) the export also has `weeks.json`:
each person's recorded settlement every week and the records that put someone at the market, on a road, at court
or at the hall that week; buildings keep the simulation's own ids (`bld:NNNN`) and states (empty, being
fortified, fortified). `pack=E.RESIST_PACK` gives the earlier month-only export.
"""
from __future__ import annotations

import json
from pathlib import Path

from ..realm import world as W
from ..realm import experiments as E
from .layout import generate

SCHEMA = "atlas-months/1"
REFS = ("actor", "target", "household", "route", "settlement", "village", "protection", "right", "src", "dst", "building")
WEEKS_SCHEMA = "atlas-weeks/1"

MISSING = [
    {"what": "weekly whereabouts for every person",
     "now": "a person's location is known only in months when a record puts them somewhere (robbed on a road, "
            "paying at market, raided at home, keeping a watch, leaving); otherwise it is not simulated",
     "owner": "realm thread (step 4)"},
    {"what": "decisions by every adult", "now": "household heads and people in code-triggered situations decide",
     "owner": "realm thread (step 4)"},
    {"what": "building state (damage, repair, fortification)", "now": "no building is simulated; occupancy is "
     "derived from the household's living, present members", "owner": "realm thread"},
    {"what": "the castle", "now": "a site is reserved; no seat, fortification or garrison exists",
     "owner": "realm thread"},
    {"what": "the river's effects", "now": "the river is world-generated scenery with fords; nothing uses it",
     "owner": "later"},
]


# with the living region (realm step 4) the first three gaps are closed by the simulation; these remain
# looks the renderer adds everywhere; none of them is simulated
RENDER_LOOKS = ["trees, crop rows, water ripples, light, season colour",
                "hedges, trodden yards, kitchen gardens, river banks and the market cross (the simulation has none of these)",
                "each house's thatch, wall wash and exact size (seeded from its id)",
                "chimney smoke (shown only for a house the simulation says is lived in; the smoke itself is drawn)",
                "the faded paper edge of the map",
                "people drawn about twice life size so they can be seen beside the houses"]
MISSING_LIVING = [
    {"what": "positions, routes and hours within a week",
     "now": "the simulation records each person's settlement every week and puts them at the market, on a road or at "
            "court only when a record does; where in a village, which way they walked and when are not simulated",
     "owner": "not planned"},
    {"what": "weekly work", "now": "the realm acts once a month, in the month's last week; most weeks have no recorded "
     "activity (Ashford's weekly work, gossip and family lines are not in this region)", "owner": "realm thread"},
    {"what": "watch posts", "now": "a watch is an arrangement between people; it has no building, so none is drawn",
     "owner": "realm thread"},
    {"what": "a castle", "now": "a hall can be fortified (ditch, bank, palisade) through records; no garrison beyond "
     "the lord's household and followers, no castle", "owner": "realm thread"},
    {"what": "building damage and repair", "now": "houses are standing or empty (derived); only the hall's "
     "fortification is simulated", "owner": "realm thread"},
    {"what": "the river's effects", "now": "the river is world-generated scenery with fords; nothing uses it",
     "owner": "later"},
]


def _r(x, n=3):
    return round(float(x), n)


class _Recorder:
    def __init__(self, w, layout):
        self.w = w
        self.bld = {o["household"]: o["id"] for o in layout["objects"] if o.get("household")}
        self.prev_beliefs: dict[str, dict] = {}
        self.prev_people: dict[str, tuple] = {}
        self.prev_parcels: dict[str, tuple] = {}
        self.prev_occ: dict[str, tuple] = {}
        self.ended: set[str] = set()
        self.states: dict[int, dict] = {}

    def snap(self, u: int):
        """State at the start of month `u` (after month u-1 resolved)."""
        w = self.w
        out = {"people": {}, "beliefs": {}, "parcels": {}, "buildings": {}, "watches": []}
        for p in w.persons.values():
            st = (bool(p.died), p.away is not None, p.household, _r(p.health, 2))
            if self.prev_people.get(p.id) != st:
                out["people"][p.id] = {"dead": st[0], "away": st[1], "household": st[2], "health": st[3]}
                self.prev_people[p.id] = st
            bl = {}
            old = self.prev_beliefs.setdefault(p.id, {})
            for tag, b in p.beliefs.items():
                cur = (_r(b.get("confidence", 0), 2), bool(b.get("accepted")))
                if tag not in old or abs(old[tag][0] - cur[0]) >= 0.05 or old[tag][1] != cur[1]:
                    bl[tag] = {"text": b.get("text", ""), "confidence": cur[0], "accepted": cur[1],
                               "source": b.get("source"), "from": b.get("from"), "record": b.get("record"),
                               "true": b.get("true")}
                    old[tag] = cur
            for tag in [t for t in old if t not in p.beliefs]:
                bl[tag] = None
                del old[tag]
            if bl:
                out["beliefs"][p.id] = bl
        for a in w.assets.values():
            if a.kind != "land":
                continue
            st = (a.owner, a.possessor, a.inventory, _r(a.acres, 1))
            if self.prev_parcels.get(a.id) != st:
                out["parcels"][a.id] = {"owner": st[0], "possessor": st[1], "inventory": st[2], "acres": st[3]}
                self.prev_parcels[a.id] = st
        liv = getattr(w, "liv", None)
        for hid, bid in self.bld.items():
            if w.kinds.get(hid) == "store":
                continue
            if liv is not None and bid in liv.buildings:
                b = liv.buildings[bid]
                home = [m.id for m in w.persons.values() if m.household == hid and not m.died and m.away is None
                        and m.id in w.region.people]
                pj = liv.projects.get(bid)
                st = (b["state"], len(home), bool(b["fortified"]), pj["labour"] if pj else None, b["history"][-1])
                if self.prev_occ.get(bid) != st:
                    out["buildings"][bid] = {"occupancy": "empty" if b["state"] == "empty" else "lived in",
                                             "at_home": len(home), "state": b["state"], "fortified": bool(b["fortified"]),
                                             "work": [pj["labour"], liv.cfg["labour_needed"]] if pj else None,
                                             "last_record": b["history"][-1], "shelters": b.get("shelters"),
                                             "basis": "the simulation's building state (occupancy derived from the household)"}
                    self.prev_occ[bid] = st
                continue
            try:
                living = [m for m in w.members(hid) if not m.died]
            except StopIteration:                       # the household is gone from the economy
                living = []
                self.ended.add(hid)
            home = [m.id for m in living if m.away is None]
            state = "ended" if hid in self.ended else ("lived in" if home else "empty")
            st = (state, len(home))
            if self.prev_occ.get(bid) != st:
                out["buildings"][bid] = {"occupancy": state, "at_home": len(home),
                                         "basis": "derived from the household's living, present members"}
                self.prev_occ[bid] = st
        sec = w.security
        if sec is not None:
            for x in sec.active():
                out["watches"].append({"id": x.id, "protector": x.protector, "village": x.village, "since": x.since,
                                       "record": x.record, "guards": [g.id for g in sec.guards(x)],
                                       "covers": sorted(h for h in self.bld if h not in self.ended and w.kinds.get(h) != "store"
                                                       and (h.split(":")[0] == x.village or not x.cover_all)
                                                       and _safe(sec.covers, x, h)),
                                       "claimed_due": x.entity is not None})
        self.states[u] = out


def _safe(fn, *a):
    try:
        return fn(*a)
    except StopIteration:
        return False


def _refs(rec: dict, bld: dict) -> dict:
    out = {k: rec[k] for k in REFS if rec.get(k)}
    objs = []
    for k in ("household", "src", "dst"):
        if rec.get(k) in bld:
            objs.append(bld[rec[k]])
    if rec.get("route"):
        objs.append(rec["route"])
    if rec.get("building"):
        objs.insert(0, rec["building"])
    for k in ("settlement", "village"):
        if rec.get(k):
            objs.append(rec[k])
    objs += list(rec.get("parcels") or [])
    if objs:
        out["objects"] = list(dict.fromkeys(objs))
    if rec.get("people"):
        out["people"] = list(rec["people"])
    return out


def _actor_of(rec, by_id, depth=4):
    """The person a record's cause chain names first (for records that name no one themselves)."""
    seen = [rec]
    for _ in range(depth):
        nxt = []
        for r in seen:
            for c in r.get("causes", []):
                x = by_id.get(c)
                if x is None:
                    continue
                if x.get("actor"):
                    return x["actor"], x["id"]
                nxt.append(x)
        seen = nxt
    return None, None


def _whereabouts(rec, by_id, bld, w, market):
    """Where a record puts a person this month: [person, object id, basis record, how]. Never invented."""
    k = rec["kind"]
    out = []
    if k == "robbed_on_road":
        out.append([rec["target"], rec["route"], rec["id"], "recorded: robbed on this road"])
        if rec.get("actor"):
            out.append([rec["actor"], rec["route"], rec["id"], "recorded: robbed a traveller on this road"])
    elif k == "goods_moved" and "paid at market" in rec.get("text", ""):
        who, via = _actor_of(rec, by_id)
        hid = rec.get("src")
        if who is None and hid in w.heads:
            who, via = w.heads[hid], None
        if who:
            out.append([who, "atlas:market_place:" + market, rec["id"],
                        "derived: paid at market this month" + (f" (decision {via})" if via else "")])
    elif k in ("raid", "livestock_stolen", "grain_raided") and rec.get("household") in bld:
        pass                                            # the household was raided; who was home is not recorded
    elif k == "raid_repelled" and rec.get("actor") and rec.get("household") in bld:
        out.append([rec["actor"], bld[rec["household"]], rec["id"], "recorded: drove raiders off here"])
    elif k == "left":
        for p in rec.get("people") or [rec.get("actor")]:
            if p:
                out.append([p, "away", rec["id"], "recorded: left the hundred"])
    return out


def export(seed: int = 1, layout_seed: int | None = None, pack: str | Path | None = None,
           weather: dict | None = None) -> tuple[dict, dict]:
    pk = W.load(pack or E.LIVING_PACK)
    weather = E.REGION_WEATHER if weather is None else weather
    w = W.Realm(pk, seed=seed, weather=weather)
    layout = generate(w, layout_seed)
    rec = _Recorder(w, layout)
    y0, y1 = w.years
    units = range(y0 * 12, (y1 + 1) * 12 + 1)
    rec.snap(units[0])
    hooks = {u: (lambda realm, u=u: rec.snap(u)) for u in units[1:]}
    # household_ended is a record; mark ended households before each snapshot
    orig_record = w.record

    def record(kind, text, cause=(), **data):
        if kind == "household_ended" and data.get("household"):
            rec.ended.add(data["household"])
        return orig_record(kind, text, cause, **data)
    w.record = record
    w.run(hooks=hooks)
    rec.snap(units[-1])

    ledger = w.region.ledger
    by_id = {r["id"]: r for r in ledger}
    market = (pk.get("world", {}).get("market") or {}).get("id", "")
    months: dict[int, dict] = {u: {"records": [], "located": []} for u in units}
    start = []
    for r in ledger:
        u = r.get("unit")
        slim = {"id": r["id"], "kind": r["kind"], "text": r.get("text", ""), "causes": r.get("causes", []),
                "week": r.get("week")}
        slim.update(_refs(r, rec.bld))
        for k in ("situation", "action", "why", "kg", "goods", "acres", "upheld", "freely"):
            if r.get(k) is not None:
                slim[k] = r[k]
        if u is None or r.get("phase") == "start":
            start.append(slim)
            continue
        m = months.setdefault(u, {"records": [], "located": []})
        m["records"].append(slim)
        m["located"] += _whereabouts(r, by_id, rec.bld, w, market)
    for u, st in rec.states.items():
        months.setdefault(u, {"records": [], "located": []})["state"] = st

    people = [{"id": p.id, "name": p.name, "sex": p.sex, "born": p.born, "household": rec.prev_people.get(p.id, (0, 0, p.household))[2],
               "first_household": None, "origin": p.origin, "incomer": p.incomer}
              for p in w.persons.values()]
    first = {}
    for u in sorted(rec.states):
        for pid, st in rec.states[u]["people"].items():
            first.setdefault(pid, st["household"])
    for p in people:
        p["first_household"] = first.get(p["id"], p["household"])
    households = [{"id": hid, "kind": k, "settlement": hid.split(":")[0], "building": rec.bld.get(hid),
                   "head_at_start": w.heads.get(hid)} for hid, k in sorted(w.kinds.items())]
    world = dict(layout)
    world.update({
        "people": people,
        "households": households,
        "start_records": start,
        "meta": {"realm_seed": seed, "layout_seed": layout["seed"], "pack": pk["pack"]["id"], "units": [units[0], units[-1]],
                 "time_step": "month (unit = year*12 + month-1); records also carry the regional week",
                 "missing": MISSING_LIVING if getattr(w, "liv", None) is not None else MISSING,
                 "weeks": getattr(w, "liv", None) is not None,
                 "renderer_derived": (["positions inside a building, field, road or village", "walking between two "
                                       "known places (never drawn: no route is shown)", "people in their settlement "
                                       "with no record that week are drawn at home", "the palisade's posts (how much "
                                       "stands follows the recorded labour)", *RENDER_LOOKS] if getattr(w, "liv", None) is not None else
                                      ["positions inside a building, field or road", "walking between two known "
                                       "places", "anyone not located by a record this month (draw them at home, "
                                       "labelled not simulated)", *RENDER_LOOKS])},
    })
    months_doc = {"schema": SCHEMA, "realm_seed": seed, "layout_seed": layout["seed"],
                  "months": {str(u): months[u] for u in sorted(months)}}
    weeks_doc = _weeks(w, rec.bld, layout) if getattr(w, "liv", None) is not None else None
    return world, months_doc, weeks_doc


def _weeks(w, bld: dict, layout: dict) -> dict:
    """Every week of the regional clock: where the simulation has each person (their settlement, kept as changes)
    and the records that put someone somewhere that week, each tied to a map object. Nothing else: no route, no
    hour, no position inside a place (the realm's `Living.whereabouts` says the same)."""
    from ..region.run import month_of
    liv = w.liv
    ex = liv.export()
    by_id = {r["id"]: r for r in w.region.ledger}
    market = (w.pack.get("world", {}).get("market") or {}).get("id", "")
    mplace = next((o["id"] for o in layout["objects"] if o["kind"] == "market_place"), market)
    weeks = []
    for k, wk in enumerate(ex["weeks"]):
        u = wk["year"] * 12 + month_of(wk["year"], wk["first_day"]) - 1
        weeks.append({"index": k, "year": wk["year"], "week": wk["week"], "unit": u})
    activity: dict[str, list] = {}
    for pid, info in ex["people"].items():
        for k in range(len(weeks)):
            g = info["gone"]
            if g and k >= g["week"]:
                break
            if not info["residence"] or info["residence"][0]["from_week"] > k:
                continue
            wa = liv.whereabouts(pid, k)
            if not isinstance(wa.get("activity"), list):
                continue
            for ev in wa["activity"]:
                site = ev["site"]
                r = by_id.get(ev["record"], {})
                if r.get("building") and r["kind"] in ("works_on_hall",):
                    activity.setdefault(str(k), []).append([pid, ev["record"], ev["kind"], r["building"], "at this building (record)"])
                    continue
                if site.startswith("road:"):
                    obj, how = site[5:], "on this road (record)"
                elif site.startswith(market + " ("):
                    obj, how = mplace, site[len(market) + 2:-1] + " (record)"
                else:
                    hid = w.persons[pid].household
                    obj, how = bld.get(hid, site), "in their own settlement (record); drawn at home"
                activity.setdefault(str(k), []).append([pid, ev["record"], ev["kind"], obj, how])
    return {"schema": WEEKS_SCHEMA, "realm_seed": w.seed, "weeks": weeks,
            "residence": {pid: [[r["from_week"], r["place"]] for r in info["residence"]] for pid, info in ex["people"].items()},
            "gone": {pid: [info["gone"]["week"], info["gone"]["record"]] for pid, info in ex["people"].items() if info["gone"]},
            "activity": activity, "coverage": ex["coverage"]}


def write(out: Path, seed: int = 1, layout_seed: int | None = None) -> dict:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    world, months, weeks = export(seed, layout_seed)
    (out / "world.json").write_text(json.dumps(world, separators=(",", ":")))
    (out / "months.json").write_text(json.dumps(months, separators=(",", ":")))
    if weeks is not None:
        (out / "weeks.json").write_text(json.dumps(weeks, separators=(",", ":")))
    elif (out / "weeks.json").exists():
        (out / "weeks.json").unlink()
    located = sum(len(m["located"]) for m in months["months"].values())
    return {"objects": len(world["objects"]), "people": len(world["people"]),
            "records": sum(len(m["records"]) for m in months["months"].values()), "located": located,
            "world_kb": (out / "world.json").stat().st_size // 1024, "months_kb": (out / "months.json").stat().st_size // 1024,
            "weeks": len(weeks["weeks"]) if weeks else 0,
            "week_activities": sum(len(v) for v in weeks["activity"].values()) if weeks else 0}
