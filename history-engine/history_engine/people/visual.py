"""Export a window of a village run for the Living Village viewer (`visual/village.html`).

The viewer is a window into the simulation, not a second simulation. This module runs the real village
(`society.village_run` steps, unchanged) and only reads it:

- each week of the window: where every resident was, from the weekly work loop (`work.Work.month`'s
  `places_week`, after errands), and who met whom that month (`work.met`);
- each month: every resident's state (health, standing, stress, goal, personality, skills, flags, memories,
  beliefs with their source, truth and confidence, open conditions), households (land, animals, food in
  person-months, debts), and relationships that differ from the starting values;
- every record in the window, the records they cite (followed back a few steps, so a "because" can be
  shown), and the consequence-ledger entries each record wrote.

Nothing is invented here. What the engine does not have (a position inside a place, a day of the week,
a market, woodland work, the neighbouring settlements' people) is not exported; the viewer draws those as
labelled scenery or leaves them out.

    python -m history_engine.people.visual --start 1066-08 --months 6 --out build/visual/ashford-1066.json
"""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict

from .society import load_pack, world_run
from .village import Village, fmt, parse_ym, ym
from . import work as W

SCALAR = (int, float, str, bool)


def _r(x, n=3):
    return round(x, n) if isinstance(x, float) else x


class Intern:
    """Memories and beliefs repeat month after month: keep each once, and per person only its index (and a
    memory's current weight, which fades)."""
    def __init__(self):
        self.items, self.ix = [], {}

    def __call__(self, d: dict) -> int:
        k = json.dumps(d, sort_keys=True, default=str)
        if k not in self.ix:
            self.ix[k] = len(self.items)
            self.items.append(d)
        return self.ix[k]


MEM, BEL = Intern(), Intern()


def _person(v, p, u):
    C = v.cons
    return {
        "id": p.id, "name": p.name, "sex": p.sex, "age": int(p.age(u)), "born": fmt(p.born),
        "household": p.household, "occupation": p.occupation, "role": p.role, "culture": p.culture,
        "incomer": p.incomer, "health": _r(p.health), "standing": _r(p.standing), "stress": _r(p.stress),
        "alive": p.alive(u), "died": fmt(p.died) if p.died is not None else None, "death_cause": p.death_cause,
        "away": p.away, "spouse": p.spouse, "parents": list(p.parents), "children": list(p.children),
        "goal": p.goal, "persona": {k: _r(x) for k, x in p.persona.items()},
        "skills": {k: _r(x) for k, x in p.skills.items()},
        "flags": {k: _r(x) for k, x in p.flags.items() if isinstance(x, SCALAR) and not k.endswith("#rec")},
        "flag_records": {k[:-4]: x for k, x in p.flags.items() if k.endswith("#rec")},
        "memories": [[MEM({"kind": m.kind, "about": m.about, "record": m.record, "when": fmt(m.unit),
                           "text": m.text, "true": m.true}), m.weight]
                     for m in sorted(p.memories, key=lambda m: -m.weight)],
        "beliefs": [BEL({"news": wid, "text": b["text"], "true": b["true"], "accepted": b["accepted"],
                         "confidence": b["confidence"], "source": b["source"], "from": b["from"],
                         "when": fmt(b["unit"]), "record": b["record"], "claims": b["claims"]})
                    for wid, b in p.beliefs.items()],
        "conditions": [{"kind": c.kind, "since": fmt(c.since), "record": c.record, "note": c.note}
                       for c in C.open_conditions() if c.subject == p.id],
        "fatigue": _r(p.counters.get("fatigue", 0.0)),
    }


def _houses(v, u):
    out = {}
    for hid, h in v.houses.items():
        ms = [m.id for m in v.members(hid) if m.alive(u)]
        head = v.head_of(hid)
        out[hid] = {"id": hid, "class": h.hh.cls, "head": head.id if head else None,
                    "name": (head.name + "'s household") if head else hid,
                    "members": ms, "land": _r(h["land"], 1), "animals": _r(h["animals"], 1),
                    "food_pm": _r(h["food"], 1), "silver_pm": _r(h["silver"], 1),
                    "tools": _r(h.get("tools", 1.0), 2),
                    "conditions": [{"kind": c.kind, "since": fmt(c.since), "record": c.record}
                                   for c in v.cons.open_conditions() if c.subject == hid]}
    return out


def _debts(v):
    return [{"debtor": d, "creditor": c, "amount_pm": x["amount"], "kind": x["kind"], "record": x["record"],
             "due": fmt(x["due"]) if x["due"] < 10 ** 8 else None} for (d, c), x in v.debts.items()]


def _rels(v):
    out = []
    for (a, b), r in v.rels.items():
        if abs(r["affection"]) >= 0.1 or r["rivalry"] >= 0.1 or abs(r["trust"] - 0.5) >= 0.1:
            out.append({"a": a, "b": b, "affection": _r(r["affection"]), "rivalry": _r(r["rivalry"]),
                        "trust": _r(r["trust"]), "last": r.get("last", "")})
    return out


def _record(r):
    return {"id": r.id, "when": fmt(r.unit), "unit": r.unit, "kind": r.kind, "category": r.category, "text": r.text,
            "actor": r.actor, "target": r.target, "cause": list(r.cause), "status": r.status,
            "situation": r.situation, "action": r.action, "why": r.why, "considered": r.considered,
            "not_taken": r.not_taken, "could_not": r.could_not, "response": r.response,
            "response_why": r.response_why, "outcome": r.outcome, "involved": list(r.involved),
            "acting_on": r.acting_on}


def neighbours(domesday: str | None, place: str, km: float = 8.0) -> list:
    """Domesday places within `km` of the village, with bearing and distance: drawn as scenery (the engine
    does not simulate their people). Empty when the evidence adapter's records are not here."""
    if not domesday or not os.path.exists(domesday):
        return []
    import math
    loc, names = {}, {}
    ents = os.path.join(os.path.dirname(domesday), "entities.jsonl")
    with open(ents) as f:
        for line in f:
            e = json.loads(line)
            if e.get("type") == "settlement":
                names[e["id"]] = e["name"]
    with open(domesday) as f:
        for line in f:
            if '"located_at"' not in line:
                continue
            r = json.loads(line)
            if r.get("predicate") == "located_at" and r.get("location"):
                loc[r["subject"]] = (r["location"]["lon"], r["location"]["lat"])
    if place not in loc:
        return []
    x0, y0 = loc[place]
    out = []
    for pid, (x, y) in loc.items():
        dx = (x - x0) * 111.32 * math.cos(math.radians(y0))
        dy = (y - y0) * 110.57
        d = math.hypot(dx, dy)
        if pid != place and 0.3 < d <= km and pid in names:
            out.append({"id": pid, "name": names[pid], "km": round(d, 1),
                        "bearing": round(math.degrees(math.atan2(dx, dy)) % 360)})
    return sorted(out, key=lambda n: n["km"])


def export(pack_name="england_1066", scenario="record", seed=1, start="1066-08", months=6,
           world_path="build/world.json", pick=None, domesday="auto") -> dict:
    MEM.__init__()
    BEL.__init__()
    pack = load_pack(pack_name)
    _, feed, _ = world_run(pack, scenario, seed, world_path, world_seed=1066, pick=pick, domesday=domesday)
    u0 = parse_ym(start)
    u1 = u0 + months - 1
    v = Village(pack, seed, 1066, [dict(x) for x in feed], end=None,
                pick=pick, domesday=domesday)
    v.end = u1                                       # the run stops at the window's last month
    weeks: list = []
    met: dict = {}
    months_out: list = []

    acts: dict = {}                                  # (unit, week, person) -> the activity they chose
    unable: dict = {}                                # (unit, person) -> why they could not work, and the record
    if v.work is not None:
        orig_enc, orig_util, orig_place, orig_unable = (v.work._encounters, v.work._utility, v.work._place,
                                                        v.work._unable)
        cur = {"wk": 0}

        def util(p, a, left, here, u, wk):
            cur["wk"] = wk
            return orig_util(p, a, left, here, u, wk)

        def place(a, p):
            if u0 <= v.now <= u1:
                acts[(v.now, cur["wk"], p.id)] = a["id"]
            return orig_place(a, p)

        def why_unable(p, u):
            r = orig_unable(p, u)
            if r and u0 <= u <= u1:
                unable[(u, p.id)] = [r[0], r[1]] if isinstance(r, (tuple, list)) else [str(r), None]
            return r
        v.work._utility, v.work._place, v.work._unable = util, place, why_unable

        def enc(u, places_week):                     # the weekly places, after errands, as the engine used them
            n = orig_enc(u, places_week)
            if u0 <= u <= u1:
                for wk, here in enumerate(places_week):
                    where = {}
                    for pl, ids in here.items():
                        for pid in ids:
                            where.setdefault(pid, []).append(pl)
                    weeks.append({"unit": u, "when": fmt(u), "week": wk + 1, "where": where,
                                  "activity": {pid: a for (uu, w, pid), a in acts.items() if uu == u and w == wk},
                                  "unable": {pid: r for (uu, pid), r in unable.items() if uu == u}})
                met[u] = {p: sorted(q) for p, q in v.work.met.items()}
            return n
        v.work._encounters = enc

    orig_upkeep = v.upkeep

    def upkeep(u):                                   # the month's last step: snapshot after it
        orig_upkeep(u)
        if u0 - 1 <= u <= u1:
            people = {p.id: _person(v, p, u) for p in v.people.values() if p.born <= u and
                      (p.died is None or p.died >= u0 - 1)}
            months_out.append({"unit": u, "when": fmt(u), "people": people, "houses": _houses(v, u),
                               "debts": _debts(v), "rels": _rels(v), "world": dict(v.world),
                               "lord": v.state.get("lord")})
    v.upkeep = upkeep
    v.run()

    by = {r.id: r for r in v.records}
    window = [r for r in v.records if u0 <= r.unit <= u1]
    keep, todo = {r.id for r in window}, [(c, 0) for r in window for c in r.cause]
    while todo:                                      # the causes behind the window's records, a few steps back
        x, d = todo.pop()
        if x in keep or d > 6:
            continue
        keep.add(x)
        if x in by:
            todo.extend((c, d + 1) for c in by[x].cause)
    records = [_record(by[x]) for x in sorted((i for i in keep if i in by), key=lambda i: (by[i].unit, int(i.split(":")[1])))]
    ledger = defaultdict(list)
    for e in v.cons.ledger:
        if e["record"] in keep:
            ledger[e["record"]].append({k: (_r(x) if isinstance(x, float) else x) for k, x in e.items()
                                        if isinstance(x, SCALAR) or x is None})
    news = {wid: {"id": wid, "text": w["text"], "short": w.get("short", ""), "claims": w.get("claims", {}),
                  "status": w.get("status", ""), "record": w.get("record"),
                  "rumour": (w.get("rumour") or {}).get("text", ""), "happened": fmt(w["unit"]), "unit": w["unit"],
                  "arrives": fmt(w["arrives"]), "channel": w.get("channel", "")}
            for wid, w in v.news.items()}
    roots = sorted({c for r in records for c in r["cause"] if c not in by})
    s = v.settlement
    return {
        "meta": {"pack": pack_name, "scenario": scenario, "seed": seed, "start": fmt(u0), "end": fmt(u1),
                 "village": v.vid, "settlement": s.id, "settlement_name": getattr(s, "name", v.vid),
                 "domesday": bool(v.domesday), "pick": v.pick, "weeks_per_month": W.WEEKS,
                 "days_per_week": W.DAYS, "records_total": len(v.records), "audit": v.audit[-5:],
                 "occupations": sorted(v.occupations)},
        "memories": MEM.items, "beliefs": BEL.items,
        "months": months_out, "weeks": weeks, "met": met, "records": records, "ledger": ledger,
        "news": news, "roots": roots, "neighbours": neighbours(v.domesday, s.id),
    }


def main(argv=None):  # noqa: D103
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pack", default="england_1066")
    ap.add_argument("--scenario", default="record")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--start", default="1066-08")
    ap.add_argument("--months", type=int, default=7)
    ap.add_argument("--world", default="build/world.json")
    ap.add_argument("--pick", default=None)
    ap.add_argument("--domesday", default="auto")
    ap.add_argument("--out", default="build/visual/ashford.json")
    a = ap.parse_args(argv)
    data = export(a.pack, a.scenario, a.seed, a.start, a.months, a.world, a.pick, a.domesday)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(data, f, separators=(",", ":"), default=str)
    print(f"{a.out}: {len(data['months'])} months, {len(data['weeks'])} weeks, {len(data['records'])} records, "
          f"{os.path.getsize(a.out) // 1024} KB")


if __name__ == "__main__":
    main()
