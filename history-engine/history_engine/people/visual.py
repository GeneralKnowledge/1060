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
from . import mind
from . import work as W

SCALAR = (int, float, str, bool)
PACKED = ("persona", "skills", "flags", "flag_records", "memories", "beliefs", "views", "children", "parents",
          "conditions")


def _r(x, n=3):
    return round(x, n) if isinstance(x, float) else x


class Intern:
    """Memories and beliefs repeat month after month: keep each once, and per person only its index (and a
    memory's current weight, which fades)."""
    def __init__(self):
        self.items, self.ix = [], {}

    def __call__(self, d) -> int:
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
                           "text": m.text, "true": m.true}), round(m.weight, 2)]
                     for m in sorted(p.memories, key=lambda m: -m.weight)],
        "beliefs": [BEL({"news": wid, "text": b["text"], "true": b["true"], "accepted": b["accepted"],
                         "confidence": b["confidence"], "source": b["source"], "from": b["from"],
                         "when": fmt(b["unit"]), "record": b["record"], "claims": b["claims"]})
                    for wid, b in p.beliefs.items()],
        "conditions": [{"kind": c.kind, "since": fmt(c.since), "record": c.record, "note": c.note}
                       for c in C.open_conditions() if c.subject == p.id],
        "fatigue": _r(p.counters.get("fatigue", 0.0)),
        "views": _views(v, p),
    }


def _views(v, p) -> list:
    """What this person thinks of others (thief, dangerous, not to be trusted, generous), read with the engine's
    own `mind.reputation`, which is what their choices read: [about, kind, strength, memory index]."""
    out = []
    kinds = sorted(v.pack.get("reputation", {}))
    for about in sorted({m.about for m in p.memories if m.about}):
        for kind in kinds:
            st, m = mind.reputation(v.pack, p, about, kind)
            if st >= 0.1 and m is not None:
                out.append([about, kind, round(st, 2), MEM({"kind": m.kind, "about": m.about, "record": m.record,
                                                  "when": fmt(m.unit), "text": m.text, "true": m.true})])
    return out


def _truth(v, u) -> dict:
    """The engine's truth that no one in the village reads when deciding: each person's secrets (a theft by
    night, an affair) and with whom. Shown only in the viewer's reality layer, never in a person's own panel."""
    out = {}
    for p in v.people.values():
        if p.secrets and p.born <= u:
            out[p.id] = {k: {"with": x.get("with"), "since": fmt(x["since"]) if x.get("since") is not None else None,
                             "record": x.get("record")} for k, x in p.secrets.items()}
    return out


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
           world_path="build/world.json", pick=None, domesday="auto", horizon=36, tests=12,
           focus="steal|accuse_at_court|watch_quietly", offline=False, households=None, end=None,
           params: dict | None = None) -> dict:
    """offline: no outside history (the generated world on its own); households: founding households (30 = the
    Village Completeness gate village); end: stop the run there (default: the pack's end)."""
    MEM.__init__()
    BEL.__init__()
    pack = load_pack(pack_name)
    if households:
        pack["population"]["households"] = households
    feed = [] if offline else world_run(pack, scenario, seed, world_path, world_seed=1066, pick=pick,
                                        domesday=domesday)[1]
    u0 = parse_ym(start)
    u1 = u0 + months - 1
    v = Village(pack, seed, 1066, [dict(x) for x in feed], end=end,
                pick=pick, domesday=domesday, params=params)
    # the run goes on to the pack's end: family lines (lineage()) need every generation; records past the window
    # are kept only up to `horizon` months after it, and the counterfactual runs stop there too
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

    tellings: list = []                              # word passed between people (Village.talk), as it happened
    last_rel: list = []
    orig_rel, orig_mem = v.rel, v.cons.memory

    def rel(a, b):                                   # talk() asks the listener's trust in the teller just before
        last_rel.append((a, b))                      # the listener remembers what was said: that names the teller
        del last_rel[:-3]
        return orig_rel(a, b)

    def memory(p, kind, about, record, weight, text, true=True):
        if kind.startswith("heard_") and u0 <= v.now <= u1:
            teller = next((b for a, b in reversed(last_rel) if a == p.id and b != about), None)
            tellings.append({"unit": v.now, "when": fmt(v.now), "teller": teller, "listener": p.id, "about": about,
                             "kind": kind[6:], "weight": _r(weight), "record": record})
        return orig_mem(p, kind, about, record, weight, text, true)
    v.rel, v.cons.memory = rel, memory

    orig_upkeep = v.upkeep

    def upkeep(u):                                   # the month's last step: snapshot after it
        orig_upkeep(u)
        if u0 - 1 <= u <= u1:
            people = {p.id: _person(v, p, u) for p in v.people.values() if p.born <= u and
                      (p.died is None or p.died >= u0 - 1)}
            months_out.append({"unit": u, "when": fmt(u), "people": people, "houses": _houses(v, u),
                               "debts": _debts(v), "rels": _rels(v), "world": dict(v.world),
                               "lord": v.state.get("lord"), "truth": _truth(v, u)})
            if getattr(v, "places", None) is not None:      # the village as world objects (Phase 1 step 2)
                months_out[-1]["places"] = json.loads(json.dumps(v.places.export()["objects"]))
                months_out[-1]["places_log"] = [e for e in v.places.log if e["unit"] == u]
                months_out[-1]["located"] = [list(x) for x in (v.work.located if v.work is not None else [])]
    v.upkeep = upkeep
    v.run()
    days = None
    if getattr(v, "days", None) is not None:          # day plans the run kept (params days_keep), as it planned them
        from history_engine.people.days import SUN
        days = {"start": v.start, "kept": v.days.kept, "conflicts": len(v.days.conflicts),
                "sun": {mo: list(rs) for mo, rs in SUN.items()}}   # the sunrise and sunset the plans were made with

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
    kids = defaultdict(list)
    for r in v.records:
        for c in r.cause:
            kids[c].append(r.id)
    later, front = set(), [r.id for r in window]     # what came of the window's records afterwards (cause links)
    for _ in range(4):
        front = [k for x in front for k in kids.get(x, ()) if k not in keep and k not in later
                 and u1 < by[k].unit <= u1 + horizon and by[k].category != "everyday"]
        later.update(front)
    keep |= later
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
    for r in records:
        r["later"] = r["id"] in later
    roots = sorted({c for r in records for c in r["cause"] if c not in by})
    tested = counterfactuals(pack, feed, seed, v, window, u1 + horizon, tests, pick, domesday, focus) \
        if tests else {}
    s = v.settlement
    objs = Intern()                                  # month after month most of a person is unchanged: keep each
    for mo in months_out:                            # value once (the viewer expands these on load)
        for pp in mo["people"].values():
            for k in PACKED:
                pp[k] = objs(pp[k])
    ids = Intern()                                   # relationships: a table of ids, and each month only the
    prev: dict = {}                                  # pairs that changed since the month before (null: gone)
    for mo in months_out:
        cur = {(r["a"], r["b"]): [r["affection"], r["rivalry"], r["trust"], r["last"]] for r in mo.pop("rels")}
        mo["rels_delta"] = [[ids(a), ids(b), *x] for (a, b), x in cur.items() if prev.get((a, b)) != x] + \
                           [[ids(a), ids(b), None] for (a, b) in prev if (a, b) not in cur]
        prev = cur
    return {
        "packed": list(PACKED), "objs": objs.items, "ids": ids.items,
        "meta": {"pack": pack_name, "scenario": scenario, "seed": seed, "start": fmt(u0), "end": fmt(u1),
                 "village": v.vid, "settlement": s.id, "settlement_name": getattr(s, "name", v.vid),
                 "domesday": bool(v.domesday), "pick": v.pick, "weeks_per_month": W.WEEKS,
                 "days_per_week": W.DAYS, "records_total": len(v.records), "audit": v.audit[-5:],
                 "occupations": sorted(v.occupations), "horizon": fmt(u1 + horizon)},
        "memories": MEM.items, "beliefs": BEL.items,
        "months": months_out, "weeks": weeks, "met": met, "records": records, "ledger": ledger,
        "news": news, "roots": roots, "neighbours": neighbours(v.domesday, s.id),
        "tellings": tellings, "tested": tested,
        "names": {p.id: p.name for p in v.people.values()},
        "lineage": lineage(v),
        "days": days,
    }


LIFE_SITUATIONS = {"inheritance", "widowed"}


def _leaving_actions(pack) -> set:
    """The pack's actions whose effects take someone out of the village (a `leave` effect)."""
    return {k for k, a in pack.get("action", {}).items()
            if any(str(e).startswith("leave ") for e in a.get("effects", a.get("do", [])))}


def lineage(v) -> dict:
    """Every person of the whole run, for following a family line across generations: birth, death and its
    cause, parents, children, last spouse, leaving (where and when, and the record), arrival from outside, the
    households they lived in year by year (the engine's yearly household state after each harvest), and the
    records of their life (births, marriages, deaths, leaving, coming home, inheritance, widowhood). The engine
    follows no one beyond the village: someone who leaves has no later life here, and an incomer's earlier family
    and home are not recorded (an incomer's "from <place>" byname is a name only)."""
    spans: dict = defaultdict(list)                  # person -> [[household, first year, last year], ...]
    for hid, hist in v.house_history.items():
        for x in hist:
            for pid in x["people"]:
                spans[pid].append((x["year"], hid))
    life: dict = defaultdict(list)
    recs: dict = {}
    leaving = _leaving_actions(v.pack)
    for r in v.records:
        if not ((r.kind == "life" and r.category not in ("relationships",)) or r.category == "family"
                or r.situation in LIFE_SITUATIONS or r.action in leaving):
            continue
        if r.category == "everyday" and "dies" not in r.text:
            continue
        who = {x for x in [r.actor, r.target, *r.involved] if x}
        for pid in who:
            life[pid].append(r.id)
        recs[r.id] = [r.unit, r.text]
    for p in v.people.values():
        for k in ("left_record", "married#rec"):
            rid = p.flags.get(k)
            if isinstance(rid, str) and rid not in recs:
                r = next((x for x in v.records if x.id == rid), None)
                if r:
                    recs[rid] = [r.unit, r.text]
                    life[p.id].append(rid)
    out = {}
    for p in v.people.values():
        sp, cur = [], None
        for y, hid in sorted(spans.get(p.id, [])):
            if cur and cur[0] == hid and y <= cur[2] + 1:
                cur[2] = y
            else:
                cur = [hid, y, y]
                sp.append(cur)
        out[p.id] = {"name": p.name, "sex": p.sex, "born": p.born, "died": p.died, "cause": p.death_cause,
                     "parents": list(p.parents), "children": list(p.children), "spouse": p.spouse,
                     "away": p.away, "away_since": p.away_since, "left": p.flags.get("left_record"),
                     "incomer": p.incomer, "arrived": p.flags.get("arrived"), "occupation": p.occupation,
                     "households": sp, "life": sorted(set(life.get(p.id, [])), key=lambda i: recs[i][0])}
    return {"people": out, "records": recs, "end": v.end}


def _key(r):
    return (r.unit, r.situation or r.category, r.action or r.kind, r.actor or "", r.target or "")


def _cf_run(args):
    from .capcheck import patched
    pack_name, feed, seed, end, pick, domesday, block = args
    with patched(block=block) as st:
        v = Village(load_pack(pack_name), seed, 1066, [dict(x) for x in feed], end=end, pick=pick,
                    domesday=domesday).run()
    return block, st["blocked"], [_key(r) + (r.id,) for r in v.records]


def counterfactuals(pack, feed, seed, v, window, end, n, pick, domesday, focus=None) -> dict:
    """Counterfactual support for the window's most consequential decisions: run the village again with that one
    choice taken away from that person in that month (capcheck.patched block=, everything else the same), and see
    which of the records that cite it (directly or through others) no longer happen. Compared with how many
    records about people with no link to it change anyway (the run's own drift once anything differs), so a
    consequence counts as counterfactually supported only when it vanishes well beyond that background.
    Everything not tested here is shown as untested, not as unsupported. `focus`: actions always tested (the
    thefts and accusations the viewer's reality-and-belief explorer is built on), on top of the `n` chosen."""
    from concurrent.futures import ProcessPoolExecutor
    from .featurecheck import _involves
    by = {r.id: r for r in v.records}
    kids = defaultdict(list)
    for r in v.records:
        for c in r.cause:
            kids[c].append(r.id)

    def desc(rid):
        seen, front = set(), [rid]
        for _ in range(6):
            front = [k for x in front for k in kids.get(x, ()) if k not in seen and by[k].unit <= end]
            seen.update(front)
        return seen
    cands = [r for r in window if r.kind == "decision" and r.actor and r.action and r.situation]
    cands = sorted(cands, key=lambda r: (-len(desc(r.id)), r.unit, r.id))
    picked, seen_sig = [], set()
    for r in cands:                                  # one test per (situation, action) kind first, then the rest
        if (r.situation, r.action) not in seen_sig and desc(r.id):
            picked.append(r)
            seen_sig.add((r.situation, r.action))
    for r in cands:
        if len(picked) >= n:
            break
        if r not in picked and desc(r.id):
            picked.append(r)
    picked = picked[:n]
    import re as _re0                                # and every decision the viewer's case explorer is built on
    picked += [r for r in cands if focus and _re0.fullmatch(focus, r.action) and r not in picked]
    import re as _re
    jobs = [(pack["pack"]["id"] if "id" in pack.get("pack", {}) else "england_1066", feed, seed, fmt_end(end), pick,
             domesday, ("^" + _re.escape(r.situation) + "$", r.actor, r.unit, "^" + _re.escape(r.action) + "$"))
            for r in picked]
    with ProcessPoolExecutor(max_workers=min(4, len(jobs) or 1)) as ex:
        res = list(ex.map(_cf_run, [(*j,) for j in [(jobs[0][0], feed, seed, fmt_end(end), pick, domesday, None)] + jobs]))
    base = set(k[:-1] for k in res[0][2])
    fact = {r.id: _key(r) for r in v.records if r.unit <= end}
    if set(fact.values()) - base:                    # the viewer's run and a plain run must agree
        drift = len(set(fact.values()) - base)
    else:
        drift = 0
    out = {}
    for r, (_, blocked, recs) in zip(picked, res[1:]):
        cf = set(k[:-1] for k in recs)
        d = desc(r.id)
        touched = set().union(*(_involves(by[k]) for k in d), _involves(r)) if d else _involves(r)
        gone = sorted(k for k in d if fact[k] not in cf)
        ctrl = [x for x in v.records if r.unit < x.unit <= end and not (_involves(x) & touched)
                and x.id not in d]
        ctrl_gone = sum(fact[x.id] not in cf for x in ctrl)
        bg = ctrl_gone / len(ctrl) if ctrl else 0.0
        share = len(gone) / len(d) if d else 0.0
        verdict = ("not tested: the choice could not be taken away" if not blocked else
                   "nothing cites it" if not d else
                   "supported" if share >= 0.5 and share >= bg + 0.3 else
                   "weak" if share > bg + 0.1 else "not supported")
        out[r.id] = {"record": r.id, "blocked": blocked, "action": r.action, "situation": r.situation,
                     "linked": len(d), "vanished": len(gone), "vanished_ids": gone,
                     "kept_ids": sorted(set(d) - set(gone)), "background": _r(bg), "controls": len(ctrl),
                     "verdict": verdict, "horizon": fmt(end), "drift_vs_plain_run": drift}
    return out


def fmt_end(u):
    y, m = ym(u)
    return f"{y:04d}-{m:02d}"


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
    ap.add_argument("--horizon", type=int, default=36, help="months to follow consequences past the window")
    ap.add_argument("--tests", type=int, default=12, help="counterfactual runs for the window's key decisions")
    ap.add_argument("--focus", default="steal|accuse_at_court|watch_quietly", help="actions always tested")
    ap.add_argument("--out", default="build/visual/ashford.json")
    a = ap.parse_args(argv)
    data = export(a.pack, a.scenario, a.seed, a.start, a.months, a.world, a.pick, a.domesday, a.horizon, a.tests, a.focus)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(data, f, separators=(",", ":"), default=str)
    print(f"{a.out}: {len(data['months'])} months, {len(data['weeks'])} weeks, {len(data['records'])} records, "
          f"{os.path.getsize(a.out) // 1024} KB")


if __name__ == "__main__":
    main()
