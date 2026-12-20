"""Feature-integration check: is each feature part of anyone's life, or only built?

A feature is complete when it changes what someone can know, wants, decides,
does or experiences later. Writing data or passing a unit test is not enough.
This check runs the village (several timelines and seeds, long runs) and asks
four questions of every feature the pack and the village code define:

- **trigger**: does the situation actually occur, how often per 1,000
  person-years, and how often is it detected but skipped (outranked or busy)?
- **decision**: does the feature change a choice? Counterfactual: the same
  person in the same situation with one thing changed (a belief removed or
  flipped, a goal swapped, a kind of memory forgotten, a trait moved, the
  personality they were born with, a flag cleared). The choice noise is fixed
  by key, so any difference comes from the change alone.
- **consequence**: when an action is resolved, does anything change in the
  world or in another person beyond bookkeeping?
- **persistence**: what an action leaves behind (a memory, a flag, a secret,
  a trait change) - is it read later, with a value that matters?

Plus wiring probes for the shared layers: does the harvest depend on who works
the land, do the simulations use the merged road and river graph, does news
reaching the village follow routes?

It reads the village and never changes how it runs: everything is observed by
wrapping functions for the length of a run and restoring them afterwards.

    python -m history_engine.people.featurecheck                    # 4 timelines x 3 seeds, 1060-1160 (~5 min on 4 cores)
    python -m history_engine.people.featurecheck --quick            # record, seed 1, 1060-1080 (~30 s)
    python -m history_engine.people.featurecheck --scenarios record --seeds 1 --end 1100-12 --out build/fc.json

Exit status is 1 when a feature FAILs that is not listed in `--allow`
(a file with one feature id per line), so known gaps can be listed and the
list only shrinks. Needs build/world.json for engine timelines; with
`--offline` it runs the village on an empty world feed (no network build).
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import json
import os
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

from . import generator, mind, resolver
from . import village as V

# ---------------------------------------------------------------- thresholds (one place to tune)

T = {
    "rare_per_1000py": 0.5,        # resolved less often than this per 1,000 person-years -> WARN
    "skipped_share": 0.6,          # detected but skipped (busy/outranked) more than this share -> WARN
    "cf_min_samples": 30,          # fewer counterfactual samples than this: not judged
    "cf_weak": 0.02,               # a feature that changes fewer than 2% of the decisions it could affect -> WARN
    "no_effect_share": 0.9,        # an action whose resolutions change nothing beyond bookkeeping this often -> WARN
    "drift_visible": 0.05,         # the story shows a trait change from this size up
    "cf_every": 7,                 # counterfactuals on every n-th decision (cost)
}
TRAIT_STEP = 0.25
BOOKKEEPING_FLAGS = re.compile(r"^(sit:|.*#rec$|last_birth$|left_record$|named_in_pack$|arrived$)")
GOALS = ("freedom", "revenge", "grow up", "safety", "land", "standing", "family", "quiet life")


# ---------------------------------------------------------------- what a person is, for comparison

def _flags(p):
    return {k: v for k, v in p.flags.items() if not BOOKKEEPING_FLAGS.match(k)}


def _snap(v, a, t, u):
    """Everything an action could lastingly change about the two people and their households."""
    def person(p):
        if p is None:
            return None
        mems = Counter((m.kind, m.about) for m in p.memories if m.kind != "experienced")
        return {"persona": dict(p.persona), "skills": dict(p.skills), "health": p.health, "stress": p.stress,
                "standing": p.standing, "away": p.away, "spouse": p.spouse, "died": p.died, "occupation": p.occupation,
                "household": p.household, "flags": _flags(p), "secrets": sorted(p.secrets), "mem": mems,
                "beliefs": sorted(p.beliefs), "goal": p.goal}

    def house(p):
        if p is None or p.household not in v.houses:
            return None
        h = v.houses[p.household]
        return {k: round(float(h.get(k, 0) or 0), 1) for k in ("land", "animals", "silver")} | {"food": round(h.food(), 1)}

    rel = None
    if a is not None and t is not None:
        r = v.rel(a.id, t.id)
        rel = {k: r.get(k) for k in ("affection", "trust", "rivalry")}
    debts = {k: round(d["amount"], 1) for k, d in v.debts.items()
             if a is not None and t is not None and set(k) & {a.household, t.household}}
    return {"a": person(a), "t": person(t), "ha": house(a), "ht": house(t), "rel": rel, "debts": debts,
            "people": len(v.people), "lord": v.state.get("lord")}


def _diff(x, y, prefix=""):
    out = []
    if isinstance(x, dict) and isinstance(y, dict):
        for k in set(x) | set(y):
            out += _diff(x.get(k), y.get(k), f"{prefix}.{k}" if prefix else str(k))
    elif x != y:
        out.append(prefix)
    return out


def _field(path):
    """a.persona.courage -> a.persona ; ha.food -> ha.food ; a.mem -> a.memory"""
    parts = path.split(".")
    if parts[0] in ("a", "t") and len(parts) > 1:
        return f"{parts[0]}.{'memory' if parts[1] == 'mem' else parts[1]}"
    return ".".join(parts[:2])


# ---------------------------------------------------------------- counterfactual re-decision

def _redecide(v, s_def, a, t, u, key):
    """What this person would do now, in this situation: None if the situation would not arise, else the action id."""
    ctx = V.Ctx(v, u, a, t)
    if not ctx.all(s_def.get("when")):
        return None
    if t is not None and not ctx.all(s_def.get("find_if")):
        return None
    opts = [v.pack["action"][x] | {"id": x} for x in s_def["actions"] if ctx.all(v.pack["action"][x].get("requires"))]
    if not opts:
        return None
    best, _, _ = mind.decide(v, a, opts, ctx, key)
    return best["id"]


def _mutations(v, a):
    """(feature id, mutated copy of the person) for every feature this person carries."""
    out = []
    for g in GOALS:
        if g != a.goal:
            out.append((f"goal:{a.goal}->{g}", "goal", dataclass_replace(a, goal=g)))
    tags = sorted({tg for b in a.beliefs.values() if b["accepted"] for tg in b["tags"]})
    for tg in tags:
        bs = {k: b for k, b in a.beliefs.items() if tg not in b["tags"]}
        out.append((f"belief:{tg}", "belief_removed", dataclass_replace(a, beliefs=bs)))
    claims = sorted({c for b in a.beliefs.values() if b["accepted"] for c, x in b["claims"].items() if x in (0, 1)})
    for c in claims:
        bs = {k: (b | {"claims": {**b["claims"], c: 1 - b["claims"][c]}}) if c in b["claims"] and b["claims"][c] in (0, 1)
              else b for k, b in a.beliefs.items()}
        out.append((f"claim:{c}", "belief_flipped", dataclass_replace(a, beliefs=bs)))
    for kind in sorted({m.kind for m in a.memories} - {"experienced"}):   # experienced = the person's own log
        out.append((f"memory:{kind}", "memory_forgotten", dataclass_replace(a, memories=[m for m in a.memories if m.kind != kind])))
    for d in sorted(a.persona):
        for sgn in (1, -1):
            pp = dict(a.persona)
            pp[d] = min(0.98, max(0.02, pp[d] + sgn * TRAIT_STEP))
            out.append((f"trait:{d}", "trait_moved", dataclass_replace(a, persona=pp)))
    if a.persona0 and any(abs(a.persona[k] - a.persona0.get(k, a.persona[k])) >= 0.005 for k in a.persona):
        out.append(("experience:personality", "born_personality", dataclass_replace(a, persona=dict(a.persona0))))
    for f in sorted(_flags(a)):
        fl = {k: x for k, x in a.flags.items() if k != f}
        out.append((f"flag:{f}", "flag_cleared", dataclass_replace(a, flags=fl)))
    for s in sorted(a.secrets):
        out.append((f"secret:{s}", "secret_gone", dataclass_replace(a, secrets={k: x for k, x in a.secrets.items() if k != s})))
    return out


def dataclass_replace(p, **kw):
    q = copy.copy(p)
    for k, x in kw.items():
        setattr(q, k, x)
    return q


# ---------------------------------------------------------------- the probe

class Probe:
    """Counts reads, writes, triggers, consequences and counterfactuals while a village runs."""

    def __init__(self, cf_every: int = T["cf_every"]):
        self.cf_every = cf_every
        self.mem_written, self.mem_read, self.mem_read_hit = Counter(), Counter(), Counter()
        self.paths, self.paths_true, self.unknown_paths = Counter(), Counter(), Counter()
        self.flag_reads, self.flag_true = Counter(), Counter()
        self.actions, self.changed, self.change_fields = Counter(), Counter(), defaultdict(Counter)
        self.cf_n, self.cf_changed, self.cf_vanished = Counter(), Counter(), Counter()
        self.cf_examples: dict = {}
        self.decisions = 0
        self._quiet = 0

    @contextlib.contextmanager
    def attached(self):
        saved = (mind.remember, mind.recall, mind.strongest, V.Ctx.get, resolver.resolve, V.Village.run)
        probe = self
        rem, rec, strg, get, resolve = saved[:5]

        def remember(p, kind, *a, **k):
            if not probe._quiet:
                probe.mem_written[kind] += 1
            return rem(p, kind, *a, **k)

        def recall(p, kind, about=None):
            x = rec(p, kind, about)
            if not probe._quiet:
                probe.mem_read[kind] += 1
                probe.mem_read_hit[kind] += x > 0
            return x

        def strongest(p, kind, about=None):
            x = strg(p, kind, about)
            if not probe._quiet:
                probe.mem_read[kind] += 1
                probe.mem_read_hit[kind] += x is not None
            return x

        def ctx_get(self, path):
            x = get(self, path)
            if not probe._quiet:
                probe.paths[path] += 1
                if isinstance(x, str) and x == path and not re.match(r"^-?[\d.]+$", path):
                    probe.unknown_paths[path] += 1
                try:
                    probe.paths_true[path] += bool(float(x))
                except (TypeError, ValueError):
                    probe.paths_true[path] += bool(x) and x != path
            return x

        def resolve_(v, sit, u):
            probe.decisions += 1
            if probe.cf_every and probe.decisions % probe.cf_every == 0:
                probe._counterfactuals(v, sit, u)
            before = _snap(v, sit.actor, sit.other, u)
            out = resolve(v, sit, u)
            if out is not None:
                after = _snap(v, sit.actor, sit.other, u)
                key = f"{sit.sid}|{out.action}"
                probe.actions[key] += 1
                fields = {_field(d) for d in _diff(before, after)}
                if fields:
                    probe.changed[key] += 1
                    probe.change_fields[key].update(fields)
            return out

        mind.remember, mind.recall, mind.strongest = remember, recall, strongest
        V.Ctx.get = ctx_get
        resolver.resolve = resolve_
        V.resolver.resolve = resolve_
        try:
            yield self
        finally:
            mind.remember, mind.recall, mind.strongest, V.Ctx.get, resolver.resolve, _ = saved
            V.resolver.resolve = resolve

    def _counterfactuals(self, v, sit, u):
        s_def = next(s for s in v.pack["situation"] if s["id"] == sit.sid)
        key = (sit.sid, sit.actor.id, u)
        self._quiet += 1
        try:
            base = _redecide(v, s_def, sit.actor, sit.other, u, key)
            if base is None:
                return
            seen_goal = False
            for fid, fam, a2 in _mutations(v, sit.actor):
                if fam == "goal":                       # one sample per decision for the goal family
                    if seen_goal:
                        continue
                    seen_goal = True
                    alts = [_redecide(v, s_def, dataclass_replace(sit.actor, goal=g), sit.other, u, key)
                            for g in GOALS if g != sit.actor.goal]
                    fid = f"goal:{sit.actor.goal}"
                    ch = [x for x in alts if x != base]
                    self._count(fid, fam, sit, base, ch[0] if ch else base)
                    continue
                self._count(fid, fam, sit, base, _redecide(v, s_def, a2, sit.other, u, key))
        finally:
            self._quiet -= 1

    def _count(self, fid, fam, sit, base, alt):
        self.cf_n[fid] += 1
        if alt != base:
            self.cf_changed[fid] += 1
            if alt is None:
                self.cf_vanished[fid] += 1
            self.cf_examples.setdefault(fid, f"{sit.sid}: {base} -> {alt or 'situation does not arise'}")


# ---------------------------------------------------------------- one run

def person_years(v):
    tot = 0
    for p in v.people.values():
        lo, hi = max(p.born, v.start), min(p.died if p.died is not None else v.end + 1, v.end + 1)
        tot += max(0, hi - lo)
    return tot / 12


def run_one(args):
    scenario, seed, end, offline, cf_every, busy_rule = args
    t0 = time.time()
    pack = V.load_pack("england_1066")
    if offline:
        feed = []
    else:
        from .society import world_run
        _, feed, _ = world_run(pack, scenario, seed)
    probe = Probe(cf_every)
    with probe.attached():
        params = {"busy_rule": busy_rule} if busy_rule else None
        v = V.Village(pack, seed, 1066, [dict(x) for x in feed], params=params, end=end).run()
    drift = []
    for p in v.people.values():
        if p.persona0 and (min(p.died or v.end, v.end) - p.born) / 12 >= 16:
            drift.append(sum(abs(p.persona[k] - p.persona0[k]) for k in p.persona))
    trait_moved = Counter(k for p in v.people.values() if p.persona0 for k in p.persona
                          if abs(p.persona[k] - p.persona0[k]) >= 0.005)
    trait_visible = Counter(k for p in v.people.values() if p.persona0 for k in p.persona
                            if abs(p.persona[k] - p.persona0[k]) >= T["drift_visible"])
    flags_set = Counter(k for p in v.people.values() for k in _flags(p))
    secrets = Counter(k for p in v.people.values() for k in p.secrets)
    return {
        "scenario": scenario, "seed": seed, "secs": round(time.time() - t0), "person_years": round(person_years(v)),
        "people": len(v.people), "decisions": probe.decisions,
        "sit_stats": {f"{a}|{b}": n for (a, b), n in v.sit_stats.items()},
        "actions": dict(probe.actions), "changed": dict(probe.changed),
        "change_fields": {k: dict(c) for k, c in probe.change_fields.items()},
        "mem_written": dict(probe.mem_written), "mem_read": dict(probe.mem_read), "mem_read_hit": dict(probe.mem_read_hit),
        "paths": {k: [probe.paths[k], probe.paths_true[k]] for k in probe.paths},
        "unknown_paths": dict(probe.unknown_paths),
        "cf_n": dict(probe.cf_n), "cf_changed": dict(probe.cf_changed), "cf_vanished": dict(probe.cf_vanished),
        "cf_examples": probe.cf_examples,
        "drift_adult": sorted(drift), "trait_moved": dict(trait_moved), "trait_visible": dict(trait_visible),
        "flags_set": dict(flags_set), "secrets": dict(secrets),
        "goals": dict(Counter(p.goal for p in v.people.values() if p.goal)),
        "cohorts": {k: {kk: c.get(kk) for kk in ("asked", "sent", "able")} | {"fate": c.get("fate")} for k, c in v.cohorts.items()},
    }


# ---------------------------------------------------------------- wiring probes (shared layers)

def probe_labour(pick="typical"):
    """Two copies of one household, one with a person fewer: does the harvest produce less?

    The household is the one whose land most needs hands (largest arable per person). Both copies start the
    harvest with empty stores and no store cap, so the store afterwards is the harvest net of seed, tithe and
    rent; eating is taken out by the empty store in both. Also reports how many households would lose
    harvest if one person left, which says how often labour can matter in this village at all."""
    from .. import settlements as S
    pack = V.load_pack("england_1066")
    v = V.Village(pack, 1, 1066, [], end="1060-01")
    fallow = S.param("fallow_share", v.pick)
    cands = [h for h in v.settlement.households if h.cls not in ("slave", "lord") and h.land_acres > 0 and len(h.people) >= 2]
    if not cands:
        return {"status": "SKIP", "why": "no household with land and 2+ people"}
    h = max(cands, key=lambda h: h.land_acres / len(h.people))
    has_labour = hasattr(h, "labour")
    bound = None
    if has_labour:
        ws, apw = S.param("worker_share", v.pick), S.param("acres_per_worker", v.pick)
        bound = sum(1 for x in cands if (len(x.people) - 1) * ws * apw < x.land_acres * (1 - fallow))
    real = S.param
    out = []
    try:
        S.param = lambda k, *a, **kw: 1e9 if k == "store_cap_years" else real(k, *a, **kw)
        for drop in (0, 1):
            e = copy.deepcopy(v.econ)
            hh = next(x for x in e.settlements[v.sid].households if x.id == h.id)
            if drop:
                hh.people = hh.people[:-1]
                hh.members = float(len(hh.people))
            hh.store_kg, hh.goods_kg = 0.0, 0.0
            e.keep_signals = False
            e.step_harvest(1060)
            out.append(round(hh.store_kg + hh.goods_kg, 1))
    finally:
        S.param = real
    same = abs(out[0] - out[1]) < 1.0
    return {"status": "FAIL" if same else "PASS", "household": h.id, "class": h.cls, "people": len(h.people),
            "land_acres": h.land_acres, "harvest_kg_all": out[0], "harvest_kg_one_fewer": out[1],
            "households_where_one_fewer_cuts_sowing": f"{bound}/{len(cands)}" if bound is not None else "no labour model",
            "why": "the harvest does not depend on who works the land" if same else "fewer hands, smaller harvest"}


def probe_graph(evdir="build/evidence"):
    """Does the graph the village's engine layer travels on hold the roads and rivers the evidence adapter built?"""
    import inspect
    try:
        from ..routes import Graph
        from . import society
    except ImportError as e:
        return {"status": "SKIP", "why": str(e)}
    if not os.path.isdir(evdir):
        return {"status": "SKIP", "why": f"no {evdir}"}
    if hasattr(Graph, "shared"):
        full = Graph.shared(evdir)
    else:
        from ..world import _routes_graph
        full = _routes_graph(evdir)
    src = inspect.getsource(society.engine_layer)
    uses_full = "Graph.shared" in src
    used = full if uses_full else Graph.load()
    a, b = (len(used.nodes), len(used.edges)), (len(full.nodes), len(full.edges))
    return {"status": "PASS" if a == b else "FAIL", "engine_layer_graph": a, "full_graph": b,
            "layers": getattr(full, "loaded", None),
            "why": "the village's engine layer uses the full map" if a == b else
            "people/society.engine_layer loads Graph.load() (the seed graph only)"}


def probe_news(world_path="build/world.json"):
    """Do news delays in the village feed follow routes, and does a month's resolution hide them?"""
    if not os.path.exists(world_path):
        return {"status": "SKIP", "why": f"no {world_path}"}
    from .. import news as N
    from ..routes import Graph
    from ..travel import Travel
    from .society import world_run
    pack = V.load_pack("england_1066")
    res, feed, _ = world_run(pack, "normandy", 1)
    world = json.load(open(world_path))
    here = (pack["pack"]["place"]["lon"], pack["pack"]["place"]["lat"])
    routed = {n["event"]: n for n in N.reaching(res.chronicle, world, here, statuses=("recorded", "alternative", "generated"),
                                                travel=Travel(Graph.load(), world))}
    items = [x for x in feed if "days" in x and x["id"] in routed]
    if not items:
        return {"status": "SKIP", "why": "no distant news in this run"}
    differ = sum(1 for x in items if x["days"] != routed[x["id"]]["days"])
    months = Counter(x["arrives"] - x["unit"] for x in items)
    return {"status": "FAIL" if differ else "PASS", "items": len(items), "days_differ_from_routes": differ,
            "delay_months": dict(months), "why": "feed.build calls news.reaching without travel (straight line)" if differ
            else "feed follows routes"}


# ---------------------------------------------------------------- reads in code (not through Ctx)

DECISION_CODE = ("generator.py", "resolver.py", "village.py", "mind.py", "econ.py")
DISPLAY_CODE = ("story.py", "views.py", "challenge.py")


def code_reads(folder=None):
    """Flags and memory kinds the village code reads directly: in decision code, or only for display."""
    folder = folder or os.path.dirname(__file__)
    out = {"flag": defaultdict(set), "memory": defaultdict(set)}
    for fn in DECISION_CODE + DISPLAY_CODE:
        path = os.path.join(folder, fn)
        if not os.path.exists(path):
            continue
        where = "decision" if fn in DECISION_CODE else "display"
        for line in open(path):
            for m in re.finditer(r'flags\.(?:get|pop)\("([a-z_]+)"|flags\["([a-z_]+)"\](?!\s*=[^=])', line):
                f = m.group(1) or m.group(2)
                if re.search(r'flags\["%s"\]\s*=[^=]' % f, line):
                    continue                    # a counter raising itself is not a read
                out["flag"][f].add(where)
            for m in re.finditer(r'kind\s*(?:==|in)\s*(\([^)]*\)|"[a-z_]+")', line):
                for k in re.findall(r'"([a-z_]+)"', m.group(1)):
                    out["memory"][k].add(where)
    return out


# ---------------------------------------------------------------- static pack audit

def static_audit(pack):
    """What the pack writes and what anything reads, and goals no action names."""
    P = re.compile(r"\b((?:a|t)\.(?:flag|secret|goal):[a-z_]+|(?:mem|memany)\.[a-z_]+|(?:know|believe)\.[a-z_]+)")
    reads = Counter()

    def scan(x):
        for s in (x if isinstance(x, list) else [x]):
            if isinstance(s, str):
                reads.update(P.findall(s))

    for s in pack["situation"]:
        for k in ("when", "find_if"):
            scan(s.get(k, []))
        scan(list(s.get("find_weight", {})) + list(s.get("urgency_from", {})))
        for m in s.get("modifier", []):
            scan(m["if"])

    acts_with_goals = set()

    def act(a):
        scan(a.get("requires", []))
        scan([k for k in a.get("appeal", {}) if "." in k])
        if a.get("goals"):
            acts_with_goals.update(a["goals"])
        for r in a.get("response", []):
            act(r)

    for a in pack["action"].values():
        act(a)
    tags_read = {r.split(".")[1] for r in reads if r.startswith(("know.", "believe."))}
    return {"actions_naming_goals": sorted(acts_with_goals),
            "goals_never_named": sorted(set(GOALS) - acts_with_goals - {r.split(":")[1] for r in reads if ".goal:" in r}),
            "news_tags_read": sorted(tags_read),
            "news_tags_never_read": sorted(set(pack.get("world_tags", [])) - tags_read)}


# ---------------------------------------------------------------- judging

def judge(runs, pack, probes, static, code=None):
    code = code or code_reads()
    agg = lambda key: sum((Counter(r[key]) for r in runs), Counter())
    py = sum(r["person_years"] for r in runs) or 1
    ss, acts, chg = agg("sit_stats"), agg("actions"), agg("changed")
    mw, mr, mh = agg("mem_written"), agg("mem_read"), agg("mem_read_hit")
    cfn, cfc, cfv = agg("cf_n"), agg("cf_changed"), agg("cf_vanished")
    fl, sec, unk = agg("flags_set"), agg("secrets"), agg("unknown_paths")
    paths = defaultdict(lambda: [0, 0])
    for r in runs:
        for k, (a, b) in r["paths"].items():
            paths[k][0] += a
            paths[k][1] += b
    ex = {}
    for r in runs:
        for k, x in r["cf_examples"].items():
            ex.setdefault(k, x)
    rows = []

    def row(fid, kind, test, status, measure, note=""):
        rows.append({"feature": fid, "kind": kind, "test": test, "status": status, "measure": measure, "note": note})

    # trigger: every situation
    for s in pack["situation"]:
        i = s["id"]
        d, o, b, res = (ss.get(f"{i}|{x}", 0) for x in ("detected", "outranked", "busy", "resolved"))
        rate = 1000 * res / py
        skipped = (o + b) / d if d else 0
        st = "FAIL" if d == 0 or res == 0 else "WARN" if rate < T["rare_per_1000py"] or skipped > T["skipped_share"] else "PASS"
        bad = [p for p in unk if any(p in c for c in s.get("when", []) + s.get("find_if", []))]
        row(f"situation:{i}", "situation", "trigger", st,
            f"{res} resolved ({rate:.1f}/1000 py), {d} detected, {o} outranked, {b} busy",
            ("condition reads an unknown path: " + ", ".join(bad)) if bad else "")
    # consequence: every action that was chosen; never-chosen actions under resolved situations
    for s in pack["situation"]:
        tot = sum(n for k, n in acts.items() if k.startswith(s["id"] + "|"))
        for a in s["actions"]:
            k = f"{s['id']}|{a}"
            n, c = acts.get(k, 0), chg.get(k, 0)
            if n == 0:
                if tot:
                    row(f"action:{k}", "action", "trigger", "WARN", f"never chosen in {tot} resolutions")
                continue
            none = 1 - c / n
            fields = Counter()
            for r in runs:
                fields.update(r["change_fields"].get(k, {}))
            row(f"action:{k}", "action", "consequence", "WARN" if none > T["no_effect_share"] else "PASS",
                f"{n} chosen, {c} changed something ({', '.join(f for f, _ in fields.most_common(4)) or 'nothing'})")
    # decision: counterfactual families
    fam = defaultdict(lambda: [0, 0, 0, None])
    for fid, n in cfn.items():
        f = fid.split("->")[0] if fid.startswith("goal:") else fid
        f = "goal" if f.startswith("goal:") else f
        fam[f][0] += n
        fam[f][1] += cfc.get(fid, 0)
        fam[f][2] += cfv.get(fid, 0)
        fam[f][3] = fam[f][3] or ex.get(fid)
    for f, (n, c, vanished, e) in sorted(fam.items()):
        if n < T["cf_min_samples"]:
            st = "INFO"
        elif c == 0:
            st = "FAIL"
        elif c / n < T["cf_weak"]:
            st = "WARN"
        else:
            st = "PASS"
        row(f, f.split(":")[0], "decision", st, f"changes {c} of {n} sampled decisions ({100 * c / n:.1f}%)"
            + (f"; {vanished} by removing the situation" if vanished else ""), e or "")
    for tg in static["news_tags_never_read"]:
        row(f"belief:{tg}", "belief", "decision", "FAIL", "no condition, requirement or appeal reads it")
    for g in static["goals_never_named"]:
        row(f"goal:{g}", "goal", "decision", "FAIL", "no action lists it in `goals` and no condition reads it")
    # persistence: memory kinds, flags, secrets, traits
    for k in sorted(set(mw) | set(mr)):
        if k == "experienced":
            continue
        w, rd, hit = mw.get(k, 0), mr.get(k, 0), mh.get(k, 0)
        cr = code["memory"].get(k, set())
        st = "WARN" if not w else "PASS" if hit or "decision" in cr else "INFO" if "display" in cr else "FAIL"
        note = "read directly by decision code" if "decision" in cr and not hit else \
            "shown in the story only, never read by a decision" if st == "INFO" else ""
        row(f"memory:{k}", "memory", "persistence", st, f"written {w}, read {rd}, read with a value {hit}", note)
    for f, n in sorted(fl.items()):
        reads = [(p, v) for p, v in paths.items() if p.endswith(f"flag:{f}")]
        rd, tr = sum(v[0] for _, v in reads), sum(v[1] for _, v in reads)
        cr = code["flag"].get(f, set())
        st = "PASS" if tr or "decision" in cr else "INFO" if "display" in cr else "FAIL"
        note = ("read by village code" if "decision" in cr else "shown in the story only" if cr else
                "nothing reads it") if not tr else ""
        row(f"flag:{f}", "flag", "persistence", st, f"set on {n} people, read by conditions {rd}, true {tr}", note)
    for s, n in sorted(sec.items()):
        reads = [(p, v) for p, v in paths.items() if p.endswith(f"secret:{s}")]
        tr = sum(v[1] for _, v in reads)
        row(f"secret:{s}", "secret", "persistence", "PASS" if tr else "FAIL", f"held by {n} people, found true {tr}")
    drift = [x for r in runs for x in r["drift_adult"]]
    if drift:
        med = statistics.median(drift)
        row("experience:personality", "trait", "persistence", "WARN" if med < T["drift_visible"] else "PASS",
            f"median adult lifetime change {med:.3f} over all traits; {sum(1 for x in drift if x >= 0.1)}/{len(drift)} reach 0.1")
    vis, moved = agg("trait_visible"), agg("trait_moved")
    for d in pack["personality"]["dimension"]:
        k = d["id"]
        row(f"trait-change:{k}", "trait", "persistence", "FAIL" if not moved.get(k) else "WARN" if not vis.get(k) else "PASS",
            f"moved for {moved.get(k, 0)} people, visibly (>= {T['drift_visible']}) for {vis.get(k, 0)}")
    for p, n in sorted(unk.items()):
        row(f"path:{p}", "path", "trigger", "FAIL", f"read {n} times, unknown to Ctx.get (always the literal string)")
    for name, pr in probes.items():
        row(f"wiring:{name}", "wiring", "consequence", pr["status"], json.dumps({k: x for k, x in pr.items() if k not in ("status", "why")}),
            pr.get("why", ""))
    return rows


def markdown(rows, meta):
    order = {"FAIL": 0, "WARN": 1, "INFO": 2, "PASS": 3, "SKIP": 4}
    c = Counter(r["status"] for r in rows)
    out = [f"# Feature-integration check\n", f"{meta}\n", ", ".join(f"{k} {c[k]}" for k in order if c[k]) + "\n",
           "| Status | Test | Feature | Measure | Note |", "| --- | --- | --- | --- | --- |"]
    for r in sorted(rows, key=lambda r: (order[r["status"]], r["test"], r["feature"])):
        out.append(f"| {r['status']} | {r['test']} | `{r['feature']}` | {r['measure']} | {r['note']} |".replace("\n", " "))
    return "\n".join(out) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m history_engine.people.featurecheck", description=__doc__.split("\n")[0])
    ap.add_argument("--scenarios", default="record,normandy,edward_1060,no_hastings")
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--end", default=None, help="YYYY-MM (default: the pack's end)")
    ap.add_argument("--quick", action="store_true", help="record, seed 1, to 1080-12")
    ap.add_argument("--offline", action="store_true", help="empty world feed: no build/world.json needed")
    ap.add_argument("--busy-rule", default=None)
    ap.add_argument("--cf-every", type=int, default=T["cf_every"], help="counterfactuals on every n-th decision (0 = off)")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--out", default="build/featurecheck")
    ap.add_argument("--allow", default=None, help="file of feature ids whose FAIL is known and accepted")
    a = ap.parse_args(argv)
    if a.quick:
        a.scenarios, a.seeds, a.end = "record", "1", a.end or "1080-12"
    jobs = [(sc, int(s), a.end, a.offline, a.cf_every, a.busy_rule) for sc in a.scenarios.split(",") for s in a.seeds.split(",")]
    t0 = time.time()
    if a.jobs > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(min(a.jobs, len(jobs))) as ex:
            runs = list(ex.map(run_one, jobs))
    else:
        runs = [run_one(j) for j in jobs]
    pack = V.load_pack("england_1066")
    probes = {"labour": probe_labour()}
    if not a.offline:
        probes["graph"] = probe_graph()
        probes["news"] = probe_news()
    static = static_audit(pack)
    rows = judge(runs, pack, probes, static)
    py = sum(r["person_years"] for r in runs)
    meta = (f"{len(runs)} runs ({a.scenarios}; seeds {a.seeds}; end {a.end or pack['pack']['end']}), "
            f"{py:,} person-years, {sum(r['decisions'] for r in runs):,} decisions, {round(time.time() - t0)} s")
    os.makedirs(a.out, exist_ok=True)
    json.dump({"meta": meta, "thresholds": T, "static": static, "probes": probes, "rows": rows,
               "runs": [{k: r[k] for k in ("scenario", "seed", "secs", "person_years", "people", "decisions", "cohorts", "goals")}
                        for r in runs]}, open(os.path.join(a.out, "featurecheck.json"), "w"), indent=1, default=str)
    md = markdown(rows, meta)
    open(os.path.join(a.out, "featurecheck.md"), "w").write(md)
    c = Counter(r["status"] for r in rows)
    print(meta)
    print(", ".join(f"{k} {n}" for k, n in c.most_common()))
    print(f"report: {a.out}/featurecheck.md")
    allowed = set(open(a.allow).read().split()) if a.allow and os.path.exists(a.allow) else set()
    fails = [r["feature"] for r in rows if r["status"] == "FAIL" and r["feature"] not in allowed]
    fixed = sorted(allowed - {r["feature"] for r in rows if r["status"] == "FAIL"})
    if fixed:
        print("no longer failing (remove from the allow list):", ", ".join(fixed))
    if fails:
        print(f"{len(fails)} FAIL not in the allow list:", ", ".join(fails[:20]) + (" ..." if len(fails) > 20 else ""))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
