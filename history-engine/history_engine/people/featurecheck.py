"""Feature-integration check: is each feature part of anyone's life, or only built?

A feature is complete when it changes what someone can know, wants, decides,
does or experiences later. Writing data or passing a unit test is not enough.
This check runs the village (several timelines and seeds, long runs) and puts
every state feature (memory kinds, flags, secrets, beliefs and claims, goals,
traits, relationships) on a ladder:

    L0 never written            L4 changes the chosen action
    L1 written, never read      L5 changes an outcome (the other choice has other effects,
    L2 read, changes no             or outcome code reads it with a value)
       decision                 L6 lasting consequence (a choice it changes writes state
    L3 starts or stops a            that itself reaches L3 or more)
       situation

The decision levels come from counterfactuals: the same person in the same
situation with one thing changed (a belief removed or flipped, a goal swapped,
a kind of memory forgotten, a trait moved, the personality they were born
with, a flag cleared, the relationship with the other party set to neutral).
The choice noise is fixed by key, so any difference comes from the change
alone. Rare situations are sampled on every decision until they have
`cf_floor` samples, then every `cf_every`-th.

Each feature is judged against its tier, not by how many decisions it moves:
core identity (traits, goals, relationships), strong experiences (grief,
betrayal, injury, love, debts), situational information (news, rumours,
summonses) and historical detail each have an expected band, and a feature
above its band is flagged as over-influential.

Also: triggers (how often each situation happens or is skipped), consequences
(what each chosen action changes), cross-system chains
(data/checks/chains.toml: each step must be caused, through recorded cause
links, by the step before), and wiring probes for the shared layers (labour,
route graph, news travel).

It reads the village and never changes how it runs: everything is observed by
wrapping functions for the length of a run and restoring them afterwards.

    python -m history_engine.people.featurecheck                    # 4 timelines x 3 seeds, 1060-1160
    python -m history_engine.people.featurecheck --quick            # record, seed 1, 1060-1080
    python -m history_engine.people.featurecheck --compare baseline/featurecheck-0e46e20.json
    python -m history_engine.people.featurecheck --freeze baseline/featurecheck-<commit>.json

Exit status is 1 when a feature FAILs that is not listed in `--allow`
(a file with one feature id per line), so known gaps can be listed and the
list only shrinks, and with `--fail-on-regression` when anything is worse
than the `--compare` baseline. Needs build/world.json for engine timelines;
with `--offline` it runs the village on an empty world feed.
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
    "cf_floor": 200,               # ... but on every decision of a situation until it has this many samples
    # expected share of the decisions a feature could touch that it changes, by tier (low, high)
    "tiers": {"core": (0.02, 0.40), "strong": (0.01, 0.40), "situational": (0.002, 0.20), "historical": (0.0, 0.10)},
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
        return {"persona": dict(p.persona), "skills": dict(p.skills), "health": p.health, "stress": p.stress,
                "standing": p.standing, "away": p.away, "spouse": p.spouse, "died": p.died, "occupation": p.occupation,
                "household": p.household, "flags": _flags(p), "secrets": {k: 1 for k in p.secrets},
                "mem": dict(Counter(m.kind for m in p.memories if m.kind != "experienced")),
                "mem_about": dict(Counter((m.kind, m.about) for m in p.memories if m.kind != "experienced")),
                "beliefs": {tg: 1 for b in p.beliefs.values() if b["accepted"] for tg in b["tags"]}, "goal": p.goal}

    def house(p):
        if p is None or p.household not in v.houses:
            return None
        h = v.houses[p.household]
        return {k: round(float(h.get(k, 0) or 0), 1) for k in ("land", "animals", "silver")} | {"food": round(h.food(), 1)}

    rel = None
    if a is not None and t is not None:
        key = (a.id, t.id) if a.id < t.id else (t.id, a.id)
        r = v.rels.get(key, {})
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
    """a.persona.courage -> a.persona ; ha.food -> ha.food ; a.mem.grief -> a.memory"""
    parts = path.split(".")
    if parts[0] in ("a", "t") and len(parts) > 1:
        return f"{parts[0]}.{'memory' if parts[1] in ('mem', 'mem_about') else parts[1]}"
    return ".".join(parts[:2])


def _feature(path):
    """The ladder feature a changed field is: a.mem.grief -> memory:grief, rel.trust -> rel:trust, ..."""
    parts = path.split(".")
    if parts[0] in ("a", "t") and len(parts) > 2:
        kind = {"mem": "memory", "flags": "flag", "secrets": "secret", "persona": "trait", "beliefs": "belief"}.get(parts[1])
        return f"{kind}:{parts[2]}" if kind else None
    if parts[0] in ("a", "t") and len(parts) == 2 and parts[1] == "goal":
        return "goal"
    if parts[0] == "rel" and len(parts) == 2:
        return f"rel:{parts[1]}"
    return None


# ---------------------------------------------------------------- counterfactual re-decision

ACTOR_POOLS = {"remembered", "comrade", "secret_partner"}    # pools that depend on what the actor remembers or hides


def _redecide(v, s_def, a, t, u, key):
    """What this person would do now, in this situation: None if the situation would not arise, else the action id."""
    ctx = V.Ctx(v, u, a, t)
    if not ctx.all(s_def.get("when")):
        return None
    if t is not None:
        if s_def.get("find") in ACTOR_POOLS and t.id not in {p.id for p in generator.pool(v, s_def["find"], a, u)}:
            return None                                  # e.g. no comrade memory: the old soldier has no one to meet
        if not ctx.all(s_def.get("find_if")):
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
    for tg in tags:                               # the tag only: one piece of news can carry several
        bs = {k: (b | {"tags": [x for x in b["tags"] if x != tg]}) if tg in b["tags"] else b for k, b in a.beliefs.items()}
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


REL_NEUTRAL = {"affection": 0.0, "trust": 0.5, "rivalry": 0.0}


# ---------------------------------------------------------------- the probe

class Watched(dict):
    """A person's flags or secrets that count every read (and whether the value was there) by phase."""

    __slots__ = ("probe", "kind", "_last")

    def __init__(self, probe, kind, data=()):
        super().__init__(data)
        self.probe, self.kind, self._last = probe, kind, None

    def _read(self, k, val):
        pr = self.probe
        if pr is None or pr._quiet or not isinstance(k, str) or BOOKKEEPING_FLAGS.match(k):
            return
        f = f"{self.kind}:{k}"
        pr.read(f, bool(val))
        self._last = (f, pr.phase, bool(val))

    def get(self, k, d=None):
        x = super().get(k, d)
        self._read(k, super().__contains__(k) and x)
        return x

    def __getitem__(self, k):
        x = super().__getitem__(k)
        self._read(k, x)
        return x

    def __contains__(self, k):
        x = super().__contains__(k)
        self._read(k, x)
        return x

    def pop(self, k, *d):
        had = super().__contains__(k)
        x = super().pop(k, *d)
        self._read(k, had and x)
        return x

    def __setitem__(self, k, x):
        pr = self.probe
        if pr is not None and not pr._quiet and isinstance(k, str) and not BOOKKEEPING_FLAGS.match(k):
            f = f"{self.kind}:{k}"
            if self._last and self._last[0] == f:        # x[k] = x.get(k, 0) + 1 raises a counter: not a read
                pr.unread(*self._last)
            pr.written[f] += 1
        self._last = None
        super().__setitem__(k, x)

    def __copy__(self):
        return Watched(self.probe, self.kind, self)

    def __deepcopy__(self, memo):
        return Watched(self.probe, self.kind, copy.deepcopy(dict(self), memo))

    def __reduce__(self):
        return (dict, (dict(self),))


class Probe:
    """Counts writes, reads (by phase), triggers, consequences and counterfactuals while a village runs.

    Phases: detect (the generator looking for situations), decide (a person choosing), outcome (the resolver
    applying the choice), world (everything else the village does in a month: battles, mortality, harvest)."""

    def __init__(self, cf_every: int = T["cf_every"], cf_floor: int = T["cf_floor"]):
        self.cf_every, self.cf_floor = cf_every, cf_floor
        self.written = Counter()
        self.reads = Counter()                    # (feature, phase) -> reads
        self.reads_true = Counter()               # (feature, phase) -> reads that found a value
        self.paths, self.unknown_paths = Counter(), Counter()
        self.actions, self.changed, self.change_fields = Counter(), Counter(), defaultdict(Counter)
        self.action_writes = defaultdict(Counter)  # situation|action -> ladder features it wrote
        self.cf_n, self.cf_changed, self.cf_vanished = Counter(), Counter(), Counter()
        self.cf_pairs = defaultdict(Counter)       # feature -> (situation, base action, alternative) -> n
        self.cf_by_sit = Counter()
        self.cf_examples: dict = {}
        self.decisions = 0
        self._quiet = 0
        self.phase = "world"

    def read(self, f, true, phase=None):
        ph = phase or self.phase
        self.reads[(f, ph)] += 1
        self.reads_true[(f, ph)] += true

    def unread(self, f, phase, true):
        self.reads[(f, phase)] -= 1
        self.reads_true[(f, phase)] -= true

    @contextlib.contextmanager
    def phased(self, name):
        old, self.phase = self.phase, name
        try:
            yield
        finally:
            self.phase = old

    @contextlib.contextmanager
    def attached(self):
        saved = (mind.remember, mind.recall, mind.strongest, mind.decide, V.Ctx.get, resolver.resolve,
                 generator.detect, V.Village.add, V.Village.belief)
        probe = self
        rem, rec, strg, dec, get, resolve, detect, add, belief = saved

        def remember(p, kind, *a, **k):
            if not probe._quiet:
                probe.written[f"memory:{kind}"] += 1
            return rem(p, kind, *a, **k)

        def recall(p, kind, about=None):
            x = rec(p, kind, about)
            if not probe._quiet:
                probe.read(f"memory:{kind}", x > 0)
            return x

        def strongest(p, kind, about=None):
            x = strg(p, kind, about)
            if not probe._quiet:
                probe.read(f"memory:{kind}", x is not None)
            return x

        def decide(v, actor, options, ctx, key):
            if not probe._quiet:
                with probe.phased("decide"):
                    gs = {g for o in options for g in o.get("goals", [])}
                    if gs:
                        probe.read("goal", actor.goal in gs)
                    for d in actor.persona:
                        probe.read(f"trait:{d}", True)
                    if actor.persona0 and actor.persona != actor.persona0:
                        probe.read("experience:personality", True)
                    return dec(v, actor, options, ctx, key)
            return dec(v, actor, options, ctx, key)

        def ctx_get(self, path):
            x = get(self, path)
            if not probe._quiet:
                probe.paths[path] += 1
                if isinstance(x, str) and x == path and not re.match(r"^-?[\d.]+$", path):
                    probe.unknown_paths[path] += 1
                head, _, rest = path.partition(".")
                if head == "rel" and rest in REL_NEUTRAL:
                    probe.read(f"rel:{rest}", abs(float(x) - REL_NEUTRAL[rest]) >= 0.05)
                elif head in ("a", "t") and rest.startswith("goal:"):
                    probe.read("goal", bool(x))
            return x

        def belief_(self, p, head, key):
            x = belief(self, p, head, key)
            if not probe._quiet:
                probe.read(f"{'belief' if head == 'know' else 'claim'}:{key}", bool(x))
            return x

        def detect_(v, u):
            with probe.phased("detect"):
                return detect(v, u)

        def add_(self, *a, **k):
            p = add(self, *a, **k)
            p.flags = Watched(probe, "flag", p.flags)
            p.secrets = Watched(probe, "secret", p.secrets)
            return p

        def resolve_(v, sit, u):
            probe.decisions += 1
            probe.cf_by_sit[sit.sid] += 1
            if probe.cf_every and (probe.cf_by_sit[sit.sid] <= probe.cf_floor or probe.decisions % probe.cf_every == 0):
                probe._counterfactuals(v, sit, u)
            before = _snap(v, sit.actor, sit.other, u)
            with probe.phased("outcome"):
                out = resolve(v, sit, u)
            if out is not None:
                after = _snap(v, sit.actor, sit.other, u)
                key = f"{sit.sid}|{out.action}"
                probe.actions[key] += 1
                diffs = _diff(before, after)
                fields = {_field(d) for d in diffs if ".mem_about" not in d}
                if fields:
                    probe.changed[key] += 1
                    probe.change_fields[key].update(fields)
                probe.action_writes[key].update({f for d in diffs if (f := _feature(d))})
                for d in diffs:                   # relationships and traits are written here, not through a dict
                    f = _feature(d)
                    if f and f.startswith(("rel:", "trait:")):
                        probe.written[f] += 1
            return out

        mind.remember, mind.recall, mind.strongest, mind.decide = remember, recall, strongest, decide
        V.Ctx.get = ctx_get
        V.Village.belief = belief_
        V.Village.add = add_
        generator.detect = detect_
        resolver.resolve = resolve_
        try:
            yield self
        finally:
            (mind.remember, mind.recall, mind.strongest, mind.decide, V.Ctx.get, resolver.resolve,
             generator.detect, V.Village.add, V.Village.belief) = saved

    def _counterfactuals(self, v, sit, u):
        s_def = next(s for s in v.pack["situation"] if s["id"] == sit.sid)
        key = (sit.sid, sit.actor.id, u)
        a, t = sit.actor, sit.other
        self._quiet += 1
        try:
            base = _redecide(v, s_def, a, t, u, key)
            if base is None:
                return
            seen_goal = False
            for fid, fam, a2 in _mutations(v, a):
                if fam == "goal":                       # one sample per decision for the goal family
                    if seen_goal:
                        continue
                    seen_goal = True
                    alts = [_redecide(v, s_def, dataclass_replace(a, goal=g), t, u, key) for g in GOALS if g != a.goal]
                    ch = [x for x in alts if x != base]
                    self._count("goal", sit, base, ch[0] if ch else base)
                    continue
                self._count(fid, sit, base, _redecide(v, s_def, a2, t, u, key))
            if t is not None:                           # the relationship with the other party, set back to neutral
                k = (a.id, t.id) if a.id < t.id else (t.id, a.id)
                r = v.rels.get(k)
                for dim, neutral in REL_NEUTRAL.items():
                    if r is None or abs(r[dim] - neutral) < 0.05:
                        continue
                    old = r[dim]
                    r[dim] = neutral
                    try:
                        alt = _redecide(v, s_def, a, t, u, key)
                    finally:
                        r[dim] = old
                    self._count(f"rel:{dim}", sit, base, alt)
        finally:
            self._quiet -= 1

    def _count(self, fid, sit, base, alt):
        self.cf_n[fid] += 1
        if alt != base:
            self.cf_changed[fid] += 1
            if alt is None:
                self.cf_vanished[fid] += 1
            else:
                self.cf_pairs[fid][(sit.sid, base, alt)] += 1
            self.cf_examples.setdefault(fid, f"{sit.sid}: {base} -> {alt or 'situation does not arise'}")


# ---------------------------------------------------------------- cross-system chains

CHAINS = os.path.join(os.path.dirname(__file__), "data", "checks", "chains.toml")


def load_chains(path=CHAINS):
    import tomllib
    return tomllib.loads(open(path).read())["chain"]


def _matches(rec, alt):
    for k, pat in alt.items():
        if k == "cause":
            if not any(re.search(pat, c) for c in rec.cause):
                return False
        elif not re.search(pat, str(getattr(rec, k, "") or "")):
            return False
    return True


def chains(v, defs):
    """For each chain: how often each step happens, how many step records are caused (within `hops` links) by a
    record of the step before, and how many first-step records lead all the way to the last step."""
    by = {r.id: r for r in v.records}
    kids = defaultdict(list)
    for r in v.records:
        for c in r.cause:
            kids[c].append(r.id)
    out = {}
    for ch in defs:
        hops = ch.get("hops", 4)
        steps = ch["steps"]
        hits = [{r.id for r in v.records if any(_matches(r, alt) for alt in st["any"])} for st in steps]
        # roots[rid] = first-step records this record descends from through the steps so far
        roots = {rid: {rid} for rid in hits[0]}
        linked = [len(hits[0])]
        for i in range(1, len(steps)):
            nxt = defaultdict(set)
            for rid, rs in roots.items():
                frontier, seen = [rid], {rid}
                for _ in range(hops):
                    new = []
                    for x in frontier:
                        for k in kids.get(x, ()):
                            if k not in seen:
                                seen.add(k)
                                new.append(k)
                    frontier = new
                    for k in new:
                        if k in hits[i]:
                            nxt[k] |= rs
                    if not frontier:
                        break
            roots = nxt
            linked.append(len(roots))
        done = set().union(*roots.values()) if roots else set()
        example = None
        if done:
            r0 = by[min(done, key=lambda x: int(x.split(":")[1]))]
            example = r0.text[:120]
        out[ch["id"]] = {"steps": [len(h) for h in hits], "linked": linked, "complete": len(done), "example": example}
    return out


# ---------------------------------------------------------------- one run

def person_years(v):
    tot = 0
    for p in v.people.values():
        lo, hi = max(p.born, v.start), min(p.died if p.died is not None else v.end + 1, v.end + 1)
        tot += max(0, hi - lo)
    return tot / 12


def run_one(args):
    scenario, seed, end, offline, cf_every, busy_rule = args[:6]
    cf_floor = args[6] if len(args) > 6 else T["cf_floor"]
    t0 = time.time()
    pack = V.load_pack("england_1066")
    if offline:
        feed = []
    else:
        from .society import world_run
        _, feed, _ = world_run(pack, scenario, seed)
    probe = Probe(cf_every, cf_floor)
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
    held = Counter()                              # what people carry at the end of the run
    for p in v.people.values():
        held.update(f"flag:{k}" for k in _flags(p))
        held.update(f"secret:{k}" for k in p.secrets)
        held.update({f"belief:{tg}" for b in p.beliefs.values() if b["accepted"] for tg in b["tags"]})
        held.update({f"claim:{c}" for b in p.beliefs.values() if b["accepted"] for c in b["claims"]})
        held.update({f"memory:{m.kind}" for m in p.memories})
        held.update(f"trait:{k}" for k in p.persona)
        if p.goal:
            held["goal"] += 1
        if p.persona0 and p.persona != p.persona0:
            held["experience:personality"] += 1
    for r in v.rels.values():
        held.update(f"rel:{k}" for k, n in REL_NEUTRAL.items() if abs(r.get(k, n) - n) >= 0.05)
    return {
        "scenario": scenario, "seed": seed, "secs": round(time.time() - t0), "person_years": round(person_years(v)),
        "people": len(v.people), "decisions": probe.decisions,
        "sit_stats": {f"{a}|{b}": n for (a, b), n in v.sit_stats.items()},
        "actions": dict(probe.actions), "changed": dict(probe.changed),
        "change_fields": {k: dict(c) for k, c in probe.change_fields.items()},
        "action_writes": {k: dict(c) for k, c in probe.action_writes.items()},
        "written": dict(probe.written), "held": dict(held),
        "reads": {f"{f}|{ph}": [n, probe.reads_true[(f, ph)]] for (f, ph), n in probe.reads.items() if n},
        "unknown_paths": dict(probe.unknown_paths),
        "cf_n": dict(probe.cf_n), "cf_changed": dict(probe.cf_changed), "cf_vanished": dict(probe.cf_vanished),
        "cf_pairs": {f: {"|".join(k): n for k, n in c.items()} for f, c in probe.cf_pairs.items()},
        "cf_examples": probe.cf_examples,
        "drift_adult": sorted(drift), "trait_moved": dict(trait_moved), "trait_visible": dict(trait_visible),
        "goals": dict(Counter(p.goal for p in v.people.values() if p.goal)),
        "chains": chains(v, load_chains()),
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


def probe_crew():
    """Does the village tell the economy who actually works each household's land (ages, health, skill, months away)?

    The shared economy can take a crew per household (`apply({"kind": "crew", ...})`, routes branch) and then a
    death, a man away at harvest or seized oxen cut what is sown. That only reaches village lives if the village
    sends its people as the crew."""
    from .. import settlements as S
    if not hasattr(S, "person_capacity"):
        return {"status": "SKIP", "why": "this economy has no crew model (settlements.person_capacity)"}
    folder = os.path.dirname(__file__)
    sends = [fn for fn in os.listdir(folder) if fn.endswith(".py") and fn != "featurecheck.py"
             and re.search(r"""["']kind["']\s*:\s*["']crew["']""", open(os.path.join(folder, fn)).read())]
    return {"status": "PASS" if sends else "FAIL", "sent_from": sends,
            "why": "the village sends its people as each household's crew" if sends else
            "the economy can count who works, but the village never sends a crew: deaths, levies and age do not change sowing"}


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


# ---------------------------------------------------------------- the integration ladder and tiers

LEVELS = ["L0 never written", "L1 written, never read", "L2 read, changes no decision",
          "L3 starts or stops a situation", "L4 changes the choice", "L5 changes an outcome", "L6 lasting consequence"]

STRONG_MEMORIES = {"grief", "grievance", "cheated", "love", "fear", "shame", "pride", "comrade", "gratitude"}
STRONG_FLAGS = {"maimed", "veteran", "dispossessed", "revenge", "returned", "freed", "thief"}
SITUATIONAL_MEMORIES = {"told", "witnessed", "suspects", "dismissed", "promise"}
SITUATIONAL_FLAGS = {"summons", "summoned", "hid_grain", "talked_about"}


def tier(f):
    """Core identity, strong experiences, situational information, historical detail."""
    kind, _, name = f.partition(":")
    if kind in ("trait", "goal", "rel", "experience"):
        return "core"
    if kind == "memory":
        return "strong" if name in STRONG_MEMORIES else "situational" if name in SITUATIONAL_MEMORIES else "historical"
    if kind == "flag":
        return "strong" if name in STRONG_FLAGS else "situational" if name in SITUATIONAL_FLAGS else "historical"
    if kind == "secret":
        return "strong"
    if kind in ("belief", "claim"):
        return "situational"
    return "historical"


_EFFECT_KEYS = ("effects", "response", "check", "success", "fail", "drift")


def _differs(pack, a, b):
    x, y = pack["action"].get(a, {}), pack["action"].get(b, {})
    return any(x.get(k) != y.get(k) for k in _EFFECT_KEYS)


def ladder(runs, pack):
    """Per state feature: how far up the ladder it gets, with the numbers behind it."""
    agg = lambda key: sum((Counter(r[key]) for r in runs), Counter())
    written, held = agg("written"), agg("held")
    cfn, cfc, cfv = agg("cf_n"), agg("cf_changed"), agg("cf_vanished")
    reads, reads_true = Counter(), Counter()
    for r in runs:
        for k, (n, t) in r["reads"].items():
            reads[k] += n
            reads_true[k] += t
    pairs = defaultdict(Counter)
    for r in runs:
        for f, c in r["cf_pairs"].items():
            pairs[f].update(c)
    aw = defaultdict(Counter)
    for r in runs:
        for k, c in r["action_writes"].items():
            aw[k].update(c)
    ex = {}
    for r in runs:
        for k, x in r["cf_examples"].items():
            ex.setdefault(k, x)
    feats = {k.rsplit("|", 1)[0] for k in reads} | set(written) | set(held) | set(cfn)
    feats = {f for f in feats if not f.startswith("goal:") and f != "memory:experienced"}   # experienced = own log
    out = {}
    for f in feats:
        by_phase = {ph: [reads.get(f"{f}|{ph}", 0), reads_true.get(f"{f}|{ph}", 0)]
                    for ph in ("detect", "decide", "outcome", "world")}
        rd = sum(x[0] for x in by_phase.values())
        out_true = by_phase["outcome"][1] + by_phase["world"][1]
        n, c, van = cfn.get(f, 0), cfc.get(f, 0), cfv.get(f, 0)
        w = max(written.get(f, 0), held.get(f, 0))     # news is learnt, not written through a dict: count holders
        lvl = 0 if not w else 1
        if rd and lvl:
            lvl = 2
        if van:
            lvl = 3
        if c - van > 0:
            lvl = 4
        effect = any(_differs(pack, b, a) for (_, b, a) in (k.split("|") for k in pairs[f]))
        if (lvl >= 4 and effect) or (lvl >= 2 and out_true):
            lvl = 5
        out[f] = {"level": lvl, "written": written.get(f, 0), "held": held.get(f, 0), "reads": rd, "by_phase": by_phase,
                  "outcome_reads": out_true, "n": n, "changed": c, "vanished": van, "pairs": pairs[f],
                  "example": ex.get(f, ""), "tier": tier(f)}
    for f, x in out.items():                     # L6: a choice it changes leaves something that itself matters
        if x["level"] < 4 or not x["pairs"]:
            continue
        acts = {f"{s}|{a}" for k in x["pairs"] for s, b, alt in [k.split("|")] for a in (b, alt)}
        left = Counter()
        for k in acts:
            left.update(g for g in aw.get(k, {}) if out.get(g, {}).get("level", 0) >= 3)
        if left:
            x["level"] = 6
            x["leaves"] = [g for g, _ in left.most_common(4)]
    return out


# ---------------------------------------------------------------- judging

def judge(runs, pack, probes, static, code=None):
    code = code or code_reads()
    agg = lambda key: sum((Counter(r[key]) for r in runs), Counter())
    py = sum(r["person_years"] for r in runs) or 1
    ss, acts, chg = agg("sit_stats"), agg("actions"), agg("changed")
    unk = agg("unknown_paths")
    rows = []

    def row(fid, kind, test, status, measure, note="", **extra):
        rows.append({"feature": fid, "kind": kind, "test": test, "status": status, "measure": measure, "note": note} | extra)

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
            ("condition reads an unknown path: " + ", ".join(bad)) if bad else "", freq=round(rate, 2))
    # consequence: every action that was chosen; never-chosen actions under resolved situations
    for s in pack["situation"]:
        tot = sum(n for k, n in acts.items() if k.startswith(s["id"] + "|"))
        for a in s["actions"]:
            k = f"{s['id']}|{a}"
            n, c = acts.get(k, 0), chg.get(k, 0)
            if n == 0:
                if tot:
                    row(f"action:{k}", "action", "trigger", "WARN", f"never chosen in {tot} resolutions", freq=0.0)
                continue
            none = 1 - c / n
            fields = Counter()
            for r in runs:
                fields.update(r["change_fields"].get(k, {}))
            row(f"action:{k}", "action", "consequence", "WARN" if none > T["no_effect_share"] else "PASS",
                f"{n} chosen, {c} changed something ({', '.join(f for f, _ in fields.most_common(4)) or 'nothing'})",
                freq=round(1000 * n / py, 2), rate=round(c / n, 3))
    # the ladder: every state feature, judged against its tier
    lad = ladder(runs, pack)
    for f, x in sorted(lad.items()):
        lvl, n, c, t = x["level"], x["n"], x["changed"], x["tier"]
        lo, hi = T["tiers"][t]
        rate = c / n if n else None
        ph = ", ".join(f"{p} {a[0]}/{a[1]}" for p, a in x["by_phase"].items() if a[0])
        measure = (f"{LEVELS[lvl]}; written {x['written']}, held at end {x['held']}, read {x['reads']} ({ph or 'never'})"
                   + (f"; changes {c} of {n} sampled decisions ({100 * rate:.1f}%)" if n else "; no sampled decision")
                   + (f", {x['vanished']} by starting or stopping the situation" if x["vanished"] else ""))
        kind = f.split(":")[0]
        cr = code[kind].get(f.split(":", 1)[-1], set()) if kind in code else set()
        choice = (c - x["vanished"]) / n if n else None     # over-influence counts changed choices only
        if lvl == 0:
            st, why = "INFO", "never written in these runs" + (f" (looked for {x['reads']} times)" if x["reads"] else "")
        elif lvl == 1:
            st, why = ("FAIL" if max(x["written"], x["held"]) >= 5 else "INFO"), "written, nothing reads it" + (
                " (shown in the story only)" if cr == {"display"} else "")
        elif lvl == 2:
            st, why = ("FAIL", "read, but no sampled decision changes without it") if n >= T["cf_min_samples"] else \
                ("INFO", f"read; too few chances to judge ({n} sampled decisions)")
        elif n >= T["cf_min_samples"] and choice > hi:
            st, why = "WARN", f"changes more choices than a {t} feature should (over {100 * hi:.0f}%)"
        elif n >= T["cf_min_samples"] and rate < lo and not x["outcome_reads"]:
            st, why = "WARN", f"weaker than a {t} feature should be (under {100 * lo:.1f}%)"
        else:
            st, why = "PASS", ""
        notes = [why] if why else []
        if x["outcome_reads"]:
            notes.append(f"read with a value by outcome code {x['outcome_reads']} times")
        if lvl == 3:
            notes.append("acts only by starting or stopping a situation")
        if x.get("leaves"):
            notes.append("its choices leave " + ", ".join(x["leaves"]))
        if x["example"]:
            notes.append(x["example"])
        row(f, kind, "ladder", st, measure, "; ".join(notes), level=lvl, tier=t,
            rate=round(rate, 4) if rate is not None else None, freq=round(1000 * x["written"] / py, 2))
    tier_sum = defaultdict(lambda: [0, 0, Counter()])
    for f, x in lad.items():
        s = tier_sum[x["tier"]]
        s[0] += x["n"]
        s[1] += x["changed"]
        s[2][x["level"]] += 1
    for t in ("core", "strong", "situational", "historical"):
        n, c, lv = tier_sum[t]
        lo, hi = T["tiers"][t]
        row(f"tier:{t}", "tier", "ladder", "INFO",
            f"{sum(lv.values())} features; levels " + ", ".join(f"L{k} {lv[k]}" for k in sorted(lv))
            + (f"; changes {c} of {n} sampled decisions ({100 * c / n:.1f}%)" if n else ""),
            f"expected band per feature {100 * lo:.1f}-{100 * hi:.0f}% of the decisions it could touch",
            rate=round(c / n, 4) if n else None)
    for tg in static["news_tags_never_read"]:
        if f"belief:{tg}" not in lad:
            row(f"belief:{tg}", "belief", "decision", "FAIL", "no condition, requirement or appeal reads it")
    for g in static["goals_never_named"]:
        row(f"goal:{g}", "goal", "decision", "FAIL", "no action lists it in `goals` and no condition reads it")
    # personality change from experience
    drift = [x for r in runs for x in r["drift_adult"]]
    if drift:
        med = statistics.median(drift)
        row("experience:drift", "trait", "persistence", "WARN" if med < T["drift_visible"] else "PASS",
            f"median adult lifetime change {med:.3f} over all traits; {sum(1 for x in drift if x >= 0.1)}/{len(drift)} reach 0.1",
            rate=round(med, 4))
    vis, moved = agg("trait_visible"), agg("trait_moved")
    for d in pack["personality"]["dimension"]:
        k = d["id"]
        row(f"trait-change:{k}", "trait", "persistence", "FAIL" if not moved.get(k) else "WARN" if not vis.get(k) else "PASS",
            f"moved for {moved.get(k, 0)} people, visibly (>= {T['drift_visible']}) for {vis.get(k, 0)}", freq=moved.get(k, 0))
    for p, n in sorted(unk.items()):
        row(f"path:{p}", "path", "trigger", "FAIL", f"read {n} times, unknown to Ctx.get (always the literal string)")
    # cross-system chains
    for ch in load_chains():
        steps = [sum(r["chains"][ch["id"]]["steps"][i] for r in runs) for i in range(len(ch["steps"]))]
        linked = [sum(r["chains"][ch["id"]]["linked"][i] for r in runs) for i in range(len(ch["steps"]))]
        done = sum(r["chains"][ch["id"]]["complete"] for r in runs)
        exm = next((r["chains"][ch["id"]]["example"] for r in runs if r["chains"][ch["id"]]["example"]), "")
        names = [s["name"] for s in ch["steps"]]
        if done:
            st, why = "PASS", f"e.g. starting from: {exm}"
        else:
            i = next(i for i, x in enumerate(linked) if x == 0)
            st = "FAIL"
            why = (f"MISSING mechanism: '{names[i]}' is never recorded" if steps[i] == 0 else
                   f"NO LINK: '{names[i]}' recorded {steps[i]} times, never caused by '{names[i - 1]}'")
        reach = next((i for i, x in enumerate(linked) if x == 0), len(linked))
        row(f"chain:{ch['id']}", "chain", "chain", st,
            f"complete {done} ({1000 * done / py:.2f}/1000 py), reaches step {reach}/{len(names)}; "
            + "; ".join(f"{nm}: {s} recorded, {l} linked" for nm, s, l in zip(names, steps, linked)),
            f"{ch.get('about', '')}. {why}", level=reach, freq=round(1000 * done / py, 3))
    for name, pr in probes.items():
        row(f"wiring:{name}", "wiring", "consequence", pr["status"], json.dumps({k: x for k, x in pr.items() if k not in ("status", "why")}),
            pr.get("why", ""))
    return rows


# ---------------------------------------------------------------- frozen baseline

RANK = {"PASS": 3, "INFO": 2, "WARN": 1, "FAIL": 0, "SKIP": 2}


def _git_head():
    import subprocess
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              cwd=os.path.dirname(__file__)).stdout.strip() or None
    except OSError:
        return None


def snapshot(rows, meta, config):
    import hashlib
    pack_sha = hashlib.sha256((V.PACKS / "england_1066.toml").read_bytes()).hexdigest()[:12]
    chains_sha = hashlib.sha256(open(CHAINS, "rb").read()).hexdigest()[:12]
    return {"commit": _git_head(), "pack_sha": pack_sha, "chains_sha": chains_sha, "config": config, "meta": meta,
            "thresholds": T,
            "features": {f"{r['test']}|{r['feature']}": {k: r.get(k) for k in ("status", "level", "rate", "freq", "measure")}
                         for r in rows}}


def compare(rows, base, config):
    """What moved against a frozen baseline: level, status, rate of decision change, frequency."""
    now = snapshot(rows, "", config)["features"]
    old = base["features"]
    better, worse, moved = [], [], []
    for k in sorted(set(now) | set(old)):
        a, b = old.get(k), now.get(k)
        if a is None or b is None:
            (better if b else worse).append((k, "new" if b else "gone", ""))
            continue
        la, lb = a.get("level"), b.get("level")
        if la is not None and lb is not None and la != lb:
            (better if lb > la else worse).append((k, f"level {la} -> {lb}", b["measure"]))
            continue
        if RANK[a["status"]] != RANK[b["status"]]:
            (better if RANK[b["status"]] > RANK[a["status"]] else worse).append((k, f"{a['status']} -> {b['status']}", b["measure"]))
            continue
        for fld, tol in (("rate", 0.25), ("freq", 0.25)):
            x, y = a.get(fld), b.get(fld)
            if x is not None and y is not None and abs(y - x) > tol * max(abs(x), 1e-9) and abs(y - x) > 0.002:
                moved.append((k, f"{fld} {x} -> {y}", ""))
                break
    same_config = base.get("config") == config
    return {"base": base.get("commit"), "base_pack": base.get("pack_sha"), "same_config": same_config,
            "better": better, "worse": worse, "moved": moved}


def compare_markdown(c):
    out = [f"## Against the frozen baseline ({c['base']}, pack {c['base_pack']})\n"]
    if not c["same_config"]:
        out.append("**The configurations differ from the baseline's; numbers are not comparable.**\n")
    out.append(f"{len(c['better'])} better, {len(c['worse'])} worse, {len(c['moved'])} moved by more than a quarter.\n")
    for title, xs in (("Worse", c["worse"]), ("Better", c["better"]), ("Moved", c["moved"])):
        if xs:
            out += [f"### {title}\n", "| Feature | Change | Now |", "| --- | --- | --- |"]
            out += [f"| `{k}` | {what} | {m[:160]} |" for k, what, m in xs]
            out.append("")
    return "\n".join(out) + "\n"


def markdown(rows, meta):
    order = {"FAIL": 0, "WARN": 1, "INFO": 2, "PASS": 3, "SKIP": 4}
    c = Counter(r["status"] for r in rows)
    lv = Counter(r["level"] for r in rows if r["test"] == "ladder" and r.get("level") is not None and r["kind"] != "tier")
    out = [f"# Feature-integration check\n", f"{meta}\n", ", ".join(f"{k} {c[k]}" for k in order if c[k]) + "\n",
           "Ladder: " + ", ".join(f"{LEVELS[k]}: {lv[k]}" for k in sorted(lv)) + "\n"]
    for test, title in (("ladder", "Integration ladder (state features, judged against their tier)"),
                        ("chain", "Cross-system chains"), ("trigger", "Triggers"),
                        ("consequence", "Consequences and wiring"), ("decision", "Never read or named"),
                        ("persistence", "Personality change from experience")):
        sel = [r for r in rows if r["test"] == test]
        if not sel:
            continue
        out += [f"## {title}\n", "| Status | Feature | Measure | Note |", "| --- | --- | --- | --- |"]
        for r in sorted(sel, key=lambda r: (order[r["status"]], -(r.get("level") or 0), r["feature"])):
            out.append(f"| {r['status']} | `{r['feature']}` | {r['measure']} | {r['note']} |".replace("\n", " "))
        out.append("")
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
    ap.add_argument("--cf-floor", type=int, default=T["cf_floor"], help="counterfactuals on every decision of a situation until it has this many")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--out", default="build/featurecheck")
    ap.add_argument("--allow", default=None, help="file of feature ids whose FAIL is known and accepted")
    ap.add_argument("--freeze", default=None, help="write this run as a baseline file")
    ap.add_argument("--compare", default=None, help="compare against a baseline file written by --freeze")
    ap.add_argument("--fail-on-regression", action="store_true", help="exit 1 when anything is worse than the baseline")
    a = ap.parse_args(argv)
    if a.quick:
        a.scenarios, a.seeds, a.end = "record", "1", a.end or "1080-12"
    config = {"scenarios": a.scenarios, "seeds": a.seeds, "end": a.end, "offline": a.offline, "busy_rule": a.busy_rule,
              "cf_every": a.cf_every, "cf_floor": a.cf_floor}
    jobs = [(sc, int(s), a.end, a.offline, a.cf_every, a.busy_rule, a.cf_floor)
            for sc in a.scenarios.split(",") for s in a.seeds.split(",")]
    t0 = time.time()
    if a.jobs > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(min(a.jobs, len(jobs))) as ex:
            runs = list(ex.map(run_one, jobs))
    else:
        runs = [run_one(j) for j in jobs]
    pack = V.load_pack("england_1066")
    probes = {"labour": probe_labour(), "crew": probe_crew()}
    if not a.offline:
        probes["graph"] = probe_graph()
        probes["news"] = probe_news()
    static = static_audit(pack)
    rows = judge(runs, pack, probes, static)
    py = sum(r["person_years"] for r in runs)
    meta = (f"{len(runs)} runs ({a.scenarios}; seeds {a.seeds}; end {a.end or pack['pack']['end']}), "
            f"{py:,} person-years, {sum(r['decisions'] for r in runs):,} decisions, {round(time.time() - t0)} s, "
            f"commit {_git_head()}")
    os.makedirs(a.out, exist_ok=True)
    md = markdown(rows, meta)
    cmp = None
    if a.compare:
        cmp = compare(rows, json.load(open(a.compare)), config)
        md += compare_markdown(cmp)
    json.dump({"meta": meta, "config": config, "thresholds": T, "static": static, "probes": probes, "rows": rows,
               "compare": cmp,
               "runs": [{k: r[k] for k in ("scenario", "seed", "secs", "person_years", "people", "decisions", "cohorts", "goals")}
                        for r in runs]}, open(os.path.join(a.out, "featurecheck.json"), "w"), indent=1, default=str)
    open(os.path.join(a.out, "featurecheck.md"), "w").write(md)
    if a.freeze:
        os.makedirs(os.path.dirname(a.freeze) or ".", exist_ok=True)
        json.dump(snapshot(rows, meta, config), open(a.freeze, "w"), indent=1, sort_keys=True)
        print(f"baseline written: {a.freeze}")
    c = Counter(r["status"] for r in rows)
    print(meta)
    print(", ".join(f"{k} {n}" for k, n in c.most_common()))
    print(f"report: {a.out}/featurecheck.md")
    if cmp:
        print(f"against baseline {cmp['base']}: {len(cmp['better'])} better, {len(cmp['worse'])} worse, {len(cmp['moved'])} moved"
              + ("" if cmp["same_config"] else " (different configuration)"))
        for k, what, _ in cmp["worse"][:20]:
            print(f"  worse: {k}: {what}")
    allowed = set(open(a.allow).read().split("\n")) if a.allow and os.path.exists(a.allow) else set()
    allowed = {x.strip() for x in allowed if x.strip() and not x.startswith("#")}
    fails = [r["feature"] for r in rows if r["status"] == "FAIL" and r["feature"] not in allowed]
    fixed = sorted(allowed - {r["feature"] for r in rows if r["status"] == "FAIL"})
    if fixed:
        print("no longer failing (remove from the allow list):", ", ".join(fixed))
    rc = 0
    if fails:
        print(f"{len(fails)} FAIL not in the allow list:", ", ".join(fails[:20]) + (" ..." if len(fails) > 20 else ""))
        rc = 1
    if cmp and a.fail_on_regression and cmp["worse"]:
        rc = 1
    return rc


if __name__ == "__main__":
    sys.exit(main())
