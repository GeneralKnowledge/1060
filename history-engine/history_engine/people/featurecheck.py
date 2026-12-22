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
from .personality import stable_rng

# ---------------------------------------------------------------- thresholds (one place to tune)

T = {
    "rare_per_1000py": 0.5,        # resolved less often than this per 1,000 person-years -> WARN
    "skipped_share": 0.6,          # detected but skipped (busy/outranked) more than this share -> WARN
    "cf_min_samples": 30,          # fewer counterfactual samples than this: not judged
    "cf_weak": 0.02,               # a feature that changes fewer than 2% of the decisions it could affect -> WARN
    "no_effect_share": 0.9,        # an action whose resolutions change nothing beyond bookkeeping this often -> WARN
    "drift_visible": 0.05,         # the story shows a trait change from this size up
    "cf_every": 7,                 # counterfactuals on every n-th decision (cost)
    "society_sample": 100,
    "cap_caused_min": 0.05,        # a capability "has consequences" when 5%+ of its records cause a later record
    "cap_reach_min": 0.02,         # and "propagates" when 2%+ reach other people and 2%+ last a year or more         # the 100-person experiment: residents followed per run (20+ years each)
    "lives_sample": 20,            # random residents followed per run
    "lives_min_years": 30,         # ... who live at least this long inside the run
    "lives_hops": 6,
    "continuity_min": 0.5,         # median share of a life's records caused by its own or close kin's earlier records
    "cross_system_min": 0.25,      # share of lives whose longest chain spans 10+ years and 3+ kinds of record
    "quality_min_changes": 20,     # fewer decision changes than this: quality not judged
    "direction_min": 0.65,         # share of classifiable changes that go the expected way
    "context_min": 0.5,            # share of a feature's changes inside its expected context
    "specificity_max": 0.5,        # change rate outside context / inside context
    "coherence_min": 0.8,
    "interaction_min": 0.01,       # share of decisions where A's effect depends on B
    "single_incident_max": 0.2,    # no single incident should move a trait more than this
    "single_share_max": 0.6,       # median share of a trait's change from its largest incident
    "swings_max": 0.05,
    "uniform_max": 0.5,            # share of experience kinds that change everyone identically
    "cf_floor": 200,               # ... but on every decision of a situation until it has this many samples
    # expected share of the decisions a feature could touch that it changes, by tier (low, high)
    "tiers": {"core": (0.02, 0.40), "strong": (0.01, 0.40), "situational": (0.002, 0.20), "historical": (0.0, 0.10)},
}
# Every change to a threshold above, with its reason (the user's rule: never move a bar just to go green).
THRESHOLD_LOG = [
    ("2026-12-21", "log started; no threshold has been changed to turn a row green since the 12-20 'don't weaken "
                   "the tests' rule. New measures (evidence labels, per-run spread, scenario tiers, role ladder) run "
                   "beside the old scoring and change no existing status", ""),
    ("2026-12-22", "capability:office expected band rare -> occasional (capabilities.toml)",
     "Reuben's decision: at about 4 appointments per 1,000 person-years (roughly 2-year reeve terms with "
     "reappointment, which he approved) the office no longer fits rare; the classification should describe what "
     "the simulation produces, not dictate what it may produce"),
]
# A capability's records should not come mostly from one run: the busiest run may hold at most this share
# (used only by the 'even' label and the reliable scenario tier, not by the old reliable stage).
EVEN_MAX_SHARE = 0.5
# A scenario is integrated only on its whole chain: at least this many critical links of its own, all shown
# (one isolated successful counterfactual must not promote a scenario; user review 2026-12-21).
MIN_CRITICAL_LINKS = 3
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


def _marks(v, sit, u) -> dict:
    """The marks a decision weighs on the other party: t.flag:x (the bearer's own flag, i.e. truth) or rep.x (what
    the decider believes of them). Key 'flag:x' / 'rep:x', value whether it is there for this decision."""
    keys = sorted({k for o in sit.options for k in (o.get("appeal") or {}) if k.startswith(("t.flag:", "rep."))})
    out = {}
    ctx = V.Ctx(v, u, sit.actor, sit.other)
    for k in keys:
        name = ("flag:" + k[7:]) if k.startswith("t.flag:") else ("rep:" + k[4:])
        try:
            out[name] = bool(ctx.get(k))
        except Exception:
            continue
    return out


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
            out.append((f"trait:{d}", "trait_up" if sgn > 0 else "trait_down", dataclass_replace(a, persona=pp)))
    if a.persona0 and any(abs(a.persona[k] - a.persona0.get(k, a.persona[k])) >= 0.005 for k in a.persona):
        out.append(("experience:personality", "born_personality", dataclass_replace(a, persona=dict(a.persona0))))
    for f in sorted(_flags(a)):
        fl = {k: x for k, x in a.flags.items() if k != f}
        out.append((f"flag:{f}", "flag_cleared", dataclass_replace(a, flags=fl)))
    for s in sorted(a.secrets):
        out.append((f"secret:{s}", "secret_gone", dataclass_replace(a, secrets={k: x for k, x in a.secrets.items() if k != s})))
    return out


def _mutate(p, fid):
    """One feature taken away (a trait lowered by TRAIT_STEP), for composing two changes; rel:* is set on the village."""
    kind, _, name = fid.partition(":")
    if kind == "memory":
        return dataclass_replace(p, memories=[m for m in p.memories if m.kind != name])
    if kind == "trait":
        return dataclass_replace(p, persona=p.persona | {name: max(0.02, p.persona[name] - TRAIT_STEP)})
    if kind == "flag":
        return dataclass_replace(p, flags={k: x for k, x in p.flags.items() if k != name})
    if kind == "secret":
        return dataclass_replace(p, secrets={k: x for k, x in p.secrets.items() if k != name})
    if kind == "belief":
        return dataclass_replace(p, beliefs={k: (b | {"tags": [x for x in b["tags"] if x != name]}) for k, b in p.beliefs.items()})
    return p


@contextlib.contextmanager
def _neutral(v, a, t, fids):
    """Set the relationship dimensions named in fids (rel:trust, ...) to neutral for the length of the block."""
    r = v.rels.get((a.id, t.id) if a.id < t.id else (t.id, a.id)) if t is not None else None
    old = {}
    for f in fids:
        if f.startswith("rel:") and r is not None:
            k = f[4:]
            old[k] = r[k]
            r[k] = REL_NEUTRAL[k]
    try:
        yield
    finally:
        for k, x in old.items():
            r[k] = x


EXPECT = os.path.join(os.path.dirname(__file__), "data", "checks", "expectations.toml")


def load_expectations(path=EXPECT):
    import tomllib
    d = tomllib.loads(open(path).read())
    feats = {f"{kind}:{name}": x for kind in ("trait", "memory", "flag", "belief", "rel", "secret", "claim")
             for name, x in d.get(kind, {}).items()}
    return feats, d.get("interaction", [])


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
        self.cf_sit_n, self.cf_sit_c = Counter(), Counter()       # (feature, situation) -> sampled / changed
        self.cf_dir = Counter()                                   # (feature, situation, more, less) -> n
        self.cf_age_n, self.cf_age_c = Counter(), Counter()       # (memory feature, age bucket)
        self.inter_n, self.inter_dep, self.inter_a, self.inter_a_wo = Counter(), Counter(), Counter(), Counter()
        self.incidents = defaultdict(list)                        # source|trait -> [delta]
        self.traj = defaultdict(list)                             # person|trait -> [(source, delta)]
        self.interactions = [(x["a"], x["b"]) for x in load_expectations()[1]]
        self.origin, self.jobs = {}, defaultdict(set)
        self.hh = {}                                              # year -> {person: household} (January)
        self.enemies, self.bonds = set(), set()
        self.tech = {}                                            # year -> {technique: [holders present]}
        self.offer = Counter()                                    # (situation, action) -> times offered
        self.rank_sits = defaultdict(Counter)                     # rank -> situation -> times offered
        self.rank_acts = defaultdict(set)                         # rank -> actions ever offered
        self.rank_years = Counter()                               # rank -> adult person-years present
        self.marks = Counter()            # (situation, flag, other party carries it, action): a mark's effect on treatment
        self.advance = []                 # (situation, person, month, action) for chances to rise: offered reeve, land
        self.reeve_events = []            # each reeve vacancy: candidates with the lord's score split, who was chosen
        self.offer_people = defaultdict(set)                      # (situation, action) -> people offered it                   # ever: rivalry 0.4+ / affection 0.5+ or married
        self.choices = []                                         # (situation, action, actor standing)
        self.truth_reads = Counter()                              # (path, phase): another person's secret read
        self.other_state = Counter()                              # (path, phase): another person's state read
        self.false_belief = Counter()                             # phase -> reads answered by a false belief
        self.false_belief_contra = 0                              # ... while someone in the household holds the truth
        self.false_memory = Counter()                             # phase -> memory reads answered by an untrue memory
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
        # where experience moves personality: Village.drift (PR 67 to 0e46e20) or activity.Consequences.drift (later)
        if hasattr(V.Village, "drift"):
            dhost = V.Village
        else:
            from . import activity
            dhost = activity.Consequences
        saved = (mind.remember, mind.recall, mind.strongest, mind.decide, V.Ctx.get, resolver.resolve,
                 generator.detect, V.Village.add, V.Village.belief, dhost.drift)
        probe = self
        rem, rec, strg, dec, get, resolve, detect, add, belief, drift = saved

        def remember(p, kind, *a, **k):
            if not probe._quiet:
                probe.written[f"memory:{kind}"] += 1
            return rem(p, kind, *a, **k)

        # reputation (mind.reputation, where it exists) reads memories by walking p.memories itself, so the
        # memory kinds it rests on are counted as read here, not only through recall/strongest
        rep = getattr(mind, "reputation", None)

        def reputation_(pack, p, about, kind):
            out = rep(pack, p, about, kind)
            if not probe._quiet:
                spec = pack.get("reputation", {}).get(kind, {})
                for k in list(spec.get("own", ())) + ["heard_" + kind, "name_" + kind]:
                    probe.read(f"memory:{k}", any(m.kind == k and m.about == about for m in p.memories))
            return out

        def recall(p, kind, about=None):
            x = rec(p, kind, about)
            if not probe._quiet:
                probe.read(f"memory:{kind}", x > 0)
                if x > 0 and any(not getattr(m, "true", True) for m in p.memories
                                 if m.kind == kind and (about is None or m.about == about)):
                    probe.false_memory[probe.phase] += 1
            return x

        def strongest(p, kind, about=None):
            x = strg(p, kind, about)
            if not probe._quiet:
                probe.read(f"memory:{kind}", x is not None)
                if x is not None and not getattr(x, "true", True):
                    probe.false_memory[probe.phase] += 1
            return x

        def decide(v, actor, options, ctx, key, detail=None):
            if not probe._quiet:
                with probe.phased("decide"):
                    gs = {g for o in options for g in o.get("goals", [])}
                    if gs:
                        probe.read("goal", actor.goal in gs)
                    for d in actor.persona:
                        probe.read(f"trait:{d}", True)
                    if actor.persona0 and actor.persona != actor.persona0:
                        probe.read("experience:personality", True)
                    return dec(v, actor, options, ctx, key, *([detail] if detail is not None else []))
            return dec(v, actor, options, ctx, key, *([detail] if detail is not None else []))

        def ctx_get(self, path):
            x = get(self, path)
            if not probe._quiet:
                probe.paths[path] += 1
                if isinstance(x, str) and x == path and not re.match(r"^-?[\d.]+$", path):
                    probe.unknown_paths[path] += 1
                head, _, rest = path.partition(".")
                if head in ("t", "th") and probe.phase in ("detect", "decide"):
                    if rest.startswith("secret:"):
                        probe.truth_reads[(path, probe.phase)] += 1
                    elif rest not in PUBLIC_STATE:
                        probe.other_state[(path, probe.phase)] += 1
                if head == "rel" and rest in REL_NEUTRAL:
                    probe.read(f"rel:{rest}", abs(float(x) - REL_NEUTRAL[rest]) >= 0.05)
                elif head in ("a", "t") and rest.startswith("goal:"):
                    probe.read("goal", bool(x))
            return x

        def belief_(self, p, head, key):
            x = belief(self, p, head, key)
            if not probe._quiet and x and isinstance(getattr(p, "beliefs", None), dict):
                sup = [b for b in p.beliefs.values() if isinstance(b, dict) and b.get("accepted")
                       and (key in b.get("tags", ()) or key in b.get("claims", {}))]
                if sup and all(not b.get("true", True) for b in sup):
                    probe.false_belief[probe.phase] += 1
                    wids = {w for w, b in p.beliefs.items() if b in sup}
                    if any(q.household == p.household and q.id != p.id and any(q.beliefs.get(w, {}).get("true") for w in wids)
                           for q in self.living(self.now)):
                        probe.false_belief_contra += 1
            if not probe._quiet:
                probe.read(f"{'belief' if head == 'know' else 'claim'}:{key}", bool(x))
            return x

        def drift_(self, p, table, key, *rest, **kw):
            before = dict(p.persona)
            out = drift(self, p, table, key, *rest, **kw)
            if not probe._quiet:
                for k in p.persona:
                    if p.persona[k] != before[k]:
                        probe.incident(f"experience:{key[0]}", p, k, p.persona[k] - before[k])
            return out

        def detect_(v, u):
            if V.ym(u)[1] == 1:                   # once a year: what everyone works at, and where they live
                probe.hh[V.ym(u)[0]] = {p.id: p.household for p in v.living(u)}
                for (x, y), r in v.rels.items():
                    if r.get("rivalry", 0) >= 0.4:
                        probe.enemies.update((x, y))
                    if r.get("affection", 0) >= 0.5:
                        probe.bonds.update((x, y))
                probe.bonds.update(p.id for p in v.living(u) if p.spouse)
                tk = defaultdict(list)
                for p in v.living(u):
                    for t in (getattr(p, "techniques", None) or {}):
                        tk[t].append(p.id)
                probe.tech[V.ym(u)[0]] = dict(tk)
                for p in v.living(u):
                    if p.age(u) >= 16:
                        probe.jobs[p.id].add(p.occupation)
                        if p.present(u):
                            probe.rank_years[_rank(v, p)] += 1     # adults present in January: person-years by rank
            with probe.phased("detect"):
                return detect(v, u)

        def add_(self, *a, **k):
            p = add(self, *a, **k)
            probe.origin[p.id] = {"household": p.household, "standing": p.standing, "land": None,
                                  "unit": getattr(self, "now", None)}
            p.flags = Watched(probe, "flag", p.flags)
            p.secrets = Watched(probe, "secret", p.secrets)
            return p

        def resolve_(v, sit, u):
            probe.decisions += 1
            probe.cf_by_sit[sit.sid] += 1
            rk = _rank(v, sit.actor)
            probe.rank_sits[rk][sit.sid] += 1
            for o in sit.options:
                probe.rank_acts[rk].add(o["id"])
                probe.offer[(sit.sid, o["id"])] += 1
                probe.offer_people[(sit.sid, o["id"])].add(sit.actor.id)
            if probe.cf_every and (probe.cf_by_sit[sit.sid] <= probe.cf_floor or probe.decisions % probe.cf_every == 0):
                probe._counterfactuals(v, sit, u)
            before = _snap(v, sit.actor, sit.other, u)
            marks_before = {}
            if sit.other is not None:             # read before the outcome, which may set it; not counted as reads
                probe._quiet += 1
                try:
                    marks_before = _marks(v, sit, u)
                finally:
                    probe._quiet -= 1
            with probe.phased("outcome"):
                out = resolve(v, sit, u)
            if out is not None:
                after = _snap(v, sit.actor, sit.other, u)
                key = f"{sit.sid}|{out.action}"
                probe.actions[key] += 1
                probe.choices.append((sit.sid, out.action, round(sit.actor.standing, 3)))
                if sit.sid in ADVANCE_SITS:
                    probe.advance.append((sit.sid, sit.actor.id, u, out.action))
                for f, had in marks_before.items():   # marks the decision weighs on the other party (t.flag:x)
                    probe.marks[(sit.sid, f, had, out.action)] += 1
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
                    if f and f.startswith("trait:"):
                        who, k = d.split(".")[0], f[6:]
                        x, y = before[who]["persona"][k], after[who]["persona"][k]
                        probe.incident(f"{key}" + ("" if who == "a" else " (other)"),
                                       sit.actor if who == "a" else sit.other, k, y - x)
            return out

        choose = getattr(V.Village, "choose_reeve", None)

        def choose_reeve_(v, u):
            ev = _reeve_vacancy(v, u) if choose is not None else None
            out = choose(v, u)
            if ev is not None:
                ev["chosen"] = v.state.get("reeve") if v.reeve() is not None else None
                probe.reeve_events.append(ev)
            return out
        if choose is not None:
            V.Village.choose_reeve = choose_reeve_
        mind.remember, mind.recall, mind.strongest, mind.decide = remember, recall, strongest, decide
        V.Ctx.get = ctx_get
        V.Village.belief = belief_
        V.Village.add = add_
        dhost.drift = drift_
        generator.detect = detect_
        resolver.resolve = resolve_
        if rep is not None:
            mind.reputation = reputation_
        try:
            yield self
        finally:
            if choose is not None:
                V.Village.choose_reeve = choose
            if rep is not None:
                mind.reputation = rep
            (mind.remember, mind.recall, mind.strongest, mind.decide, V.Ctx.get, resolver.resolve,
             generator.detect, V.Village.add, V.Village.belief, dhost.drift) = saved

    def incident(self, source, p, trait, delta):
        if abs(delta) < 1e-9:
            return
        self.incidents[f"{source}|{trait}"].append(round(delta, 4))
        self.traj[f"{p.id}|{trait}"].append((source, round(delta, 4)))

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
            present = set()
            for fid, fam, a2 in _mutations(v, a):
                present.add(fid)
                if fam == "goal":                       # one sample per decision for the goal family
                    if seen_goal:
                        continue
                    seen_goal = True
                    alts = [_redecide(v, s_def, dataclass_replace(a, goal=g), t, u, key) for g in GOALS if g != a.goal]
                    ch = [x for x in alts if x != base]
                    self._count("goal", sit, base, ch[0] if ch else base)
                    continue
                alt = _redecide(v, s_def, a2, t, u, key)
                self._count(fid, sit, base, alt, up=(fam == "trait_up"))
                if fam == "memory_forgotten":
                    age = (u - max(m.unit for m in a.memories if m.kind == fid[7:])) / 12
                    b = "under 1 year" if age < 1 else "1-5 years" if age < 5 else "5+ years"
                    self.cf_age_n[(fid, b)] += 1
                    self.cf_age_c[(fid, b)] += alt != base
            if t is not None:                           # the other party's flags (t.flag:*, e.g. a known poacher)
                for f in sorted(_flags(t)):
                    t2 = dataclass_replace(t, flags={k: x for k, x in t.flags.items() if k != f})
                    alt = _redecide(v, s_def, a, t2, u, key)
                    self._count(f"flag:{f}", sit, base, alt)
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
                    present.add(f"rel:{dim}")
            for fa, fb in self.interactions:              # does A's effect depend on B being there?
                if fa not in present or fb not in present:
                    continue
                with _neutral(v, a, t, [fa]):
                    alt_a = _redecide(v, s_def, _mutate(a, fa), t, u, key)
                with _neutral(v, a, t, [fb]):
                    alt_b = _redecide(v, s_def, _mutate(a, fb), t, u, key)
                with _neutral(v, a, t, [fa, fb]):
                    alt_ab = _redecide(v, s_def, _mutate(_mutate(a, fb), fa), t, u, key)
                k = f"{fa}|{fb}"
                self.inter_n[k] += 1
                self.inter_a[k] += alt_a != base
                self.inter_a_wo[k] += alt_ab != alt_b
                self.inter_dep[k] += (alt_a != base) != (alt_ab != alt_b)
        finally:
            self._quiet -= 1

    def _count(self, fid, sit, base, alt, up=False):
        self.cf_n[fid] += 1
        self.cf_sit_n[(fid, sit.sid)] += 1
        if alt != base:
            self.cf_sit_c[(fid, sit.sid)] += 1
            if alt is not None and fid != "goal":
                more, less = (alt, base) if up else (base, alt)
                self.cf_dir[(fid, sit.sid, more, less)] += 1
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


# ---------------------------------------------------------------- whole lives (causal continuity)

def _involves(r):
    return {x for x in [r.actor, r.target, *r.involved] if x}


def _best_path(v, order, causes, members):
    """Longest cause path counting records that involve `members`: (count, path of those records' ids).
    The path may pass through records that involve no one in `members` (a harvest, a battle)."""
    best, back = {}, {}
    for rid in order:
        top, arg = 0, None
        for c in causes[rid]:
            if best.get(c, 0) > top:
                top, arg = best[c], c
        best[rid] = top + bool(_involves(v._by[rid]) & members)
        back[rid] = arg
    if not best:
        return 0, []
    end = max(best, key=lambda k: best[k])
    path, x = [], end
    while x is not None:
        if _involves(v._by[x]) & members:
            path.append(x)
        x = back[x]
    return best[end], path[::-1]


def lives(v, n=T["lives_sample"], hops=6):
    """Follow random residents and whole families: is a life a chain of causes, or a list of things that happened?

    - continuity: share of the records in a person's life that are caused (within `hops` links) by an earlier
      record of their own life or their close kin's. A record whose causes are only chance counts as not continuing.
    - the longest causal chain through a life: how many of their records, over how many years, across how many
      kinds of record (economy, family, conflict, military, ...).
    - families: for each lineage (a founder, their descendants and spouses) with three generations in the run,
      whether one causal chain carries from one generation to the grandchildren's."""
    v._by = {r.id: r for r in v.records}
    order = [r.id for r in v.records]
    causes = {r.id: [c for c in r.cause if c in v._by] for r in v.records}
    mine = defaultdict(list)
    for r in v.records:
        for p in _involves(r):
            mine[p].append(r.id)
    years = lambda p: (min(p.died if p.died is not None else v.end, v.end) - max(p.born, v.start)) / 12
    elig = sorted(p.id for p in v.people.values() if years(p) >= T["lives_min_years"] and len(mine[p.id]) >= 5)
    pick = stable_rng(v.seed, "lives").sample(elig, min(n, len(elig)))
    out = []
    for pid in pick:
        p = v.people[pid]
        kin = {pid, *p.parents, *p.children} | ({p.spouse} if p.spouse else set()) | \
            {q.id for q in v.people.values() if set(q.parents) & set(p.parents)}
        kin_recs = {rid for k in kin for rid in mine[k]}
        recs = mine[pid][1:]                      # the first is usually their birth or arrival
        cont = 0
        for rid in recs:
            seen, frontier, hit = set(), [rid], False
            for _ in range(hops):
                frontier = [c for x in frontier for c in causes[x] if c not in seen]
                seen.update(frontier)
                if any(c in kin_recs for c in frontier):
                    hit = True
                    break
                if not frontier:
                    break
            cont += hit
        cnt, path = _best_path(v, order, causes, {pid})
        cats = {v._by[x].category for x in path}
        sits = [v._by[x].situation for x in path if v._by[x].situation]
        rep = sum(1 for a, b in zip(sits, sits[1:]) if a == b) / (len(sits) - 1) if len(sits) > 1 else 0
        span = (v._by[path[-1]].unit - v._by[path[0]].unit) / 12 if path else 0
        out.append({"person": pid, "name": p.name, "records": len(recs), "continuity": round(cont / len(recs), 3) if recs else 0,
                    "chain": cnt, "chain_years": round(span, 1), "chain_kinds": sorted(cats), "repeats": round(rep, 2),
                    "trace": [f"{V.fmt(v._by[x].unit)} {v._by[x].text[:110]}" for x in path][:14]})
    # families over generations
    gen = {}
    for p in sorted(v.people.values(), key=lambda q: q.born):
        ps = [gen[q] for q in p.parents if q in gen]
        gen[p.id] = (max(ps) + 1) if ps else 0
    roots = [p for p in v.people.values() if not any(q in v.people for q in p.parents) and p.children]
    fams, seen_sets = [], set()
    for r in roots:
        line, todo = {r.id: 0}, [r.id]
        while todo:
            x = todo.pop()
            for c in v.people[x].children:
                if c in v.people and c not in line:
                    line[c] = line[x] + 1
                    todo.append(c)
        if max(line.values()) < 2:
            continue
        key = frozenset(k for k, g in line.items() if g > 0)
        if key in seen_sets:
            continue
        seen_sets.add(key)
        members = set(line) | {v.people[x].spouse for x in line if v.people[x].spouse}
        lg = dict(line) | {v.people[x].spouse: line[x] for x in line if v.people[x].spouse}
        cnt, path = _best_path(v, order, causes, members)
        # generations count by who acts or is acted on, not by who lives in a household that went hungry
        gs = sorted({lg[m] for x in path for m in {v._by[x].actor, v._by[x].target} & members})
        fams.append({"root": r.id, "name": r.name, "people": len(members), "generations": max(line.values()) + 1,
                     "chain": cnt, "chain_generations": (gs[-1] - gs[0] + 1) if gs else 0,
                     "chain_years": round((v._by[path[-1]].unit - v._by[path[0]].unit) / 12, 1) if path else 0,
                     "chain_kinds": sorted({v._by[x].category for x in path}),
                     "trace": [f"{V.fmt(v._by[x].unit)} {v._by[x].text[:110]}" for x in path][:16]})
    del v._by
    return {"people": out, "families": fams}


# ---------------------------------------------------------------- personality and debts

def personality_summary(v, probe):
    """Each person's lifetime trait change, split into the incidents that made it.

    - explained: share of all lifetime change that recorded experiences account for
    - coherent: of clear changes (0.05+), the share whose direction is that of their largest single source
    - largest share: how much of a person's change on a trait came from one incident (resistance)
    - swings: trajectories that reverse direction three or more times (instability)
    - same for everyone: per kind of experience, whether everyone it touches changes by exactly the same amount"""
    tot = expl = 0.0
    clear = coherent = swings = n_traj = 0
    big_share, biggest = [], 0.0
    for p in v.people.values():
        if not p.persona0:
            continue
        for k in p.persona:
            net = p.persona[k] - p.persona0[k]
            inc = probe.traj.get(f"{p.id}|{k}", [])
            got = sum(d for _, d in inc)
            tot += abs(net)
            expl += min(abs(net), abs(got)) if net * got > 0 else 0.0
            if not inc:
                continue
            n_traj += 1
            by = Counter()
            for src, d in inc:
                by[src] += d
            dom = max(by.values(), key=abs)
            if abs(net) >= 0.05:
                clear += 1
                coherent += (net > 0) == (dom > 0)
            m = max(abs(d) for _, d in inc)
            biggest = max(biggest, m)
            if abs(got) >= 0.05:
                big_share.append(m / sum(abs(d) for _, d in inc))
            signs = [d > 0 for _, d in inc if abs(d) >= 0.01]
            swings += sum(1 for x, y in zip(signs, signs[1:]) if x != y) >= 3
    sources = {}
    for k, ds in probe.incidents.items():
        if len(ds) >= 10:
            sources[k] = [len(ds), round(statistics.mean(ds), 4), round(statistics.pstdev(ds), 4), len(set(ds))]
    return {"total_change": round(tot, 2), "explained": round(expl, 2), "clear": clear, "coherent": coherent,
            "trajectories": n_traj, "swings": swings, "largest_single": round(biggest, 3),
            "largest_share": sorted(round(x, 3) for x in big_share), "sources": sources}


DEBT_ACTIONS = re.compile(r"^(borrow|ask_help|ask_delay|work_off|sell_to_pay)$")


def debt_causes(v):
    """Why people borrowed: the roots each borrowing decision traces back to (a harvest, a shortage of hands, a lord's
    demand, a death, a battle) or only chance."""
    kinds, only_chance, n = Counter(), 0, 0
    deaths = {r.id for r in v.records if " dies " in r.text or "falls in the fighting" in r.text}
    via_death = 0
    by = {x.id: x for x in v.records}
    for r in v.records:
        if r.kind != "decision" or not DEBT_ACTIONS.match(r.action or ""):
            continue
        n += 1
        roots = v.trace(r.id)
        ks = set()
        for x in roots:
            if x.startswith("fact:"):
                ks.add("fact:" + x.split(":")[1])
            elif x.startswith("roll:"):
                ks.add("chance")
            elif x == "start":
                ks.add("founding state")
            else:
                ks.add("world event")
        kinds.update(ks)
        only_chance += ks <= {"chance", "founding state"}
        seen, todo = set(), [r.id]          # does a death lie on the way?
        while todo:
            x = todo.pop()
            if x in seen or x not in by:
                continue
            seen.add(x)
            todo.extend(by[x].cause)
        via_death += bool(seen & deaths)
    return {"n": n, "only_chance": only_chance, "via_death": via_death, "kinds": dict(kinds)}


# ---------------------------------------------------------------- capabilities (docs/people_capabilities.md)

CAPS = os.path.join(os.path.dirname(__file__), "data", "checks", "capabilities.toml")


def load_capabilities(path=CAPS, part="capability"):
    import tomllib
    return tomllib.loads(open(path).read())[part]


def _kids_index(v):
    kids = defaultdict(list)
    for r in v.records:
        for c in r.cause:
            kids[c].append(r.id)
    return kids


def _reach(start, nxt, hops):
    seen, frontier = set(), [start]
    for _ in range(hops):
        frontier = [k for x in frontier for k in nxt(x) if k not in seen]
        seen.update(frontier)
        if not frontier:
            break
    return seen


def opportunities(v, cap, probe):
    """For a chosen capability: how often its action was offered, to how many people, their person-years in the
    run (from 14), and how many choices took it. None for capabilities that are not a choice."""
    alts = [a for a in cap.get("any", []) if "action" in a]
    if not alts or probe is None:
        return None
    keys = [k for k in probe.offer if any(re.search(a["action"], k[1]) and re.search(a.get("situation", "."), k[0]) for a in alts)]
    people = set().union(*(probe.offer_people[k] for k in keys)) if keys else set()
    py = 0.0
    for pid in people:
        p = v.people.get(pid)
        if p:
            lo, hi = max(p.born + 14 * 12, v.start), min(p.died if p.died is not None else v.end, v.end)
            py += max(0, hi - lo) / 12
    taken = sum(1 for r in v.records if r.action and any(re.search(a["action"], r.action) and
                                                          re.search(a.get("situation", "."), r.situation or "") for a in alts))
    return {"offers": sum(probe.offer[k] for k in keys), "people": len(people), "eligible_py": round(py, 1), "taken": taken}


def capabilities(v, defs, hops=6, emergent_sample=1500, probe=None):
    """Per capability: [records, caused, reached others, lasted a year+, people, emergent].

    caused: some later record names it as a cause (within `hops` links); reached others: one of those involves
    someone the record did not; emergent: the record sits inside one causal chain (its causes and its
    consequences) spanning 3+ kinds of record and 3+ years. Emergent is counted on a sample of at most
    `emergent_sample` records and scaled up."""
    kids = _kids_index(v)
    by = {r.id: r for r in v.records}
    up = lambda x: [c for c in by[x].cause if c in by] if x in by else []
    down = lambda x: kids.get(x, ())
    out = {}
    for cap in defs:
        if not cap.get("any"):
            out[cap["id"]] = [0, 0, 0, 0, 0, 0, None]
            continue
        hits = [r for r in v.records if any(_matches(r, alt) for alt in cap["any"])]
        caused = others = later = 0
        for r in hits:
            seen = _reach(r.id, down, hops)
            if seen:
                mine = _involves(r)
                caused += 1
                others += any(_involves(by[k]) - mine for k in seen)
                later += any(by[k].unit - r.unit >= 12 for k in seen)
        sample = hits if len(hits) <= emergent_sample else stable_rng(v.seed, "emergent", cap["id"]).sample(hits, emergent_sample)
        em = 0
        for r in sample:
            seen, anc = _reach(r.id, down, hops), _reach(r.id, up, hops)
            if not seen or not anc:
                continue
            chain = seen | anc | {r.id}
            units = [by[k].unit for k in chain]
            em += len({by[k].category for k in chain}) >= 3 and max(units) - min(units) >= 36
        em = round(em * len(hits) / len(sample)) if sample else 0
        actors = {x for r in hits for x in ([r.actor] if r.actor else list(_involves(r)))}
        out[cap["id"]] = [len(hits), caused, others, later, len(actors), em, opportunities(v, cap, probe)]
    return out


LEAVE = re.compile(r"^(migrate|leave_for_town|run_away|join_retinue|flee_to_woods|take_to_woods|seek_own_holding)$")
SOCIETY = [("left_household", "left the household they started in"),
           ("left_village", "left the village (migrated, ran away, joined a retinue, fled)"),
           ("changed_occupation", "held two or more occupations"),
           ("lasting_relationship", "married or kept a close bond (affection 0.5+)"),
           ("local_law", "broke local law (theft, damage, violence, poaching, dues withheld, summons dodged)"),
           ("obligation", "breached an obligation (dues, debts, service, a master)"),
           ("condemned", "did something the community condemns (affair, slander, spreading gossip, insult)"),
           ("harm", "harmed someone (theft, damage, violence, slander, revenge, seizing goods)"),
           ("defiance", "acted with independence or defiance (left, resisted, refused a match, asked freedom)"),
           ("victim_local_law", "were the victim of someone breaking local law"),
           ("victim_harm", "were harmed by someone"),
           ("indebted", "borrowed or worked off a debt"),
           ("social_mobility", "rose or fell in standing by 0.15+ (economic and social position, not reputation)"),
           ("enemy", "made an enemy (rivalry 0.4+)"),
           ("reconciled", "reconciled with someone"),
           ("personality_change", "changed in personality (summed drift 0.3+)"),
           ("skill_growth", "grew in skill through practice"),
           ("multi_year_story", "hold one causal chain of 3+ years through 3+ kinds of record")]
SOCIETY_UNMEASURABLE = {"skill_growth": "the village has no skill state that practice raises; not measurable yet"}


def society(v, probe, n=T["society_sample"], conduct=None, short_years=20):
    """The 100-person experiment as a cohort: up to `n` residents aged 16+ who are in the village when the run
    starts, picked then, and followed until death, leaving the village, or the end. Survivors are not favoured.
    Per measure: how many had it, and how many of those without it were observed under `short_years` years
    (an absence that may only be incomplete observation)."""
    conduct = conduct or load_capabilities(part="conduct")
    cre = {k: re.compile(x) for k, x in conduct.items()}
    start, end = v.start, v.end
    elig = sorted(pid for pid, o in probe.origin.items()
                  if (o.get("unit") is None or o["unit"] <= start) and pid in v.people
                  and v.people[pid].age(start) >= 16)
    pick = stable_rng(v.seed, "society").sample(elig, min(n, len(elig)))
    acts, targ, invl = defaultdict(list), defaultdict(list), defaultdict(list)
    for r in v.records:
        if r.actor:
            acts[r.actor].append(r)
        if r.target:
            targ[r.target].append(r)
        for x in _involves(r):
            invl[x].append(r.unit)
    v._by = {r.id: r for r in v.records}
    order = [r.id for r in v.records]
    causes = {r.id: [c for c in r.cause if c in v._by] for r in v.records}
    had, short = Counter(), Counter()
    exposure, died, ages, left, present = 0.0, 0, [], 0, 0
    for pid in pick:
        p = v.people[pid]
        o = probe.origin.get(pid, {})
        mine = acts[pid]
        gone = [r.unit for r in mine if LEAVE.match(r.action or "")]
        if gone or (p.away is not None and (p.died is None or p.died > end)):
            until = min(gone) if gone else (max(invl[pid]) if invl[pid] else start)
            left += 1
        elif p.died is not None and p.died <= end:
            until = p.died
            died += 1
            ages.append(p.age(p.died))
        else:
            until = end
            present += 1
        yrs = max(0, until - start) / 12
        exposure += yrs
        a = lambda rx, xs: any(rx.match(r.action or "") for r in xs)
        m = {
            "left_household": p.household != o.get("household", p.household),
            "left_village": bool(gone) or p.away not in (None,),
            "changed_occupation": len(probe.jobs.get(pid, set()) - {"child"}) >= 2,
            "lasting_relationship": pid in probe.bonds or bool(p.spouse) or any(r["affection"] >= 0.5 for k, r in v.rels.items() if pid in k),
            **{k: a(rx, mine) for k, rx in cre.items()},
            "victim_local_law": a(cre["local_law"], targ[pid]),
            "victim_harm": a(cre["harm"], targ[pid]),
            "indebted": any((r.action or "") in ("borrow", "work_off", "ask_delay") for r in mine),
            "social_mobility": abs(p.standing - o.get("standing", p.standing)) >= 0.15,
            "enemy": pid in probe.enemies or any(r["rivalry"] >= 0.4 for k, r in v.rels.items() if pid in k),
            "reconciled": any((r.action or "") in ("reconcile", "make_peace", "forgive", "seek_mediation") for r in mine),
            "personality_change": bool(p.persona0) and sum(abs(p.persona[k] - p.persona0[k]) for k in p.persona) >= 0.3,
            "skill_growth": False,
        }
        cnt, path = _best_path(v, order, causes, {pid})
        m["multi_year_story"] = bool(path) and (v._by[path[-1]].unit - v._by[path[0]].unit) >= 36 and \
            len({v._by[x].category for x in path}) >= 3
        for k, x in m.items():
            had[k] += bool(x)
            short[k] += (not x) and yrs < short_years
    del v._by
    return {"people": len(pick), "eligible": len(elig), "exposure_years": round(exposure, 1), "died": died,
            "death_age_median": statistics.median(ages) if ages else None, "left": left, "present_end": present,
            "had": dict(had), "short": dict(short)}


def interactions(v, defs, probe, hops=6):
    """Per interaction: A events (one per person or household per window), how many were followed by B within
    the window, the same for matched controls, and how many A-then-B pairs are linked by causes."""
    by = {r.id: r for r in v.records}
    kids = _kids_index(v)
    out = {}
    hh_at = lambda pid, u: probe.hh.get(V.ym(u)[0], {}).get(pid)
    def members(pid, u):
        h = hh_at(pid, u)
        if h is None:
            return {pid}
        return {x for x, hx in probe.hh.get(V.ym(u)[0], {}).items() if hx == h}
    for d in defs:
        if d.get("special") == "shortage_by_standing":
            rx = re.compile(d["situations"])
            out[d["id"]] = [(s, a, st) for s, a, st in probe.choices if rx.match(s)]
            continue
        a_recs = [r for r in v.records if any(_matches(r, alt) for alt in d["a"])]
        b_recs = [r for r in v.records if any(_matches(r, alt) for alt in d["b"])]
        bmode, win = d.get("a_who", "actor"), d.get("months", 12)
        bidx = defaultdict(list)
        for r in b_recs:
            for x in ([r.actor] if bmode != "household" and r.actor else _involves(r)):
                bidx[x].append(r)
        def who(r):
            if bmode == "actor":
                return {r.actor} if r.actor else set()
            if bmode == "target":
                return {r.target} if r.target else set()
            base = r.actor or next(iter(_involves(r)), None)
            return members(base, r.unit) if base else set()
        def b_after(ws, u):
            return [b for x in ws for b in bidx.get(x, ()) if u < b.unit <= u + win]
        last = {}
        n = na = nc = nb = linked = 0
        rng = stable_rng(v.seed, "interaction", d["id"])
        for r in a_recs:
            ws = who(r)
            if not ws or r.unit + win > v.end:
                continue
            key = frozenset(ws)
            if key in last and r.unit - last[key] < win:
                continue
            last[key] = r.unit
            n += 1
            bs = b_after(ws, r.unit)
            na += bool(bs)
            if bs:
                desc = _reach(r.id, lambda x: kids.get(x, ()), hops)
                linked += any(b.id in desc for b in bs)
            pool = [p.id for p in v.people.values() if p.id not in ws and p.born <= r.unit
                    and (p.died is None or p.died > r.unit) and p.age(r.unit) >= 12]
            if pool:
                c = rng.choice(pool)
                cws = members(c, r.unit) if bmode == "household" else {c}
                nc += 1
                nb += bool(b_after(cws - ws, r.unit))
        out[d["id"]] = {"n": n, "b_after_a": na, "n_ctrl": nc, "b_after_ctrl": nb, "linked": linked,
                        "a_total": len(a_recs), "b_total": len(b_recs)}
    return out


PUBLIC_STATE = {"age", "sex", "married", "occupation", "name", "alive", "present", "class", "is_lord", "is_priest"}
ACCUSE = re.compile(r"^(inform_against|accuse_at_court|confront|challenge|slander|ask_lord_to_judge)$")
ACCUSE_SITS = re.compile(r"^(suspicion|robbed|gossip)$")
WRONG = re.compile(r"^(steal|steal_livestock|strike_at_property|slander|insult|begin_affair|seize_goods|take_it_all|avoid_creditor|settle_score)$")


def knowledge(v, probe, hops=6):
    """People act on what they believe, not on what is true. From the run's end state and records:
    interpretation (one event, several versions among those who heard it), rumour (a version changed between
    teller and hearer), false accusation (accused of a wrong they never did to the accuser, and what followed
    for them), persistence and truth-blindness (from the probe)."""
    news = defaultdict(list)
    changed = told = false_held = held = 0
    for p in v.people.values():
        for wid, b in (getattr(p, "beliefs", None) or {}).items():
            if not isinstance(b, dict):
                continue
            held += 1
            false_held += not b.get("true", True)
            news[wid].append(json.dumps(b.get("claims", {}), sort_keys=True))
            t = b.get("from")
            if t and t in v.people:
                told += 1
                tb = (v.people[t].beliefs or {}).get(wid)
                changed += bool(tb) and tb.get("claims") != b.get("claims")
    multi = [w for w, xs in news.items() if len(xs) >= 2]
    versions = [w for w in multi if len(set(news[w])) >= 2]
    mem = defaultdict(set)
    for p in v.people.values():
        for m in p.memories:
            if m.record:
                mem[m.record].add((p.id, m.kind, getattr(m, "true", True)))
    shared = [r for r, xs in mem.items() if len({x[0] for x in xs}) >= 2]
    differ = [r for r in shared if any(len({t for _, k2, t in mem[r] if k2 == k}) >= 2 for k in {k for _, k, _ in mem[r]})]
    untrue_mem = sum(1 for p in v.people.values() for m in p.memories if not getattr(m, "true", True))
    # false accusations
    wrongs = defaultdict(list)
    for r in v.records:
        if r.actor and r.target and WRONG.match(r.action or ""):
            wrongs[(r.actor, r.target)].append(r.unit)
    kids = _kids_index(v)
    by = {r.id: r for r in v.records}
    acc = false = hurt = 0
    for r in v.records:
        if not (r.actor and r.target and ACCUSE.match(r.action or "") and ACCUSE_SITS.match(r.situation or "")):
            continue
        acc += 1
        year = probe.hh.get(V.ym(r.unit)[0], {})
        home = {x for x, h in year.items() if h is not None and h == year.get(r.actor)} | {r.actor}
        if any(u <= r.unit for x in home for u in wrongs.get((r.target, x), ())):
            continue                          # the accused did wrong someone in the accuser's household
        false += 1
        desc = _reach(r.id, lambda x: kids.get(x, ()), hops)
        hurt += any(r.target in _involves(by[k]) and by[k].unit > r.unit for k in desc)
    tk = tn = 0
    for r in v.records:
        if r.actor and r.target and (r.action or "").startswith("steal"):
            tn += 1
            vic = {r.target} | {x for x, p in v.people.items() if p.household == getattr(v.people.get(r.target), "household", None)}
            tk += any(c in by and (_involves(by[c]) & vic) and r.actor in _involves(by[c]) for c in r.cause)
    return {"thefts": tn, "thefts_known_how": tk,
            "news": len(news), "news_multi": len(multi), "news_versions": len(versions),
            "beliefs": held, "beliefs_false": false_held, "told": told, "told_changed": changed,
            "memories_shared": len(shared), "memories_differ": len(differ), "memories_untrue": untrue_mem,
            "accusations": acc, "accusations_false": false, "accusations_false_followed": hurt,
            "false_belief": dict(probe.false_belief), "false_belief_contra": probe.false_belief_contra,
            "false_memory": dict(probe.false_memory),
            "truth_reads": {f"{a}|{b}": n for (a, b), n in probe.truth_reads.items()},
            "other_state": {f"{a}|{b}": n for (a, b), n in probe.other_state.items()}}


CAP_STAGES = ["available", "observed", "reliable", "causal", "emergent"]
CAP_BANDS = {"rare": (0.01, 2.0, 1), "occasional": (0.2, 50.0, 6), "common": (5.0, 5000.0, 10)}   # per 1000 py, runs of 12


def capability_levels(runs, pack, ss=None, py=None, capcheck=None):
    """Stages per capability, summed over runs. available (happens, or a forced-opportunity test resolves it),
    observed (happens in some run), reliable (rate per 1000 person-years within its expected band, in enough
    runs), causal (5%+ of its records cause a later one, 2%+ reach others and last a year; and no paired
    counterfactual says otherwise), emergent (2%+ of its records, at least one, sit in a multi-system causal
    chain of 3+ years). The level is the number of stages passed in order."""
    defs = {c["id"]: c for c in load_capabilities()}
    py = py or sum(r["person_years"] for r in runs) or 1
    nruns = len(runs)
    ss = ss or Counter()
    forced = (capcheck or {}).get("forced", {})
    cfs = (capcheck or {}).get("by_capability", {})
    tot, seen_runs, em_runs = defaultdict(lambda: [0] * 6), Counter(), Counter()
    opp = defaultdict(Counter)
    per_run = defaultdict(list)                  # (records, person-years, offers, taken) per run, for the spread
    for r in runs:
        for k, xs in r["capabilities"].items():
            xs = list(xs) + [0] * (7 - len(xs))
            o6 = xs[6] or {}
            per_run[k].append((xs[0], r["person_years"] or 1, o6.get("offers", 0), o6.get("taken", 0)))
            for i, x in enumerate(xs[:6]):
                tot[k][i] += x
            seen_runs[k] += xs[0] > 0
            em_runs[k] += xs[5] > 0
            if xs[6]:
                opp[k].update(xs[6])
    out = {}
    for k, cap in defs.items():
        if not cap.get("any"):
            out[k] = (None, "INFO", f"no record of its own; measured by {cap.get('see', 'another test')}",
                      cap["area"] + ": " + cap["name"], {})
            continue
        hits, caused, others, later, actors, em = tot[k]
        off = _offered(cap, pack)
        sits = [s["id"] for s in pack["situation"] if any(re.search(alt.get("situation", "."), s["id"]) and
                (("action" not in alt) or any(re.search(alt["action"], a if isinstance(a, str) else a["id"]) for a in s["actions"]))
                for alt in cap["any"] if "action" in alt or "situation" in alt)]
        arises = sum(ss.get(f"{s}|detected", 0) for s in sits)
        expect = cap.get("expect", "occasional")
        lo, hi, need_runs = CAP_BANDS[expect]
        need_runs = max(1, round(need_runs * nruns / 12))
        rate = 1000 * hits / py
        sh = lambda x: x / hits if hits else 0
        fz = forced.get(k)
        cf = cfs.get(k)
        st = {
            "available": hits > 0 or bool(fz and fz.get("resolved")),          # conditions can be met and it resolves
            "observed": hits > 0,
            "reliable": lo <= rate <= hi and seen_runs[k] >= need_runs,
            "causal": (bool(cf) and cf.get("verdict") == "shown") or
                      (sh(caused) >= T["cap_caused_min"] and min(sh(others), sh(later)) >= T["cap_reach_min"]
                       and not (cf and cf.get("verdict") == "not shown")),
            "emergent": em >= max(1, 0.02 * hits),
        }
        lvl = 0
        for s in CAP_STAGES:
            if not st[s]:
                break
            lvl += 1
        if hits:
            why = "" if st["reliable"] else (f"rate {rate:.2f}/1000 py outside the {expect} band {lo}-{hi}" if not lo <= rate <= hi
                                             else f"seen in {seen_runs[k]} of {nruns} runs, {expect} needs {need_runs}")
        else:
            why = ("offered, and its situation arises " + str(arises) + " times, but nobody ever does it" if off and arises
                   else "offered, but its situation never arises" if off
                   else "matched on text only; nothing in the pack names it" if off is None
                   else "nothing in the pack offers it")
        note = [cap["area"] + ": " + cap["name"]]
        o = opp.get(k)
        conv = (o["taken"] / o["offers"]) if o and o["offers"] else None
        erate = (1000 * o["taken"] / o["eligible_py"]) if o and o["eligible_py"] else None
        if o:
            note.append(f"opportunity: offered {o['offers']} times to {o['people']} people ({o['eligible_py']:.0f} eligible "
                        f"person-years), taken {o['taken']} times" + (f" ({100 * conv:.1f}% of offers)" if conv is not None else ""))
        pc = lambda x: f"{100 * sh(x):.1f}%"
        meas = (f"{lvl}/5 ({', '.join(s for s in CAP_STAGES if st[s]) or 'none'}): {hits} records in {seen_runs[k]}/{nruns} runs "
                f"({rate:.2f}/1000 py, expected {expect}), {actors} people; caused {pc(caused)}, reached others {pc(others)}, "
                f"lasted {pc(later)}, emergent {pc(em)} ({em} records in {em_runs[k]} runs)")
        if why:
            note.append(why)
        if cap.get("via") == "process":
            note.append("world process, not a choice")
        if fz:
            note.append("forced test: " + ("no opportunity arose" if not fz.get("forced") else "resolves" if fz.get("resolved") else "does not resolve") +
                        (f", {fz.get('caused', 0)} later records caused" if fz.get("resolved") else ""))
        if cf:
            note.append(f"counterfactual: {cf.get('verdict')}")
        # evidence kept apart (the old causal stage accepts either cause links or a paired counterfactual)
        links = sh(caused) >= T["cap_caused_min"] and min(sh(others), sh(later)) >= T["cap_reach_min"]
        ev = {"links": links, "counterfactual": (cf or {}).get("verdict") or "untested", "emergent": st["emergent"]}
        pr = per_run.get(k, [])
        rates = sorted(1000 * h / y for h, y, _, _ in pr)
        top = max((h for h, *_ in pr), default=0)
        dist = {"per_run": [round(x, 2) for x in rates], "median": round(statistics.median(rates), 3) if rates else 0,
                "min": round(rates[0], 3) if rates else 0, "max": round(rates[-1], 3) if rates else 0,
                "zero_runs": sum(1 for h, *_ in pr if not h), "busiest_share": round(top / hits, 3) if hits else 0}
        convs = sorted(t / o for _, _, o, t in pr if o)
        if convs:
            dist["conversion_min"], dist["conversion_max"] = round(convs[0], 3), round(convs[-1], 3)
        even = bool(hits) and dist["busiest_share"] <= EVEN_MAX_SHARE and seen_runs[k] >= need_runs
        note.append(f"evidence: cause links {'yes' if links else 'no'}, counterfactual {ev['counterfactual']}, "
                    f"emergent {'yes' if ev['emergent'] else 'no'}")
        if hits:
            note.append(f"per run: median {dist['median']:.2f}/1000 py (range {dist['min']:.2f}-{dist['max']:.2f}), "
                        f"absent in {dist['zero_runs']} of {nruns}, busiest run holds {100 * dist['busiest_share']:.0f}%"
                        + (f", conversion {100 * convs[0]:.0f}-{100 * convs[-1]:.0f}% of offers by run" if convs else "")
                        + ("" if even else " (uneven)"))
        if cap.get("see"):
            note.append(f"see {cap['see']}")
        note.append("player test: not built (no takeover interface)")
        out[k] = (lvl, "PASS" if lvl >= 4 else "WARN", meas, "; ".join(note),
                  {"stages": st, "rate": round(rate, 3), "runs": seen_runs[k], "expect": expect, "records": hits,
                   "people": actors, "caused": round(sh(caused), 3), "others": round(sh(others), 3),
                   "later": round(sh(later), 3), "emergent": round(sh(em), 3), "why": why,
                   "emergence_count": em, "emergence_effective_runs": em_runs[k],
                   "offers": o["offers"] if o else None, "offered_people": o["people"] if o else None,
                   "eligible_py": o["eligible_py"] if o else None,
                   "conversion": round(conv, 4) if conv is not None else None,
                   "rate_eligible": round(erate, 3) if erate is not None else None,
                   "cf_verdict": cf.get("verdict") if cf else None,
                   "evidence": ev, "dist": dist, "even": even})
    return out


def _offered(cap, pack):
    """Can the pack produce this capability at all? True / False, or None when only text matchers say."""
    if cap.get("via") == "process":
        return True
    known = False
    for alt in cap.get("any", []):
        if "action" in alt:
            known = True
            for s in pack["situation"]:
                if "situation" in alt and not re.search(alt["situation"], s["id"]):
                    continue
                if any(re.search(alt["action"], a if isinstance(a, str) else a["id"]) for a in s["actions"]):
                    return True
        elif "situation" in alt:
            known = True
            if any(re.search(alt["situation"], s["id"]) for s in pack["situation"]):
                return True
    return False if known else None



# ---------------------------------------------------------------- one run

def person_years(v):
    tot = 0
    for p in v.people.values():
        lo, hi = max(p.born, v.start), min(p.died if p.died is not None else v.end + 1, v.end + 1)
        tot += max(0, hi - lo)
    return tot / 12


# Failures that no allow list may excuse (user, 2026-12-20: truth-blind knowledge is protected above everything)
NEVER_ALLOW = {"belief:truth_blind", "wiring:truth_blind", "religion:no_rewrite"}


def _rank(v, p) -> str:
    """Who someone is in the village's order: the manor's lord, a landless person, or their occupation."""
    if v.state.get("lord") == p.id:
        return "manor lord"
    return p.occupation or "none"


def _record_digest(v) -> dict:
    """What every record says when the run starts (the world's past, including lore's happenings before the
    start): id -> (unit, text, causes). A story must never change these."""
    return {r.id: (r.unit, r.text, tuple(r.cause)) for r in v.records}


def lore_summary(v, before: dict) -> dict:
    """Religion and cultural memory (World Completeness Framework rows religion:*): the starting world's
    traditions, how stories changed as they passed, whether every belief traces to a source, and whether any
    record of the world's past was rewritten."""
    L = getattr(v, "lore", None) or {}
    if not L.get("stories"):
        return {}
    by = {r.id: r for r in v.records}
    fam = L.get("family", {})
    readings = defaultdict(set)
    for key, vid in fam.items():
        readings[key.split("|")[0]].add(L["versions"][vid]["reading"])
    vers = list(L["versions"].values())
    told = [x for x in vers if x.get("teller")]
    depth, broken, imported = 0, 0, 0
    for x in vers:
        try:
            line = [y for y in _lineage(L, x["id"])]
        except KeyError:
            broken += 1
            continue
        depth = max(depth, len(line))
        root = line[-1]
        st = L["stories"][root["story"]]
        origin = st.get("origin")
        if st.get("elsewhere") and origin in by:
            imported += 1                # a story a newcomer brought: its earliest record is the arrival
        elif root.get("parent") is not None or origin not in by or by[origin].unit >= v.start:
            broken += 1
    rewritten = sum(1 for rid, d in before.items() if rid not in by or (by[rid].unit, by[rid].text, tuple(by[rid].cause)) != d)
    held = sources = untraced = from_teller = adopted = ledger_gap = 0
    for p in v.people.values():
        for sid, h in (getattr(p, "lore", None) or {}).items():
            held += 1
            rec = by.get(h.get("record"))
            if rec is None:
                untraced += 1
                continue
            sources += 1
            if h.get("from"):
                from_teller += 1
                if p.id not in (rec.actor, rec.target) and p.id not in (getattr(rec, "involved", None) or []):
                    # told: the record cited must be a telling this person heard, or the teller's own source
                    if not any(r.target == p.id and r.actor == h["from"] for r in v.records if r.category == "lore"):
                        ledger_gap += 1          # the person knows who told them (from, since); the ledger does not
            start_v = fam.get(f"{sid}|{p.household}")
            if h.get("accepted") and start_v and L["versions"][start_v]["reading"] != h.get("reading"):
                adopted += 1
    lore_recs = [r for r in v.records if r.category == "lore"]
    return {
        "places": len(L.get("places", {})), "stories": len(L["stories"]),
        "kinds": sorted({pl.get("kind", "") for pl in L.get("places", {}).values()}),
        "keepers": sum(len(pl.get("keepers", [])) for pl in L.get("places", {}).values()),
        "preached": sum(1 for pl in L.get("places", {}).values() if pl.get("preached")),
        "past_happenings": sum(1 for r in lore_recs if r.unit < v.start),
        "disputed_stories": sum(1 for x in readings.values() if len(x) > 1),
        "readings": sorted({x["reading"] for x in vers}),
        "versions": len(vers), "versions_told": len(told), "changed": sum(1 for x in told if x.get("changed")),
        "max_lineage": depth, "lineage_broken": broken, "imported_versions": imported, "rewritten": rewritten, "past_records": len(before),
        "tellings": sum(1 for r in lore_recs if " tells " in r.text),
        "doubted": sum(1 for r in lore_recs if "is not sure of it" in r.text),
        "held": held, "held_untraced": untraced, "held_from_teller": from_teller, "adopted_other_reading": adopted,
        "ledger_gap": ledger_gap,
        "offerings": sum(1 for r in v.records if r.action == "leave_offering")
        + sum(1 for r in lore_recs if "leave offerings" in r.text),
        "conformity": sum(1 for r in lore_recs if "only because their family always has" in r.text),
    }


def _lineage(L, vid):
    seen = set()
    while vid:
        if vid in seen:
            raise KeyError(vid)
        seen.add(vid)
        x = L["versions"][vid]
        yield x
        vid = x["parent"]


ADVANCE_SITS = {"offered_reeve", "prosperous", "vacant_holding"}


def _reeve_vacancy(v, u):
    """Before Village.choose_reeve: is there a vacancy, who could the lord ask (his score split into merit, his
    liking and chance), and why each other adult man is not in the running. None if there is no vacancy."""
    k = v.pack.get("reeve")
    lord = v.people.get(v.state.get("lord", ""))
    if not k or lord is None or not lord.alive(u) or v.reeve() is not None:
        return None
    cands = []
    for score, p, why in v.reeve_candidates(u):
        like = 0.3 * v.rel(lord.id, p.id)["affection"]
        luck = 0.05 * v.roll("reeve", u, p.id)
        cands.append({"id": p.id, "score": round(score, 3), "merit": round(score - like - luck, 3),
                      "like": round(like, 3), "luck": round(luck, 3)})
    heads = {v.head_of(h).id for h in v.houses if v.head_of(h) is not None}
    out = {}
    for p in v.living(u):
        if p.id in {c["id"] for c in cands} or p.age(u) < 16 or p.id == lord.id:
            continue
        out[p.id] = ("not head of a household" if p.id not in heads else "a woman" if p.sex != "m"
                     else "age" if not (k["age"][0] <= p.age(u) <= k["age"][1])
                     else f"occupation {p.occupation}" if p.occupation in k["not"]
                     else "away" if (not p.present(u) or p.away) else "declined lately")
    return {"u": u, "cands": cands, "tries": k.get("tries", 2), "excluded": out}


LIFE_PATHS = {   # one person's life must hold these capabilities in this order (scenarios count them across a village)
    "master_craftsman": ["apprentice", "practise_skill", "independent_practice|paid_service", "reputation", "rise_in_station|office"],
    "wrongly_accused": ["false_accusation", "investigate_punish|infamy", "flee|seek_work_away|run_away", "recognised"],
    "leaver_recognised": ["seek_work_away|run_away", "recognised"],
    "land_lost": ["fall_into_debt", "lose_land", "seek_work_away|run_away"],
    "injured_farmer": ["sickness_injury", "fall_into_debt", "beg_borrow_barter|hire_out|seek_work_away"],
}
# Whose step a record is: the one taken on (target), the one who practises, sets up, mends, buys or takes office
# (actor), the one the village names (target), the one falsely accused (target). Being merely involved (working
# beside the master on his mend) is not it. Recognition records name the knower as actor and the one whose past
# is known as target. "either" (actor or target) is available for capabilities without a fixed role.
STEP_ROLE = {"apprentice": "target", "reputation": "target", "false_accusation": "target",
             "investigate_punish": "target", "infamy": "target", "recognised": "target"}
# which scenario a life path is the one-life version of (the integrated scenario tier needs it lived once)
SCENARIO_LIFE = {"master_craftsman": "master_craftsman", "wrongly_accused": "wrongly_accused",
                 "vcp_new_life": "leaver_recognised", "vcp_land_lost": "land_lost", "injured_farmer": "injured_farmer"}
ADVANCE_PATHS = ("master_craftsman",)      # paths whose last step is advancement (reeve, land)


def _role_ok(r, pid, cap):
    role = STEP_ROLE.get(cap, "actor")
    return (pid in (r.actor, r.target)) if role == "either" else getattr(r, role) == pid


def life_paths(v) -> dict:
    """For each LIFE_PATHS entry: how many people's own records hold every step in
    order, how many reach each step, and one example. A step 'a|b' is met by either capability; the person must hold
    the step's role in the record (STEP_ROLE, default actor)."""
    caps = {c["id"]: c for c in load_capabilities()}
    mine = defaultdict(list)
    for r in v.records:
        for pid in {x for x in [r.actor, r.target] if x}:
            mine[pid].append(r)
    out, ready = {}, {}
    for name, steps in LIFE_PATHS.items():
        reach, done, example = Counter(), 0, None
        for pid, recs in mine.items():
            recs.sort(key=lambda r: r.unit)
            i, at = 0, []
            for r in recs:
                if i < len(steps) and any(_role_ok(r, pid, c) and _matches(r, alt)
                                          for c in steps[i].split("|") for alt in caps[c].get("any", [])):
                    at.append(r)
                    i += 1
            for k in range(i):
                reach[k] += 1
            if i >= len(steps) - 1:
                ready.setdefault(name, {})[pid] = at[-1].unit if i == len(steps) - 1 else at[-2].unit
            if i == len(steps):
                done += 1
                if example is None:
                    example = {"person": pid, "years": [ym // 12 for ym in (x.unit for x in at)],
                               "steps": [x.text[:90] for x in at]}
        out[name] = {"steps": steps, "reach": [reach[k] for k in range(len(steps))], "done": done, "example": example,
                     "ready": ready.get(name, {})}
    return out


def advancement(v, probe, paths) -> dict:
    """For people who earned a name on a LIFE_PATHS path: were they considered for advancement afterwards (asked to
    be reeve, offered land), did they take it, and if never considered, why. Plus, over all reeve vacancies, whether
    the lord's choice rested on merit (his view of their standing and name) or on his liking and chance."""
    out = {}
    for name, lp in paths.items():
        if name not in ADVANCE_PATHS:
            continue
        ready = lp.get("ready", {})
        rs = {"respected": len(ready), "asked_reeve": 0, "offered_land": 0, "considered": 0, "advanced": 0,
              "declined": 0, "why_not": Counter(), "histories": [], "how": Counter()}
        for pid, since in sorted(ready.items()):
            p = v.people[pid]
            evs = [e for e in probe.reeve_events if e["u"] >= since]
            asked = [e for e in evs if pid in [c["id"] for c in e["cands"][:e["tries"]]]]
            ranked = [e for e in evs if pid in [c["id"] for c in e["cands"]]]
            offers = [x for x in probe.advance if x[1] == pid and x[2] >= since]
            took = [x for x in offers if x[3] in ("accept_reeve", "buy_land", "take_up_holding")]
            rs["asked_reeve"] += bool(asked)
            rs["offered_land"] += any(x[0] != "offered_reeve" for x in offers)
            rs["considered"] += bool(asked or offers)
            rs["advanced"] += bool(took)
            rs["how"].update({x[3] for x in took})
            rs["declined"] += any(x[3] == "decline_reeve" for x in offers)
            if not (asked or offers):
                if not evs:
                    rs["why_not"]["no reeve vacancy after their name, and no land offer"] += 1
                elif ranked:
                    rs["why_not"]["eligible for reeve but another man stood higher with the lord"] += 1
                else:
                    rs["why_not"]["reeve: " + Counter(e["excluded"].get(pid, "not in the village then") for e in evs).most_common(1)[0][0]] += 1
            if len(rs["histories"]) < 6:
                rs["histories"].append({
                    "person": f"{p.name} ({p.occupation})", "named": since // 12,
                    "vacancies_after": len(evs), "eligible_in": len(ranked), "asked_in": len(asked),
                    "lost_to": [next((c["id"] for c in e["cands"] if c["id"] == e.get("chosen")), e.get("chosen"))
                                for e in ranked if e.get("chosen") and e.get("chosen") != pid][:3],
                    "excluded_as": sorted({e["excluded"].get(pid, "not in the village then") for e in evs
                                           if pid not in [c["id"] for c in e["cands"]]}),
                    "offers": [f"{x[0]}:{x[3]}@{x[2] // 12}" for x in offers][:4]})
        rs["why_not"], rs["how"] = dict(rs["why_not"]), dict(rs["how"])
        out[name] = rs
    fair = {"vacancies": len(probe.reeve_events), "filled": 0, "merit_would_differ": 0, "field": []}
    for e in probe.reeve_events:
        if not e["cands"]:
            continue
        fair["field"].append(len(e["cands"]))
        if e.get("chosen"):
            fair["filled"] += 1
            best = max(e["cands"], key=lambda c: (c["merit"], c["id"]))["id"]
            first = e["cands"][0]["id"]
            fair["merit_would_differ"] += best != first
    out["_fair"] = fair
    return out


def office_ladder(v, probe, hops=6) -> dict:
    """The reeve's office transition by transition, each with its own denominator (rows role:reeve:*):
    vacancies, whether a respected man (a village name for reliable or skilled, formed before the vacancy) was
    eligible, who was chosen, each appointment's term (to the next appointment, death or the run's end), the
    records of the term that name the office (duties), which of those involve someone else, and records after
    the term that involve the man and trace back (within `hops` cause links) to his appointment or duties."""
    R = v.pack.get("reputation", {})
    words = [R.get(k, {}).get("word") for k in ("reliable", "skilled") if R.get(k, {}).get("word")]
    named = defaultdict(lambda: 10 ** 9)
    for r in v.records:
        if r.target and "has a name in the village" in r.text and any(w in r.text for w in words):
            named[r.target] = min(named[r.target], r.unit)
    evs = probe.reeve_events
    out = {"vacancies": len(evs), "with_respected": 0, "respected_slots": 0, "filled": 0, "filled_resp_present": 0,
           "chose_respected": 0, "appointments": 0, "terms_ended": 0, "term_months": 0, "with_duties": 0,
           "duty_records": 0, "duty_others": 0, "with_duty_others": 0, "later": 0, "later_records": 0,
           "duty_kinds": Counter(), "example": None}
    for e in evs:
        resp = [c["id"] for c in e["cands"] if named[c["id"]] <= e["u"]]
        out["with_respected"] += bool(resp)
        out["respected_slots"] += len(resp)
        if e.get("chosen"):
            out["filled"] += 1
            out["filled_resp_present"] += bool(resp)
            out["chose_respected"] += e["chosen"] in resp
    by = {r.id: r for r in v.records}
    up = lambda x: [c for c in by[x].cause if c in by] if x in by else []
    appts = sorted((r for r in v.records if r.action == "accept_reeve" and r.actor), key=lambda r: r.unit)
    word = re.compile(r"\breeve\b", re.I)
    for i, a in enumerate(appts):
        pid, p = a.actor, v.people.get(a.actor)
        nxt = appts[i + 1].unit if i + 1 < len(appts) else v.end
        end = min(nxt, p.died if p is not None and p.died else v.end, v.end)
        out["appointments"] += 1
        out["term_months"] += max(0, end - a.unit)
        duties = [r for r in v.records if a.unit <= r.unit < end and r.id != a.id and pid in (r.actor, r.target)
                  and word.search(r.text) and not (r.actor == pid and r.action == "ask_the_reeve")]  # his own asking is not a duty
        others = [r for r in duties if _involves(r) - {pid}]
        out["with_duties"] += bool(duties)
        out["duty_records"] += len(duties)
        out["duty_others"] += len(others)
        out["with_duty_others"] += bool(others)
        out["duty_kinds"].update(r.action or r.category for r in duties)
        if end < v.end:
            out["terms_ended"] += 1
            roots = {a.id} | {r.id for r in duties}
            later = [r for r in v.records if r.unit >= end and pid in _involves(r) and _reach(r.id, up, hops) & roots]
            out["later"] += bool(later)
            out["later_records"] += len(later)
            if later and out["example"] is None:
                out["example"] = [a.text[:100]] + [r.text[:100] for r in (duties[:1] + later[:2])]
    out["duty_kinds"] = dict(out["duty_kinds"].most_common(6))
    return out


def reeve_vacancy_test(v) -> dict:
    """Targeted test at the end of a run: the reeve's place is made vacant; is a respected man (one with a name for
    being reliable or skilled) eligible, is he the one asked, and does anyone take it? Not counted in any rate."""
    u = v.end
    lord = v.people.get(v.state.get("lord", ""))
    if not hasattr(v, "choose_reeve") or lord is None or not lord.alive(u):
        return {}
    v.state["reeve"] = None
    ev = _reeve_vacancy(v, u) or {"cands": [], "excluded": {}, "tries": 0}
    respected = [p for p in v.living(u) if p.flags.get("name:reliable") or p.flags.get("name:skilled")]
    elig = [c["id"] for c in ev["cands"]]
    v.choose_reeve(u)
    chosen = v.state.get("reeve")
    return {"respected": len(respected), "respected_eligible": sum(1 for p in respected if p.id in elig),
            "respected_excluded": dict(Counter(ev["excluded"].get(p.id, "?") for p in respected if p.id not in elig)),
            "first_asked_respected": bool(ev["cands"]) and ev["cands"][0]["id"] in {p.id for p in respected},
            "field": len(elig), "filled": chosen is not None,
            "chosen_respected": chosen in {p.id for p in respected}}


def run_one(args):
    scenario, seed, end, offline, cf_every, busy_rule = args[:6]
    cf_floor = args[6] if len(args) > 6 else T["cf_floor"]
    households = args[7] if len(args) > 7 else None
    t0 = time.time()
    pack = V.load_pack("england_1066")
    if households:                                   # a bigger village from the same pack (the completeness gate)
        pack["population"]["households"] = households
    if offline:
        feed = []
    else:
        from .society import world_run
        _, feed, _ = world_run(pack, scenario, seed)
    probe = Probe(cf_every, cf_floor)
    with probe.attached():
        params = {"busy_rule": busy_rule} if busy_rule else None
        v = V.Village(pack, seed, 1066, [dict(x) for x in feed], params=params, end=end)
        before = _record_digest(v)
        v.run()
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
        "scenario": scenario, "seed": seed, "households": households, "secs": round(time.time() - t0), "person_years": round(person_years(v)),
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
        "lives": lives(v),
        "quality": {"sit_n": {f"{f}|{si}": n for (f, si), n in probe.cf_sit_n.items()},
                    "sit_c": {f"{f}|{si}": n for (f, si), n in probe.cf_sit_c.items()},
                    "dir": {"|".join(k): n for k, n in probe.cf_dir.items()},
                    "age_n": {f"{f}|{b}": n for (f, b), n in probe.cf_age_n.items()},
                    "age_c": {f"{f}|{b}": n for (f, b), n in probe.cf_age_c.items()},
                    "inter": {k: [probe.inter_n[k], probe.inter_dep[k], probe.inter_a[k], probe.inter_a_wo[k]]
                              for k in probe.inter_n}},
        "personality": personality_summary(v, probe),
        "debts": debt_causes(v),
        "capabilities": capabilities(v, load_capabilities(), probe=probe),
        "society": society(v, probe),
        "marks": {"|".join(map(str, k)): n for k, n in probe.marks.items()},
        "ranks": {r: {"offers": sum(c.values()), "situations": dict(c), "actions": sorted(probe.rank_acts[r]),
                      "years": probe.rank_years.get(r, 0)}
                  for r, c in probe.rank_sits.items()},
        "interactions": interactions(v, load_capabilities(part="interaction"), probe),
        "lore": lore_summary(v, before),
        "life_paths": (lp := life_paths(v)),
        "advancement": advancement(v, probe, lp),
        "office_ladder": office_ladder(v, probe),
        "knowledge": knowledge(v, probe),
        "causes": causes_typed(v),
        "culture": culture(v, probe),
        "cohorts": {k: {kk: c.get(kk) for kk in ("asked", "sent", "able")} | {"fate": c.get("fate")} for k, c in v.cohorts.items()},
        "reeve_test": reeve_vacancy_test(v),             # last: it changes the finished village
    }


# ---------------------------------------------------------------- wiring probes (shared layers)

def probe_truth_blind(months=36, seed=1):
    """Acceptance test for truth-blind detection: plant an affair nobody has seen, heard of or can infer (the
    village's way of letting signs show, if it has one, is switched off), run three years, and count situations
    that nonetheless pick out the lovers as suspected or gossiped about. Any is a truth read."""
    pack = V.load_pack("england_1066")
    v = V.Village(pack, seed, 1066, [], end=None)
    v.end = v.start + months
    adults = sorted((p for p in v.people.values() if p.alive(v.start) and 20 <= p.age(v.start) <= 45), key=lambda p: p.id)
    a = next((p for p in adults if p.spouse), None)
    b = next((p for p in adults if not p.spouse and p.sex != a.sex and p.household != a.household), None) if a else None
    if not a or not b:
        return {"status": "SKIP", "why": "no married adult and unmarried adult of the other sex in different households"}
    for x, y in ((a, b), (b, a)):
        x.secrets["affair"] = {"with": y.id, "since": v.start, "record": "probe:affair"}
    hooks = [m for m in ("signs",) if hasattr(V.Village, m)]
    saved = {m: getattr(V.Village, m) for m in hooks}
    try:
        for m in hooks:
            setattr(V.Village, m, lambda self, *x, **k: None)
        v.run()
    finally:
        for m, f in saved.items():
            setattr(V.Village, m, f)
    hits = [r for r in v.records if (r.situation or "") in ("gossip", "suspicion") and {r.actor, r.target} & {a.id, b.id}
            and r.actor not in (a.id, b.id)]
    return {"status": "FAIL" if hits else "PASS", "lovers": [a.id, b.id], "months": months,
            "signs_switched_off": bool(hooks), "found_out": len(hits),
            "example": hits[0].text[:160] if hits else "",
            "why": "an affair nobody saw was found by reading the secret" if hits else "nobody can find an affair they have no sign of"}


def culture(v, probe):
    """Cultural memory: which techniques the village can do, year by year, through the people who carry them.
    Reads Person.techniques {name: {proficiency, learned_from, since, record}} where the village has it."""
    holders = [p for p in v.people.values() if getattr(p, "techniques", None)]
    built = any(hasattr(p, "techniques") for p in v.people.values())
    out = {"built": built, "techniques": {}}
    years = sorted(probe.tech)
    names = {t for y in years for t in probe.tech[y]} | {t for p in holders for t in p.techniques}
    for t in sorted(names):
        present = [len(probe.tech[y].get(t, ())) > 0 for y in years]
        lost = sum(1 for a, b in zip(present, present[1:]) if a and not b)
        regained = sum(1 for a, b in zip(present, present[1:]) if b and not a)
        learners = [p for p in holders if t in p.techniques]
        taught = [p for p in learners if (p.techniques[t] or {}).get("learned_from") in v.people]
        other = Counter(str((p.techniques[t] or {}).get("learned_from") or "unknown").split(":")[0] for p in learners
                        if p not in taught)
        outlived = sum(1 for p in learners for q in [v.people.get((p.techniques[t] or {}).get("learned_from"))]
                       if q is not None and q.died is not None and (p.died is None or p.died > q.died))
        used = sum(1 for r in v.records if getattr(r, "technique", None) == t)
        out["techniques"][t] = {"years": len(years), "years_available": sum(present), "lost": lost, "regained": regained,
                                "holders": len(learners), "taught": len(taught), "other_sources": dict(other),
                                "outlived_teacher": outlived, "used": used}
    return out


def causes_typed(v):
    """Typed causes: does each cause link say what kind of cause it is (physical, economic, social,
    informational, psychological, institutional, environmental)? Read from Record.cause_types (cause id -> type)."""
    links = typed = 0
    kinds = Counter()
    for r in v.records:
        ct = getattr(r, "cause_types", None) or {}
        for c in r.cause:
            links += 1
            t = ct.get(c) if isinstance(ct, dict) else None
            if t:
                typed += 1
                kinds[t] += 1
    return {"links": links, "typed": typed, "kinds": dict(kinds)}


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
            if getattr(e, "roster", None) is not None:    # the economy reads who works from the village roster
                ros = e.roster
                e.roster = (lambda hid, year, _r=ros, _d=drop:
                            (lambda got: got[:-1] if _d and hid == h.id and got else got)(_r(hid, year)))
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
    roster = hasattr(S.Economy, "roster")
    if not hasattr(S, "person_capacity") and not roster:
        return {"status": "SKIP", "why": "this economy has no crew model (settlements.person_capacity / Economy.roster)"}
    folder = os.path.dirname(__file__)
    pat = r"""["']kind["']\s*:\s*["']crew["']|\.roster\b|roster\s*="""
    sends = [fn for fn in os.listdir(folder) if fn.endswith(".py") and fn != "featurecheck.py"
             and re.search(pat, open(os.path.join(folder, fn)).read())]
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
    # compare against the map the simulation travels on (society._travel uses Graph.shared() where it exists)
    graph = Graph.shared() if hasattr(Graph, "shared") else Graph.load()
    routed = {n["event"]: n for n in N.reaching(res.chronicle, world, here, statuses=("recorded", "alternative", "generated"),
                                                travel=Travel(graph, world))}
    items = [x for x in feed if "days" in x and x["id"] in routed]
    if not items:
        return {"status": "SKIP", "why": "no distant news in this run"}
    differ = sum(1 for x in items if x["days"] != routed[x["id"]]["days"])
    months = Counter(x["arrives"] - x["unit"] for x in items)
    return {"status": "FAIL" if differ else "PASS", "items": len(items), "days_differ_from_routes": differ,
            "delay_months": dict(months), "map": getattr(graph, "loaded", ["seed"]),
            "why": "feed news days differ from routes on the shared map" if differ else "feed follows routes on the shared map"}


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

def judge(runs, pack, probes, static, code=None, capcheck=None, links=None):
    link_results = links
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
    # causal quality: does it matter in the right places, the right way, and for long enough?
    feats, inters = load_expectations()
    q = lambda k: sum((Counter(r["quality"][k]) for r in runs), Counter())
    sn, sc, dr, an, ac = q("sit_n"), q("sit_c"), q("dir"), q("age_n"), q("age_c")
    cats = defaultdict(set)
    for x in pack["situation"]:
        cats[x["category"]].add(x["id"])
    for f, e in sorted(feats.items()):
        ctx = set()
        for c in e.get("context", []):
            ctx |= cats[c[9:]] if c.startswith("category:") else {c}
        n_in = sum(n for k, n in sn.items() if k.rsplit("|", 1)[0] == f and k.rsplit("|", 1)[1] in ctx)
        n_out = sum(n for k, n in sn.items() if k.rsplit("|", 1)[0] == f and k.rsplit("|", 1)[1] not in ctx)
        c_in = sum(n for k, n in sc.items() if k.rsplit("|", 1)[0] == f and k.rsplit("|", 1)[1] in ctx)
        c_out = sum(n for k, n in sc.items() if k.rsplit("|", 1)[0] == f and k.rsplit("|", 1)[1] not in ctx)
        tw, aw_ = re.compile(f"^(?:{e.get('toward', '$^')})$"), re.compile(f"^(?:{e.get('away', '$^')})$")
        right = wrong = 0
        wrong_ex = Counter()
        for k, n in dr.items():
            ff, si, more, less = k.split("|")
            if ff != f:
                continue
            ok = bool(tw.match(more) or aw_.match(less))
            bad = bool(aw_.match(more) or tw.match(less))
            if ok and not bad:
                right += n
            elif bad and not ok:
                wrong += n
                wrong_ex[f"{si}: {less} -> {more}"] += n
        ch = c_in + c_out
        r_in = c_in / n_in if n_in else 0
        r_out = c_out / n_out if n_out else 0
        spec = r_out / r_in if r_in else None
        share_in = c_in / ch if ch else None
        dirs = right / (right + wrong) if right + wrong else None
        if ch < T["quality_min_changes"]:
            st, why = "INFO", f"too few changes to judge ({ch})"
        elif dirs is not None and right + wrong >= T["quality_min_changes"] and dirs < 0.4:
            st, why = "FAIL", "mostly moves choices the wrong way"
        else:
            bad = []
            if dirs is not None and right + wrong >= T["quality_min_changes"] and dirs < T["direction_min"]:
                bad.append("direction mixed")
            if share_in is not None and share_in < T["context_min"]:
                bad.append("mostly matters outside its context")
            if spec is not None and n_out >= 30 and spec > T["specificity_max"]:
                bad.append("as strong outside its context as inside")
            st, why = ("WARN", "; ".join(bad)) if bad else ("PASS", "")
        measure = (f"context: {c_in} of {ch} changes inside ({100 * share_in:.0f}%)" if ch else "context: no changes") + \
            (f"; rate inside {100 * r_in:.1f}% vs outside {100 * r_out:.1f}%" if n_in else "") + \
            (f"; direction: {right} right, {wrong} wrong ({100 * dirs:.0f}%)" if dirs is not None else "; direction: none classifiable")
        note = [why] if why else []
        if wrong_ex:
            note.append("wrong way e.g. " + ", ".join(k for k, _ in wrong_ex.most_common(2)))
        outside = Counter({k.rsplit("|", 1)[1]: n for k, n in sc.items() if k.rsplit("|", 1)[0] == f
                           and k.rsplit("|", 1)[1] not in ctx})
        if share_in is not None and share_in < T["context_min"] and outside:
            note.append("outside in " + ", ".join(f"{k} {n}" for k, n in outside.most_common(3)))
        row(f"quality:{f}", f.split(":")[0], "quality", st, measure, "; ".join(note),
            rate=round(dirs, 3) if dirs is not None else None, freq=round(share_in, 3) if share_in is not None else None)
        if f.startswith("memory:"):
            bs = ("under 1 year", "1-5 years", "5+ years")
            nb = {b: (an.get(f"{f}|{b}", 0), ac.get(f"{f}|{b}", 0)) for b in bs}
            old_n = nb["1-5 years"][0] + nb["5+ years"][0]
            old_c = nb["1-5 years"][1] + nb["5+ years"][1]
            st = "INFO" if old_n < 30 or not nb["under 1 year"][1] else "WARN" if not old_c and tier(f) == "strong" else "PASS"
            row(f"persistence:{f}", "memory", "quality", st,
                "changes " + "; ".join(f"{c} of {n} decisions {b} after" for b, (n, c) in nb.items() if n),
                "a strong experience that stops mattering within a year is not persistent" if st == "WARN" else "")
    inter = defaultdict(Counter)
    for r in runs:
        for k, x in r["quality"]["inter"].items():
            inter[k].update(dict(zip(("n", "dep", "a", "a_wo"), x)))
    for x in inters:
        k = f"{x['a']}|{x['b']}"
        c = inter.get(k, Counter())
        n = c["n"]
        st = "INFO" if n < T["cf_min_samples"] else "WARN" if c["dep"] / n < T["interaction_min"] else "PASS"
        row(f"interaction:{x['a']}*{x['b']}", "interaction", "quality", st,
            f"{n} decisions with both: {x['a']} changes {c['a']} with {x['b']} there, {c['a_wo']} without it; "
            f"its effect depends on {x['b']} in {c['dep']} ({100 * c['dep'] / n:.1f}%)" if n else "never both present",
            x.get("why", ""), rate=round(c["dep"] / n, 4) if n else None)
    # personality: explained, coherent, resistant, varied
    pers = [r["personality"] for r in runs]
    tot, expl = sum(x["total_change"] for x in pers), sum(x["explained"] for x in pers)
    clear, coh = sum(x["clear"] for x in pers), sum(x["coherent"] for x in pers)
    trajs, sw = sum(x["trajectories"] for x in pers), sum(x["swings"] for x in pers)
    shares = sorted(y for x in pers for y in x["largest_share"])
    big = max((x["largest_single"] for x in pers), default=0)
    if tot:
        row("personality:explained", "personality", "personality", "PASS" if expl / tot >= 0.9 else "WARN",
            f"{100 * expl / tot:.0f}% of all lifetime trait change is accounted for by recorded experiences",
            "the rest moved with no experience the check saw", rate=round(expl / tot, 3))
    if clear:
        row("personality:coherence", "personality", "personality", "PASS" if coh / clear >= T["coherence_min"] else "WARN",
            f"{coh} of {clear} clear lifetime changes (0.05+) go the way of the person's largest kind of experience "
            f"({100 * coh / clear:.0f}%)", "repeated experiences should produce understandable change", rate=round(coh / clear, 3))
    if shares:
        med = statistics.median(shares)
        row("personality:resistance", "personality", "personality",
            "WARN" if big > T["single_incident_max"] or med > T["single_share_max"] else "PASS",
            f"largest single incident {big:.2f}; median share of a trait's change that came from its largest incident "
            f"{100 * med:.0f}%", "one incident should not decide a personality", rate=round(med, 3))
    if trajs:
        row("personality:swings", "personality", "personality", "WARN" if sw / trajs > T["swings_max"] else "PASS",
            f"{sw} of {trajs} trait trajectories reverse direction 3+ times ({100 * sw / trajs:.1f}%)",
            "a personality that swings back and forth is unstable", rate=round(sw / trajs, 4))
    srcs = defaultdict(list)
    for x in pers:
        for k, (n, mean, sd, dist) in x["sources"].items():
            srcs[k].append((n, sd, dist))
    if srcs:
        uni = sorted((k for k, xs in srcs.items() if all(sd < 1e-4 for _, sd, _ in xs)),
                     key=lambda k: -sum(n for n, _, _ in srcs[k]))
        share = len(uni) / len(srcs)
        row("personality:variation", "personality", "personality", "WARN" if share > T["uniform_max"] else "PASS",
            f"{len(uni)} of {len(srcs)} kinds of experience change every person they touch by exactly the same amount "
            f"({100 * share:.0f}%)", ("e.g. " + ", ".join(uni[:4])) if uni else "", rate=round(share, 3))
    dc = [r["debts"] for r in runs]
    dn = sum(x["n"] for x in dc)
    if dn:
        oc, vd = sum(x["only_chance"] for x in dc), sum(x["via_death"] for x in dc)
        kinds = sum((Counter(x["kinds"]) for x in dc), Counter())
        row("debt:causes", "debt", "quality", "WARN" if oc / dn > 0.5 else "PASS",
            f"{dn} borrowing decisions: {100 * (dn - oc) / dn:.0f}% trace back to something other than chance; "
            f"{vd} ({100 * vd / dn:.1f}%) have a death on the way; roots: "
            + ", ".join(f"{k} {n}" for k, n in kinds.most_common()),
            "why someone borrowed should be recoverable from the chronicle", rate=round((dn - oc) / dn, 3))
    # whole lives and families
    ppl = [x for r in runs for x in r["lives"]["people"]]
    fams = [x for r in runs for x in r["lives"]["families"]]
    if ppl:
        cs = sorted(x["continuity"] for x in ppl)
        q = lambda xs, f: xs[min(len(xs) - 1, int(f * len(xs)))]
        med = statistics.median(cs)
        row("lives:continuity", "lives", "lives", "WARN" if med < T["continuity_min"] else "PASS",
            f"{len(ppl)} random residents (30+ years each): median {100 * med:.0f}% of the records in a life are caused by an "
            f"earlier record of their own or close kin's (10th percentile {100 * q(cs, 0.1):.0f}%, 90th {100 * q(cs, 0.9):.0f}%)",
            "the rest happen by chance alone or because of other people's lives", rate=round(med, 3))
        wide = [x for x in ppl if x["chain_years"] >= 10 and len(x["chain_kinds"]) >= 3]
        share = len(wide) / len(ppl)
        row("lives:cross_system", "lives", "lives", "WARN" if share < T["cross_system_min"] else "PASS",
            f"{len(wide)} of {len(ppl)} lives ({100 * share:.0f}%) hold one causal chain over 10+ years through 3+ kinds of "
            f"record; median longest chain {statistics.median(x['chain'] for x in ppl)} of their records over "
            f"{statistics.median(x['chain_years'] for x in ppl)} years",
            "kinds: " + ", ".join(f"{k} {n}" for k, n in Counter(k for x in ppl for k in x["chain_kinds"]).most_common()),
            rate=round(share, 3))
        reps = sorted(x["repeats"] for x in ppl)
        loops = sum(1 for x in reps if x >= 0.5)
        row("lives:repetition", "lives", "lives", "WARN" if loops / len(ppl) > 0.25 else "PASS",
            f"in {loops} of {len(ppl)} lives half or more of the longest chain is the same situation again "
            f"(median {100 * statistics.median(reps):.0f}% of links repeat the one before)",
            "a feud or debt that loops with nothing new happening reads as repetition, not a story", rate=round(statistics.median(reps), 3))
    three = [f for f in fams if f["generations"] >= 3]
    if three:
        bridged = [f for f in three if f["chain_generations"] >= 3]
        two = [f for f in three if f["chain_generations"] == 2]
        row("lives:generations", "lives", "lives", "FAIL" if not bridged else "PASS",
            f"{len(three)} families with 3+ generations: one causal chain reaches the third generation in {len(bridged)}, "
            f"the second in {len(two)}; median chain {statistics.median(f['chain'] for f in three)} records over "
            f"{statistics.median(f['chain_years'] for f in three)} years",
            "a chain that starts with a grandparent and still shapes the grandchildren", rate=round(len(bridged) / len(three), 3))
    # capability catalogue (docs/people_capabilities.md)
    levels = {}
    if runs and "capabilities" in runs[0]:
        levels = capability_levels(runs, pack, ss, py, capcheck)
        for cap, (lvl, st, meas, note, det) in levels.items():
            row(f"capability:{cap}", "capability", "capability", st, meas, note, level=lvl, **({"stages": det} if det else {}))
        for sc in load_capabilities(part="scenario"):
            def ok(c):
                d = levels[c][4]
                if not d:                            # measured by another row (see = ...): checked once all rows exist
                    return True
                return d["stages"]["available"] and d["stages"]["causal"]
            gaps = [c for c in sc["needs"] if not ok(c)]

            def stage(c, s):
                d = levels[c][4]
                if not d:
                    return None                    # measured elsewhere: not counted for or against
                if s == "runnable":
                    return d["records"] > 0
                if s == "cf":
                    return d.get("cf_verdict") == "shown"
                return bool(d["stages"][s])
            # available: code or data exists / runnable: it happens in these runs / causal / emergent /
            # counterfactually verified: a paired counterfactual removes or changes what follows (kept apart)
            sts = {lab: sum(1 for c in sc["needs"] if stage(c, s)) for lab, s in
                   (("available", "available"), ("runnable", "runnable"), ("causal", "causal"), ("emergent", "emergent"),
                    ("counterfactually verified", "cf"))}
            row(f"scenario:{sc['id']}", "scenario", "scenario", "WARN" if gaps else "PASS",
                f"{len(sc['needs']) - len(gaps)} of {len(sc['needs'])} capabilities it needs are available and causal"
                + (": missing " + ", ".join(f"{c} ({levels[c][0]}/5)" for c in gaps) if gaps else "")
                + "; by stage " + ", ".join(f"{k} {v}/{len(sc['needs'])}" for k, v in sts.items()),
                sc["name"], level=len(sc["needs"]) - len(gaps), stages=sts,
                see_needs=[c for c in sc["needs"] if not levels[c][4]])
    # the 100-person experiment, as a cohort picked at the start
    soc = [r["society"] for r in runs if r.get("society") and "had" in r["society"]]
    if soc:
        n = sum(x["people"] for x in soc) or 1
        exp_ = sum(x["exposure_years"] for x in soc)
        died, left, pres = (sum(x[k] for x in soc) for k in ("died", "left", "present_end"))
        ages = [x["death_age_median"] for x in soc if x["death_age_median"] is not None]
        row("society:cohort", "society", "society", "INFO",
            f"{n} residents aged 16+ picked when each run starts (of {sum(x['eligible'] for x in soc)} eligible), "
            f"followed {exp_:.0f} person-years ({exp_ / n:.1f} each): {died} died (median of run medians "
            f"{round(statistics.median(ages)) if ages else 'n/a'} years old), {left} left the village (counted from leaving), {pres} present at the end",
            "picked at the start, so those who die early are counted", rate=round(died / n, 3))
        for k, label in SOCIETY:
            got = sum(x["had"].get(k, 0) for x in soc)
            sh = sum(x["short"].get(k, 0) for x in soc)
            st = "WARN" if k in SOCIETY_UNMEASURABLE else "INFO"
            row(f"society:{k}", "society", "society", st,
                f"{got} of {n} ({100 * got / n:.0f}%) {label}; of the {n - got} without it, {sh} were observed under 20 years",
                SOCIETY_UNMEASURABLE.get(k, ""), rate=round(got / n, 3))
    # decision space by rank: power should widen what someone can decide, not narrow it
    rk_s, rk_a, rk_n, rk_y = defaultdict(set), defaultdict(set), Counter(), Counter()
    for r in runs:
        for k, x in (r.get("ranks") or {}).items():
            rk_s[k].update(x["situations"])
            rk_a[k].update(x["actions"])
            rk_n[k] += x["offers"]
            rk_y[k] += x.get("years", 0)
    if rk_s:
        order = sorted(rk_s, key=lambda k: (-len(rk_s[k]), k))

        def per_year(k):
            return f"{rk_n[k] / rk_y[k]:.1f}/person-year" if rk_y[k] else "no adult years"
        row("society:decision_space", "society", "society", "INFO",
            "; ".join(f"{k} {len(rk_s[k])} situations/{len(rk_a[k])} actions, {rk_n[k]} offers "
                      f"({per_year(k)} over {rk_y[k]} adult years)" for k in order),
            "kinds of situation and of action ever offered, and how often decisions actually come, by rank "
            "(manor lord, else occupation)")
        if rk_y.get("manor lord"):
            com = [rk_n[k] / rk_y[k] for k in rk_s if k not in ("manor lord", "thegn", "priest", "child", "none") and rk_y[k] >= 20]
            if com:
                mr, cr = rk_n["manor lord"] / rk_y["manor lord"], statistics.median(com)
                row("society:power_brings_decisions", "society", "society", "WARN" if mr < cr else "PASS",
                    f"the manor lord faced {mr:.1f} decisions a year; the median commoner rank {cr:.1f}",
                    "how often holdings and office actually ask something of someone, not only how many kinds of question exist")
        lord = len(rk_s.get("manor lord", ()))
        common = [len(rk_s[k]) for k in rk_s if k not in ("manor lord", "thegn", "priest", "child", "none")]
        if lord and common:
            med = statistics.median(common)
            row("society:power_widens_choice", "society", "society", "WARN" if lord < med else "PASS",
                f"the manor lord was offered {lord} kinds of situation; the median commoner rank {med:g}",
                "power as capabilities: holding land, stores and an office should add decisions (emperor-and-beggar test)")
    mk = Counter()
    for r in runs:
        for k, n in r.get("marks", {}).items():
            mk[tuple(k.split("|"))] += n
    pairs = sorted({(k[0], k[1]) for k in mk})
    for sid, f in pairs:
        with_ = Counter({k[3]: n for k, n in mk.items() if k[:3] == (sid, f, "True")})
        without = Counter({k[3]: n for k, n in mk.items() if k[:3] == (sid, f, "False")})
        nw, nn = sum(with_.values()), sum(without.values())

        def share(c, n):
            return ", ".join(f"{a} {100 * x / n:.0f}%" for a, x in c.most_common(3)) if n else "none"
        acts = set(with_) | set(without)
        gap = max((abs(with_[a] / nw - without[a] / nn) for a in acts), default=0) if nw and nn else 0
        st = "PASS" if nw >= 10 and nn >= 10 and gap >= 0.15 else "WARN" if nw >= 10 and nn >= 10 else "INFO"
        row(f"mark:{f}:{sid}", "mark", "mark", st,
            f"{sid}: when {'the decider believes the other party ' + f[4:] if f.startswith('rep:') else 'the other party carries ' + f} ({nw} decisions): {share(with_, nw)}; when not ({nn}): {share(without, nn)}; "
            f"largest difference {100 * gap:.0f} points",
            "a mark must change how others treat its bearer (needs 10+ decisions each way and a 15-point difference); "
            "rep:* is the decider's own belief (knowledge-gated); flag:* is read from the bearer (truth)")
    for name, steps in LIFE_PATHS.items():
        lp = [r["life_paths"][name] for r in runs if r.get("life_paths", {}).get(name)]
        if not lp:
            continue
        done = sum(x["done"] for x in lp)
        reach = [sum(x["reach"][k] for x in lp) for k in range(len(steps))]
        ex = next((x["example"] for x in lp if x["example"]), None)
        row(f"life:{name}", "life", "life", "PASS" if done else "WARN",
            f"{done} people lived the whole path in {sum(1 for x in lp if x['done'])} of {len(lp)} runs; reached each step: "
            + ", ".join(f"{st} {n}" for st, n in zip(steps, reach))
            + (f"; e.g. {ex['person']} in years {ex['years']}: " + " / ".join(ex["steps"]) if ex else ""),
            "one person's own life holds every step in order (a scenario only counts them across the village)")
    for name in ADVANCE_PATHS:
        ad = [r["advancement"][name] for r in runs if r.get("advancement", {}).get(name)]
        if not ad:
            continue
        t = {k: sum(x[k] for x in ad) for k in ("respected", "asked_reeve", "offered_land", "considered", "advanced", "declined")}
        why = Counter()
        for x in ad:
            why.update(x["why_not"])
        hist = [h for x in ad for h in x["histories"]][:3]
        how = Counter()
        for x in ad:
            how.update(x.get("how", {}))
        row(f"advance:{name}:consideration", "advance", "advance",
            "PASS" if t["respected"] and t["considered"] * 2 >= t["respected"] else "WARN" if t["respected"] else "INFO",
            f"{t['considered']} of {t['respected']} who earned a name were later considered (asked to be reeve {t['asked_reeve']}, "
            f"offered land {t['offered_land']}); never considered because: "
            + ("; ".join(f"{k} {n}" for k, n in why.most_common(4)) or "-"),
            "reputation to consideration: a respected person gets the chance (not the place)")
        row(f"advance:{name}:advancement", "advance", "advance",
            "PASS" if t["advanced"] else "WARN" if t["considered"] else "INFO",
            f"{t['advanced']} of {t['considered']} considered took office or land ("
            + (", ".join(f"{k} {n}" for k, n in how.most_common()) or "none")
            + f"; a rented vacant holding is land, not station); declined the reeveship {t['declined']}; "
            "histories: " + " | ".join(f"{h['person']} named {h['named']}: {h['vacancies_after']} vacancies after, eligible in "
                                     f"{h['eligible_in']}, asked in {h['asked_in']}, excluded as {h['excluded_as'] or '-'}, "
                                     f"offers {h['offers'] or '-'}" for h in hist),
            "consideration to advancement: when the conditions are there, can they actually obtain it")
    ol = [r["office_ladder"] for r in runs if r.get("office_ladder")]
    if ol:
        t = {k: sum(x[k] for x in ol) for k in ol[0] if isinstance(ol[0][k], int)}
        dk = Counter()
        for x in ol:
            dk.update(x["duty_kinds"])
        ex = next((x["example"] for x in ol if x["example"]), None)
        fl = next((r for r in rows if r["feature"] == "flag:reeve"), None)
        pc = lambda a, b: f"{a} of {b}" + (f" ({100 * a / b:.0f}%)" if b else "")
        note = "beside the old scoring; each line has its own denominator, judged by no threshold yet"
        row("role:reeve:eligible", "role", "role", "INFO",
            f"respected man eligible at {pc(t['with_respected'], t['vacancies'])} reeve vacancies "
            f"({t['respected_slots']} respected-candidate places in all)",
            "respected = a village name for reliable or skilled formed before the vacancy; " + note)
        row("role:reeve:selected", "role", "role", "INFO",
            f"vacancies filled: {pc(t['filled'], t['vacancies'])}; where a respected man was eligible and the place "
            f"was filled, he was chosen in {pc(t['chose_respected'], t['filled_resp_present'])}", note)
        row("role:reeve:behaviour", "role", "role", "INFO",
            "paired counterfactual on the office (flag:reeve): " + (f"{fl['status']}, {fl['measure']}" if fl else "not measured"),
            "does holding the office change what the holder chooses; " + note)
        row("role:reeve:duties", "role", "role", "INFO",
            f"{pc(t['with_duties'], t['appointments'])} appointments led to records of the office during the term "
            f"({t['duty_records']} records over {t['term_months'] / 12:.0f} reeve-years"
            + (f", {12 * t['duty_records'] / t['term_months']:.1f} a year" if t["term_months"] else "") + "); kinds: "
            + (", ".join(f"{k} {n}" for k, n in dk.most_common(6)) or "none"),
            "duty = a record during the term that involves the reeve and names the office; " + note)
        row("role:reeve:others", "role", "role", "INFO",
            f"{pc(t['duty_others'], t['duty_records'])} duty records involve someone else; "
            f"{pc(t['with_duty_others'], t['appointments'])} reeves' duties touched another person", note)
        row("role:reeve:later_life", "role", "role", "INFO",
            f"of {t['terms_ended']} terms that ended inside the run, {pc(t['later'], t['terms_ended'])} left a later record "
            f"in the man's own life tracing back (6 cause links) to his appointment or duties ({t['later_records']} records)"
            + ("; e.g. " + " / ".join(ex) if ex else ""),
            "the old capability:office causal share (records citing the appointment) is a different, record-level "
            "denominator; " + note)
    fr = [r["advancement"]["_fair"] for r in runs if r.get("advancement", {}).get("_fair")]
    if fr:
        vac, filled, diff = (sum(x[k] for x in fr) for k in ("vacancies", "filled", "merit_would_differ"))
        field = [n for x in fr for n in x["field"]]
        row("advance:fair_competition", "advance", "advance",
            "PASS" if filled and diff * 4 <= filled else "WARN" if filled else "INFO",
            f"{vac} reeve vacancies, {filled} filled, median field {statistics.median(field) if field else 0} eligible men; "
            f"in {diff} the lord's first choice was not the man of most merit in his own eyes (his liking or chance decided)",
            "when several qualify, standing and name should decide, not favour or chance (a little favour is human)")
    rt = [r["reeve_test"] for r in runs if r.get("reeve_test")]
    if rt:
        t = {k: sum(x[k] for x in rt) for k in ("respected", "respected_eligible", "first_asked_respected", "filled", "chosen_respected")}
        exc = Counter()
        for x in rt:
            exc.update(x["respected_excluded"])
        ok = t["respected_eligible"] and t["chosen_respected"]
        row("advance:reeve_vacancy_test", "advance", "advance",
            "PASS" if ok else "WARN" if t["respected"] else "INFO",
            f"targeted: the reeve's place made vacant at the end of {len(rt)} runs; {t['respected']} men with a name for being "
            f"reliable or skilled, {t['respected_eligible']} of them eligible (not: "
            + (", ".join(f"{k} {n}" for k, n in exc.most_common(4)) or "-")
            + f"); a respected man asked first in {t['first_asked_respected']}, the place filled in {t['filled']}, "
            f"by a respected man in {t['chosen_respected']}",
            "a respected, capable, eligible man and a vacancy: if nobody advances the mechanism is broken")
    lo = [r["lore"] for r in runs if r.get("lore")]
    if runs and not lo:
        row("religion:start_has_history", "religion", "religion", "FAIL",
            "no sacred places or stories in any run", "religion is there before the simulation begins (R0)")
    if lo:
        def tot(k):
            return sum(x.get(k, 0) for x in lo)
        ok = all(x["places"] and x["past_happenings"] and x["disputed_stories"] for x in lo)
        row("religion:start_has_history", "religion", "religion", "PASS" if ok else "WARN",
            f"per run: sacred places {min(x['places'] for x in lo)}-{max(x['places'] for x in lo)} "
            f"({', '.join(sorted({k for x in lo for k in x['kinds']}))}), happenings before the start {tot('past_happenings')}, "
            f"stories families tell differently {tot('disputed_stories')} of {tot('stories')}, keepers {tot('keepers')}, "
            f"preached against {tot('preached')}; readings {', '.join(sorted({k for x in lo for k in x['readings']}))}",
            "R0: a religious history, not just a religious population: places, earlier happenings, families' versions, disputes")
        row("religion:versions_evolve", "religion", "religion",
            "PASS" if tot("changed") and not tot("lineage_broken") else "FAIL" if tot("lineage_broken") else "WARN",
            f"{tot('tellings')} tellings ({tot('doubted')} doubted), {tot('versions_told')} new versions, {tot('changed')} changed; "
            f"longest lineage {max(x['max_lineage'] for x in lo)}; versions that do not trace back to a record before the start "
            f"{tot('lineage_broken')}; versions of stories newcomers brought, traced to their arrival {tot('imported_versions')}",
            "R1: versions change as they pass and every one traces back to its earliest recorded source")
        row("religion:no_rewrite", "religion", "religion", "FAIL" if tot("rewritten") else "PASS",
            f"{tot('rewritten')} of {tot('past_records')} records present at the start changed or vanished by the end",
            "hard gate: a story never changes an event record (never allowed)")
        row("religion:provenance", "religion", "religion",
            "FAIL" if tot("held_untraced") else "WARN" if tot("ledger_gap") else "PASS",
            f"{tot('held')} stories held at the end: {tot('held_untraced')} with no source record; {tot('held_from_teller')} came "
            f"from a teller, and for {tot('ledger_gap')} of those the telling that left them holding it is not in the ledger "
            "(the person knows who told them; the cited record is the teller's own source)",
            "truth-blind for stories: each belief carries observation/source, never the world's truth")
        row("religion:selective_spread", "religion", "religion", "PASS" if tot("adopted_other_reading") else "WARN",
            f"{tot('adopted_other_reading')} people came to hold a reading their family did not start with, through tellings; "
            "counterfactual (no traveller) not yet run",
            "traditions move only through people, and partly; counterfactual verification still to come")
        row("religion:causal", "religion", "religion", "INFO",
            f"offerings {tot('offerings')}, of them out of family custom only {tot('conformity')}; causal credit comes from capcheck "
            "(sacred_place) once it has a paired test",
            "a practice must change a decision with a physical consequence, counterfactually verified (R3)")
        row("religion:later_tests", "religion", "religion", "INFO",
            "not testable yet: same_event_two_readings, resembles_myth, mistaken_tradition, contradictory_evidence (R2), "
            "outlives_believers (R3)", "framework rows waiting for their stage")
    # interactions between capabilities
    idefs = {d["id"]: d for d in load_capabilities(part="interaction")} if runs and "interactions" in runs[0] else {}
    for k, d in idefs.items():
        if d.get("special") == "shortage_by_standing":
            ch = [c for r in runs for c in r["interactions"].get(k, [])]
            if len(ch) < 30:
                row(f"interaction:{k}", "interaction", "interaction", "WARN", f"only {len(ch)} choices in shortage", d["name"])
                continue
            st_ = sorted(c[2] for c in ch)
            lo_, hi_ = st_[len(st_) // 3], st_[2 * len(st_) // 3]
            bot = Counter(f"{c[0]}|{c[1]}" for c in ch if c[2] <= lo_)
            top = Counter(f"{c[0]}|{c[1]}" for c in ch if c[2] >= hi_)
            nb, nt = sum(bot.values()) or 1, sum(top.values()) or 1
            tvd = 0.5 * sum(abs(bot[x] / nb - top[x] / nt) for x in set(bot) | set(top))
            row(f"interaction:{k}", "interaction", "interaction", "PASS" if tvd >= 0.15 else "WARN",
                f"{len(ch)} choices in hunger, lean times or debt: the lowest and highest third by standing choose "
                f"differently by {tvd:.2f} (total variation; 0 = identical). Poorest most often: "
                + ", ".join(f"{x} {c}" for x, c in bot.most_common(3)) + "; richest: " + ", ".join(f"{x} {c}" for x, c in top.most_common(3)),
                d["name"], rate=round(tvd, 3))
            continue
        agg_ = Counter()
        for r in runs:
            agg_.update(r["interactions"].get(k, {}))
        if not agg_["a_total"] or not agg_["b_total"]:
            row(f"interaction:{k}", "interaction", "interaction", "WARN",
                f"not testable: {'A' if not agg_['a_total'] else 'B'} never happens ({agg_['a_total']} A, {agg_['b_total']} B records)", d["name"])
            continue
        pa = agg_["b_after_a"] / agg_["n"] if agg_["n"] else 0
        pc_ = agg_["b_after_ctrl"] / agg_["n_ctrl"] if agg_["n_ctrl"] else 0
        lift = pa / pc_ if pc_ else (float("inf") if pa else 0)
        link = agg_["linked"] / agg_["b_after_a"] if agg_["b_after_a"] else 0
        verdict = "shown" if lift >= 1.5 and link >= 0.2 else "weak" if lift >= 1.2 or link >= 0.2 else "not shown"
        row(f"interaction:{k}", "interaction", "interaction", "PASS" if verdict == "shown" else "WARN",
            f"{verdict}: B follows A in {100 * pa:.1f}% of {agg_['n']} cases vs {100 * pc_:.1f}% for matched controls "
            f"(lift {lift:.2f}); {100 * link:.0f}% of A-then-B pairs are linked by causes",
            d["name"], rate=round(min(lift, 99), 3))
    # knowledge and belief
    kn = [r["knowledge"] for r in runs if r.get("knowledge")]
    if kn:
        K = Counter()
        for x in kn:
            K.update({k: y for k, y in x.items() if isinstance(y, (int, float))})
        fb, fm = Counter(), Counter()
        tr, ot = Counter(), Counter()
        for x in kn:
            fb.update(x["false_belief"]); fm.update(x["false_memory"]); tr.update(x["truth_reads"]); ot.update(x["other_state"])
        row("belief:interpretation", "belief", "belief", "PASS" if K["news_versions"] or K["memories_differ"] else "WARN",
            f"{K['news_versions']} of {K['news_multi']} pieces of news heard by 2+ people are held in 2+ versions; "
            f"{K['memories_differ']} of {K['memories_shared']} events remembered by 2+ people are remembered as true by one "
            f"and untrue by another; {K['memories_untrue']} untrue memories at the end",
            "two people witness the same event but form different beliefs")
        row("belief:rumour", "belief", "belief", "PASS" if K["told_changed"] else "WARN",
            f"{K['told_changed']} of {K['told']} beliefs passed on by word of mouth differ from the teller's version; "
            f"{K['beliefs_false']} of {K['beliefs']} beliefs held are false",
            "information changes as it passes between people")
        row("belief:false_accusation", "belief", "belief",
            "PASS" if K["accusations_false"] and K["accusations_false_followed"] else "WARN",
            f"{K['accusations_false']} of {K['accusations']} accusations (suspicion, robbery, gossip) name someone with "
            f"no recorded wrong against the accuser's household; {K['accusations_false_followed']} of those lead to a later record about the accused",
            "a person blamed for what they did not do, and the blame affects their life")
        dec = fb.get("decide", 0) + fm.get("decide", 0)
        row("belief:persistence", "belief", "belief", "PASS" if dec and K["false_belief_contra"] else "WARN" if dec else "WARN",
            f"choices read a false belief {fb.get('decide', 0)} times and an untrue memory {fm.get('decide', 0)} times "
            f"(situation detection: {fb.get('detect', 0)} / {fm.get('detect', 0)}); {K['false_belief_contra']} false-belief "
            f"reads came while someone in the same household held the true version",
            "acting on an outdated or false belief despite contradicting evidence nearby")
        bad = sum(tr.values())
        row("belief:truth_blind", "belief", "belief", "FAIL" if bad else "PASS",
            (f"{bad} reads of another person's secret while detecting or deciding: "
             + ", ".join(f"{k} {n}" for k, n in tr.most_common(6)) if bad else "no decision or detection reads another person's secret"),
            "decisions must use the person's knowledge and beliefs; the truth is for resolving outcomes only")
        if ot:
            row("belief:other_state", "belief", "belief", "INFO",
                f"{sum(ot.values())} reads of another person's or household's state while detecting or deciding: "
                + ", ".join(f"{k} {n}" for k, n in ot.most_common(10)),
                "not secrets, but each is a fact the chooser may not know; judge which should come from belief")
    if kn:
        row("belief:theft_knowledge", "belief", "belief", "PASS" if K["thefts"] and K["thefts_known_how"] / K["thefts"] >= 0.5 else "WARN",
            f"{K['thefts_known_how']} of {K['thefts']} thefts cite a cause record that put the thief together with the victim's "
            f"household (a visit, work, kinship, a meeting) before the theft",
            "a thief must know the store exists and where it is; the chronicle should say how they knew")
    cu = [r["culture"] for r in runs if r.get("culture")]
    if cu:
        if not any(x["built"] for x in cu):
            row("culture:techniques", "culture", "culture", "WARN", "not built: people carry no techniques (Person.techniques)",
                "know-how lives in people: known by, proficiency, learned from, requirements, whether it can be practised here")
        names = sorted({t for x in cu for t in x["techniques"]})
        for t in names:
            xs = [x["techniques"][t] for x in cu if t in x["techniques"]]
            S = Counter()
            for x in xs:
                S.update({k: y for k, y in x.items() if isinstance(y, int)})
            st = "PASS" if S["used"] and S["taught"] and S["outlived_teacher"] else "WARN"
            row(f"culture:{t}", "culture", "culture", st,
                f"available {S['years_available']} of {S['years']} run-years; lost {S['lost']} times, regained {S['regained']}; "
                f"{S['holders']} people knew it, {S['taught']} taught by a person, {S['outlived_teacher']} outlived their teacher; used {S['used']} times",
                "available, used, spreading, surviving its practitioners")
    cz = [r["causes"] for r in runs if r.get("causes")]
    if cz:
        links, typed = sum(x["links"] for x in cz), sum(x["typed"] for x in cz)
        kinds = sum((Counter(x["kinds"]) for x in cz), Counter())
        row("causes:typed", "causes", "belief", "PASS" if links and typed / links >= 0.9 else "WARN",
            f"{typed} of {links} cause links ({100 * typed / max(1, links):.0f}%) say what kind of cause they are"
            + (": " + ", ".join(f"{k} {n}" for k, n in kinds.most_common()) if kinds else ""),
            "Record.cause_types maps each cause id to physical, economic, social, informational, psychological, "
            "institutional or environmental, so the chronicle can say why, not only that")
    for name, pr in probes.items():
        row(f"wiring:{name}", "wiring", "consequence", pr["status"], json.dumps({k: x for k, x in pr.items() if k not in ("status", "why")}),
            pr.get("why", ""))
    # a scenario's capability measured by another row (see = "culture:*") counts only if every such row passes
    see_of = {c["id"]: c.get("see", "") for c in load_capabilities()}
    for r in rows:
        for c in r.get("see_needs", []):
            pat = see_of.get(c, "")
            hit = [x for x in rows if pat and (x["feature"].startswith(pat[:-1]) if pat.endswith("*") else x["feature"] == pat)]
            if not hit or any(x["status"] != "PASS" for x in hit):
                if r["status"] == "PASS":
                    r["status"] = "WARN"
                r["measure"] += f"; {c} is measured by {pat or 'nothing'}, which does not pass"
    # scenario tiers, beside the old pass (= basic): reliable adds even, in-band frequency for every need;
    # integrated adds emergence for every need, the one-life path lived (where the scenario has one) and every
    # critical causal link of the scenario shown by linkcheck ON THIS BUILD (same simulation code and pack).
    # capcheck's older capability counterfactuals are listed as historical evidence and never count.
    lived = {r["feature"][5:]: r["status"] == "PASS" for r in rows if r["kind"] == "life"}
    tiers = Counter()
    ver = versions()
    lk_same = bool(link_results) and all(link_results.get("versions", {}).get(k) == ver.get(k) for k in ("sim_sha", "pack_sha"))
    crit = defaultdict(list)
    for lid, l in ((link_results or {}).get("links") or {}).items():
        for sc_id in l.get("scenarios", []):
            crit[sc_id].append((lid, l))
    for sc in load_capabilities(part="scenario"):
        base = next((r for r in rows if r["feature"] == f"scenario:{sc['id']}"), None)
        if base is None or not levels:
            continue
        dets = {c: levels[c][4] for c in sc["needs"] if levels.get(c) and levels[c][4]}
        basic = base["status"] == "PASS"
        unrel = [c for c, d in dets.items() if not (d["stages"]["reliable"] and d.get("even"))]
        hist = [c for c, d in dets.items() if d.get("cf_verdict") == "shown"]
        no_em = [c for c, d in dets.items() if not d["stages"]["emergent"]]
        life = SCENARIO_LIFE.get(sc["id"])
        life_ok = lived.get(life, False) if life else True
        reliable = basic and not unrel
        cl = crit.get(sc["id"], [])
        links_ok = len(cl) >= MIN_CRITICAL_LINKS and lk_same and all(l["verdict"] == "shown" for _, l in cl)
        integrated = reliable and not no_em and life_ok and links_ok
        tiers["scenarios"] += 1
        tiers["basic"] += basic
        tiers["reliable"] += reliable
        tiers["integrated"] += integrated
        why = []
        if unrel:
            why.append("not reliable: " + ", ".join(unrel))
        if not cl:
            why.append("no critical causal links defined (links.toml)")
        elif not link_results:
            why.append(f"{len(cl)} critical links, not tested (run linkcheck, pass --links)")
        elif not lk_same:
            why.append(f"{len(cl)} critical links tested on another build (historical, not counted)")
        else:
            why.append("links: " + ", ".join(f"{lid} {l['verdict']}" for lid, l in cl)
                       + (f" (only {len(cl)} critical link{'s' if len(cl) > 1 else ''} defined; the whole chain needs "
                          f"{MIN_CRITICAL_LINKS}+)" if len(cl) < MIN_CRITICAL_LINKS else ""))
        if hist:
            why.append("historical capcheck counterfactual shown (older build, not counted): " + ", ".join(hist))
        if no_em:
            why.append("not emergent: " + ", ".join(no_em))
        if life and not life_ok:
            why.append(f"life path {life} never lived")
        row(f"tier:{sc['id']}", "scenario_tier", "tier", "INFO",
            f"basic {'yes' if basic else 'no'}, reliable {'yes' if reliable else 'no'}, integrated {'yes' if integrated else 'no'}"
            + ("; " + "; ".join(why) if why else ""),
            "basic = the old scenario pass; reliable = every need also in its frequency band, in enough runs, no run "
            "holding most records; integrated = also emergence for every need, every critical causal link shown by "
            "linkcheck on this build" + (f", and the one-life path {life} lived" if life else ""))
    for lid, l in ((link_results or {}).get("links") or {}).items():
        row(f"link:{lid}", "link", "link", "INFO", f"{l['verdict']}: {l['measure']}" + ("" if lk_same else
            " (tested on another build: historical)"), l["name"] + "; critical to " + ", ".join(l.get("scenarios", [])))
    if tiers:
        row("tier:summary", "scenario_tier", "tier", "INFO",
            f"of {tiers['scenarios']} scenarios: basic {tiers['basic']}, reliable {tiers['reliable']}, integrated {tiers['integrated']}",
            "reported beside the old scenario pass, which is the basic tier")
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


def versions():
    """What a measurement depends on, each hashed on its own: the simulation code (everything in history_engine
    except this check), the content pack, the check (this file, capcheck.py, linkcheck.py and the data/checks files), and the git commit with a flag for
    uncommitted changes. A comparison says which of these differ, so a change is put down to the right cause."""
    import hashlib
    import subprocess
    root = os.path.dirname(os.path.dirname(__file__))
    mine = {os.path.abspath(__file__), os.path.abspath(CHAINS), os.path.abspath(EXPECT), os.path.abspath(CAPS),
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "capcheck.py"),
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "linkcheck.py"),
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "checks", "links.toml")}

    def sha(paths):
        h = hashlib.sha256()
        for x in sorted(paths):
            h.update(os.path.relpath(x, root).encode())
            h.update(open(x, "rb").read())
        return h.hexdigest()[:12]

    code = [os.path.join(d, f) for d, _, fs in os.walk(root) for f in fs
            if f.endswith(".py") and os.path.abspath(os.path.join(d, f)) not in mine]
    try:
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", root], capture_output=True, text=True,
                                    cwd=root).stdout.strip())
    except OSError:
        dirty = None
    return {"commit": _git_head(), "uncommitted": dirty, "sim_sha": sha(code),
            "pack_sha": sha([str(V.PACKS / "england_1066.toml")]), "check_sha": sha(mine)}


def snapshot(rows, meta, config):
    ver = versions()
    return {"commit": ver["commit"], "versions": ver, "pack_sha": ver["pack_sha"], "config": config, "meta": meta,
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
            if b:
                better.append((k, "new", ""))
            elif a["status"] == "FAIL":          # a failing row that no longer exists (an unknown path now known)
                better.append((k, "gone (was FAIL)", ""))
            else:
                worse.append((k, "gone", ""))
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
    bv, nv = base.get("versions", {}), versions()
    changed = {k: (bv.get(k), nv.get(k)) for k in ("sim_sha", "pack_sha", "check_sha") if bv.get(k) != nv.get(k)}
    return {"base": base.get("commit"), "base_pack": base.get("pack_sha"), "same_config": same_config,
            "base_versions": bv, "versions": nv, "changed": changed,
            "better": better, "worse": worse, "moved": moved}


def compare_markdown(c):
    bv, nv = c.get("base_versions", {}), c.get("versions", {})
    out = [f"## Against the frozen baseline\n",
           "| | Baseline | This run |", "| --- | --- | --- |"]
    for k, label in (("commit", "commit"), ("uncommitted", "uncommitted changes"), ("sim_sha", "simulation code"),
                     ("pack_sha", "content pack"), ("check_sha", "the check itself")):
        out.append(f"| {label} | {bv.get(k, 'not recorded')} | {nv.get(k)} |")
    out.append("")
    ch = c.get("changed", {})
    what = [n for k, n in (("sim_sha", "the simulation code"), ("pack_sha", "the content pack")) if k in ch]
    out.append(("Same seeds and configuration, so every difference below comes from " + " and ".join(what) + "."
                if what and c["same_config"] else "Simulation code and pack unchanged." if not what else ""))
    if "check_sha" in ch:
        out.append("**The check itself changed since the baseline: some differences may come from the measurement, "
                   "not the village. Re-freeze the baseline on the old simulation code to separate them.**")
    if not c["same_config"]:
        out.append("**The configurations differ from the baseline's; numbers are not comparable.**")
    out.append("")
    out.append(f"{len(c['better'])} better, {len(c['worse'])} worse, {len(c['moved'])} moved by more than a quarter.\n")
    if c["worse"]:
        out += ["### Worse\n", "| Feature | Change | Now |", "| --- | --- | --- |"]
        out += [f"| `{k}` | {what} | {m[:160]} |" for k, what, m in c["worse"]]
        out.append("")
    for title, xs in (("Better", c["better"]), ("Moved", c["moved"])):
        if xs:
            out.append(f"**{title} ({len(xs)}):** " + ", ".join(f"`{k}` ({what})" for k, what, _ in xs) + "\n")
    return "\n".join(out) + "\n"


def markdown(rows, meta, full=False):
    """FAIL and WARN rows in full; PASS (and INFO) as a list of names per section, unless full."""
    order = {"FAIL": 0, "WARN": 1, "INFO": 2, "PASS": 3, "SKIP": 4}
    c = Counter(r["status"] for r in rows)
    lv = Counter(r["level"] for r in rows if r["test"] == "ladder" and r.get("level") is not None and r["kind"] != "tier")
    out = [f"# Feature-integration check\n", f"{meta}\n", ", ".join(f"{k} {c[k]}" for k in order if c[k]) + "\n",
           "Ladder: " + ", ".join(f"{LEVELS[k]}: {lv[k]}" for k in sorted(lv)) + "\n"]
    for test, title in (("ladder", "Integration ladder (state features, judged against their tier)"),
                        ("chain", "Cross-system chains"), ("lives", "Whole lives and families"),
                        ("quality", "Causal quality (direction, context, specificity, persistence, interaction)"),
                        ("personality", "Personality change"), ("trigger", "Triggers"),
                        ("consequence", "Consequences and wiring"), ("decision", "Never read or named"),
                        ("persistence", "Personality change from experience"),
                        ("capability", "Capability catalogue (docs/people_capabilities.md)"),
                        ("scenario", "Acceptance scenarios (could an NPC live this story?)"),
                        ("tier", "Scenario tiers: basic / reliable / integrated (beside the old pass)"),
                        ("life", "One-life paths"), ("advance", "Advancement"),
                        ("role", "Office, transition by transition (each with its own denominator)"),
                        ("link", "Critical causal links (linkcheck: one intervention per link, paired runs)"),
                        ("interaction", "Capability interactions"),
                        ("belief", "Knowledge and belief (people act on what they believe)"),
                        ("culture", "Cultural memory (techniques carried by people)"),
                        ("society", "The 100-person, 20-year experiment")):
        sel = [r for r in rows if r["test"] == test]
        if not sel:
            continue
        out.append(f"## {title}\n")
        always = ("society", "interaction", "belief", "culture", "tier", "role", "life", "advance", "link")
        long = [r for r in sel if full or r["status"] in ("FAIL", "WARN") or test in always]
        if long:
            out += ["| Status | Feature | Measure | Note |", "| --- | --- | --- | --- |"]
            for r in sorted(long, key=lambda r: (order[r["status"]], -(r.get("level") or 0), r["feature"])):
                out.append(f"| {r['status']} | `{r['feature']}` | {r['measure']} | {r['note']} |".replace("\n", " "))
            out.append("")
        if not full and test not in always:
            for st in ("PASS", "INFO", "SKIP"):
                names = sorted(r["feature"] for r in sel if r["status"] == st)
                if names:
                    out.append(f"**{st} ({len(names)}):** " + ", ".join(f"`{n}`" for n in names) + "\n")
    return "\n".join(out) + "\n"


def provenance_markdown(runs, config, households, baseline, ver):
    """What this report rests on: configuration, code and data fingerprints, the baseline it is read against,
    each run on its own, and the threshold log."""
    out = ["## What this report rests on\n",
           f"Configuration: scenarios {config['scenarios']}; seeds {config['seeds']}; end {config['end'] or 'pack end'}; "
           f"founding households {households or 'pack default'}; counterfactuals every {config['cf_every']}th decision "
           f"(floor {config['cf_floor']}); offline {config['offline']}.\n",
           "Fingerprints: " + ", ".join(f"{k} {x}" for k, x in ver.items()) + ".\n",
           f"Baseline: {baseline or 'none given (use --compare FILE; nothing below is read against an accepted baseline)'}.\n",
           "| Run | Person-years | People | Decisions | Seconds |", "| --- | --- | --- | --- | --- |"]
    out += [f"| {r['scenario']} seed {r['seed']} | {r['person_years']:,} | {r['people']} | {r['decisions']:,} | {r['secs']} |"
            for r in runs]
    out += ["", "Thresholds: " + ", ".join(f"{k} {x}" for k, x in T.items() if k != "tiers")
            + f"; capability bands {CAP_BANDS}; even = busiest run holds at most {EVEN_MAX_SHARE:.0%} of a capability's records.\n",
            "Threshold log:\n"] + [f"- {d}: {what}" + (f" ({why})" if why else "") for d, what, why in THRESHOLD_LOG] + [""]
    return "\n".join(out) + "\n"


def lives_markdown(runs, k=2):
    """The longest causal chains through followed lives and families, to read: no scripted sequence, only what the
    rules produced."""
    ppl = sorted((x | {"run": f"{r['scenario']} seed {r['seed']}"} for r in runs for x in r["lives"]["people"]),
                 key=lambda x: (-len(x["chain_kinds"]), -x["chain"]))
    fams = sorted((x | {"run": f"{r['scenario']} seed {r['seed']}"} for r in runs for x in r["lives"]["families"]),
                  key=lambda x: (-x["chain_generations"], -x["chain"]))
    out = ["## Lives to read\n", "The longest cause chain through each, as the chronicle records it "
           "(first 14-16 links). Picked by breadth, not by any expected story.\n"]
    for x in ppl[:k]:
        out += [f"### {x['name']} ({x['run']}): {x['chain']} records over {x['chain_years']} years, "
                f"continuity {100 * x['continuity']:.0f}%\n"] + [f"- {t}" for t in x["trace"]] + [""]
    for x in fams[:k]:
        out += [f"### The family of {x['name']} ({x['run']}): {x['generations']} generations, chain reaches "
                f"{x['chain_generations']} over {x['chain_years']} years\n"] + [f"- {t}" for t in x["trace"]] + [""]
    return "\n".join(out) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m history_engine.people.featurecheck", description=__doc__.split("\n")[0])
    ap.add_argument("--scenarios", default="record,normandy,edward_1060,no_hastings")
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--end", default=None, help="YYYY-MM (default: the pack's end)")
    ap.add_argument("--quick", action="store_true", help="record, seed 1, to 1080-12")
    ap.add_argument("--offline", action="store_true", help="empty world feed: no build/world.json needed")
    ap.add_argument("--busy-rule", default=None)
    ap.add_argument("--households", type=int, default=None,
                    help="founding households (the pack's population.households); 30 = the Village Completeness gate")
    ap.add_argument("--cf-every", type=int, default=T["cf_every"], help="counterfactuals on every n-th decision (0 = off)")
    ap.add_argument("--cf-floor", type=int, default=T["cf_floor"], help="counterfactuals on every decision of a situation until it has this many")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--out", default="build/featurecheck")
    ap.add_argument("--allow", default=None, help="file of feature ids whose FAIL is known and accepted")
    ap.add_argument("--capcheck", default=None, help="results of `python -m history_engine.people.capcheck` "
                    "(forced-opportunity tests and paired counterfactuals) to fold into the capability levels")
    ap.add_argument("--links", default=None, help="results of `python -m history_engine.people.linkcheck` (critical "
                    "causal links); they count towards a scenario's integrated tier only if run on the same build")
    ap.add_argument("--freeze", default=None, help="write this run as a baseline file")
    ap.add_argument("--compare", default=None, help="compare against a baseline file written by --freeze")
    ap.add_argument("--full", action="store_true", help="describe passing features too, not only FAIL and WARN")
    ap.add_argument("--fail-on-regression", action="store_true", help="exit 1 when anything is worse than the baseline")
    a = ap.parse_args(argv)
    if a.quick:
        a.scenarios, a.seeds, a.end = "record", "1", a.end or "1080-12"
    config = {"scenarios": a.scenarios, "seeds": a.seeds, "end": a.end, "offline": a.offline, "busy_rule": a.busy_rule,
              "cf_every": a.cf_every, "cf_floor": a.cf_floor}
    jobs = [(sc, int(s), a.end, a.offline, a.cf_every, a.busy_rule, a.cf_floor, a.households)
            for sc in a.scenarios.split(",") for s in a.seeds.split(",")]
    t0 = time.time()
    if a.jobs > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(min(a.jobs, len(jobs))) as ex:
            runs = list(ex.map(run_one, jobs))
    else:
        runs = [run_one(j) for j in jobs]
    pack = V.load_pack("england_1066")
    probes = {"labour": probe_labour(), "crew": probe_crew(), "truth_blind": probe_truth_blind()}
    if not a.offline:
        probes["graph"] = probe_graph()
        probes["news"] = probe_news()
    static = static_audit(pack)
    rows = judge(runs, pack, probes, static, capcheck=json.load(open(a.capcheck)) if a.capcheck else None,
                 links=json.load(open(a.links)) if a.links else None)
    py = sum(r["person_years"] for r in runs)
    meta = (f"{len(runs)} runs ({a.scenarios}; seeds {a.seeds}; end {a.end or pack['pack']['end']}"
            + (f"; {a.households} founding households" if a.households else "") + "), "
            f"{py:,} person-years, {sum(r['decisions'] for r in runs):,} decisions, {round(time.time() - t0)} s, "
            "versions " + ", ".join(f"{k} {x}" for k, x in versions().items()))
    os.makedirs(a.out, exist_ok=True)
    md = (markdown(rows, meta, a.full) + provenance_markdown(runs, config, a.households, a.compare, versions())
          + lives_markdown(runs))
    cmp = None
    if a.compare:
        cmp = compare(rows, json.load(open(a.compare)), config)
        md += compare_markdown(cmp)
    json.dump({"meta": meta, "config": config, "thresholds": T, "static": static, "probes": probes, "rows": rows,
               "compare": cmp,
               "versions": versions(),
               "threshold_log": THRESHOLD_LOG,
               "runs": [{k: r.get(k) for k in ("scenario", "seed", "households", "secs", "person_years", "people", "decisions", "cohorts", "goals", "lives",
                                         "capabilities", "society", "life_paths", "office_ladder", "reeve_test")}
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
    refused = sorted(allowed & NEVER_ALLOW)
    if refused:                                # truth-blind knowledge is a hard gate: it can never be allow-listed
        print("never allowed, still counted as FAIL:", ", ".join(refused))
        allowed -= NEVER_ALLOW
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
