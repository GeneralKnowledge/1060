"""Psychology: memories, belief, trust, goals and decisions.

A person remembers a limited number of things: what they experienced, what
they witnessed, what they were told, what they suspect, grievances, gratitude,
promises, fears and griefs. Memories fade at their own rates, can be wrong
(a rumour remembered as fact), and feed every decision: the same news makes
one person flee and another shrug, because one trusts the teller and the other
remembers being cheated by them.

`decide` is the only place a person chooses. It scores the options a
situation offers from personality (tendencies), relationships, memories,
resources, perceived risk and what the person believes, then adds noise.
Personality is a tendency, not a script: context terms can outweigh it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from . import personality as P
from .personality import stable_rng

FADE = {"absences": 0.97, "saw_together": 0.98, "grievance": 0.996, "gratitude": 0.993, "cheated": 0.997, "fear": 0.99, "grief": 0.985, "promise": 0.995,
        "suspects": 0.99, "experienced": 0.99, "witnessed": 0.99, "told": 0.98, "love": 0.995,
        "comrade": 0.997, "pride": 0.995, "shame": 0.995, "faith": 0.997, "friendship": 0.995,
        "saw_near_store": 0.95, "heard_thief": 0.99, "heard_violent": 0.99, "heard_cheat": 0.99,
        "heard_generous": 0.99, "thief": 0.998,
        # everyday impressions of others (reputation kinds): they fade unless renewed
        "saw_plenty": 0.96, "heard_well_off": 0.97, "saw_at_prayer": 0.97, "heard_devout": 0.97,
        "good_work": 0.99, "poor_work": 0.99, "heard_skilled": 0.98, "heard_poor_hand": 0.98,
        "kept_word": 0.99, "heard_reliable": 0.98,
        # news of the market goes stale within a season (rumour.py)
        "saw_no_grain": 0.85, "heard_no_grain": 0.8, "saw_dear": 0.85, "heard_dear": 0.8}
CAP = 40
# when memory is full, everyday impressions go before what happened to oneself (a battle, a loss, a wrong)
LIGHT = {"saw_plenty", "heard_well_off", "saw_at_prayer", "heard_devout", "good_work", "poor_work", "heard_skilled",
         "heard_poor_hand", "kept_word", "heard_reliable", "heard_bad_neighbour", "heard_generous",
         "saw_no_grain", "heard_no_grain", "saw_dear", "heard_dear"}   # idle talk too


@dataclass
class Memory:
    kind: str
    about: str | None
    record: str
    unit: int
    weight: float
    text: str
    true: bool = True


def remember(p, kind: str, about: str | None, record: str, unit: int, weight: float, text: str, true: bool = True):
    new = Memory(kind, about, record, unit, round(min(1.0, weight), 3), text, true)
    if len(p.memories) >= CAP:
        # what has just happened is not forgotten the moment it is learnt: the faintest older memory gives way
        # (everyday impressions and idle talk count for less, so they go first)
        p.memories.remove(min(p.memories, key=lambda m: (m.weight * (0.4 if m.kind in LIGHT else 1.0), m.unit)))
    p.memories.append(new)


def recall(p, kind: str, about: str | None = None) -> float:
    return round(min(1.0, sum(m.weight for m in p.memories if m.kind == kind and (about is None or m.about == about))), 3)


def strongest(p, kind: str, about: str | None = None) -> Memory | None:
    ms = [m for m in p.memories if m.kind == kind and (about is None or m.about == about)]
    return max(ms, key=lambda m: m.weight) if ms else None


def fade(p):
    for m in p.memories:
        m.weight = round(m.weight * FADE.get(m.kind, 0.99), 4)
    p.memories = [m for m in p.memories if m.weight >= 0.03]


def trust_in(v, listener, teller_id: str | None, source: str) -> float:
    """How far a listener believes what they hear: by channel, and for word of mouth by who said it."""
    base = v.pack["knowledge"]["confidence"][source]
    if teller_id is None:
        return base
    r = v.rel(listener.id, teller_id)
    return max(0.0, min(1.0, base * (0.4 + r["trust"]) - 0.8 * recall(listener, "cheated", teller_id)))


def goal(pack: dict, p, u: int, v) -> str:
    """What a person is after now. Recomputed yearly from personality and circumstances, so it can change."""
    if p.occupation == "slave":
        return "freedom"
    g = strongest(p, "grievance")
    if g and g.weight >= 0.6 and p.persona["temperament"] + p.persona["ambition"] - p.persona["morality"] > 0.4:
        return "revenge"
    if p.age(u) < 15:
        return "grow up"
    hh = v.house(p)
    if hh["food"] < hh_need(v, p.household) * 2:
        return "safety"
    if p.persona["ambition"] >= 0.6:
        return "land" if p.skills["stewardship"] >= p.skills["martial"] else "standing"
    if p.persona["courage"] <= 0.3:
        return "safety"
    return "family" if p.persona["social"] >= 0.45 else "quiet life"


def hh_need(v, hid: str) -> float:
    return sum(0.6 if m.age(v.now) < 12 else 1.0 for m in v.members(hid))


def reputation(pack: dict, p, about: str, kind: str):
    """What `p` believes of `about` (thief, violent, cheat, generous...): the strongest of their own memories that
    bear on it (pack [reputation.<kind>] own) and what they have heard said (heard_<kind>, discounted). Returns
    (strength 0-1, the memory it rests on). Each person's view is their own: two neighbours can think differently
    of the same man, and a view can outlast the facts it grew from."""
    spec = pack.get("reputation", {}).get(kind, {})
    best, mem = 0.0, None
    for m in p.memories:
        if m.about != about:
            continue
        if m.kind in spec.get("own", ()):
            w = m.weight
        elif m.kind in ("heard_" + kind, "name_" + kind):   # told by someone, or what the village calls him
            w = m.weight * spec.get("hearsay", 0.7)
        else:
            continue
        if w > best:
            best, mem = w, m
    return round(min(1.0, best), 3), mem


def factor(actor, ctx, f: str) -> float:
    """One factor of an interaction term: a context path (mem.grievance, rel.trust, h.food) or a trait or skill
    of the one deciding."""
    if "." in f:
        return float(ctx.num(f))
    if f in actor.persona:
        return actor.persona[f]
    return actor.skills.get(f, 0.0)


def decide(v, actor, options: list[dict], ctx, key, detail: dict | None = None) -> tuple[dict, list, str]:
    """Pick one option. Returns the option, every option's score, and a "why" in plain words. With `detail`,
    also says which option came closest and why it was not taken (the terms that favoured the choice over it
    most, or chance when it scored higher on its merits)."""
    scored = []
    for opt in options:
        s, terms = P.appeal({k: w for k, w in opt.get("appeal", {}).items() if "." not in k and "*" not in k},
                            actor.persona, actor.skills)
        for path, w in opt.get("appeal", {}).items():
            if "*" in path:                     # an interaction: the factors only count together
                x = 1.0                         # (a grudge weighs by how vindictive one is, a cheat by lost trust)
                for f in path.split("*"):
                    x *= factor(actor, ctx, f)
                s += w * x
                terms.append((w * x, path, round(x, 3)))
            elif "." in path:
                x = ctx.num(path)
                s += w * x
                terms.append((w * x, path, x))
        s += opt.get("base", 0.0)
        if opt.get("_tried"):                   # tried before for the same trouble, and it came back
            x = -opt["_tried_w"] * opt["_tried"]
            s += x
            terms.append((x, "tried", opt["_tried"]))
        gv = goal_value(v.pack, actor, opt, ctx)
        if actor.goal in opt.get("goals", []):
            gv += 0.6
        if gv:
            s += gv
            terms.append((gv, "goal", actor.goal))
        g = -math.log(-math.log(max(1e-9, stable_rng(v.seed, "choice", *key, opt["id"]).random())))
        scored.append((s + v.p.get("choice_noise", 0.5) * g, s, opt, terms))
    scored.sort(key=lambda x: -x[0])
    _, _, best, terms = scored[0]
    pos = sorted((t for t in terms if t[0] > 0.08), key=lambda t: -t[0])[:3]
    reasons = []
    for _, k, x in pos:
        if k == "goal":
            reasons.append(f"wants {x} [goal]")
        elif "." in k or "*" in k:
            reasons.append(f"{label(v.pack, k, x)} [{layer(v.pack, actor, k)}]")
        else:
            reasons.append(f"{P.word(v.pack, k, x)} ({k} {x:.2f}) [{layer(v.pack, actor, k)}]")
    against = [t for t in sorted(terms, key=lambda t: t[0]) if t[0] < -0.3][:1]
    why = "; ".join(reasons) if reasons else "no strong pull either way"
    if against:
        _, k, x = against[0]
        why += f"; despite {_term_word(v, k, x)} [{layer(v.pack, actor, k)}]"
    considered = [(x[2]["id"], round(x[1], 2)) for x in scored]
    if detail is not None:
        detail["terms"] = terms                     # what moved the chosen option (for its causes)
        detail["layers"] = [(round(w, 3), layer(v.pack, actor, k)) for w, k, _ in terms]
        if len(scored) > 1:
            detail["not_taken"] = not_taken(v, actor, scored[0], scored[1])
    return best, considered, why


def layer(pack: dict, actor, path: str) -> str:
    """Which layer of the person a decision term comes from: trait, capacity, need, emotion, belief, memory,
    relationship, social, circumstance, goal or habit (pack `[personality.layers]`). An interaction term names
    each factor's layer ("trait x memory"). Layers keep apart what a person is (traits) from what they know,
    feel, need and have done, so a why can say which of them carried a choice."""
    if "*" in path:
        return " x ".join(dict.fromkeys(layer(pack, actor, f) for f in path.split("*")))
    if path in ("goal", "tried"):
        return "goal" if path == "goal" else "habit"
    if "." not in path:
        return "trait" if path in actor.persona or path in getattr(actor, "traits", {}) else "capacity"
    head, _, rest = path.partition(".")
    sub = f"{head}.{rest.split(':')[0].split('.')[0]}"
    table = _layer_table(pack)
    return table.get(sub) or table.get(head) or "circumstance"


_LAYERS: dict = {}


def _layer_table(pack: dict) -> dict:
    key = pack["pack"]["id"]
    if key not in _LAYERS:
        t = {}
        for name, heads in pack.get("personality", {}).get("layers", {}).items():
            for h in ([heads] if isinstance(heads, str) else heads):
                t[h] = name
        _LAYERS[key] = t
    return _LAYERS[key]


def _term_word(v, k, x) -> str:
    if k == "goal":
        return f"wants {x}"
    if k == "tried":
        return f"tried it {x} time{'s' if x > 1 else ''} already, and the trouble came back"
    return label(v.pack, k, x) if "." in k or "*" in k else P.word(v.pack, k, x)


def not_taken(v, actor, chosen, runner) -> str:
    """Why the next-best option lost: the largest differences between the two options' terms. If the runner-up
    scored higher before the day's noise, say that chance tipped it."""
    _, s1, o1, t1 = chosen
    _, s2, o2, t2 = runner
    a = {k: (w, x) for w, k, x in t1}
    b = {k: (w, x) for w, k, x in t2}
    diffs = []
    for k in sorted(set(a) | set(b)):
        w1 = a.get(k, (0.0, None))[0]
        w2 = b.get(k, (0.0, None))[0]
        x = (a.get(k) or b.get(k))[1]
        if w1 - w2 > 0.08:
            diffs.append((w1 - w2, f"{_term_word(v, k, x)} favoured {o1['id'].replace('_', ' ')}"))
        elif w2 - w1 > 0.08:
            diffs.append((0.0, f"{_term_word(v, k, x)} pulled towards it"))
    base = o1.get("base", 0.0) - o2.get("base", 0.0)
    if base > 0.08:
        diffs.append((base, "it is the less usual course"))
    diffs.sort(key=lambda d: -d[0])
    head = f"not {o2['id'].replace('_', ' ')}"
    if s2 > s1:
        pull = [d[1] for d in diffs if d[0] == 0.0][:1]
        return f"{head}: it suited {actor.name} better ({s2:.2f} vs {s1:.2f}), but the moment went the other way" + \
            (f" ({pull[0]})" if pull else "")
    why = [d[1] for d in diffs if d[0] > 0][:2]
    return f"{head} ({s2:.2f} vs {s1:.2f}): " + ("; ".join(why) if why else "a little less appealing all round")


def goal_value(pack: dict, actor, opt: dict, ctx) -> float:
    """How far an option serves what the person is after now. The pack's `[goals.<goal>]` table values
    the option's effects (and, for a risky option, half of each branch): `h.land = 1.0` means each acre an
    option adds is worth 1 to someone after land. Effects are what the option does to the world, so the
    same goal reads every option the same way; no option needs to be tagged by hand."""
    table = pack.get("goals", {}).get(actor.goal)
    if not table:
        return 0.0
    effs = list(opt.get("effects", []))
    for br in ("success", "fail"):
        effs += [("half", e) for e in opt.get(br, {}).get("effects", [])]
    total = 0.0
    for e in effs:
        k = 0.5 if isinstance(e, tuple) else 1.0
        e = e[1] if isinstance(e, tuple) else e
        w = e.split()
        if len(w) >= 3 and w[1] in ("+=", "-="):
            try:
                val = float(w[2]) * (1 if w[1] == "+=" else -1)
            except ValueError:
                continue
            if w[0] in table:
                total += k * table[w[0]] * val
        elif w and w[0] in table:                       # a verb, valued as a whole: "leave", "debt", "seize"...
            total += k * table[w[0]]
        elif len(w) >= 3 and w[0] == "memory" and f"memory:{w[2]}" in table:
            total += k * table[f"memory:{w[2]}"]
    return round(max(-1.5, min(1.5, total)), 3)


def label(pack: dict, path: str, x) -> str:
    lab = pack.get("labels", {}).get(path)
    if lab:
        return f"{lab} ({x:.2f})" if isinstance(x, float) else f"{lab} ({x})"
    return f"{path} {x:.2f}" if isinstance(x, float) else f"{path} {x}"
