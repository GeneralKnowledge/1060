"""The situation generator: circumstances in, situations with options out.

It never decides and never changes the world. Each month it looks at every
person's circumstances (food, debts, grievances, news they believe, who is
near them) through the pack's reusable situation rules, finds the other party
the situation concerns, and offers the actions whose requirements hold. Each
situation names the records behind its circumstances (`because`), which is how
a chronicle can later say "the brother refused because of the old debt".

The resolver (`resolver.py`) takes it from there.
"""

from __future__ import annotations

import re

from dataclasses import dataclass, field

from . import mind
from .personality import stable_rng


@dataclass
class Situation:
    sid: str
    actor: object
    other: object | None
    urgency: float
    options: list
    because: list = field(default_factory=list)
    acting_on: str = ""
    kinds: dict = field(default_factory=dict)     # cause record id -> kind of cause (see cause_types)


def pool(v, spec: str, a, u: int) -> list:
    live = [p for p in v.living(u) if p.id != a.id]
    if spec == "spouse":
        return [p for p in live if p.id == a.spouse]
    if spec == "lord":
        return [p for p in live if p.id == v.state.get("lord")]
    if spec == "household":
        return [p for p in live if p.household == a.household]
    if spec == "kin":
        return [p for p in live if v.kin(a, p)]
    if spec == "sibling":
        return [p for p in live if set(a.parents) & set(p.parents)]
    if spec == "child":
        return [p for p in live if p.id in a.children]
    if spec == "parent":
        return [p for p in live if p.id in a.parents]
    if spec == "creditor":
        hs = {c for (d, c), x in v.debts.items() if d == a.household and x["amount"] > 0.5}
        return [p for p in live if p.household in hs and v.attr(p, "is_head", u)]
    if spec == "debtor":
        hs = {d for (d, c), x in v.debts.items() if c == a.household and x["amount"] > 0.5}
        return [p for p in live if p.household in hs and v.attr(p, "is_head", u)]
    if spec == "neighbour_head":
        return [p for p in live if p.household != a.household and v.attr(p, "is_head", u)]
    if spec == "secret_partner":
        ids = {s["with"] for s in a.secrets.values()}
        return [p for p in live if p.id in ids]
    if spec == "remembered":
        ids = {m.about for m in a.memories if m.kind in ("grievance", "cheated", "suspects")}
        return [p for p in live if p.id in ids]
    if spec == "comrade":                   # men who stood in the same battle line
        ids = {m.about for m in a.memories if m.kind == "comrade"}
        return [p for p in live if p.id in ids]
    if spec == "villager":
        return live
    raise ValueError(f"unknown pool {spec}")


POOLS = {"spouse", "lord", "household", "kin", "sibling", "child", "parent", "creditor", "debtor", "neighbour_head",
         "secret_partner", "remembered", "comrade", "villager"}


def provenance(v, path: str, a, t) -> tuple[str | None, str]:
    """Which record made this circumstance true, and (for news) how the person came to believe it."""
    head, _, rest = path.partition(".")
    if head in ("h", "th"):
        p = a if head == "h" else t
        if rest == "debt" and p:                      # the household's newest debt still owed
            ds = sorted((d for (dh, _), d in v.debts.items() if dh == p.household and d["amount"] > 0.5
                         and str(d.get("record") or "start") != "start"),
                        key=lambda d: int(str(d["record"]).split(":")[-1]) if str(d["record"]).split(":")[-1].isdigit() else 0)
            return (ds[-1].get("record") if ds else None), ""
        return (v.houses[p.household]["cause"].get(rest) if p else None), ""
    if head == "credit" and a:                        # the refusal the household remembers
        from .credit import MANOR
        if rest == "spare":
            e = v.credit.seen.get((a.household, t.household)) if t else None
            return (e[2] if e else None), ""
        key = (a.household, MANOR if rest == "manor" else (t.household if t else None))
        e = v.credit.closed.get(key)
        return (e["record"] if e else None), ""
    if head in ("owes", "owed") and a and t:
        d, c = (a, t) if head == "owes" else (t, a)
        x = v.debts.get((d.household, c.household))
        return (x["record"] if x else None), ""
    if head in ("mem", "memany") and a:
        m = mind.strongest(a, rest, t.id if (t and head == "mem") else None)
        return (m.record if m else None), ""
    if head in ("know", "believe") and a:
        bs = sorted((b for b in a.beliefs.values() if b["accepted"] and (rest in b["tags"] or b["claims"].get(rest))),
                    key=lambda b: -b["unit"])
        if bs:
            b = bs[0]
            src = b["source"] + (f" from {v.people[b['from']].name}" if b.get("from") else "")
            return b["record"], f"acting on news heard {src}: {b['text']}" + ("" if b["true"] else " (which was wrong)")
        return None, ""
    if head == "lore" and a:
        from . import lore
        return lore.strength(a, rest)[1], ""
    if head == "rep" and a and t:
        _, m = mind.reputation(v.pack, a, t.id, rest)
        return (m.record if m else None), ""
    if head == "hrep" and a and t:                    # what was heard of one of that household
        from .rumour import household_view
        _, m = household_view(v, a, t.household, rest)
        return (m.record if m else None), ""
    if head == "news" and a:                          # the trip or the telling the belief about the market rests on
        from .rumour import nearest_market, news
        mid = nearest_market(v)
        m = news(v, a, mid, rest)[1] if mid else None
        return (m.record if m else None), ""
    if head == "rel" and a and t:
        r = v.rel(a.id, t.id).get("last")
        return (r if r and r != "start" else None), ""
    if head in ("a", "t") and rest.startswith("cond:"):             # an open condition: the record that opened it
        p = a if head == "a" else t
        c = v.cons.current(rest[5:], p.id) if p is not None and getattr(v, "cons", None) else None
        return (c.record if c else None), ""
    if head == "a" and rest.startswith("secret:") and a:          # what they did, which only they know
        return (a.secrets.get(rest[7:]) or {}).get("record"), ""
    if head in ("a", "t") and rest.startswith("flag:"):
        p = a if head == "a" else t
        return (p.flags.get(rest[5:] + "#rec") if p else None), ""
    if head in ("a", "t") and rest in LIFE_STATE:               # married, widowed, a parent: the record that made it so
        p = a if head == "a" else t
        return (p.flags.get(LIFE_STATE[rest]) if p else None), ""
    if head == "world":
        return v.world.get(rest + "_record") or v.state.get(rest + "_record"), ""
    if head == "village":
        return v.state.get(rest + "_record"), ""
    return None, ""


# The kind of cause a circumstance is, by the state it reads: typed, so the chronicle can say a rumour caused a
# suspicion (informational) and a debt caused a sale (economic), not only that one record came before another.
CAUSE_KINDS = ("physical", "economic", "social", "informational", "psychological", "institutional", "environmental")
MEMORY_KIND = {
    "psychological": {"grief", "fear", "love", "shame", "pride", "faith", "hunger", "loss", "despair", "hope"},
    "informational": {"suspects", "saw_near_store", "absences", "saw_together", "told", "witnessed", "rumour", "thief"},
    "physical": {"wound", "injury", "maimed"},
}


def cause_kind(path: str) -> str:
    head, _, rest = path.partition(".")
    if head in ("h", "th", "owes", "owed"):
        return "economic"
    if head in ("know", "believe", "rep", "hrep", "news"):
        return "informational"
    if head == "lore":
        return "psychological"
    if head == "rel":
        return "social"
    if head in ("mem", "memany"):
        k = rest.split("*")[0]
        if k.startswith("heard_"):
            return "informational"
        return next((kind for kind, ks in MEMORY_KIND.items() if k in ks), "social")
    if head == "world":
        return "environmental" if rest in ("harvest", "weather", "fever", "famine") else "institutional"
    if head == "village":
        return "environmental" if rest in ("harvest", "weather", "fever") else "institutional"
    if head in ("a", "t"):
        if rest in ("health", "age", "maimed") or rest in ("cond:wounded", "cond:maimed", "cond:sick"):
            return "physical"
        return "social"
    return "social"


LIFE_STATE = {"married": "married#rec", "widowed": "widowed#rec", "children": "parent#rec",
              "young_children": "parent#rec"}
PATH = re.compile(r"\b((?:a|t|h|th|world|village|know|believe|mem|memany|rel|owes|owed|rep|hrep|news|lore|credit)\.[a-z_:]+)")


def circumstances(s: dict) -> list[str]:
    """Every path a situation's conditions read: what has to be true for it to arise. Their records are causes
    too (a married man's quarrel with his wife has the marriage behind it), after the situation's own `because`."""
    out = []
    for cond in list(s.get("when", [])) + list(s.get("find_if", [])):
        for m in PATH.finditer(cond):
            if m.group(1) not in out:
                out.append(m.group(1))
    return out


def detect(v, u: int) -> list[Situation]:
    from .village import Ctx
    found: dict[str, Situation] = {}
    for a in sorted(v.living(u), key=lambda p: p.id):
        for s in v.pack["situation"]:
            if s.get("trigger") == "activity":        # made by the work loop at a place, not detected here
                continue
            c = Ctx(v, u, a)
            if s.get("cooldown") and u - a.flags.get("sit:" + s["id"], -10 ** 6) < s["cooldown"]:
                continue
            if not c.all(s.get("when")):
                continue
            chance = s.get("chance", 1.0)
            for mod in s.get("modifier", []):
                if c.all(mod["if"]):
                    chance *= mod["factor"]
            if chance < 1.0 and v.roll("sit", s["id"], a.id, u) >= chance:
                continue
            t = None
            if s.get("find"):
                cands = [p for p in pool(v, s["find"], a, u) if Ctx(v, u, a, p).all(s.get("find_if"))]
                work = getattr(v, "work", None)
                if s.get("meet") and work is not None:      # only someone actually met this month at a shared place
                    cands = [p for p in cands if p.id in work.met.get(a.id, ())]
                if not cands:
                    continue
                ws = [max(0.05, 1.0 + sum(k * Ctx(v, u, a, p).num(path) for path, k in s.get("find_weight", {}).items()))
                      for p in cands]
                t = stable_rng(v.seed, "find", s["id"], a.id, u).choices(cands, ws)[0]
            c = Ctx(v, u, a, t)
            opts = [v.pack["action"][x] | {"id": x} for x in s["actions"] if c.all(v.pack["action"][x].get("requires"))]
            if not opts:
                continue
            urg = s.get("urgency", 1.0) + sum(k * c.num(path) for path, k in s.get("urgency_from", {}).items())
            because, acting, kinds = [], "", {}
            for path in s.get("because", []):
                rid, how = provenance(v, path, a, t)
                if rid and rid not in because:
                    because.append(rid)
                    kinds[rid] = cause_kind(path)
                acting = acting or how
            for path in circumstances(s):
                if path in s.get("because", []):
                    continue
                rid, _ = provenance(v, path, a, t)
                if rid and rid not in because and rid != "start":
                    because.append(rid)
                    kinds[rid] = cause_kind(path)
            sit = Situation(s["id"], a, t, urg, opts, because or ["roll:" + s["id"]], acting, kinds)
            st = getattr(v, "sit_stats", None)
            if st is not None:
                st[(s["id"], "detected")] += 1
            if a.id not in found or found[a.id].urgency < urg:
                if st is not None and a.id in found:
                    st[(found[a.id].sid, "outranked")] += 1
                found[a.id] = sit
            elif st is not None:
                st[(s["id"], "outranked")] += 1
    return sorted(found.values(), key=lambda s: (-s.urgency, s.actor.id))
