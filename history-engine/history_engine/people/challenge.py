"""The 10-year story challenge: does the village make recognisable, connected stories by itself?

For each seed the village runs ten years with no intervention. Five residents are
drawn at random (alive at the start, aged 12-45, not the lord, not an incomer),
and every major event of their decade is written out with what caused it. The
stories from all seeds are shuffled under letters, so a reviewer reads them
without knowing which seed (or which run) produced them; the key and the
automatic measures go in a separate file.

Automatic measures per story (a reviewer's judgement is the real test):
- events: major events in the decade (routine company, neighbourly help and
  lean-month thrift are left out);
- kinds: distinct situations behind those events;
- consequences: events caused, through the causal links, by an earlier event of
  the same story; longest: the longest such chain;
- years_spanned: the longest gap between an event and an earlier event of the
  same story that caused it;
- crossings: how many of the other sampled residents of that seed appear in it.
"""

from __future__ import annotations

import json
import random
import string

from .society import village_run
from .story import short
from .village import fmt, load_pack

ROUTINE = {"companionship", "neighbourly", "lean_times"}


def sample(v, n: int, seed: int) -> list[str]:
    pool = sorted(p.id for p in v.people.values() if p.born <= v.start and 12 <= p.age(v.start) <= 45
                  and p.role != "lord" and not p.incomer and not p.flags.get("named_in_pack"))
    return random.Random(f"challenge:{seed}").sample(pool, min(n, len(pool)))


def major(v, pid: str, until: int) -> list:
    out = []
    for r in v.records:
        if r.unit > until:
            break
        mine = pid in r.involved or r.actor == pid or r.target == pid
        if not mine:
            continue
        if r.kind == "decision" and r.situation in ROUTINE:
            continue
        out.append(r)
    return out


def measures(v, pid: str, recs: list, others: set) -> dict:
    by = {r.id: r for r in v.records}
    mine = {r.id for r in recs}
    longest, conseq, span = 0, 0, 0
    depth: dict = {}
    for r in recs:                         # recs are in time order
        best, gap, todo, seen = 0, 0, [(c, 1) for c in r.cause], set()
        while todo:
            c, d = todo.pop()
            if c in seen or c not in by or d > 12:
                continue
            seen.add(c)
            if c in mine:
                best = max(best, depth.get(c, 0) + 1)
                gap = max(gap, r.unit - by[c].unit)
            todo += [(x, d + 1) for x in by[c].cause]
        depth[r.id] = best
        if best:
            conseq += 1
            span = max(span, gap)
        longest = max(longest, best)
    who = {x for r in recs for x in r.involved + [r.actor, r.target] if x}
    return {"events": len(recs), "kinds": len({r.situation or r.kind for r in recs}), "consequences": conseq,
            "longest_chain": longest + 1 if recs else 0, "years_spanned": round(span / 12, 1),
            "crossings": len(who & (others - {pid}))}


def write_story(v, pid: str, recs: list, until: int) -> list[str]:
    p = v.people[pid]
    by = {r.id: r for r in v.records}
    age = int(p.age(v.start))
    lines = [f"{p.name}, {age} in {fmt(v.start)[-4:]}, {p.occupation if age >= 14 else 'a child'} "
             f"(a generated villager of {v.settlement.name}; not a historical person)"]
    for r in recs:
        t = r.text
        line = f"  {fmt(r.unit):9} {t}"
        if r.kind == "decision":
            who_why = r.why if r.actor == pid else r.response_why if r.target == pid else ""
            if who_why:
                line += f"\n            why: {who_why.split(': ', 1)[-1]}"
            if r.acting_on:
                line += f"\n            {r.acting_on}"
        causes = [by[c] for c in r.cause if c in by]
        if causes and r.kind != "life":
            line += "\n            because: " + " / ".join(short(c.text, 80) for c in causes[:2])
        lines.append(line)
    alive = p.alive(until)
    end = [f"  By {fmt(until)}: " + ("alive" if alive else f"died {fmt(p.died)} {p.death_cause}")]
    if p.spouse:
        end.append(f"married to {v.people[p.spouse].name}")
    kids = [c for c in p.children if v.people[c].born <= until]
    if kids:
        end.append(f"{len(kids)} children born")
    if alive and p.away:
        end.append(f"away ({p.away})")
    lines.append(", ".join(end) + ".")
    return lines


def run(seeds=(1, 2, 3), residents=5, years=10, pack="england_1066", world_path="build/world.json", pick=None):
    stories, key = [], []
    for s in seeds:
        y0 = int(load_pack(pack)["pack"]["start"][:4])
        v, _ = village_run(pack, "record", s, world_path=world_path, pick=pick, end=f"{y0 + years - 1}-12")
        until = v.end
        picked = sample(v, residents, s)
        for pid in picked:
            recs = major(v, pid, until)
            stories.append((s, pid, write_story(v, pid, recs, until), measures(v, pid, recs, set(picked))))
    order = list(range(len(stories)))
    random.Random("blind").shuffle(order)
    letters = string.ascii_uppercase
    blind, keyed = [], []
    for i, k in enumerate(order):
        s, pid, lines, m = stories[k]
        lab = letters[i] if i < 26 else f"Z{i}"
        blind += [f"Story {lab}", ""] + lines + ["", ""]
        keyed.append({"story": lab, "seed": s, "person": pid, **m})
    return blind, keyed


def main(out_dir: str, **kw):
    import os
    blind, keyed = run(**kw)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "story-challenge-blind.txt"), "w") as f:
        f.write("Ten years in a generated village (Ashford, 1060-1069). Each story follows one resident chosen at\n"
                "random from one run. Runs are mixed and lettered; the key is in a separate file. Everyone here is\n"
                "generated; the kings, battles and news come from the recorded history the village lives inside.\n\n")
        f.write("\n".join(blind))
    with open(os.path.join(out_dir, "story-challenge-key.json"), "w") as f:
        json.dump(keyed, f, indent=1)
    return keyed
