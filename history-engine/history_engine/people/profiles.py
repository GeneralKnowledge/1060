"""The personality harness: 50 trait profiles meet the same situations through the real `mind.decide`.

Human Nature & Agency, Milestone 1 (docs/human-nature.md). Each profile is a full set of catalogue traits
(`data/fixtures/profiles.toml`, named and often contradictory, plus generated ones that cover every high/low pair).
Each meets the pack's own situations under four circumstances (need x relationship), many times with
different noise, and the harness measures:

- distinct:     do different natures choose differently in the same circumstance (total variation distance)?
- open:         does every nature keep some uncertainty (a second choice at 5% or more somewhere)?
- circumstance: does the same nature choose differently when its circumstances change?
- traits:       which traits move any choice at all (each trait flipped low/high on the ordinary profile)?

It never asserts a moral outcome. Milestone 1 recorded the baseline (the new traits moved nothing); since
Milestone 2 every trait must move some choice.

Profiles are test fixtures, never people: nobody in a world is given one.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import tomllib
from pathlib import Path
from types import SimpleNamespace

from . import mind
from . import personality as P

PROFILES = Path(__file__).parent / "data" / "fixtures" / "profiles.toml"

# Situations whose choices carry character (honesty, compassion, greed, courage, revenge, duty, deference), and
# three requests seen from the side of the one asked (`<action>:response`). Options are the pack's own; nothing here adds content.
SITUATIONS = ["hunger", "debt_due", "unpaid", "reeve_account", "grievance", "revenge_chance", "neighbourly",
              "covet_beast", "temptation", "mistreated", "summoned", "friction", "lean_times", "suspicion",
              "inheritance", "offered_reeve", "new_master", "borrow:response", "ask_delay:response",
              "ask_for_hands:response"]

# Four circumstances: need (comfortable / desperate) x relationship (friendly / wronged). Paths are the pack's.
CIRCUMSTANCES = {
    "comfortable_friendly": {"h.food": 5.0, "h.animals": 2, "th.surplus": 6, "rel.trust": 0.6, "rel.affection": 0.4,
                             "mem.friendship": 0.5, "a.age": 35},
    "comfortable_wronged": {"h.food": 5.0, "h.animals": 2, "th.surplus": 6, "rel.trust": 0.1, "rel.affection": -0.4,
                            "rel.rivalry": 0.5, "mem.grievance": 0.7, "memany.grievance": 0.7, "mem.cheated": 0.5,
                            "owes.overdue": 1, "owed.overdue": 1, "owes.amount": 10, "owed.amount": 10, "a.age": 35},
    "desperate_friendly": {"h.food": 0.3, "h.animals": 1, "a.young_children": 2, "a.stress": 0.7, "th.surplus": 6,
                           "rel.trust": 0.6, "rel.affection": 0.4, "mem.friendship": 0.5, "a.age": 35},
    "desperate_wronged": {"h.food": 0.3, "h.animals": 1, "a.young_children": 2, "a.stress": 0.7, "th.surplus": 6,
                          "rel.trust": 0.1, "rel.affection": -0.4, "rel.rivalry": 0.5, "mem.grievance": 0.7,
                          "memany.grievance": 0.7, "mem.cheated": 0.5, "owes.overdue": 1, "owed.overdue": 1,
                          "owes.amount": 10, "owed.amount": 10, "a.age": 35},
}

_REQ = re.compile(r"^\s*([\w.:]+)\s*(>=|<=|==|>|<)\s*(-?[\d.]+)\s*$")


class _Ctx:
    """A circumstance as decide sees it: every path reads the circumstance's value (0 when unset)."""

    def __init__(self, values: dict):
        self.values = values

    def num(self, path: str) -> float:
        return float(self.values.get(path, 0.0))

    def ok(self, cond: str) -> bool:
        m = _REQ.match(cond)
        if not m:
            return True                         # a condition the harness cannot read is taken as met
        x, op, y = self.num(m[1]), m[2], float(m[3])
        return {">=": x >= y, "<=": x <= y, "==": x == y, ">": x > y, "<": x < y}[op]


def load(pack: dict) -> list[dict]:
    """The named profiles plus generated ones up to `total`: each {id, note, traits (every catalogue trait)}."""
    spec = tomllib.loads(PROFILES.read_text())
    ids = [t["id"] for t in P.catalogue(pack)]
    level = {"high": spec["high"], "low": spec["low"]}
    out = []
    for p in spec["profile"]:
        unknown = set(p["traits"]) - set(ids)
        if unknown:
            raise ValueError(f"profile {p['id']}: unknown traits {sorted(unknown)}")
        tr = {k: 0.5 for k in ids} | {k: float(level.get(x, x)) for k, x in p["traits"].items()}
        out.append({"id": p["id"], "note": p.get("note", ""), "traits": tr})
    rng = random.Random(spec["generated_seed"])
    i = 0
    while len(out) < spec["total"]:
        # each trait independently low, ordinary or high: unusual combinations on purpose
        tr = {k: rng.choice((spec["low"], 0.5, spec["high"])) for k in ids}
        out.append({"id": f"generated_{i:02d}", "note": "generated: each trait low, ordinary or high at random",
                    "traits": tr})
        i += 1
    return out


def person(pack: dict, prof: dict):
    """A stand-in decider with this profile (every catalogue trait set, under the names people carry them)."""
    persona = {d["id"]: 0.5 for d in pack["personality"]["dimension"] if not d.get("retired")}
    for t in P.catalogue(pack):
        persona[t.get("legacy") or t["id"]] = prof["traits"][t["id"]]
    return SimpleNamespace(id=prof["id"], name=prof["id"], persona=persona, goal="",
                           skills={s["id"]: 0.5 for s in pack["skills"]})


def options(pack: dict, sid: str, ctx: _Ctx) -> list[dict]:
    if sid.endswith(":response"):
        act = sid.split(":")[0]
        return [o for o in pack["action"][act]["response"] if all(ctx.ok(c) for c in o.get("requires", []))]
    s = next(s for s in pack["situation"] if s["id"] == sid)
    return [pack["action"][a] | {"id": a} for a in s["actions"]
            if all(ctx.ok(c) for c in pack["action"][a].get("requires", []))]


def choices(pack: dict, prof: dict, sid: str, circ: str, samples: int) -> dict:
    """How often this profile takes each option, over `samples` draws of the decision noise."""
    ctx = _Ctx(CIRCUMSTANCES[circ])
    opts = options(pack, sid, ctx)
    v = SimpleNamespace(pack=pack, seed=0, p=pack.get("params", {}))
    a = person(pack, prof)
    n: dict = {}
    for i in range(samples):
        best, _, _ = mind.decide(v, a, opts, ctx, ("harness", sid, circ, i))
        n[best["id"]] = n.get(best["id"], 0) + 1
    return {k: round(x / samples, 4) for k, x in sorted(n.items())}


def tv(p: dict, q: dict) -> float:
    """Total variation distance between two choice distributions (0 same, 1 never the same choice)."""
    return round(0.5 * sum(abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in set(p) | set(q)), 4)


def run(pack: dict, samples: int = 200, situations=None) -> dict:
    situations = situations or SITUATIONS
    profs = load(pack)
    dist = {pr["id"]: {f"{s}|{c}": choices(pack, pr, s, c, samples) for s in situations for c in CIRCUMSTANCES}
            for pr in profs}
    cells = [f"{s}|{c}" for s in situations for c in CIRCUMSTANCES]
    ids = [pr["id"] for pr in profs]
    # distinct: share of profile pairs whose choices differ clearly (TV >= 0.2) in at least one cell
    pairs = [(a, b) for i, a in enumerate(ids) for b in ids[i + 1:]]
    gap = {(a, b): max(tv(dist[a][c], dist[b][c]) for c in cells) for a, b in pairs}
    apart = sum(1 for x in gap.values() if x >= 0.2)
    # named natures the decisions cannot tell apart (no cell differs by 0.1 or more)
    same = sorted(f"{a} = {b}" for (a, b), x in gap.items() if x < 0.1
                  and not a.startswith("generated_") and not b.startswith("generated_"))
    # open: every profile has a second choice at 5% or more somewhere
    open_ = {pid: max((sorted(d.values())[-2] if len(d) > 1 else 0.0) for d in dist[pid].values()) for pid in ids}
    # circumstance: per profile, the largest change between circumstances within one situation
    circ = {pid: max(tv(dist[pid][f"{s}|{c1}"], dist[pid][f"{s}|{c2}"]) for s in situations
                     for c1 in CIRCUMSTANCES for c2 in CIRCUMSTANCES if c1 < c2) for pid in ids}
    # traits: flip each catalogue trait low/high on the ordinary profile; the largest change in any cell
    base = next(pr for pr in profs if pr["id"] == "ordinary")
    effect = {}
    for t in P.catalogue(pack):
        lo = base | {"traits": base["traits"] | {t["id"]: 0.15}}
        hi = base | {"traits": base["traits"] | {t["id"]: 0.85}}
        effect[t["id"]] = max(tv(choices(pack, lo, s, c, samples), choices(pack, hi, s, c, samples))
                              for s in situations for c in CIRCUMSTANCES)
    return {"samples": samples, "profiles": len(ids), "situations": situations, "circumstances": list(CIRCUMSTANCES),
            "distinct_pairs": apart, "pairs": len(pairs), "indistinguishable_named": same, "open": open_,
            "circumstance": circ,
            "trait_effect": effect, "dist": dist, "notes": {pr["id"]: pr["note"] for pr in profs}}


def report(pack: dict, r: dict) -> str:
    cat = {t["id"]: t for t in P.catalogue(pack)}
    closed = [p for p, x in r["open"].items() if x < 0.05]
    flat = [p for p, x in r["circumstance"].items() if x < 0.1]
    lines = [
        "# Personality harness",
        "",
        f"{r['profiles']} profiles x {len(r['situations'])} situations x {len(r['circumstances'])} circumstances, "
        f"{r['samples']} noise draws each, through `mind.decide`.",
        "",
        "| Check | Result |",
        "| --- | --- |",
        f"| Different natures, different choices | {r['distinct_pairs']} of {r['pairs']} profile pairs differ clearly "
        f"(TV >= 0.2) somewhere |",
        f"| Not deterministic | {r['profiles'] - len(closed)} of {r['profiles']} profiles have a second choice "
        f"at >= 5% "
        f"somewhere{'; closed: ' + ', '.join(closed) if closed else ''} |",
        f"| Circumstances matter | {r['profiles'] - len(flat)} of {r['profiles']} profiles change (TV >= 0.1) "
        f"between circumstances{'; unmoved: ' + ', '.join(flat) if flat else ''} |",
        f"| Named natures decisions cannot tell apart | {len(r['indistinguishable_named'])} pairs (no cell differs by "
        f"0.1 or more) |",
        "",
        "## Which traits move any choice",
        "",
        "Each trait flipped from 0.15 to 0.85 on the ordinary profile; the largest change in any situation and "
        "circumstance (TV). Below 0.05 = no effect.",
        "",
        "| Trait | Group | Carried by | Largest change |",
        "| --- | --- | --- | --- |",
    ]
    for tid, x in sorted(r["trait_effect"].items(), key=lambda z: -z[1]):
        t = cat[tid]
        lines.append(f"| {tid} | {t['group']} | {t.get('legacy') or 'new'} | {x:.2f}{'' if x >= 0.05 else ' (none)'} |")
    if r["indistinguishable_named"]:
        lines += ["", "## Named natures that choose alike", "",
                  "These pairs differ in character but not in any choice:", ""]
        lines += [f"- {x.replace('_', ' ')}" for x in r["indistinguishable_named"]]
    lines += ["", "## Named profiles in the hardest circumstance (desperate, wronged)", "",
              "| Profile | Hunger | Debt due | Reeve's account | Grievance |", "| --- | --- | --- | --- | --- |"]
    for pid, note in r["notes"].items():
        if pid.startswith("generated_"):
            continue
        row = []
        for s in ("hunger", "debt_due", "reeve_account", "grievance"):
            d = r["dist"][pid].get(f"{s}|desperate_wronged", {})
            top = sorted(d.items(), key=lambda z: -z[1])[:2]
            row.append(", ".join(f"{k.replace('_', ' ')} {x:.0%}" for k, x in top))
        lines.append(f"| {pid.replace('_', ' ')} | " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    from .village import load_pack
    ap = argparse.ArgumentParser(description="personality harness (Human Nature & Agency M1)")
    ap.add_argument("--pack", default="england_1066")
    ap.add_argument("--samples", type=int, default=200)
    ap.add_argument("--out", help="directory for harness.json and harness.md")
    a = ap.parse_args(argv)
    pack = load_pack(a.pack)
    r = run(pack, a.samples)
    md = report(pack, r)
    if a.out:
        Path(a.out).mkdir(parents=True, exist_ok=True)
        (Path(a.out) / "harness.json").write_text(json.dumps(r, indent=1, sort_keys=True))
        (Path(a.out) / "harness.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
