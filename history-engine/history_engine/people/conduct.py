"""Before-picture of wrongdoing (Human Nature & Agency, Milestone 1): what people do to others, what follows,
and what kind of people do it.

For each rule-breaking or harmful action the pack already offers (theft, a short account, keeping out of a
creditor's way, slander, striking at property...), over whole village runs:

- how often it happens (per 1,000 person-years);
- how often a skill check went the doer's way (where the action has one);
- how often someone else responded to it later (a record by another person citing it: an accusation, a court
  case, a refusal) and how often nothing answered it at all;
- the doers' traits against everyone's (legacy dimensions and the new catalogue), so Milestone 2 can show
  whether the new traits start to matter.

It also lists the places in the code that read a personality trait outside `mind.decide` (rates and rolls),
which Milestone 2 moves into decisions where they are choices. It changes nothing in the world.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

from . import personality as P

# The pack's actions that break a rule or harm someone else, as their own texts describe them.
WRONGS = ["steal", "steal_beast", "keep_some_back", "avoid_creditor", "slander", "strike_at_property",
          "lie_in_wait", "come_to_blows", "begin_affair", "hide_from_summons", "withhold_dues", "take_it_all",
          "spread_gossip", "insult", "seize_goods"]

_ROLL = re.compile(r"persona\[\"(\w+)\"\]")
_SKIP = {"featurecheck.py", "experiment.py", "views.py", "story.py", "follow.py", "personality.py",
         "profiles.py", "conduct.py", "capcheck.py", "realmcheck.py", "checks.py"}


def person_years(v) -> float:
    return sum(max(0, min(p.died if p.died is not None else v.end, v.end) - max(p.born, v.start)) / 12
               for p in v.people.values())


def tally(v) -> dict:
    """One run: per wrong, counts, check outcomes, responses by others, and the doers."""
    later: dict = {}
    for r in v.records:
        for c in r.cause:
            later.setdefault(c, []).append(r)
    out = {}
    for r in v.records:
        if r.action not in WRONGS or r.kind != "decision":
            continue
        t = out.setdefault(r.action, {"n": 0, "checked": 0, "succeeded": 0, "answered": 0, "doers": []})
        t["n"] += 1
        if "succeed" in r.outcome or "failed" in r.outcome:
            t["checked"] += 1
            t["succeeded"] += "succeed" in r.outcome
        if any(x.actor not in (None, r.actor) for x in later.get(r.id, [])):
            t["answered"] += 1
        t["doers"].append(r.actor)
    return out


def outside_decide(root: Path) -> list[str]:
    """file:line of every trait read outside `mind.decide` in simulation code (checks and reports excluded)."""
    hits = []
    for f in sorted(root.glob("*.py")):
        if f.name in _SKIP:
            continue
        for i, line in enumerate(f.read_text().splitlines(), 1):
            for m in _ROLL.finditer(line):
                hits.append(f"{f.name}:{i} {m[1]}")
    return hits


def run(pack: dict, feed: list, seeds=(1, 2, 3, 4), end: str = "1096-12", domesday=None) -> dict:
    from .village import Village
    total: dict = {}
    py = 0.0
    traits_all: dict = {}
    traits_doers: dict = {}
    for seed in seeds:
        v = Village(pack, seed, 1066, [dict(x) for x in feed], end=end, domesday=domesday).run()
        py += person_years(v)
        adults = [p for p in v.people.values() if p.age(v.end if p.died is None else p.died) >= 16]
        for p in adults:
            for k, x in P.profile(pack, p).items():
                traits_all.setdefault(k, []).append(x)
            for d in ("morality", "temperament", "intellect"):       # whichever of these people still carry
                if d in p.persona:
                    traits_all.setdefault(d, []).append(p.persona[d])
        for act, t in tally(v).items():
            T = total.setdefault(act, {"n": 0, "checked": 0, "succeeded": 0, "answered": 0, "doers": 0})
            for k in ("n", "checked", "succeeded", "answered"):
                T[k] += t[k]
            T["doers"] += len(set(t["doers"]))
            for pid in t["doers"]:
                p = v.people[pid]
                for k, x in P.profile(pack, p).items():
                    traits_doers.setdefault(act, {}).setdefault(k, []).append(x)
                for d in ("morality", "temperament", "intellect"):
                    if d in p.persona:
                        traits_doers.setdefault(act, {}).setdefault(d, []).append(p.persona[d])
    mean_all = {k: round(statistics.mean(x), 3) for k, x in traits_all.items()}
    lean = {}
    for act, ts in traits_doers.items():
        # how far the doers' mean sits from everyone's, per trait: the three largest either way
        d = sorted(((round(statistics.mean(x) - mean_all[k], 3), k) for k, x in ts.items()), key=lambda z: -abs(z[0]))
        lean[act] = d[:4]
    return {"seeds": list(seeds), "end": end, "person_years": round(py), "wrongs": total, "lean": lean,
            "mean_all": mean_all,
            "outside_decide": outside_decide(Path(__file__).parent)}


def report(r: dict) -> str:
    py = r["person_years"] or 1
    lines = ["# Before-picture: wrongdoing in the village", "",
             f"Seeds {', '.join(map(str, r['seeds']))}, 1066 to {r['end']}, {r['person_years']:,} person-years, "
             "generic village (no Domesday entry). Leans are per act: how far the doers' mean trait sits from "
             "everyone's.", "",
             "| Wrong | Per 1,000 person-years | Distinct doers | Check went their way | Answered by someone else | "
             "Doers lean (difference from everyone's mean) |",
             "| --- | --- | --- | --- | --- | --- |"]
    for act, t in sorted(r["wrongs"].items(), key=lambda z: -z[1]["n"]):
        chk = f"{t['succeeded']}/{t['checked']}" if t["checked"] else "no check"
        lean = ", ".join(f"{k} {d:+.2f}" for d, k in r["lean"].get(act, []))
        lines.append(f"| {act.replace('_', ' ')} | {1000 * t['n'] / py:.1f} | {t['doers']} | {chk} | "
                     f"{t['answered']}/{t['n']} | {lean} |")
    lines += ["", "## Trait reads outside mind.decide", "",
              "Rolls and rates that read a trait directly. Milestone 2 moves the ones that are choices into "
              "decisions; rates (how often someone talks) may stay.", ""]
    lines += [f"- `{h}`" for h in r["outside_decide"]]
    return "\n".join(lines) + "\n"


def main(argv=None):
    import sys
    from .village import load_pack
    ap = argparse.ArgumentParser(description="wrongdoing before-picture (Human Nature & Agency M1)")
    ap.add_argument("--seeds", default="1,2,3,4")
    ap.add_argument("--end", default="1096-12")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
    from test_village import feed                         # the small stand-in world the village tests use
    pack = load_pack("england_1066")
    r = run(pack, feed(), tuple(int(s) for s in a.seeds.split(",")), a.end)
    md = report(r)
    if a.out:
        Path(a.out).mkdir(parents=True, exist_ok=True)
        (Path(a.out) / "conduct.json").write_text(json.dumps(r, indent=1, sort_keys=True))
        (Path(a.out) / "conduct.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
