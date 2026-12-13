#!/usr/bin/env python3
"""The resident with its six personality decisions made through pathway/0.1 (Self Model thread, branch a2qqwr),
and the replay check: conform(log, dims, sm, expected = the world's decision points) must be empty, i.e. every
decision follows from its recorded inputs and no decision point is unaccounted for.

  python3 run_pathways.py --entity ../entity                    # 14 days, community a, thoughtful_human
  python3 run_pathways.py --entity ../entity --divergence       # same personality, communities a and b
  python3 run_pathways.py --entity ../entity --profiles         # all dimensions 0.15 / 0.5 / 0.85

--entity is experiments/entity from branch claude/project-thread-a2qqwr (pathway/0.1 frozen at 8696413).
Fake speaker; behaviour only.
"""
import argparse
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sharedchat import metrics, pathways_bridge, sim     # noqa: E402
from sharedchat.core import jaccard                       # noqa: E402
from sharedchat.decision import Policy                    # noqa: E402
from sharedchat.speaker import FakeSpeaker                # noqa: E402
from sharedchat.traces import TraceBuilder                # noqa: E402


def go(entity, days=14, seed=0, community="a", config="thoughtful_human", dims=None, **tb):
    ev, w = TraceBuilder(days, seed, community=community, views=True, **tb).build()
    res, gov, ad = sim.make(FakeSpeaker(seed=seed), Policy(seed=seed), seed=seed)
    pw = pathways_bridge.attach(res, entity, config, dims=dims)
    world = sim.World(days, seed)
    d = sim.run(ev, res, ad, seed=seed, until=days * 86400, world=world)
    pts = world.points(d)
    problems = pw.conform(pts) + [(p["id"], "visible post without verification") for p in
                                  pw.unverified_posts(ad.posted)]
    return res, d, w, pw, pts, problems


def summary(res, d, w, pw, pts, problems, days):
    m = metrics.day_metrics(d, w, res, days)
    recs = Counter(r["pathway"] for r in pw.log)
    want = Counter(p["pathway"] for p in pts)
    dec = Counter()
    for r in pw.log:
        x = r["decision"]
        key = {"reading": lambda: f"read {len(x['read'])}",
               "belief": lambda: "formed" if x["formed"] else "not formed",
               "agenda": lambda: "waits" if not x["pick"] else "works",
               "challenge": lambda: "challenges" if x["challenge"] else "lets it pass",
               "revision": lambda: "revises" if x["revise"] else "keeps view",
               "verification": lambda: x["action"]}[r["pathway"]]()
        dec[f"{r['pathway']}: {key}"] += 1
    posted = Counter(x["kind"] for x in res.log if x["outcome"] == "posted")
    return {"dims": pw.dims, "points": dict(want), "records": dict(recs),
            "conform_problems": len(problems), "first_problems": problems[:5],
            "posts_without_verification": len(pw.unverified_posts(res.gov.adapter.posted)),
            "system_posts": sum(1 for p in res.gov.adapter.posted if p.get("system")),
            "decisions": dict(sorted(dec.items())),
            "beliefs": {t: {"stance": k["stance"], "confidence": k["confidence"], "evidence": len(k["evidence"])}
                        for t, k in res.kn.items()},
            "pursuits": m["pursuits"], "posted": dict(posted),
            "withdrawn_unverified": sum(1 for x in res.log if x["outcome"] == "withdrawn_unverified"),
            "unprompted_posts": m["unprompted_posts"], "interests_top": m["interests_top"][:6]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--entity", required=True, help="path to experiments/entity (branch a2qqwr)")
    ap.add_argument("--days", type=int, default=14)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--config", default="thoughtful_human")
    ap.add_argument("--divergence", action="store_true")
    ap.add_argument("--profiles", action="store_true")
    ap.add_argument("--json", default="")
    args = ap.parse_args()
    ent = os.path.abspath(args.entity)
    out = {}
    if args.profiles:
        for lvl in (0.15, 0.5, 0.85):
            dims = {k: lvl for k in ("openness", "sociability", "assertiveness", "playfulness", "empathy",
                                     "scepticism", "drive", "caution", "independence")}
            r = go(ent, args.days, args.seed, dims=dims)
            out[f"all_{lvl}"] = summary(*r, args.days)
    elif args.divergence:
        for c in ("a", "b"):
            r = go(ent, args.days, args.seed, community=c, config=args.config)
            out[c] = summary(*r, args.days)
            out[c]["likes"] = {u: (p["interests"].most_common(1) or [("", 0)])[0][0] for u, p in r[0].mem.people.items()}
        a, b = out["a"], out["b"]
        out["overlap"] = {"interests": round(jaccard(a["interests_top"], b["interests_top"]), 2),
                          "beliefs": round(jaccard(sorted(a["beliefs"]), sorted(b["beliefs"])), 2),
                          "pursuits": round(jaccard(a["pursuits"]["topics"], b["pursuits"]["topics"]), 2),
                          "people_same_top_interest": round(
                              sum(a["likes"][u] == b["likes"].get(u) for u in a["likes"]) / max(1, len(a["likes"])), 2)}
    else:
        r = go(ent, args.days, args.seed, config=args.config)
        out = summary(*r, args.days)
    print(json.dumps(out, indent=1, default=str))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f, indent=1, default=str)
    bad = [k for k, v in (out.items() if not args.profiles and not args.divergence else
                          ((k, v) for k, v in out.items() if isinstance(v, dict) and "conform_problems" in v))
           if (v if isinstance(v, int) else v.get("conform_problems", 0) if isinstance(v, dict) else 0)] \
        if (args.profiles or args.divergence) else ([1] if out["conform_problems"] else [])
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
