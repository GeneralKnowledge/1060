#!/usr/bin/env python3
"""The four resident tests over several seeds, plus a separate pathway/0.1 coverage report (when --entity is
given): for every simulated run, the world's decision points by pathway, the records logged, and the two halves
of the acceptance gate reported separately: coverage (every world point has exactly one record of its pathway,
no record without a point) and replay (each record's decision follows from its inputs).

  python3 run_multiseed.py --seeds 5                       # behaviour only
  python3 run_multiseed.py --seeds 5 --entity ../entity    # behaviour + pathway coverage report
"""
import argparse
import json
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_tests4 as T   # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--entity", default="")
    ap.add_argument("--md", default="")
    ap.add_argument("--json", default="")
    args = ap.parse_args()
    T.ENTITY = os.path.abspath(args.entity) if args.entity else None
    seeds = list(range(args.seeds))
    res = defaultdict(lambda: {"pass": 0, "n": 0, "fails": []})
    order, extra = [], defaultdict(list)
    for s in seeds:
        for name, fn in T.TESTS.items():
            base = s * 3 if name == "ignored" else s        # ignored averages 3 seeds itself: no overlap
            checks, info = fn(base)
            for c in checks:
                k = (name, c["check"])
                if k not in res:
                    order.append(k)
                r = res[k]
                r["n"] += 1
                r["pass"] += c["pass"]
                if not c["pass"]:
                    r["fails"].append((s, json.dumps(c["got"], default=str)[:90]))
            if name == "empty":
                extra["no_ai_unprompted_per_day"].append(info["no_ai_unprompted_per_day"])
            print(f"seed {s} {name}: {sum(c['pass'] for c in checks)}/{len(checks)}", file=sys.stderr)
    lines = [f"# Four resident tests over {len(seeds)} seeds ({'pathways on' if T.ENTITY else 'pathways off'}, "
             "fake speaker)", "", "| test | check | seeds passing | failures (seed: got) |", "|---|---|---|---|"]
    for k in order:
        r = res[k]
        lines.append(f"| {k[0]} | {k[1]} | {r['pass']}/{r['n']} | "
                     f"{'; '.join(f'{s}: {g}' for s, g in r['fails'][:2])} |")
    tot, ok = sum(r["n"] for r in res.values()), sum(r["pass"] for r in res.values())
    lines += ["", f"**{ok}/{tot} check-runs pass.**", ""]
    per_day = [x for run in extra["no_ai_unprompted_per_day"] for x in run]
    if per_day:
        lines.append(f"Unprompted posts per day when people chat but never address it: mean "
                     f"{sum(per_day) / len(per_day):.2f}, days with 0: {per_day.count(0)}/{len(per_day)}, "
                     f"max {max(per_day)} (DAY.md soft target 1-3; not forced).")
    out = {"checks": {f"{a} | {b}": v for (a, b), v in res.items()}, "no_ai_per_day": per_day}
    if T.ENTITY:
        pts, recs = Counter(), Counter()
        cov, rep, unv, posts, sysp = [], [], [], 0, 0
        for r in T.RUNS:
            pts.update(r["points"])
            recs.update(r["records"])
            cov += [(r["seed"], r["days"], p) for p in r["coverage_problems"]]
            rep += [(r["seed"], r["days"], p) for p in r["replay_problems"]]
            unv += [(r["seed"], r["days"], p["id"]) for p in r["unverified_posts"]]
            posts += r["posts"]
            sysp += r["system_posts"]
        lines += ["", "## Pathway coverage report (pathway/0.1, separate acceptance gate)", "",
                  f"{len(T.RUNS)} simulated runs. Decision points come from the world's event log (sim.World), "
                  "never from the resident.", "", "| pathway | world points | records |", "|---|---|---|"]
        for k in sorted(set(pts) | set(recs)):
            lines.append(f"| {k} | {pts[k]} | {recs[k]} |")
        lines += ["", f"- Coverage problems (missing invocation, wrong pathway, two decisions for one point, "
                      f"record without a point): **{len(cov)}** {cov[:3] if cov else ''}",
                  f"- Replay problems (decision doesn't follow from inputs, wrong dims, id reuse, belief without "
                  f"Self Model change): **{len(rep)}** {rep[:3] if rep else ''}",
                  f"- Posting routes, checked from the platform's side (Discord nonce): {posts} visible posts, "
                  f"{sysp} of them system messages (audit log, owner-command replies); posts that are neither "
                  f"system nor verified: **{len(unv)}** {unv[:3] if unv else ''}"]
        out["coverage"] = {"runs": len(T.RUNS), "points": dict(pts), "records": dict(recs),
                           "coverage_problems": cov, "replay_problems": rep, "unverified_posts": unv}
    md = "\n".join(lines)
    print(md)
    if args.md:
        open(args.md, "w").write(md + "\n")
    if args.json:
        json.dump(out, open(args.json, "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
