#!/usr/bin/env python3
"""The resident's day (DAY.md): run a simulated community, print the day checks and a readable day report.

  python3 run_day.py                          # 6 days (day 5 idle), fake speaker, community a
  python3 run_day.py --divergence             # same seed, communities a and b: do interests differ?
  python3 run_day.py --speaker openai --url http://127.0.0.1:8099 --days 3 --out runs/day   # real model
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sharedchat import metrics, sim                       # noqa: E402
from sharedchat.core import jaccard                       # noqa: E402
from sharedchat.decision import Policy                    # noqa: E402
from sharedchat.speaker import FakeSpeaker, OpenAISpeaker  # noqa: E402
from sharedchat.traces import TraceBuilder                # noqa: E402


def run(args, community, seed):
    idle = (args.days - 1,) if args.idle_last and args.days > 2 else ()
    ev, w = TraceBuilder(args.days, seed, community=community, idle_days=idle).build()
    sp = OpenAISpeaker(args.url, max_tokens=args.max_tokens) if args.speaker == "openai" else FakeSpeaker(seed=seed)
    res, gov, ad = sim.make(sp, Policy(seed=seed), seed=seed)
    if args.eas:
        from sharedchat import eas_bridge
        eas_bridge.attach(res, args.eas)
    d = sim.run(ev, res, ad, seed=seed, until=args.days * 86400)
    return res, d, w, ad, gov


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--days", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--community", default="a", choices=("a", "b"))
    ap.add_argument("--no-idle", dest="idle_last", action="store_false", help="don't make the last day idle")
    ap.add_argument("--speaker", choices=("fake", "openai"), default="fake")
    ap.add_argument("--url", default="http://127.0.0.1:8099")
    ap.add_argument("--max-tokens", type=int, default=80)
    ap.add_argument("--eas", default="")
    ap.add_argument("--divergence", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    if args.divergence:
        out = {}
        for c in ("a", "b"):
            res, d, w, ad, gov = run(args, c, args.seed)
            m = metrics.day_metrics(d, w, res, args.days)
            out[c] = {"interests": m["interests_top"], "opinions": m["opinion_topics"],
                      "rooms": sorted(r for r, x in ad.rooms().items() if x.get("dynamic")),
                      "shared": [i.topic for i in res.intent.items.values() if i.status == "shared"]}
        a, b = out["a"], out["b"]
        out["overlap"] = {k: round(jaccard(a[k], b[k]), 2) for k in ("interests", "opinions", "rooms", "shared")}
        print(json.dumps(out, indent=1))
        return
    res, d, w, ad, gov = run(args, args.community, args.seed)
    m = metrics.day_metrics(d, w, res, args.days)
    base = metrics.compute(d, w, res, ad, gov, args.days)
    m["room_metrics"] = {k: base[k] for k in ("messages_in", "pct_messages_triggering_inference",
                                              "gpu_s_per_1k_messages", "interruption_rate_pct", "missed_pct",
                                              "missed_why", "repeats", "speaker_outcomes", "audit")}
    rep = metrics.day_report(res, d, args.days)
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out + ".day.json", "w") as f:
            json.dump(m, f, indent=1, default=str)
        with open(args.out + ".day-report.md", "w") as f:
            f.write(f"# Resident day report (community {args.community}, seed {args.seed}, {args.speaker})\n{rep}\n")
    print(json.dumps({k: v for k, v in m.items() if k != "days"}, indent=1, default=str))
    for x in m["days"]:
        print(x)
    if not args.out:
        print(rep)


if __name__ == "__main__":
    main()
