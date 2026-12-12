#!/usr/bin/env python3
"""Run the digital resident through a scripted multi-day community and print the metrics.

  python3 run_sim.py                                   # fake speaker (9B time model), 5 days, scale 1.0
  python3 run_sim.py --sweep 0.25,0.5,1,2              # speaking-probability sweep (fake speaker)
  python3 run_sim.py --speaker openai --url http://127.0.0.1:8099 --days 2 --transcript out.txt
                                                       # real model: serve.py (Bonsai-9B) or llama-server
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sharedchat import metrics, sim                       # noqa: E402
from sharedchat.decision import Policy                    # noqa: E402
from sharedchat.speaker import FakeSpeaker, OpenAISpeaker  # noqa: E402
from sharedchat.traces import TraceBuilder                # noqa: E402


def one(args, scale, out_prefix=None):
    events, windows = TraceBuilder(days=args.days, seed=args.seed).build()
    sp = OpenAISpeaker(args.url, max_tokens=args.max_tokens) if args.speaker == "openai" else FakeSpeaker(seed=args.seed)
    res, gov, ad = sim.make(sp, Policy(scale=scale, seed=args.seed), seed=args.seed)
    res.identity.traits["talkativeness"] = scale      # the knob: talkativeness is what Policy.scale follows
    if args.eas:
        from sharedchat import eas_bridge
        eas_bridge.attach(res, args.eas)
    delivered = sim.run(events, res, ad, seed=args.seed)
    m = metrics.compute(delivered, windows, res, ad, gov, args.days)
    m["scale"] = scale
    if args.eas:
        m["eas_counts"] = res.eas[1].counts
    if out_prefix:
        with open(out_prefix + ".transcript.txt", "w") as f:
            items = [(e.t, e.room, e.user, e.text or f"[{e.kind}]") for e in delivered] + \
                    [(x["t"], x["room"], "AI" if x["outcome"] == "posted" else f"(ai {x['outcome']})",
                      f"[{x['kind']}{'/' + x['opp'] if x['opp'] else ''} p={x['p']}] {x['text']}")
                     for x in res.log]
            for t, room, u, text in sorted(items, key=lambda z: z[0]):
                d, s = divmod(int(t), 86400)
                f.write(f"d{d} {s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d} #{room:<12} {u:>12}: {text}\n")
        with open(out_prefix + ".audit.jsonl", "w") as f:
            for e in gov.log.entries:
                f.write(json.dumps(e) + "\n")
        res.save_identity(out_prefix + ".identity.json")
    return m


def table(args, scales):
    cols = ["scale", "msgs", "infer%", "gpu s/1K fg", "gpu s/1K bg", "AI posts", "AI share%", "interrupt%",
            "missed%", "missed by choice", "stuck helped%", "repeats", "welcomes"]
    print("| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    for s in scales:
        rows = []
        for seed in range(args.seeds):
            args.seed = seed
            rows.append(one(args, s))
        mean = lambda f: sum(f(r) for r in rows) / len(rows)
        frac = lambda k: mean(lambda r: int(r[k].split("/")[0]) / max(1, int(r[k].split("/")[1])))
        vals = [s, mean(lambda r: r["messages_in"]), mean(lambda r: r["pct_messages_triggering_inference"]),
                mean(lambda r: r["gpu_s_per_1k_messages"]["foreground"]),
                mean(lambda r: r["gpu_s_per_1k_messages"]["background"]), mean(lambda r: r["ai_posts"]),
                mean(lambda r: r["ai_share_of_room_messages_pct"]), mean(lambda r: r["interruption_rate_pct"] or 0),
                mean(lambda r: r["missed_pct"] or 0),
                mean(lambda r: r["missed_why"].get("chose_silence", 0) / max(1, r["missed_questions"]) * 100),
                100 * frac("stuck_groups_helped"),
                mean(lambda r: r["repeats"]["answered_after_a_person"] + r["repeats"]["said_twice"]),
                mean(lambda r: sum(int(v.split("/")[0]) for v in r["welcomes"].values()))]
        print("| " + " | ".join([str(s)] + [f"{v:.1f}" for v in vals[1:]]) + " |")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--days", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--speaker", choices=("fake", "openai"), default="fake")
    ap.add_argument("--url", default="http://127.0.0.1:8099")
    ap.add_argument("--max-tokens", type=int, default=80)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--sweep", default="")
    ap.add_argument("--out", default="", help="prefix for transcript / audit log / identity files")
    ap.add_argument("--eas", default="", help="path to the EAS thread's experiments/eas/activity.py: activities go through its ActivityManager")
    ap.add_argument("--seeds", type=int, default=1, help="with --sweep: mean over seeds 0..N-1 (a table)")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    scales = [float(x) for x in args.sweep.split(",")] if args.sweep else [args.scale]
    if args.seeds > 1:
        return table(args, scales)
    results = []
    for s in scales:
        prefix = f"{args.out}-s{s}" if args.out and len(scales) > 1 else (args.out or None)
        results.append(one(args, s, prefix))
    if args.json:
        print(json.dumps(results if len(results) > 1 else results[0], indent=1, default=str))
        return
    if len(results) == 1:
        print(json.dumps(results[0], indent=1, default=str))
        return
    keys = ["pct_messages_triggering_inference", "gpu_s_per_1k_messages", "ai_posts", "ai_share_of_room_messages_pct",
            "interruption_rate_pct", "missed_pct", "stuck_groups_helped", "repeats", "honest_about_being_ai",
            "welcomes", "spam", "traits_end"]
    for r in results:
        print(f"== scale {r['scale']}")
        for k in keys:
            print(f"  {k}: {r[k]}")


if __name__ == "__main__":
    main()
