#!/usr/bin/env python3
"""Request traces from the shared-chat resident's real day loop (replaces EAS's synthetic social layer).

The EAS simulation (community.py + policies.Entity) invented its own entity. This driver runs the resident that the
shared-chat thread builds instead (experiments/sharedchat, PR 37: presence, activity curve, threads, commitments,
pursuits, held mentions), wired to EAS through sharedchat/eas_bridge.py, and records every model call it makes:

  t           when the resident created the job (= when it would submit the request to a shared GPU)
  conversation the resident (its persona prompt is the reusable prefix: serve.py's slot reuse is by common prefix,
              and every call of one resident starts with the same persona)
  room, kind  where and what (answer, contribute, welcome, reflect, pursue, commitment, share, callback, ...)
  cls, priority, rank, deadline_ms, pausable   the EAS activity (activity.py), as sent to serve.py --agent-policy
  ctx         persona tokens (rebuilt only when the resident's state is not resident in a slot)
  new         the rest of the prompt (room state, recent messages, task); every call is a fresh prompt
  max_tokens  the resident's limit (80); out = tokens the fake speaker produced
  fresh       true: the prompt does not extend the previous one (eas_replay sends persona + new each time)

Several residents (seeds, alternating communities a/b) can share one GPU: --residents N gives a population trace
with conversation ids r0..rN-1, the input to trace_sim.py (timing model, EAS vs FIFO) and eas_replay.py (real engine).

The humans, their reactions and the fake speaker's time model are the shared-chat thread's (scripted, not people).

  python3 resident_trace.py --sharedchat ../sharedchat --residents 4 --days 3 --out traces/resident-4x3d.jsonl
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def tokens(s):
    return max(1, len(s) // 4)          # the fake speaker's own estimate (sharedchat/speaker.py)


def run_one(sc, idx, seed, community, days, idle_last):
    from sharedchat import eas_bridge, sim
    from sharedchat.decision import Policy
    from sharedchat.speaker import FakeSpeaker
    from sharedchat.traces import TraceBuilder

    idle = (days - 1,) if idle_last and days > 2 else ()
    ev, _ = TraceBuilder(days, seed, community=community, idle_days=idle).build()
    rows = []

    class Recording(FakeSpeaker):
        def generate(self, messages, seed=0):
            out = super().generate(messages, seed=seed)
            j = res_box[0]._pending
            a = j.meta.get("activity")
            persona = tokens(messages[0]["content"])
            body = sum(tokens(m["content"]) for m in messages[1:])
            # the room transcript part ("Recent messages:" block): what residents of one server could share
            u = messages[-1]["content"]
            tr = 0
            if "Recent messages:" in u:
                tr = tokens(u.split("Recent messages:", 1)[1].split("Your task:", 1)[0])
            req = a.to_request(j.t) if a is not None else {}
            rows.append({"t": round(j.t, 3), "conversation": f"r{idx}", "room": j.room, "kind": j.kind,
                         "cls": req.get("class", "participate"), "priority": req.get("priority", "interactive"),
                         "rank": req.get("rank", 1), "deadline_ms": req.get("deadline_ms"),
                         "pausable": req.get("pausable", False), "ctx": persona, "new": body + 8,
                         "max_tokens": 80, "out": out["completion_tokens"], "transcript": tr, "fresh": True,
                         "skip": out["text"] == "SKIP"})
            return out

    sp = Recording(seed=seed)
    res, gov, ad = sim.make(sp, Policy(seed=seed), seed=seed)
    res_box = [res]
    eas_bridge.attach(res, os.path.join(HERE, "activity.py"))
    # which job is being generated: the resident sets inflight after generate(), so peek at prompt() instead
    orig_prompt = res.prompt

    def prompt(j, now):
        res._pending = j
        return orig_prompt(j, now)
    res.prompt = prompt
    sim.run(ev, res, ad, seed=seed, until=days * 86400)
    mgr = res.eas[1]
    return rows, dict(mgr.counts), {"human_msgs": sum(1 for e in ev if e.kind == "msg"),
                                    "posts": sum(1 for x in res.log if x["outcome"] == "posted")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sharedchat", default=os.environ.get("SHAREDCHAT", os.path.join(HERE, "..", "sharedchat")),
                    help="experiments/sharedchat of the shared-chat branch (PR 37)")
    ap.add_argument("--residents", type=int, default=1)
    ap.add_argument("--days", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-idle", dest="idle_last", action="store_false")
    ap.add_argument("--jitter-min", type=float, default=0.0,
                    help="shift each resident's timeline by a fixed random offset in +-N minutes (the scripted "
                         "communities share join times; real servers would not)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sc = os.path.abspath(a.sharedchat)
    if not os.path.isdir(os.path.join(sc, "sharedchat")):
        sys.exit(f"no sharedchat package under {sc} (check out the shared-chat branch, PR 37, and pass --sharedchat)")
    sys.path.insert(0, sc)
    rows, info = [], []
    for i in range(a.residents):
        community = "ab"[i % 2]
        r, counts, base = run_one(sc, i, a.seed + i, community, a.days, a.idle_last)
        if a.jitter_min > 0:
            import random
            off = random.Random(1000 + i).uniform(-60 * a.jitter_min, 60 * a.jitter_min)
            for x in r:
                x["t"] = round(max(0.0, x["t"] + off), 3)
        rows += r
        info.append(dict(resident=f"r{i}", seed=a.seed + i, community=community, calls=len(r), eas=counts, **base))
    rows.sort(key=lambda x: x["t"])
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        for x in rows:
            f.write(json.dumps(x) + "\n")
    with open(a.out.rsplit(".", 1)[0] + ".info.json", "w") as f:
        json.dump(dict(days=a.days, jitter_min=a.jitter_min, residents=info), f, indent=1)
    by = {}
    for x in rows:
        by[x["cls"]] = by.get(x["cls"], 0) + 1
    print(f"{len(rows)} calls from {a.residents} resident(s) over {a.days} days: {dict(sorted(by.items()))}")
    for x in info:
        print(f"  {x['resident']} ({x['community']}, seed {x['seed']}): {x['calls']} calls, {x['posts']} posts, "
              f"{x['human_msgs']} human messages")


if __name__ == "__main__":
    main()
