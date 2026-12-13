#!/usr/bin/env python3
"""Replay a request trace through the GPU timing model (gpu_sim.py), FIFO vs EAS, for growing populations.

Input: a trace from resident_trace.py (or run_sim.py --trace). With --populations, the first N conversations
(r0..rN-1) of the trace share one GPU, so one large trace gives every population size. Timing model of the 9B agent
engine on the 1060, not measurements.

  python3 trace_sim.py traces/resident-256x3d.jsonl --populations 1,16,64,128,256 --out results/resident-pop
"""
import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gpu_sim import GPU, Job  # noqa: E402

ONE_SHOT = ("research", "consolidate")


def pct(xs, q):
    if not xs:
        return float("nan")
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def load(path):
    with open(path) as f:
        return [json.loads(x) for x in f if x.strip()]


def conv_index(c):
    return int(c[1:]) if c[:1] == "r" and c[1:].isdigit() else 0


def simulate(rows, mode, slots=8, evict="cost", spill=False, bg_max_wait=60.0, bg_wait_weight=0.0):
    gpu = GPU(mode=mode, slots=slots, evict=evict, spill=spill, bg_max_wait=bg_max_wait, bg_wait_weight=bg_wait_weight)
    jobs = []
    for rq in rows:
        dl = rq.get("deadline_ms")
        j = Job(rq["t"], rq["conversation"], rq["ctx"], rq["new"], max(1, rq.get("out", rq["max_tokens"])),
                prio=rq["rank"], deadline=None if dl is None else rq["t"] + dl / 1000.0, kind=rq["cls"],
                pausable=rq["pausable"], keep=rq["cls"] not in ONE_SHOT)
        j.priority = rq["priority"]
        jobs.append(j)
    jobs.sort(key=lambda j: j.t_arr)
    i, now = 0, 0.0
    end = (jobs[-1].t_arr if jobs else 0) + 3600
    while now <= end and (i < len(jobs) or gpu.has_work()):
        while i < len(jobs) and jobs[i].t_arr <= now:
            gpu.submit(jobs[i])
            i += 1
        nt = jobs[i].t_arr if i < len(jobs) else end + 1
        w = gpu.next_wake(now)
        if w is not None:
            nt = min(nt, w)
        dt = gpu.step(now, until=nt)
        now = now + dt if dt > 0 else nt
    span = max(1.0, (jobs[-1].t_arr - jobs[0].t_arr) if jobs else 1.0)
    out = {"mode": mode, "requests": len(jobs), "gpu_busy_pct": 100 * gpu.busy_ms / 1000 / span,
           "rebuild_tok": gpu.stats["rebuild_tok"], "unfinished": sum(1 for j in jobs if j.t_done is None)}
    for name, sel in (("interactive", lambda j: j.priority == "interactive"), ("direct", lambda j: j.kind == "direct"),
                      ("background", lambda j: j.priority == "background")):
        xs = [j for j in jobs if sel(j) and j.t_done is not None]
        tt = [j.t_first - j.t_arr for j in xs if j.t_first is not None]
        tot = [j.t_done - j.t_arr for j in xs]
        dl = [j for j in jobs if sel(j) and j.deadline is not None]
        met = sum(1 for j in dl if j.t_done is not None and j.t_done <= j.deadline)
        out[name] = {"n": sum(1 for j in jobs if sel(j)), "ttft_p50": pct(tt, 0.5), "ttft_p95": pct(tt, 0.95),
                     "ttft_max": max(tt) if tt else float("nan"), "total_p95": pct(tot, 0.95),
                     "deadline_met_pct": 100 * met / len(dl) if dl else float("nan")}
    return out


def fmt(x, d=1):
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{d}f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trace")
    ap.add_argument("--populations", default="")
    ap.add_argument("--slots", type=int, default=8)
    ap.add_argument("--evict", default="cost")
    ap.add_argument("--spill", default="")
    ap.add_argument("--bg-max-wait", type=float, default=60.0, help="starvation bound s (serve.py default 60; <0 off)")
    ap.add_argument("--bg-wait-weight", type=float, default=0.0, help="serve.py --agent-bg-wait-weight (0 = off)")
    ap.add_argument("--jitter-min", type=float, default=0.0,
                    help="shift each resident's whole timeline by a fixed random offset in +-N minutes (breaks the "
                         "lockstep of identical scripted communities; keeps the daily shape)")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    rows = load(a.trace)
    if a.jitter_min > 0:
        import random
        rng = random.Random(1)
        off = {}
        for r in rows:
            c = r["conversation"]
            if c not in off:
                off[c] = rng.uniform(-60 * a.jitter_min, 60 * a.jitter_min)
        rows = sorted((dict(r, t=r["t"] + off[r["conversation"]]) for r in rows), key=lambda r: r["t"])
    n_all = 1 + max(conv_index(r["conversation"]) for r in rows)
    pops = [int(x) for x in a.populations.split(",")] if a.populations else [n_all]
    res = []
    for n in pops:
        sub = [r for r in rows if conv_index(r["conversation"]) < n]
        for mode in ("fifo", "eas"):
            r = simulate(sub, mode, slots=a.slots, evict=a.evict, spill=a.spill or False,
                         bg_max_wait=None if a.bg_max_wait < 0 else a.bg_max_wait,
                         bg_wait_weight=a.bg_wait_weight)
            r["population"] = n
            res.append(r)
    lines = [f"Trace {os.path.basename(a.trace)}, {a.slots} slots, jitter +-{a.jitter_min:g} min, background starvation "
             f"bound {a.bg_max_wait:g} s, wait weight {a.bg_wait_weight:g}, timing model (not measurements)", "",
             "| residents | scheduler | requests | GPU busy % | interactive TTFT p50 / p95 / max s | direct deadline met % "
             "| background TTFT p95 s | rebuilt tokens | unfinished |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in res:
        i, d, b = r["interactive"], r["direct"], r["background"]
        lines.append(f"| {r['population']} | {r['mode']} | {r['requests']} | {fmt(r['gpu_busy_pct'], 2)} | "
                     f"{fmt(i['ttft_p50'], 2)} / {fmt(i['ttft_p95'], 2)} / {fmt(i['ttft_max'], 1)} | "
                     f"{fmt(d['deadline_met_pct'], 1)} | {fmt(b['ttft_p95'], 1)} | {r['rebuild_tok']} | {r['unfinished']} |")
    print("\n".join(lines))
    if a.out:
        with open(a.out + ".md", "w") as f:
            f.write("\n".join(lines) + "\n")
        with open(a.out + ".json", "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
