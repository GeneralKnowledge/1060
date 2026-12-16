#!/usr/bin/env python3
"""EAS experiment: one simulated Discord evening (30 members, 5 channels, 8 h) per seed and load, played against
four behaviours on the same 9B/GTX 1060 timing model. Writes results/<tag>.json and prints a Markdown table.

    python3 run_sim.py                    # loads 1x, 4x, 8x, seeds 1-10 (a few minutes on a laptop CPU)
    python3 run_sim.py --seeds 1 --loads 1
"""
import argparse
import json
import os
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from community import Community                      # noqa: E402
from gpu_sim import GPU                              # noqa: E402
from policies import Chatbot, BatchedObserver, Entity  # noqa: E402

BEHAVIOURS = {
    "chatbot": (Chatbot, "fifo"),
    "observer": (BatchedObserver, "fifo"),
    "entity": (Entity, "eas"),
    "entity-fifo": (Entity, "fifo"),      # ablation: same entity, today's FIFO scheduler
    "entity-busy": (Entity, "eas"),       # hungry mind: up to 4 research activities, starts them below 95 % busy
    "entity-busy-fifo": (Entity, "fifo"),
}
HUNGRY = dict(appetite=4, spare_busy=0.95, compute_share=0.95)
KW = {"entity-busy": HUNGRY, "entity-busy-fifo": HUNGRY}


def pct(xs, q):
    if not xs:
        return float("nan")
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def run(name, seed, load, hours=8, slots=8, tolerant=False, channels=5, evict="cost", spill=False, trace=None, **kw):
    cls, mode = BEHAVIOURS[name]
    w = Community(seed=seed, hours=hours, load=load, tolerant=tolerant, channels=channels)
    gpu = GPU(mode=mode, slots=slots, evict=evict, spill=spill)
    pol = cls(w, gpu, seed, **{**KW.get(name, {}), **kw})
    if trace:
        pol.trace = []
    now, end = 0.0, w.T + 1800
    while now <= end:
        for m in w.pop_due(now):
            pol.on_message(m, now)
        pol.tick(now)
        cand = [x for x in (w.next_time(), pol.next_t) if x is not None and x > now]
        nt = min(cand) if cand else end + 1
        dt = gpu.step(now, until=nt)
        now = now + dt if dt > 0 else nt
    E = w.finish()
    if trace:
        with open(trace, "w") as f:
            for rq in pol.trace:
                f.write(json.dumps(rq) + "\n")
    busy_s = gpu.busy_ms / 1000
    hm = max(1, E["human_msgs"])
    bg = sum(v for k, v in gpu.ms_by_kind.items() if k in ("understand", "consolidate", "research", "initiative"))
    r = dict(
        behaviour=name, seed=seed, load=load, human_msgs=E["human_msgs"],
        gpu_busy_pct=100 * busy_s / (w.T + 1800), gpu_s_per_1k=1000 * busy_s / hm, requests_per_1k=1000 * pol.req / hm,
        background_gpu_pct=100 * bg / max(1, gpu.busy_ms),
        ttft_p50=pct(pol.lat, 0.5), ttft_p95=pct(pol.lat, 0.95),
        direct_p50=pct(E["direct_lat"], 0.5), direct_p95=pct(E["direct_lat"], 0.95),
        direct_ok_pct=100 * E["direct_ok"] / max(1, E["direct_total"]),
        direct_missed=E["direct_missed"],
        stuck_helped_pct=100 * E["stuck_helped"] / max(1, E["stuck_total"]),
        args_ok=E["args_ok"], args_total=E["args_total"], args_missed=E.get("args_missed", 0),
        joins_ok=E["joins_ok"], joins_total=E["joins_total"],
        posts=E["posts"], posts_per_100=100 * E["posts"] / hm, engaged_pct=100 * E["engaged"] / max(1, E["posts"]),
        interrupt=E["interrupt"], stale=E["stale"], spam_reply=E["spam_reply"], noise_reply=E["noise_reply"],
        repeat=E["repeat"], redundant=E["redundant"], fuel=E["fuel"], dominating=E["dominating"],
        unwanted_pct=100 * (E["interrupt"] + E["stale"] + E["spam_reply"] + E["noise_reply"] + E["repeat"]
                            + E["redundant"] + E["fuel"]) / max(1, E["posts"]),
        self_posts=E["self_posts"], self_engaged=E["self_engaged"], callbacks=E["callbacks"],
        enjoy=E["enjoy"], annoyance=E["annoyance"],
        evictions=gpu.stats["evictions"], rebuild_tok=gpu.stats["rebuild_tok"], cancelled=gpu.stats["cancelled"],
        paused_passes=gpu.stats["paused_passes"], req_by=pol.req_by,
        warm_evicted=gpu.stats["warm_evicted"], bg_evicted=gpu.stats["bg_evicted"], bg_lost_tok=gpu.stats["bg_lost_tok"],
        spill_ms=gpu.stats["spill_ms"], restored=gpu.stats["restored"],
        casual_ok=E["casual_ok"], casual_total=E["casual_total"], direct_total=E["direct_total"],
        direct_ok=E["direct_ok"],
        gpu_ms_by_kind={k: round(v) for k, v in gpu.ms_by_kind.items()},
    )
    if isinstance(pol, Entity):
        it = pol.am.agenda.values()
        r.update(thought_silent_pct=100 * (1 - pol.thoughts_spoken / max(1, pol.thoughts)), thoughts=pol.thoughts, thoughts_spoken=pol.thoughts_spoken, cpu_actions=pol.cpu_actions,
                 researched=sum(1 for i in it if i.done_t is not None),
                 shared=sum(i.shared for i in it), am_counts=pol.am.counts, research_tok=pol.research_tok)
        rr, rs = pol.research_rounds, pol.research_shared
        span_h = (w.T + 1800) / 3600
        res_jobs = [j for j in pol.jobs if j.kind == "research" and j.t_done]
        r.update(
            research_rounds=sum(rr.values()), research_topics=len(rr),
            research_topics_shared=sum(1 for t in rr if t in rs),
            research_topics_engaged=sum(1 for t in rr if rs.get(t, [0, 0])[1] > 0),
            useful_research_pct=100 * sum(n for t, n in rr.items() if rs.get(t, [0, 0])[1] > 0) / max(1, sum(rr.values())),
            talk_per_hour=len(pol.am.talk.posts) / span_h,
            compute_share_pct=100 * pol.am.compute.total_ms / 1000 / (w.T + 1800),
            research_pauses_mean=(sum(getattr(j, "pauses", 0) for j in res_jobs) / len(res_jobs)) if res_jobs else 0,
            research_slowdown=(sum((j.t_done - j.t_arr) for j in res_jobs) / len(res_jobs) / (1200 * 0.0034 + 600 * 0.0175))
            if res_jobs else float("nan"),
        )
    return r


COLS = [("gpu_busy_pct", "GPU busy %", 1), ("gpu_s_per_1k", "GPU s / 1k msgs", 0), ("requests_per_1k", "requests / 1k", 0),
        ("background_gpu_pct", "bg GPU %", 0), ("ttft_p95", "interactive TTFT p95 s", 1), ("direct_p50", "direct p50 s", 1), ("direct_p95", "direct p95 s", 1),
        ("direct_ok_pct", "direct questions in patience %", 0), ("casual_ok", "casual mentions answered quickly", 1), ("stuck_helped_pct", "stuck Qs helped %", 0),
        ("args_ok", "args moderated in time", 1), ("args_missed", "args never moderated", 1),
        ("joins_ok", "joins welcomed", 1), ("posts_per_100", "bot posts / 100 msgs", 1),
        ("engaged_pct", "posts engaged %", 0), ("unwanted_pct", "unwanted posts %", 0),
        ("self_engaged", "own-initiative posts engaged", 1), ("thought_silent_pct", "thoughts kept silent %", 0),
        ("research_tok", "research tokens", 0), ("useful_research_pct", "research rounds later shared + engaged %", 0),
        ("talk_per_hour", "unprompted posts / hour (talk budget)", 1),
        ("compute_share_pct", "autonomous GPU % of wall time (compute budget)", 1), ("callbacks", "memory callbacks", 1),
        ("enjoy", "enjoyment index", 2), ("annoyance", "annoyance / member", 2)]


def table(rows, load):
    names = [n for n in BEHAVIOURS if any(r["behaviour"] == n and r["load"] == load for r in rows)]
    out = ["| metric | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for k, label, d in COLS:
        cells = []
        for n in names:
            xs = [r[k] for r in rows if r["behaviour"] == n and r["load"] == load and r.get(k) is not None
                  and r[k] == r[k]]
            if not xs:
                cells.append("-")
            elif len(xs) >= 3:
                h = 1.96 * st.stdev(xs) / len(xs) ** 0.5 if len(xs) > 1 else 0
                cells.append(f"{st.mean(xs):.{d}f} ±{h:.{d}f}")
            else:
                cells.append(f"{st.mean(xs):.{d}f}")
        out.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="1-10")
    ap.add_argument("--channels", type=int, default=5)
    ap.add_argument("--slots", type=int, default=8)
    ap.add_argument("--evict", default="cost", choices=("cost", "age", "lru"))
    ap.add_argument("--spill", default="", choices=("", "bg", "all"))
    ap.add_argument("--loads", default="1,4,8")
    ap.add_argument("--tolerant", action="store_true", help="forgiving user model (sensitivity check)")
    ap.add_argument("--judge-scale", type=float, default=None, help="entity behaviours only: scale speaking chances")
    ap.add_argument("--tag", default="main")
    ap.add_argument("--behaviours", default=",".join(BEHAVIOURS))
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"))
    ap.add_argument("--trace", default="", help="write the scheduler request stream of the first run to this JSONL "
                    "(input of eas_replay.py)")
    ap.add_argument("--table-only", action="store_true", help="print the table from results/<tag>.json")
    a = ap.parse_args()
    if a.table_only:
        rows = json.load(open(os.path.join(a.out, a.tag + ".json")))
        return report(rows, a)
    rows = []
    for load in [float(x) for x in a.loads.split(",")]:
        seeds = list(range(int(a.seeds.split("-")[0]), int(a.seeds.split("-")[1]) + 1)) if "-" in a.seeds \
            else [int(x) for x in a.seeds.split(",")]
        for seed in seeds:
            for n in a.behaviours.split(","):
                kw = {} if a.judge_scale is None else dict(judge_scale=a.judge_scale)
                rows.append(run(n, seed, load, tolerant=a.tolerant, channels=a.channels, slots=a.slots,
                                evict=a.evict, spill=a.spill or False, trace=a.trace if not rows else None, **kw))
                print(f"done {n} seed={seed} load={load}", file=sys.stderr)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, a.tag + ".json"), "w") as f:
        json.dump(rows, f, indent=1, default=str)
    report(rows, a)


def report(rows, a):
    for load in sorted({r["load"] for r in rows}):
        hm = st.mean(r["human_msgs"] for r in rows if r["load"] == load)
        print(f"\n### Load {load:g}x (~{hm:.0f} human messages per evening, mean ±95% CI over seeds {a.seeds})\n")
        print(table(rows, load))


if __name__ == "__main__":
    main()
