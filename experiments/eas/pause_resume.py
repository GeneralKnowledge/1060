#!/usr/bin/env python3
"""Pause/resume survival test (user's request, 2026-12-12): one long background task (the entity's own research,
2000 tokens in / 4000 out, ~75 s alone on the GPU) runs while waves of conversations become active. Does its
accumulated progress survive interruptions without reconstruction, and what does it cost the conversations?

Each wave: `conv` conversations wake up within 20 s; each gets 3 direct questions 25-40 s apart (100-token answers)
on a 1500-3500-token history (rebuilt if its state is not resident). Waves every 60 s for 6 minutes. Variants:
slots (memory: how many states fit), evict policy, host-RAM spill (proposed tier): of an evicted background request
only ("bg"), or of every evicted conversation state ("all", restored instead of rebuilt, ~7 ms + 4.5 us/token, 2.5 GB host tier).

    python3 pause_resume.py
"""
import os
import random
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gpu_sim import GPU, Job  # noqa: E402


def scenario(seed, slots, conv, mode="eas", evict="cost", spill=False):
    rng = random.Random(seed)
    g = GPU(mode=mode, slots=slots, evict=evict, spill=spill)
    bg = Job(0.0, "research", 0, 2000, 4000, prio=4, kind="research", keep=False)
    g.submit(bg)
    events, n = [], 0
    for w in range(6):
        t0 = 10 + 60 * w
        for c in range(conv):
            key = f"c{n % (conv * 2)}"         # conversations recur every other wave (warm states matter)
            n += 1
            hist = rng.randint(1500, 3500)
            t = t0 + rng.uniform(0, 20)
            for q in range(3):
                events.append((t, key, hist + q * 150))
                t += rng.uniform(25, 40)
    events.sort()
    fg = []
    t, i = 0.0, 0
    while bg.t_done is None or i < len(events) or g.has_work():
        while i < len(events) and events[i][0] <= t:
            et, key, ctx = events[i]
            j = Job(et, key, ctx, 40, 100, prio=0, kind="direct")
            g.submit(j)
            fg.append(j)
            i += 1
        nxt = events[i][0] if i < len(events) else None
        dt = g.step(t, until=nxt)
        t = t + dt if dt > 0 else (nxt if nxt is not None else t + 0.01)
        if t > 3600:
            break
    ttft = sorted(j.t_first - j.t_arr for j in fg if j.t_first)
    alone = (2000 * 3.4 + 4000 * 17.5) / 1000
    return dict(bg_done_s=bg.t_done, bg_slowdown=(bg.t_done or float("nan")) / alone, pauses=getattr(bg, "pauses", 0),
                bg_evicted=g.stats["bg_evicted"], bg_lost_tok=g.stats["bg_lost_tok"], spill_ms=g.stats["spill_ms"],
                rebuild_tok=g.stats["rebuild_tok"], warm_evicted=g.stats["warm_evicted"], restored=g.stats["restored"],
                ttft_p50=ttft[len(ttft) // 2], ttft_p95=ttft[int(0.95 * len(ttft))])


VARIANTS = [
    ("FIFO (today)", dict(mode="fifo", evict="lru")),
    ("EAS, evict lru", dict(evict="lru")),
    ("EAS, evict age (10 min)", dict(evict="age")),
    ("EAS, evict cost", dict(evict="cost")),
    ("EAS, evict cost + spill bg", dict(evict="cost", spill="bg")),
    ("EAS, evict cost + spill all states", dict(evict="cost", spill="all")),
]


def main():
    print("| slots | conversations per wave | variant | bg pauses | bg evictions | bg tokens recomputed | "
          "bg slowdown vs alone | direct TTFT p50 / p95 s | conversation rebuild tokens | warm states evicted |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for slots in (8, 4):
        for conv in (2, 4, 8):
            for name, kw in VARIANTS:
                rs = [scenario(s, slots, conv, **kw) for s in range(1, 11)]
                m = lambda k: st.mean(r[k] for r in rs)
                print(f"| {slots} | {conv} | {name} | {m('pauses'):.1f} | {m('bg_evicted'):.1f} | {m('bg_lost_tok'):.0f} | "
                      f"{m('bg_slowdown'):.2f} | {m('ttft_p50'):.2f} / {m('ttft_p95'):.2f} | {m('rebuild_tok'):.0f} | "
                      f"{m('warm_evicted'):.1f} |")


if __name__ == "__main__":
    main()
