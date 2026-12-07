#!/usr/bin/env python3
"""Shared K/V pool under correlated demand (agent engine, BONSAI_AGENT_PAGED=1): does a paged configuration keep
every conversation moving when they all grow at once, and how do waits, fairness and tail latency compare
with fewer agents or contiguous K/V?

    python3 pool_pressure.py --model 9B-Q2_0.gguf [--configs 16:16384:paged,16:8192:paged,8:32768:paged,8:8704:contiguous]

How paged K/V behaves (multi_agent.h): a request reserves prompt + max_new blocks when it starts (AGEN), so a
running generation never loses K/V and is never paged out; if the pool cannot cover a new request it waits
(state 4), oldest first (FIFO: a large waiting request holds back smaller ones behind it). To make room, idle
agents' cached conversations are reclaimed, oldest first, and such an agent's next turn re-reads its whole
history (reuse "none" instead of "live").

Per configuration (one engine start; startup is retried without checkpoints / prefix cache if admission refuses):
  S1 correlated growth: all N agents run turns back to back (each turn appends --turn-tokens of user text to the
     whole history so far, then generates --gen tokens) until a conversation reaches 90% of its context or
     --s1-seconds pass. Every agent grows at the same time, so the pool fills.
  S2 hogs: N - 2 agents run short turns (256 + 64); after --s2-warm seconds two agents send one prompt of 80% of
     their context each. Short-turn TTFT before vs while the hogs are admitted / prefilled.
Measured: TTFT per turn (send -> first token; p50 / p95 / max), requests that waited for blocks and how long
(engine lines), the pool's free blocks sampled every second (AKV: minimum, time at zero), tokens generated per
agent (min / max / Jain fairness index), the longest pause between two tokens of a generating agent, decode
tok/s in total, reuse kind per turn (live / prefix / none = history re-read after a reclaim) and the
reclaimed count. Ends with one table over the configurations and RESULT: DONE (measurements; no pass/fail line
is drawn here, the interactive thresholds are autotune's).
"""
import argparse
import os
import re
import select
import statistics as st
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import autotune as at   # noqa: E402


def log(*a):
    print(*a, flush=True)


def pct(xs, p):
    if not xs:
        return None
    s = sorted(xs)
    return round(s[min(len(s) - 1, int(round(p / 100 * (len(s) - 1))))], 2)


class Run:
    """one engine, a reader with time stamps for every line (engine [..] lines included)"""

    def __init__(self, a, n, ctx, env):
        self.n, self.ctx = n, ctx
        self.e = at.Engine(a.model, "", ctx, {**env, "BONSAI_AGENTS": str(n), "BONSAI_AGENT_CTX": str(ctx)}, None)
        self.f = self.e.p.stdout
        self.pool = None
        for ln in self.e.lines:
            m = re.search(r"pool (\d+) blocks .* = (\d+) tokens shared", ln)
            if m:
                self.pool = (int(m.group(1)), int(m.group(2)))
        self.events = []          # (t, kind, agent)
        self.gen = {i: [] for i in range(n)}   # token times per agent
        self.ids = {i: [] for i in range(n)}   # ids of the current turn
        self.done = set()
        self.reply = []           # non-A protocol lines (OK ...)
        self.kv = []              # (t, free, total, waiting, reclaimed)

    def _line(self, timeout):
        if not select.select([self.f], [], [], timeout)[0]:
            return False
        ln = self.f.readline()
        if not ln:
            raise at.EngineDied(f"engine exited (code {self.e.p.poll()}): " + " | ".join(self.e.lines[-3:]))
        ln = ln.decode("utf-8", "replace").rstrip("\n")
        t = time.time()
        if ln.startswith("["):
            self.e.lines.append(ln)
            m = re.search(r"agent (\d+) (waits for K/V blocks|got its K/V blocks)", ln)
            if m:
                self.events.append((t, "wait" if m.group(2).startswith("waits") else "got", int(m.group(1))))
            if "FAIL" in ln or "DIE" in ln:
                raise at.EngineDied(ln)
            return True
        f = ln.split()
        if f and f[0] == "A":
            a = int(f[1])
            if f[2] == "T":
                self.gen[a].append(t)
                self.ids[a].append(int(f[3]))
            elif f[2] == "DONE":
                self.done.add(a)
            elif f[2] == "ERR":
                raise at.EngineDied(ln)
        else:
            self.reply.append(ln)
        return True

    def pump(self, timeout=0.05):
        while self._line(timeout):
            timeout = 0

    def cmd(self, s, timeout=600):
        self.e.tx(s)
        t0 = time.time()
        while not self.reply:
            if time.time() - t0 > timeout:
                raise at.EngineDied(f"no reply to {s[:40]}")
            self._line(1.0)
        return self.reply.pop(0)

    def akv(self):
        f = self.cmd("AKV").split()   # OK kv free total waiting reclaimed
        if len(f) >= 6:
            self.kv.append((time.time(), int(f[2]), int(f[3]), int(f[4]), int(f[5])))

    def close(self):
        self.e.close()


def turns(R, a, agents, user, gen, until, max_frac, start_at=None, tag=""):
    """run turns on `agents` until `until` (time) or the context limit; returns per-turn records"""
    hist = {i: list(start_at[i]) if start_at else [] for i in agents}
    off = {i: (i * 997) % max(1, len(a.text) - user) for i in agents}
    recs, cur, last_kv = [], {}, 0

    def send(i, extra):
        h = hist[i] + extra
        R.ids[i] = []
        R.done.discard(i)
        r = R.cmd(f"ASEQ {i} {len(h)} {','.join(map(str, h))}").split()   # OK a n ms live|prefix|none
        kind = r[4] if len(r) > 4 else "?"
        t = time.time()
        R.e.tx(f"AGEN {i} {gen} -")
        cur[i] = {"agent": i, "t": t, "prompt": len(h), "kind": kind, "tag": tag, "hist": h}

    for i in agents:
        u = a.text[off[i]:off[i] + user]; off[i] = (off[i] + user) % max(1, len(a.text) - user)
        send(i, u)
    while cur:
        R.pump(0.05)
        now = time.time()
        if now - last_kv >= 1.0:
            R.akv(); last_kv = now
        for i in list(cur):
            c = cur[i]
            if "ttft" not in c and R.ids[i]:
                c["ttft"] = R.gen[i][-len(R.ids[i])] - c["t"]
            if i in R.done:
                c["n"] = len(R.ids[i]); c["end"] = time.time()
                hist[i] = c.pop("hist") + R.ids[i]
                recs.append(c); del cur[i]
                if time.time() < until and len(hist[i]) + user + gen < max_frac * R.ctx:
                    u = a.text[off[i]:off[i] + user]; off[i] = (off[i] + user) % max(1, len(a.text) - user)
                    send(i, u)
    return recs, hist


def gaps(R, recs, t0, t1):
    """longest pause between two tokens of one turn (a running generation; the wait for the next turn's first
    token is TTFT, not a pause)"""
    g = 0.0
    for r in recs:
        if "end" not in r:
            continue
        ts = [t for t in R.gen[r["agent"]] if r["t"] <= t <= r["end"] and t0 <= t <= t1]
        g = max([g] + [y - x for x, y in zip(ts, ts[1:])])
    return round(g, 2)


def waits(R, t0, t1):
    out, open_ = [], {}
    for t, k, a in R.events:
        if not t0 <= t <= t1:
            continue
        if k == "wait":
            open_[a] = t
        elif a in open_:
            out.append(t - open_.pop(a))
    return out, len(open_)


def jain(xs):
    return round(sum(xs) ** 2 / (len(xs) * sum(x * x for x in xs)), 3) if xs and any(xs) else None


def s1(R, a):
    log(f"  S1 correlated growth: {R.n} agents, turns of {a.turn_tokens} + {a.gen} tokens, up to {a.s1_seconds} s or 90% of {R.ctx}")
    t0 = time.time(); k0 = len(R.kv)
    recs, hist = turns(R, a, list(range(R.n)), a.turn_tokens, a.gen, t0 + a.s1_seconds, 0.9, tag="s1")
    t1 = time.time()
    tt = [r["ttft"] for r in recs if "ttft" in r]
    per = [sum(1 for t in R.gen[i] if t0 <= t <= t1) for i in range(R.n)]
    w, still = waits(R, t0, t1)
    kv = [k for k in R.kv[k0:] if k[2] > 0]   # contiguous K/V: AKV reports no pool
    # the per-agent share (pool / agents) is an admission/capacity bound, not resident K/V: count waits of requests
    # whose whole reservation (prompt + gen) was within that share
    share = R.pool[1] // R.n if R.pool else None
    wsets = [(t, ag) for t, k, ag in R.events if k == "wait" and t0 <= t <= t1]
    def req_at(ag, t):
        c = [r for r in recs if r["agent"] == ag and r["t"] <= t + 1.0]
        return max(c, key=lambda r: r["t"]) if c else None
    within = sum(1 for t, ag in wsets if share and (lambda r: r and r["prompt"] + a.gen <= share)(req_at(ag, t)))
    res = {"seconds": round(t1 - t0), "turns": len(recs), "ttft_p50": pct(tt, 50), "ttft_p95": pct(tt, 95), "ttft_max": pct(tt, 100),
           "decode_tok_s": round(sum(per) / (t1 - t0), 1), "tokens_min": min(per), "tokens_max": max(per), "jain": jain(per),
           "max_gap_s": gaps(R, recs, t0, t1), "waited": len(w) + still, "wait_p95_s": pct(w, 95), "wait_max_s": pct(w, 100),
           "free_min": min((k[1] for k in kv), default=None), "pool_blocks": kv[0][2] if kv else None,
           "s_at_zero_free": sum(1 for k in kv if k[1] == 0), "max_waiting": max((k[3] for k in kv), default=None),
           "reclaimed": (kv[-1][4] - kv[0][4]) if kv else None,
           "reuse": {k: sum(1 for r in recs if r["kind"] == k) for k in sorted({r["kind"] for r in recs})},
           "ttft_after_reclaim_max": pct([r["ttft"] for r in recs if r["kind"] == "none" and r["prompt"] > a.turn_tokens + 64 and "ttft" in r], 100),
           "longest_history": max(len(h) for h in hist.values()), "share_tokens": share, "waits_within_share": within}
    log(f"    {res}")
    if kv:
        step = max(1, len(kv) // 12)
        log("    pool free blocks over time (s: free/total, waiting): " + ", ".join(f"{k[0] - t0:.0f}: {k[1]}/{k[2]} w{k[3]}" for k in kv[::step]))
    return res


def s2(R, a):
    if R.n < 3:
        return None
    short = list(range(2, R.n))
    hog_len = int(0.8 * R.ctx)
    log(f"  S2 hogs: {len(short)} agents short turns (256 + 64); after {a.s2_warm} s agents 0 and 1 send {hog_len}-token prompts")
    t0 = time.time()
    rec_w, hist = turns(R, a, short, 256, 64, t0 + a.s2_warm, 0.9, tag="before")
    th = time.time()
    hog = {}
    for i in (0, 1):
        h = (a.text * (hog_len // len(a.text) + 1))[i * 31: i * 31 + hog_len]
        R.ids[i] = []; R.done.discard(i)
        R.cmd(f"ASEQ {i} {len(h)} {','.join(map(str, h))}")
        hog[i] = time.time()
        R.e.tx(f"AGEN {i} 256 -")
    rec_h, _ = turns(R, a, short, 256, 64, th + a.s2_seconds, 0.9, start_at=hist, tag="during")
    t1 = time.time()
    while not all(i in R.done for i in (0, 1)) and time.time() - t1 < 600:
        R.pump(0.5)
    hog_ttft = [round(R.gen[i][-len(R.ids[i])] - hog[i], 1) if R.ids[i] else None for i in (0, 1)]
    b = [r["ttft"] for r in rec_w if "ttft" in r]
    d = [r["ttft"] for r in rec_h if "ttft" in r]
    w, still = waits(R, th, t1)
    res = {"short_ttft_before_p50": pct(b, 50), "short_ttft_before_p95": pct(b, 95), "short_ttft_during_p50": pct(d, 50),
           "short_ttft_during_p95": pct(d, 95), "short_ttft_during_max": pct(d, 100), "hog_ttft_s": hog_ttft,
           "short_max_gap_s": gaps(R, rec_h, th, t1), "waited_during": len(w) + still, "wait_max_s": pct(w, 100)}
    log(f"    {res}")
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--configs", default="16:16384:paged,16:8192:paged,8:32768:paged,8:8704:contiguous")
    ap.add_argument("--scenarios", default="s1,s2")
    ap.add_argument("--turn-tokens", type=int, default=1024)
    ap.add_argument("--gen", type=int, default=128)
    ap.add_argument("--s1-seconds", type=int, default=240)
    ap.add_argument("--s2-warm", type=int, default=40)
    ap.add_argument("--s2-seconds", type=int, default=120)
    a = ap.parse_args()
    a.text = at.tokenize_prompts(a.model, 40000)["long"]
    log(f"pool_pressure: configs {a.configs}; text {len(a.text)} tokens")
    rows = []
    for spec in a.configs.split(","):
        f = spec.split(":"); n, ctx, kv = int(f[0]), int(f[1]), f[2]   # n:ctx:paged|contiguous[:K=V+K=V]
        xenv = dict(x.split("=", 1) for x in f[3].split("+")) if len(f) > 3 and f[3] else {}
        log(f"\n== {n} agents x {ctx} ({kv} K/V)")
        R, env = None, None
        for extra in ({}, {"BONSAI_AGENT_CKPT": "0"}, {"BONSAI_AGENT_CKPT": "0", "BONSAI_PREFIX_SLOTS": "0"}):
            env = {**({"BONSAI_AGENT_PAGED": "1"} if kv == "paged" else {}), **xenv, **extra}
            try:
                R = Run(a, n, ctx, env)
                break
            except (at.EngineDied, SystemExit) as ex:
                log(f"  does not start with {extra or 'defaults'}: {str(ex)[:120]}")
                time.sleep(2)
        if R is None:
            rows.append({"cfg": spec, "error": "does not start"})
            continue
        log(f"  env {env}; pool {R.pool[1] if R.pool else '-'} tokens" + (f" = {R.pool[1] // n} per agent when all are long" if R.pool else ""))
        row = {"cfg": spec, "env": env, "pool_tokens": R.pool[1] if R.pool else None}
        try:
            if "s1" in a.scenarios:
                row["s1"] = s1(R, a)
            if "s2" in a.scenarios:
                row["s2"] = s2(R, a)
        except (at.EngineDied, AssertionError) as ex:
            row["error"] = str(ex)[:200]
            log(f"  FAILED {row['error']}")
        try:
            R.close()
        except Exception:
            pass
        rows.append(row)
        time.sleep(3)
    log("\n## Pool pressure summary")
    log("| config | pool tok (per agent) | S1 turns | S1 TTFT p50 / p95 / max s | S1 decode tok/s | tokens/agent min-max (Jain) | "
        "longest pause s | waited (p95 / max s) | free blocks min, s at 0 | reuse | S2 short TTFT p95 before / during s | S2 hog TTFT s |")
    log("|---|---|---:|---|---:|---|---:|---|---|---|---|---|")
    for r in rows:
        if "s1" not in r and "s2" not in r:
            log(f"| {r['cfg']} | {r.get('error', '-')} |")
            continue
        s, h = r.get("s1") or {}, r.get("s2") or {}
        pt = r.get("pool_tokens")
        n = int(r["cfg"].split(":")[0])
        g = lambda k: s.get(k, "-")
        log(f"| {r['cfg']} | {pt} ({pt // n if pt else '-'}) | {g('turns')} | {g('ttft_p50')} / {g('ttft_p95')} / {g('ttft_max')} | {g('decode_tok_s')} | "
            f"{g('tokens_min')}-{g('tokens_max')} ({g('jain')}) | {g('max_gap_s')} | {g('waited')} ({g('wait_p95_s')} / {g('wait_max_s')}) | "
            f"{g('free_min')}, {g('s_at_zero_free')} | {g('reuse')} | {h.get('short_ttft_before_p95')} / {h.get('short_ttft_during_p95')} | {h.get('hog_ttft_s')} |"
            + (f" ERROR {r['error']}" if r.get("error") else ""))
    log("\nRESULT: DONE" if all(("s1" in r or "s2" in r) and not r.get("error") for r in rows) else "\nRESULT: PARTIAL (a configuration did not start or failed)")


if __name__ == "__main__":
    main()
