#!/usr/bin/env python3
"""Arrival-pattern benchmark for the agent engine's scheduler (thread "Build a self-organising multi-agent scheduler",
2026-12-12). Earlier benches asked "if I start N agents, how fast do they decode?". This one asks: given a stream of
arriving requests, how much useful work does the GPU complete, and how long does EVERY request wait?

    python3 agent_scheduler_bench.py --model 9B-Q2_0.gguf [--agents 8] [--ctx 8192] [--window 30] [--drain 45]
        [--policies single,fixed,default,wc] [--scenarios S1,S2,S3,S3c,S4,S4c,S5,S6,S7,S8] [--out DIR]
        [--engine "python3 serve_selftest/fake_sched.py"]   # CPU self-test with a timing model (no GPU)

One engine process per policy (bonsai_serve agent mode; --agents slots, one engine for all scenarios of the policy).
A client-side request manager queues requests (FIFO) until an agent slot is free, then picks the free slot whose last
conversation the prompt continues longest (as serve.py: live continuation), else the least recently used one.

Policies (--policy-def name=agents:ENV=V,ENV=V adds more, e.g. the aging scheduler once it exists):
  single   1 agent slot: one request at a time (the plain engine's speed; MTP is off in agent mode)
  fixed    N slots, the scheduling before 2026-12-07: no fused passes, 16 prompt tokens per joiner per iteration, each
  default  N slots, today's defaults: fused passes + 150 ms prefill budget, FIFO joiner
  wc       N slots, the work-conserving scheduler (BONSAI_AGENT_SCHED=1: ITL target, short/long classes)
  srf      N slots, shortest-remaining-first joiners (BONSAI_AGENT_SRF=2048; starves long prompts)
  eas      N slots, the scheduling contract (BONSAI_AGENT_POLICY=1): background requests (classes long / research) pause
           while interactive ones run, prompts in HRRN token-aging order; the request manager serves interactive first

Scenarios (times in model seconds; open = arrivals independent of the engine, closed = a client sends its next request
when the previous one finished; --window W seconds of arrivals, then up to --drain seconds to finish):
  S1  one prompt at a time (closed, 1 client; 512 + 256)
  S2  two requests together (closed, 2 clients in step; 512 + 256)
  S3  continuous stream of short requests (open, Poisson 0.3/s; 128-512 + 64-192); S3c = closed, --clients clients
  S4  mixed short and long (open, Poisson 0.18/s; 80% 256-512 + 64-128, 20% 2-3K + 256-384); S4c = closed
  S5  long requests (3 closed clients, 3K + 512; background) with urgent short ones (open, every ~5 s, 256 + 64)
  S6  bursts (every 20 s, 6 requests at once; 256-512 + 128-256)
  S7  shared prefix (open, Poisson 0.35/s; one 2K prefix + 64-256 private + 128; snapshot K at the prefix)
  S8  conversations growing together (closed, --clients conversations; each turn = history + 128-256 + 128 generated)
  S9  hungry entity: 6 closed background research clients (1-2K + 384) + interactive questions (open, every ~4 s, 128-384 + 96)

Per scenario and policy: aggregate generated tok/s (first arrival -> last finish), useful tokens per GPU-second
(prompt + generated tokens / GPU busy time), TTFT p50/p95 (arrival -> first token, client queue included), queue
wait, inter-token latency p50/p95 and per-request worst gap, completion time, slowdown vs the same request alone
(solo model calibrated on the single-slot engine: TTFT + prompt / prefill rate + generated / decode rate), Jain's
index over 1/slowdown, by class where a scenario has classes; and the engine's telemetry (ATEL): wall time split
(empty / prefill / fused / decode / host), decode passes by width, passes narrower than the live requests,
prefill time that stalled decode-ready agents, agent-time by state, and per request pf queue / K/V wait.
Writes DIR/results.json + DIR/SUMMARY.txt; ends with RESULT: DONE (measurements, no pass/fail) or FAIL (engine error).
"""
import argparse
import json
import math
import os
import random
import select
import shlex
import statistics as st
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def log(*a):
    print(*a, flush=True)


def pct(xs, p):
    if not xs:
        return None
    s = sorted(xs)
    k = (len(s) - 1) * p / 100
    f = math.floor(k)
    return s[f] + (s[min(f + 1, len(s) - 1)] - s[f]) * (k - f)


def jain(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) ** 2 / (len(xs) * sum(x * x for x in xs)) if xs and any(xs) else None


def r2(x, n=2):
    return None if x is None else round(x, n)


POLICIES = {
    "single": (1, {}),
    "fixed": (None, {"BONSAI_AGENT_FUSE": "0", "BONSAI_AGENT_CHUNK_MS": "0", "BONSAI_AGENT_CHUNK": "16", "BONSAI_AGENT_FIFO": "0"}),
    "default": (None, {}),
    "wc": (None, {"BONSAI_AGENT_SCHED": "1"}),
    "srf": (None, {"BONSAI_AGENT_SRF": "2048"}),
    "eas": (None, {"BONSAI_AGENT_POLICY": "1"}),
    "eas2": (None, {"BONSAI_AGENT_POLICY": "1", "BONSAI_AGENT_FG_ITL_PCT": "200", "BONSAI_AGENT_BG_MAX_PAUSE_MS": "2000"}),   # background shares decode / bounded pauses
    "easmp": (None, {"BONSAI_AGENT_POLICY": "1", "BONSAI_AGENT_BG_MAX_PAUSE_MS": "2000"}),   # bounded background pauses only
    "eas150": (None, {"BONSAI_AGENT_POLICY": "1", "BONSAI_AGENT_FG_ITL_PCT": "150", "BONSAI_AGENT_BG_MAX_PAUSE_MS": "2000"}),
    "width": (None, {"BONSAI_AGENT_WIDTH": "1"}),   # step 4: adaptive concurrency (hold new requests when S(w) is flat)
    "easw": (None, {"BONSAI_AGENT_POLICY": "1", "BONSAI_AGENT_WIDTH": "1"}),
}
BG_CLASSES = ("long", "research")   # requests of these classes are sent as background (AGEN ... B); only the eas policy acts on it


# ---------------------------------------------------------------- engine
class EngineDied(Exception):
    pass


class Engine:
    def __init__(self, a, n, env):
        e = {k: v for k, v in os.environ.items() if not k.startswith("BONSAI_") or k == "BONSAI_SERVE_EXE"}
        e.update(env)
        e.update(BONSAI_AGENTS=str(n), BONSAI_AGENT_CTX=str(a.ctx), BONSAI_AGENT_TEL="1")
        cmd = shlex.split(a.engine) if a.engine else [os.environ.get("BONSAI_SERVE_EXE") or os.path.join(HERE, "bonsai_serve")]
        cmd += [a.model, os.path.join(HERE, "bonsai_kernels.cubin"), str(a.ctx)]
        self.logf = open(os.path.join(a.out, "engine.log"), "a")
        self.logf.write(f"=== {time.strftime('%H:%M:%S')} {n} agents {env}\n")
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=e, bufsize=0)
        self.fd, self.buf, self.n = self.p.stdout.fileno(), b"", n
        self.lines, self.telq = [], []
        t0 = time.time()
        while True:
            ln = self.rd(600)
            if ln is None:
                raise EngineDied("no READY in 600 s")
            if ln.startswith("READY"):
                f = ln.split()
                self.vocab, self.ts = int(f[1]), float(f[5]) if len(f) > 5 else 1.0
                self.load_s = time.time() - t0
                break

    def rd(self, timeout):
        """one protocol line (engine '[...]' logs are kept in self.lines and the log file), or None on timeout"""
        end = time.time() + timeout
        while True:
            while b"\n" in self.buf:
                ln, self.buf = self.buf.split(b"\n", 1)
                ln = ln.decode("utf-8", "replace").rstrip()
                if ln.startswith("["):
                    self.logf.write(ln + "\n")
                    self.lines.append((time.time(), ln))
                    if ln.startswith("[tel] req"):
                        self.telq.append(ln)
                    if "ADMISSION REFUSED" in ln or "FAIL" in ln:
                        raise EngineDied(ln)
                    continue
                return ln
            left = end - time.time()
            if left <= 0 or not select.select([self.fd], [], [], left)[0]:
                return None
            d = os.read(self.fd, 1 << 20)
            if not d:
                raise EngineDied(f"engine exited (code {self.p.poll()}): " + " | ".join(l for _, l in self.lines[-3:]))
            self.buf += d

    def tx(self, s):
        self.p.stdin.write((s + "\n").encode())
        self.p.stdin.flush()

    def ask(self, s, prefix="OK"):
        self.tx(s)
        while True:
            ln = self.rd(120)
            if ln is None:
                raise EngineDied(f"no reply to {s.split()[0]}")
            if ln.startswith(prefix) or ln.startswith("ERR"):
                return ln

    def tel(self):
        f = self.ask("ATEL", "OK tel").split()[2:]
        d = {}
        for k, v in zip(f[0::2], f[1::2]):
            if k in ("dec_w", "fu_w"):
                d[k] = [] if v == "-" else [[float(x) for x in it.split(":")] for it in v.split(",")]
            else:
                d[k] = float(v)
        return d

    def close(self):
        try:
            self.tx("QUIT")
            self.p.wait(timeout=30)
        except Exception:
            self.p.kill()
            self.p.wait()
        self.logf.close()


def start_engine(a, n, env):
    """admission ladder as pool_pressure.py: without checkpoints, then a smaller context"""
    tries = [env, {**env, "BONSAI_AGENT_CKPT": "0"}]
    last = None
    for e in tries:
        try:
            return Engine(a, n, e), e
        except EngineDied as x:
            last = x
            log(f"  engine start refused ({x}); retrying without checkpoints" if e is env else f"  engine start failed: {x}")
    raise last


# ---------------------------------------------------------------- workload
class Req:
    __slots__ = ("id", "cls", "toks", "gen", "K", "conv", "arr", "disp", "first", "times", "ids", "done", "reason",
                 "reuse", "how", "slot", "tel", "solo")

    def __init__(self, rid, cls, toks, gen, arr, K=0, conv=None):
        self.id, self.cls, self.toks, self.gen, self.arr, self.K, self.conv = rid, cls, toks, gen, arr, K, conv
        self.disp = self.first = self.done = None
        self.times, self.ids, self.reason, self.reuse, self.how, self.slot, self.tel, self.solo = [], [], None, 0, "", None, None, None


class Scenario:
    """open arrivals: self.arrivals = [(t, cls, ntoks, gen, K, prefix_key)]; closed clients: self.clients = [(cls, maker)],
    maker(prev_req_or_None, rng) -> (toks, gen, K) or None (client stops)"""

    def __init__(self, name, desc):
        self.name, self.desc, self.arrivals, self.clients = name, desc, [], []


def make_scenarios(a, rnd, V):
    W = a.window
    lo, hi = 100, min(V, 150000)
    toks = lambda n: [rnd.randrange(lo, hi) for _ in range(n)]
    U = lambda x, y: rnd.randint(x, y)
    C = a.clients
    out = {}

    def poisson(rate, f):
        t = rnd.expovariate(rate)
        while t < W:
            f(t)
            t += rnd.expovariate(rate)

    def fixed_client(cls, np_, gen):
        return (cls, lambda prev, r: (toks(np_), gen, 0))

    s = Scenario("S1", "one prompt at a time")
    s.clients = [fixed_client("req", 512, 256)]
    out["S1"] = s
    s = Scenario("S2", "two requests together")
    s.clients = [fixed_client("req", 512, 256) for _ in range(2)]
    out["S2"] = s

    s = Scenario("S3", "stream of short requests (open)")
    poisson(0.3 * a.load, lambda t: s.arrivals.append((t, "short", toks(U(128, 512)), U(64, 192), 0)))
    out["S3"] = s
    s3c = Scenario("S3c", f"stream of short requests (closed, {C} clients)")
    s3c.clients = [("short", lambda prev, r: (toks(U(128, 512)), U(64, 192), 0)) for _ in range(C)]
    out["S3c"] = s3c

    def mixed():
        return ("long", toks(U(2048, 3072)), U(256, 384)) if rnd.random() < 0.2 else ("short", toks(U(256, 512)), U(64, 128))

    s = Scenario("S4", "mixed short and long (open)")

    def s4(t):
        c, tk, g = mixed()
        s.arrivals.append((t, c, tk, g, 0))
    poisson(0.18 * a.load, s4)
    out["S4"] = s
    s4c = Scenario("S4c", f"mixed short and long (closed, {C} clients)")

    def s4m(prev, r):
        c, tk, g = mixed()
        return tk, g, 0, c
    s4c.clients = [("mixed", s4m) for _ in range(C)]
    out["S4c"] = s4c

    s = Scenario("S5", "long requests + urgent short ones")
    s.clients = [fixed_client("long", 3072, 512) for _ in range(3)]
    poisson(1 / 5 * a.load, lambda t: s.arrivals.append((t, "urgent", toks(256), 64, 0)))
    out["S5"] = s

    s = Scenario("S6", "bursts of 6 every 20 s")
    t = 0.0
    while t < W:
        for _ in range(6):
            s.arrivals.append((t, "burst", toks(U(256, 512)), U(128, 256), 0))
        t += 20
    out["S6"] = s

    s = Scenario("S7", "shared 2K prefix (open)")
    pre = toks(2048)
    poisson(0.35 * a.load, lambda t: s.arrivals.append((t, "shared", pre + toks(U(64, 256)), 128, 2048)))
    out["S7"] = s

    s = Scenario("S9", "hungry entity: background research + questions")
    s.clients = [("research", lambda prev, r: (toks(U(1024, 2048)), 384, 0)) for _ in range(6)]
    poisson(0.25 * a.load, lambda t: s.arrivals.append((t, "question", toks(U(128, 384)), 96, 0)))
    out["S9"] = s

    s = Scenario("S10", "four clients, equal requests (closed)")
    s.clients = [fixed_client("req", 512, 256) for _ in range(4)]
    out["S10"] = s

    s = Scenario("S8", f"{C} conversations growing together (closed)")

    def turn(prev, r):
        if prev is None or len(prev.toks) + len(prev.ids) + 512 > 0.8 * a.ctx:
            return toks(512), 128, 0
        return prev.toks + prev.ids + toks(U(128, 256)), 128, 0
    s.clients = [("conv", turn) for _ in range(C)]
    out["S8"] = s
    return out


# ---------------------------------------------------------------- one scenario on one engine
def run_scenario(E, sc, a, rnd, solo):
    ts = E.ts
    W, D = a.window * ts, a.drain * ts
    E.ask("ATEL R")
    t0 = time.time()
    reqs, pending, rid = [], [], [0]
    arrivals = sorted(sc.arrivals, key=lambda x: x[0])
    ai = 0
    slots = [None] * E.n                 # Req running on each slot
    last_use = [0.0] * E.n
    slot_hist = [[] for _ in range(E.n)]  # tokens of the slot's last conversation (prompt + generated)
    clients = [{"cls": c, "mk": m, "prev": None, "busy": False, "stop": False} for c, m in sc.clients]
    waiting_ok = []                      # slots with an ASEQ in flight (OK lines come back in order)

    def new_req(cls, tk, g, K, conv, now):
        rid[0] += 1
        r = Req(rid[0], cls, tk, g, now, K, conv)
        reqs.append(r)
        pending.append(r)
        return r

    def client_next(ci, now):
        c = clients[ci]
        if c["stop"] or now - t0 >= W:
            c["stop"] = True
            return
        m = c["mk"](c["prev"], rnd)
        if m is None:
            c["stop"] = True
            return
        tk, g, K = m[:3]
        cls = m[3] if len(m) > 3 else c["cls"]
        new_req(cls, tk, g, K, ci, now)
        c["busy"] = True

    for ci in range(len(clients)):
        client_next(ci, t0)

    def dispatch(now):
        if a.client_prio:   # the request manager serves interactive requests first (as serve.py --agent-policy)
            pending.sort(key=lambda r: (r.cls in BG_CLASSES, r.arr))
        while pending:
            free = [s for s in range(E.n) if slots[s] is None and s not in waiting_ok]
            if not free:
                return
            r = pending.pop(0)
            def lcp(s):   # as serve.py: the free agent whose last conversation this prompt continues longest
                h = slot_hist[s]
                n = min(len(h), len(r.toks))
                k = 0
                while k < n and h[k] == r.toks[k]:
                    k += 1
                return k
            s = max(free, key=lambda s: (lcp(s), -last_use[s]))
            r.slot, r.disp = s, now
            slots[s] = r
            k = f" K {r.K}" if r.K else ""
            E.tx(f"ASEQ {s} {len(r.toks)} {','.join(map(str, r.toks))}{k}")
            E.tx(f"AGEN {s} {r.gen} -" + (" B" if r.cls in BG_CLASSES else ""))
            waiting_ok.append(s)

    deadline_hit = False
    while True:
        now = time.time()
        while ai < len(arrivals) and t0 + arrivals[ai][0] * ts <= now:
            t, c, tk, g, K = arrivals[ai]
            new_req(c, tk, g, K, None, t0 + t * ts)
            ai += 1
        dispatch(now)
        active = any(slots)
        more = ai < len(arrivals) or any(not c["stop"] for c in clients)
        if not active and not pending and not more:
            break
        if now - t0 > W + D:
            deadline_hit = True
            break
        nxt = t0 + arrivals[ai][0] * ts if ai < len(arrivals) else now + 0.2
        ln = E.rd(max(0.0, min(nxt - now, 0.2)))
        # per-request telemetry lines arrive just before DONE
        while E.telq:
            f = E.telq.pop(0).split()
            s = int(f[2])
            if slots[s] is not None:
                kv = dict(zip(f[3::2], f[4::2]))
                slots[s].tel = {k: float(v) for k, v in kv.items() if k not in ("reason",)}
        if ln is None:
            continue
        tn = time.time()
        f = ln.split()
        if f[0] == "OK" and waiting_ok and len(f) >= 5 and f[1].isdigit():
            s = waiting_ok.pop(0)
            if slots[s] is not None:
                slots[s].reuse, slots[s].how = int(f[2]), f[4]
        elif f[0] == "A" and len(f) >= 3:
            s = int(f[1])
            r = slots[s]
            if r is None:
                continue
            if f[2] == "T":
                r.times.append(tn)
                r.ids.append(int(f[3]))
                if r.first is None:
                    r.first = tn
            elif f[2] == "DONE":
                r.done, r.reason = tn, f[4]
                slots[s] = None
                slot_hist[s] = r.toks + r.ids
                last_use[s] = tn
                if r.conv is not None:
                    c = clients[r.conv]
                    c["prev"], c["busy"] = r, False
                    client_next(r.conv, tn)
            elif f[2] == "ERR":
                log(f"    engine: {ln}")
                r.done, r.reason = tn, "error"
                slots[s] = None
                if s in waiting_ok:
                    waiting_ok.remove(s)
    # stop what is left (counted as unfinished)
    for s, r in enumerate(slots):
        if r is not None:
            E.tx(f"ASTOP {s}")
    end = time.time() + 30
    while any(slots) and time.time() < end:
        ln = E.rd(1)
        if ln and ln.startswith("A ") and ln.split()[2] == "DONE":
            s = int(ln.split()[1])
            if slots[s] is not None:
                slots[s].reason = "unfinished"
                slots[s] = None
        elif ln and ln.startswith("OK") and waiting_ok:
            waiting_ok.pop(0)
    while waiting_ok:   # an ASEQ reply still in flight
        ln = E.rd(5)
        if ln is None:
            break
        if ln.startswith("OK"):
            waiting_ok.pop(0)
    tel = E.tel()
    E.telq.clear()
    return summarise(sc, reqs, pending, tel, t0, ts, solo, deadline_hit)


def hash_ids(ids):
    h = 1469598103934665603
    for t in ids:
        h = ((h ^ t) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return f"{len(ids)}:{h:016x}"


def summarise(sc, reqs, pending, tel, t0, ts, solo, deadline_hit):
    S = lambda x: None if x is None else x / ts      # wall seconds -> model seconds (fake engine's time scale)
    fin = [r for r in reqs if r.done is not None and r.reason in ("length", "stop", "context")]
    unfinished = len(reqs) - len(fin)
    gen = sum(len(r.ids) for r in reqs)
    first_arr = min((r.arr for r in reqs), default=t0)
    last = max((r.done or r.times[-1] if r.times else r.arr for r in reqs), default=t0)
    span = S(last - first_arr) or 1e-9
    m = {"scenario": sc.name, "desc": sc.desc, "requests": len(reqs), "finished": len(fin), "unfinished": unfinished,
         "deadline_hit": deadline_hit, "gen_tokens": gen, "span_s": r2(span), "agg_tok_s": r2(gen / span, 1)}
    busy = (tel.get("pf_ms", 0) + tel.get("fused_ms", 0) + tel.get("dec_ms", 0)) / 1e3
    busy_m = S(busy) if busy else None
    m["useful_tok_per_gpu_s"] = r2((tel.get("dec_tok", 0) + tel.get("pf_tok", 0)) / busy_m, 1) if busy_m else None

    def block(rs):
        ttft = [S(r.first - r.arr) for r in rs if r.first]
        qw = [S(r.disp - r.arr) for r in rs if r.disp]
        comp = [S(r.done - r.arr) for r in rs]
        itl, worst = [], []
        for r in rs:
            g = [S(b - x) * 1e3 for x, b in zip(r.times, r.times[1:])]
            itl += g
            if g:
                worst.append(max(g))
        sl = []
        for r in rs:
            if solo and r.done:
                base = solo["ttft0"] + max(0, len(r.toks) - r.reuse) / solo["pf_rate"] + max(0, len(r.ids) - 1) / solo["dec_rate"]
                sl.append(S(r.done - r.arr) / base)
        return {"n": len(rs), "ttft_p50": r2(pct(ttft, 50)), "ttft_p95": r2(pct(ttft, 95)), "ttft_max": r2(max(ttft) if ttft else None),
                "queue_p50": r2(pct(qw, 50)), "queue_p95": r2(pct(qw, 95)),
                "itl_p50_ms": r2(pct(itl, 50), 1), "itl_p95_ms": r2(pct(itl, 95), 1), "worst_gap_p95_ms": r2(pct(worst, 95), 0),
                "done_p50": r2(pct(comp, 50)), "done_p95": r2(pct(comp, 95)), "done_max": r2(max(comp) if comp else None),
                "slowdown_p50": r2(pct(sl, 50)), "slowdown_p95": r2(pct(sl, 95)), "slowdown_max": r2(max(sl) if sl else None),
                "jain": r2(jain([1 / x for x in sl if x]), 3),
                "tok_s_per_req_p50": r2(pct([len(r.ids) / max(1e-9, S(r.done - r.first)) for r in rs if r.first and r.done and len(r.ids) > 1], 50), 1)}
    m["all"] = block(fin)
    classes = sorted({r.cls for r in fin})
    if len(classes) > 1:
        m["by_class"] = {c: block([r for r in fin if r.cls == c]) for c in classes}
    hows = {}
    for r in fin:
        hows[r.how or "?"] = hows.get(r.how or "?", 0) + 1
    m["reuse"] = hows
    # for the exactness comparison across policies (--agemm "1 9"), keyed by the request's prompt (closed-loop clients may
    # draw their prompts in another order under another policy; only requests with the same prompt are compared)
    m["ids"] = {hash_ids(r.toks) + f"/{r.gen}": hash_ids(r.ids) for r in fin if r.reason == "length"}
    rt = [r.tel for r in fin if r.tel]
    if rt:
        m["req_tel_mean_ms"] = {k: r2(S(st.mean(t.get(k, 0) for t in rt) / 1e3) * 1e3, 0) for k in ("pf_queue", "pf_run", "ready", "pick", "kvwait", "follow")}
    wall = tel.get("wall_ms", 0) or 1
    m["tel_pct"] = {k: r2(100 * tel.get(k + "_ms", 0) / wall, 1) for k in ("empty", "pick", "cmd", "admit", "pf", "fused", "dec", "host")}
    dw = tel.get("dec_w", [])
    n_dec = sum(x[1] for x in dw) or 1
    m["dec_width_hist"] = {int(x[0]): int(x[1]) for x in dw}
    m["dec_mean_width"] = r2(sum(x[0] * x[1] for x in dw) / n_dec, 2)
    fw = tel.get("fu_w", [])
    m["fused_passes"] = int(sum(x[1] for x in fw))
    m["narrow_pct"] = r2(100 * tel.get("narrow_n", 0) / n_dec, 1)
    m["stall_pct"] = r2(100 * tel.get("stall_ms", 0) / wall, 1)
    ag = {k[3:-3]: tel[k] for k in tel if k.startswith("ag_")}
    tot = sum(ag.values()) or 1
    m["agent_time_pct"] = {k: r2(100 * v / tot, 1) for k, v in ag.items()}
    m["kvwait_req"] = int(tel.get("kvwait_req", 0))
    if tel.get("bg_tok", 0) or tel.get("bg_pf_tok", 0):
        m["class_split"] = {k: tel.get(k) for k in ("fg_tok", "bg_tok", "fg_pf_tok", "bg_pf_tok", "fg_gpu_ms", "bg_gpu_ms")}
    m["reclaimed"] = int(tel.get("reclaimed", 0))
    m["held_n"] = int(tel.get("held_n", 0))
    return m


# ---------------------------------------------------------------- calibration (the same request alone)
def calibrate(E, a, rnd):
    hi = min(E.vocab, 150000)
    pts = []
    for np_, g in ((256, 128), (2048, 16), (4096 if a.ctx >= 6144 else 1024, 16)):
        E.tx(f"ASEQ 0 {np_} {','.join(str(rnd.randrange(100, hi)) for _ in range(np_))}")
        while True:
            ln = E.rd(120)
            if ln is None:
                raise EngineDied("calibration: no ASEQ reply")
            if ln.startswith("OK"):
                break
        E.tx(f"AGEN 0 {g} -")
        while True:
            ln = E.rd(600)
            if ln is None:
                raise EngineDied("calibration: no DONE")
            f = ln.split()
            if f[:3] == ["A", "0", "DONE"]:
                pts.append((np_, g, float(f[6]) / 1e3 / E.ts, float(f[7]) / 1e3 / E.ts))
                break
    (n1, g1, p1, d1), (n2, _, p2, _), (n3, _, p3, _) = pts
    pf_rate = (n3 - n1) / max(1e-6, p3 - p1)
    solo = {"pf_rate": r2(pf_rate, 1), "ttft0": r2(max(0.0, p1 - n1 / pf_rate), 3), "dec_rate": r2((g1 - 1) / max(1e-6, d1), 1), "points": pts}
    return solo


# ---------------------------------------------------------------- main
def table(results, scen):
    rows = []
    hdr = (f"{'scen':5} {'policy':8} {'req':>4} {'unf':>3} {'agg':>6} {'u/GPUs':>6} {'TTFTp50':>7} {'TTFTp95':>7} {'ITLp50':>6} {'ITLp95':>6} "
           f"{'gap95':>6} {'donep95':>7} {'slow50':>6} {'slow95':>6} {'Jain':>5} {'w̄':>4} {'narr%':>5} {'stall%':>6} {'empty%':>6} {'dec%':>5} {'pf%':>5} {'fu%':>5}")
    rows.append(hdr)
    for s in scen:
        for p, R in results.items():
            m = R.get("scenarios", {}).get(s)
            if not m:
                continue
            A = m["all"]
            T = m["tel_pct"]
            f = lambda x, w, d=1: (f"{x:{w}.{d}f}" if isinstance(x, (int, float)) else f"{'-':>{w}}")
            rows.append(f"{s:5} {p:8} {m['requests']:4d} {m['unfinished']:3d} {f(m['agg_tok_s'], 6)} {f(m['useful_tok_per_gpu_s'], 6, 0)} "
                        f"{f(A['ttft_p50'], 7, 2)} {f(A['ttft_p95'], 7, 2)} {f(A['itl_p50_ms'], 6, 0)} {f(A['itl_p95_ms'], 6, 0)} "
                        f"{f(A['worst_gap_p95_ms'], 6, 0)} {f(A['done_p95'], 7, 1)} {f(A['slowdown_p50'], 6, 2)} {f(A['slowdown_p95'], 6, 2)} "
                        f"{f(A['jain'], 5, 2)} {f(m['dec_mean_width'], 4, 1)} {f(m['narrow_pct'], 5)} {f(m['stall_pct'], 6)} {f(T['empty'], 6)} "
                        f"{f(T['dec'], 5)} {f(T['pf'], 5)} {f(T['fused'], 5)}")
            for c, B in (m.get("by_class") or {}).items():
                rows.append(f"{'':5} {'  ' + c:8} {B['n']:4d} {'':3} {'':6} {'':6} {f(B['ttft_p50'], 7, 2)} {f(B['ttft_p95'], 7, 2)} "
                            f"{f(B['itl_p50_ms'], 6, 0)} {f(B['itl_p95_ms'], 6, 0)} {f(B['worst_gap_p95_ms'], 6, 0)} {f(B['done_p95'], 7, 1)} "
                            f"{f(B['slowdown_p50'], 6, 2)} {f(B['slowdown_p95'], 6, 2)} {f(B['jain'], 5, 2)}")
    return "\n".join(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--engine", default="", help="engine command (default ./bonsai_serve); serve_selftest/fake_sched.py = CPU self-test")
    ap.add_argument("--agents", type=int, default=8)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--clients", type=int, default=8, help="closed-loop clients / conversations (S3c, S4c, S8)")
    ap.add_argument("--window", type=float, default=30, help="seconds of arrivals per scenario (model seconds)")
    ap.add_argument("--drain", type=float, default=45, help="seconds after the window to finish (then stopped, counted unfinished)")
    ap.add_argument("--load", type=float, default=1.0, help="multiplies the open-loop arrival rates")
    ap.add_argument("--policies", default="single,fixed,default,wc")
    ap.add_argument("--policy-def", action="append", default=[], help="name=agents:ENV=V,ENV=V (agents empty = --agents)")
    ap.add_argument("--scenarios", default="S1,S2,S3,S3c,S4,S4c,S5,S6,S7,S8,S9")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--agemm", default="", help='e.g. "1 9": every pass uses the 16-column GEMM, so ids do not depend on scheduling; '
                    "the summary then compares each request's ids across policies (exactness of a scheduling policy)")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    a.out = a.out or os.path.join(HERE, "sched_runs", time.strftime("%Y%m%dT%H%MZ", time.gmtime()))
    os.makedirs(a.out, exist_ok=True)
    pol = dict(POLICIES)
    for d in a.policy_def:
        name, rest = d.split("=", 1)
        n, _, envs = rest.partition(":")
        pol[name] = (int(n) if n else None, dict(kv.split("=", 1) for kv in envs.split(",") if kv))
    names = a.policies.split(",")
    scen = a.scenarios.split(",")
    if "single" in names:
        names = ["single"] + [n for n in names if n != "single"]   # calibrates the solo model first
    log(f"agent_scheduler_bench: {a.agents} slots x {a.ctx}, window {a.window} s + drain {a.drain} s, policies {names}, scenarios {scen}, out {a.out}")
    results, solo, failed = {}, None, False
    for p in names:
        n, env = pol[p]
        n = n or a.agents
        log(f"== policy {p}: {n} slot(s) {env}")
        a.client_prio = env.get("BONSAI_AGENT_POLICY") == "1"
        try:
            E, env_used = start_engine(a, n, env)
        except EngineDied as x:
            log(f"   FAILED to start: {x}")
            results[p] = {"error": str(x)}
            failed = True
            continue
        R = results[p] = {"agents": n, "env": env_used, "load_s": round(E.load_s, 1), "scenarios": {}}
        try:
            if a.agemm:
                log("   " + E.ask(f"AGEMM {a.agemm}"))
            if solo is None:
                solo = calibrate(E, a, random.Random(a.seed + 99))
                log(f"   solo model: prefill {solo['pf_rate']} tok/s, decode {solo['dec_rate']} tok/s, TTFT offset {solo['ttft0']} s")
            for s in scen:
                rnd = random.Random(f"{a.seed}-{s}")
                sc = make_scenarios(a, rnd, E.vocab)[s]
                t = time.time()
                m = run_scenario(E, sc, a, rnd, solo)
                if env.get("BONSAI_AGENT_WIDTH") == "1":   # the learned pass-time model t(w) and how often requests were held
                    m["width_model"] = E.ask("AWIDTH", "OK width")
                R["scenarios"][s] = m
                A = m["all"]
                log(f"   {s:4} {sc.desc[:38]:38} {m['finished']:3d}/{m['requests']:<3d} agg {m['agg_tok_s']} tok/s, TTFT p50/p95 {A['ttft_p50']}/{A['ttft_p95']} s, "
                    f"slowdown p50/p95 {A['slowdown_p50']}/{A['slowdown_p95']}, Jain {A['jain']}, width {m['dec_mean_width']}, "
                    f"empty {m['tel_pct']['empty']}% ({time.time() - t:.0f} s)")
        except EngineDied as x:
            log(f"   FAILED: {x}")
            R["error"] = str(x)
            failed = True
        finally:
            E.close()
        json.dump({"args": vars(a), "solo": solo, "results": results}, open(os.path.join(a.out, "results.json"), "w"), indent=1)
    t = table(results, scen)
    hdr = (f"agent_scheduler_bench {time.strftime('%Y-%m-%d %H:%M', time.gmtime())}Z  slots {a.agents} x {a.ctx}, window {a.window} s, load x{a.load}, "
           f"solo prefill {solo and solo['pf_rate']} tok/s decode {solo and solo['dec_rate']} tok/s\n"
           "agg = generated tok/s over the scenario; u/GPUs = prompt+generated tokens per GPU-busy second; TTFT/done in s from arrival "
           "(client queue included); ITL/gap ms; slow = completion / same request alone; w̄ = mean decode width; narr% = decode passes "
           "narrower than live requests; stall% = prefill time while decode-ready agents waited; empty/dec/pf/fu % of engine wall time\n")
    ex = ""
    if a.agemm:   # same request (same seed, same tokens) under different policies: same ids?
        base = next((p for p in names if p != "single" and "scenarios" in results.get(p, {})), None)
        for p in names:
            if p in ("single", base) or "scenarios" not in results.get(p, {}):
                continue
            same = diff = 0
            for s_, m in results[p]["scenarios"].items():
                b = results[base]["scenarios"].get(s_, {}).get("ids", {})
                for k, v in m.get("ids", {}).items():
                    if k in b:
                        # a request that finished in both runs; lengths can differ only if one was stopped
                        same += b[k] == v
                        diff += b[k] != v
            ex += f"exactness (AGEMM {a.agemm}) {p} vs {base}: {same} requests identical, {diff} differ\n"
    for p in names:   # step 4: requests held back, share of agent time held, learned t(w)
        for s_, m in results.get(p, {}).get("scenarios", {}).items():
            if "width_model" in m:
                ex += f"width {p} {s_}: held {m['held_n']} times, held {m['agent_time_pct'].get('held', 0)}% of agent time; {m['width_model']}\n"
    t = t + ("\n" + ex if ex else "")
    open(os.path.join(a.out, "SUMMARY.txt"), "w").write(hdr + t + "\n")
    log(hdr + t)
    log(f"RESULT: {'FAIL' if failed else 'DONE'} ({a.out})")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
