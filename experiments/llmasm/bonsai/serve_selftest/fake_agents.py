#!/usr/bin/env python3
"""CPU stand-in for bonsai_serve for multi_bench.py's self-test: the server protocol (SEQ/GEN G/RESET) and,
with BONSAI_AGENTS=N, the agent protocol (ASEQ/AGEN/ASTOP/ASTAT) with lockstep passes. Token ids are a
deterministic function of the sequence so far, so an agent's ids equal the same prompt alone.
FAKE_SPLIT=1 makes agent 3 diverge (the bench must then FAIL)."""
import os, select, sys, time

def nxt(seq): return (sum((i + 1) * t for i, t in enumerate(seq[-8:])) * 2654435761 + len(seq)) % 50000
out = lambda s: (sys.stdout.write(s + "\n"), sys.stdout.flush())
BUF = [b""]
def readline(block):   # unbuffered, so select() sees every pending line (as the engine's poll())
    while b"\n" not in BUF[0]:
        if not block and not select.select([0], [], [], 0)[0]: return None
        d = os.read(0, 65536)
        if not d: sys.exit(0)
        BUF[0] += d
    ln, BUF[0] = BUF[0].split(b"\n", 1)
    return ln.decode().strip()

NA = int(os.environ.get("BONSAI_AGENTS") or 0)
if not NA:
    seq = []; out("[serve] fake"); out("READY 50000 8192 1 0")
    while True:
        ln = readline(True)
        if ln.startswith("RESET"): out("OK 0 reset")
        elif ln.startswith("SEQ"):
            f = ln.split(); seq = [int(x) for x in f[3].split(",")]; out("OK 0 none")
        elif ln.startswith("GEN"):
            n = int(ln.split()[2]); s = list(seq)
            for _ in range(n): s.append(nxt(s)); out(f"T {s[-1]}"); time.sleep(0.001)
            out(f"DONE {n} length {len(seq)} 5.0 {n * 1.0:.3f} {n} 0 0 {len(s)}")
        elif ln.startswith("QUIT"): sys.exit(0)
ag = [dict(state=0) for _ in range(NA)]; passes = [0] * NA; ms = [0.0] * NA
PAGED = os.environ.get("BONSAI_AGENT_PAGED") == "1"; SMALL = PAGED and os.environ.get("BONSAI_AGENT_KV_MB"); PFX = []; WAITS = [0]; FUSE = [int(os.environ.get("BONSAI_AGENT_FUSE") or 0)]
if PAGED: out("[agents] paged K/V: fake pool")
out("[agents] fake"); out(f"READY 50000 8192 {NA} 16")
while True:
    active = [i for i in range(NA) if ag[i]["state"] == 2]
    ln = readline(not active)
    if ln is not None:
        f = ln.split()
        if f[0] == "ASEQ":
            a = int(f[1]); new = [int(x) for x in f[3].split(",")]; old = ag[a].get("seq", []) if ag[a].get("live") else []
            live = len(old) - 1 if old and len(new) > len(old) - 1 and new[:len(old) - 1] == old[:-1] and new[len(old) - 1] == old[-1] else 0
            how = "live" if live else "none"
            if not live and PFX and new[:len(PFX)] == PFX and len(new) > len(PFX): live, how = len(PFX), "prefix"
            if "K" in f[4:]: PFX[:] = new[:int(f[f.index("K", 4) + 1])]
            ag[a] = dict(state=1, seq=new, np=len(new)); out(f"OK {a} {live} 0.0 {how}")
        elif f[0] == "AGEN":
            a = int(f[1]); ag[a].update(state=2, max=int(f[2]), n=0, t0=time.time(), tf=0)
            if SMALL and sum(x["state"] == 2 for x in ag) > 2: ag[a]["state"] = 4; WAITS[0] += 1; out(f"[agents] agent {a} waits for K/V blocks (9 needed, 0 free)")
        elif f[0] == "PCLEAR": PFX[:] = []; out("OK prefix cache cleared")
        elif f[0] == "AGEMM": out("OK GEMM decode")
        elif f[0] == "APROF" and len(f) > 1: out(f"OK profiling {f[1]} passes")
        elif f[0] == "APROF":
            out("PROF gemm 4: 10 passes, 50000 us GPU/pass, 55.00 ms wall/pass, 300 launches, weights 2.600 GB")
            for k, us in (("k_q2g8_set", 30000.0), ("k_prep_cols3", 5000.0), ("k_cdelta_ip_t", 8000.0), ("k_attn_t", 4000.0), ("k_topk_partial", 3000.0)):
                out(f"PROF   {k:22} x 10.0 {us:9.1f} us  50.0%")
            out("OK prof")
        elif f[0] == "AFOLLOW": out(f"OK follow {f[1] if len(f) > 1 else 0}")
        elif f[0] == "ASPF": out("OK spf 0 min 64 points 0 follows 0 took 0 saved_tok 0 late 0 fallback 0")
        elif f[0] == "ASCHED": out("OK sched reset" if len(f) > 1 else "OK sched policy 0 pf_tok 0 pf_ms 0.0")
        elif f[0] == "ACHUNK": out(f"OK chunk {f[1] if len(f) > 1 else 16} {f[2] if len(f) > 2 else 'each'}")
        elif f[0] == "AFUSEMIN": out(f"OK fusemin {f[1] if len(f) > 1 else 1}")
        elif f[0] == "AFUSEWIN": out(f"OK fusewin {f[1] if len(f) > 1 else 1}")
        elif f[0] == "AFUSE": FUSE[0] = int(f[1]) if len(f) > 1 else FUSE[0]; out(f"OK fuse {FUSE[0]} 0 0 0.0")
        elif f[0] == "AKV": out(f"OK kv {64 if PAGED else 0} {64 if PAGED else 0} {sum(x['state'] == 4 for x in ag)} 0")
        elif f[0] == "ASTAT": out("STAT " + " ".join(map(str, passes)) + " " + " ".join(f"{m:.1f}" for m in ms))
        elif f[0] == "QUIT": sys.exit(0)
        continue
    t = time.time(); time.sleep(0.002 * (1 + 0.3 * len(active)))
    passes[len(active) - 1] += 1; ms[len(active) - 1] += (time.time() - t) * 1e3
    for a in active:
        A = ag[a]; tok = nxt(A["seq"]) + (1 if os.environ.get("FAKE_SPLIT") and a == 3 and A["n"] == 5 else 0)
        A["seq"].append(tok); A["n"] += 1
        if not A["tf"]: A["tf"] = time.time()
        out(f"A {a} T {tok}")
        if A["n"] >= A["max"]:
            out(f"A {a} DONE {A['n']} length {A['np']} {(A['tf'] - A['t0']) * 1e3:.3f} {(time.time() - A['tf']) * 1e3:.3f} {A['n']}"); A["state"] = 0; A["live"] = 1
            w = [i for i in range(NA) if ag[i]["state"] == 4]
            if w: ag[w[0]]["state"] = 2
