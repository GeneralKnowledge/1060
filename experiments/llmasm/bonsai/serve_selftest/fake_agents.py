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
out("[agents] fake"); out(f"READY 50000 8192 {NA} 16")
while True:
    active = [i for i in range(NA) if ag[i]["state"] == 2]
    ln = readline(not active)
    if ln is not None:
        f = ln.split()
        if f[0] == "ASEQ":
            a = int(f[1]); new = [int(x) for x in f[3].split(",")]; old = ag[a].get("seq", []) if ag[a].get("live") else []
            live = len(old) - 1 if old and len(new) > len(old) - 1 and new[:len(old) - 1] == old[:-1] and new[len(old) - 1] == old[-1] else 0
            ag[a] = dict(state=1, seq=new, np=len(new)); out(f"OK {a} {live} 0.0 {'live' if live else 'none'}")
        elif f[0] == "AGEN":
            a = int(f[1]); ag[a].update(state=2, max=int(f[2]), n=0, t0=time.time(), tf=0)
        elif f[0] == "PCLEAR": out("OK prefix cache cleared")
        elif f[0] == "AGEMM": out("OK GEMM decode")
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
