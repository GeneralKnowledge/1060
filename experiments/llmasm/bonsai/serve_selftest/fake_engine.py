#!/usr/bin/env python3
# protocol emulator of bonsai_serve for testing serve.py: the "model" wants to write a fixed answer
import os, random, select, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import serve
meta = serve.gguf_meta(sys.argv[1]); tok = serve.Tokenizer(meta)
T = 3; CTX = int(sys.argv[3]); V = len(tok.tokens)
END = tok.special["<|im_end|>"]
PLAIN = tok.encode("Hello, world! This is the test.") + [END]
JSON = tok.encode('{"thought": "write it", "action": "write", "path": "a.py", "content": "print(1)\\n"}') + [END]
THINK = tok.encode("Let me think.\nStep two.\n</think>\n\nThe answer is 4.") + [END]
JUNK = tok.encode("\x01")[0]
LONG = tok.encode(" ".join("word%d" % i for i in range(400))) + [END]   # "long test": slow passes, for disconnect tests
_fd = os.environ.get("FAKE_DIFF", "=").split("=", 1)   # autotune dry runs: this setting changes the greedy answer
if _fd[0] and os.environ.get(_fd[0]) == _fd[1]: PLAIN = PLAIN[:3] + tok.encode(" other") + PLAIN[4:]
out = sys.stdout
def w(s): out.write(s + "\n"); out.flush()
print("[fake] loading", flush=True)
NA = int(os.environ.get("BONSAI_AGENTS") or 0)
def target_for(seq):
    text = tok.decode(seq)
    j = "json" in text.lower()
    return (JSON if j else THINK if "think test" in text else LONG if "long test" in text else PLAIN), j
def cands_for(corr, json_mode, full):
    others = [t for t in range(V) if t not in (JUNK, corr)]
    rng.shuffle(others)
    c = ([(JUNK, 12.0)] if json_mode else []) + [(corr, 10.0)]
    return c + [(t, 5.0 - i * 0.01) for i, t in enumerate(others if full else others[:62])]
if NA:   # throughput mode (multi_agent.h protocol): lockstep passes over the agents that are generating
    import select as _sel
    rng = random.Random(5)
    w("[agents] fake")
    if os.environ.get("BONSAI_AGENT_PAGED") == "1":   # autotune dry runs: the pool line it parses
        w(f"[agents] paged K/V: blocks of 32 positions (1.05 MB), pool 2048 blocks = 2.15 GB = 65536 tokens shared by {NA} agents (up to {os.environ.get('BONSAI_AGENT_CTX')} each)")
    w(f"READY {V} {CTX} {NA} 16")
    ag = [dict(state=0, seq=[], live=0) for _ in range(NA)]
    buf = b""
    def lines(block):
        global buf
        while b"\n" not in buf:
            if not _sel.select([0], [], [], None if block else 0)[0]: return None
            d = os.read(0, 65536)
            if not d: sys.exit(0)
            buf += d
        l, buf = buf.split(b"\n", 1); return l.decode()
    def finish(a, reason):
        A = ag[a]; tf = A["tf"] or time.time()
        w(f"A {a} DONE {A['n']} {reason} {len(A['prompt'])} {(tf - A['t0']) * 1e3:.3f} {(time.time() - tf) * 1e3:.3f} {A['n']}")
        A["state"] = 0; A["live"] = len(A["seq"]) - 1
    def took(a, t):
        A = ag[a]; A["seq"].append(t); A["n"] += 1
        if A["g"] < len(A["target"]): A["target"] = A["target"][:A["g"]] + [t] + A["target"][A["g"] + 1:]
        A["g"] += 1
        if t in A["stops"]: finish(a, "stop")
        elif A["n"] >= A["max"]: finish(a, "length")
        else: A["state"] = 2
    while True:
        active = [a for a in range(NA) if ag[a]["state"] == 2]
        l = lines(not active)
        if l is not None:
            f = l.split()
            if f[0] == "ASEQ":
                a, n = int(f[1]), int(f[2]); new = [int(x) for x in f[3].split(",")]
                A = ag[a]; old = A["seq"] if A["live"] else []
                live = A["live"] if old and len(new) > A["live"] and new[:A["live"] + 1] == old[:A["live"] + 1] else 0
                ckn = A.get("ck", [])   # checkpoint emulation: tokens [0, c) rounded down to 16
                ck = len(ckn) if ckn and len(new) > len(ckn) and new[:len(ckn)] == ckn else 0
                how = "live" if live and live >= ck else "ckpt" if ck else "none"
                if how == "none": A["ck"] = []
                f2 = f[4:]; c = 0
                for i in range(0, len(f2) - 1, 2):
                    if f2[i] == "C": c = int(f2[i + 1]) // 16 * 16
                if c > (live if how == "live" else ck): A["ck"] = new[:c]
                A.update(state=1, prompt=new, seq=list(new), live=0)
                w(f"OK {a} {live if how == 'live' else ck} 0.1 {how}")
            elif f[0] == "AGEN":
                a = int(f[1]); A = ag[a]
                if A["state"] != 1: w(f"A {a} ERR no ASEQ yet"); continue
                tg, jm = target_for(A["prompt"])
                A.update(state=2, max=int(f[2]), stops=[] if f[3] == "-" else [int(x) for x in f[3].split(",")], pick=len(f) > 4 and f[4] == "S",
                         n=0, g=0, target=list(tg), json=jm, t0=time.time(), tf=0)
            elif f[0] == "APICK":
                a, t = int(f[1]), int(f[2])
                if ag[a]["state"] != 3: w(f"A {a} ERR not waiting for a pick"); continue
                took(a, t)
            elif f[0] == "AALL":
                a = int(f[1]); A = ag[a]
                w(f"A {a} C " + " ".join("%d:%.3f" % x for x in A["cands_all"]))
            elif f[0] == "ASTOP":
                a = int(f[1])
                if ag[a]["state"] >= 2: finish(a, "stop")
            elif f[0] == "AKV":   # pool_pressure.py dry runs
                w(f"OK kv {sum(1 for x in ag if x['state'] != 2) * 8} {NA * 8} 0 0")
            elif f[0] == "QUIT": sys.exit(0)
            else: w("ERR unknown")
            continue
        time.sleep(0.003 if not any(len(ag[a]["target"]) > 300 for a in active) else 0.01)
        for a in active:
            A = ag[a]
            if not A["tf"]: A["tf"] = time.time()
            corr = A["target"][A["g"]] if A["g"] < len(A["target"]) else END
            if A["pick"]:
                A["cands_all"] = cands_for(corr, A["json"], True)
                c64 = A["cands_all"][:64]
                A["state"] = 3
                w(f"A {a} C " + " ".join("%d:%.3f" % x for x in c64))
            else:
                w(f"A {a} T {corr}"); took(a, corr)
w(f"READY {V} {CTX} {T} 1")
rng = random.Random(5)
seqtoks = []; target = PLAIN; json_mode = False
# image input (bonsai_serve IMG / BONSAI_IMG_ROWS): rows of FAKE_D floats; the "model" answers with the grids it was shown
IMG_BASE = 0x40000000; IMG_ROWS = int(os.environ.get("BONSAI_IMG_ROWS") or 0); FD = int(os.environ.get("FAKE_D") or 8)
img = {}   # row -> (first row, nx, ny, first value of the row)
def vis_check(seq):   # bonsai_serve vis_update's rules; returns (error, [(nx, ny, value)])
    shown, s = [], 0
    while s < len(seq):
        t = seq[s]
        if t < IMG_BASE: s += 1; continue
        if not IMG_ROWS: return "image rows need BONSAI_IMG_ROWS", None
        r = t - IMG_BASE
        if r >= IMG_ROWS or r not in img: return "image row not uploaded", None
        f, nx, ny, v = img[r]
        if f != r: return "image run does not start at its first row", None
        if s + nx * ny > len(seq): return "image run cut short", None
        if seq[s:s + nx * ny] != list(range(t, t + nx * ny)): return "image run out of order", None
        shown.append((nx, ny, v)); s += nx * ny
    return None, shown
def rd():
    l0 = None
    l = sys.stdin.readline()
    if not l: sys.exit(0)
    return l.rstrip("\n")
while True:
    l = rd()
    if l.startswith("SEQ"):
        parts = l.split(" ")
        seqtoks = [int(x) for x in parts[3].split(",")]
        err, shown = vis_check(seqtoks)
        if err: w("ERR " + err); continue
        text = tok.decode([t for t in seqtoks if t < IMG_BASE])
        json_mode = "json" in text.lower()
        target = JSON if json_mode else THINK if "think test" in text else LONG if "long test" in text else PLAIN
        if shown: target = tok.encode("Shown: " + ", ".join("%dx%d v%g" % x for x in shown) + ".") + [END]
        w("OK 0 none")
    elif l.startswith("IMG "):
        import struct
        f = l.split(" "); row, n, nx, ny, path = int(f[1]), int(f[2]), int(f[3]), int(f[4]), f[5]
        if not IMG_ROWS: w("ERR image input is off (BONSAI_IMG_ROWS)"); continue
        if n != nx * ny or row + n > IMG_ROWS: w("ERR usage"); continue
        data = open(path, "rb").read()
        if len(data) != n * FD * 4: w("ERR %s: %d bytes, expected %d rows of %d floats" % (path, len(data), n, FD)); continue
        reused = any(r in img for r in range(row, row + n))
        for k in range(n): img[row + k] = (row, nx, ny, struct.unpack_from("<f", data, 0)[0])
        w("OK img %d %d%s" % (row, n, " reset" if reused else ""))
    elif l.startswith("GEN"):
        _, mode, maxn, stops = l.split(" ")
        maxn = int(maxn); stops = [] if stops == "-" else [int(x) for x in stops.split(",")]
        g = 0; ngen = 0; passes = 0; drafted = 0; acc = 0; reason = "length"
        while True:
            if mode == "G":
                k = rng.randint(1, T)
                picks = target[g:g + k] or [END] * k   # past the answer: keep emitting <|im_end|> (no stop ids given)
            else:
                drafts = [target[g + c - 1] if g + c - 1 < len(target) and rng.random() < 0.8 else JUNK for c in range(1, T)]
                full = False
                r = None
                if mode == "C":   # argmax per column; in JSON mode column 0's argmax sometimes breaks the schema
                    am = [target[g + c] if g + c < len(target) else END for c in range(T)]
                    if json_mode and rng.random() < 0.3: am[0] = JUNK
                    w("A %d %s %s" % (T, " ".join(map(str, am)), " ".join(map(str, drafts))))
                    r = rd()
                    assert r[0] in "PWX", r
                    if r == "W": r = None
                while r is None or r == "W":
                    w("S %d %s" % (T, " ".join(map(str, drafts))))
                    for c in range(T):
                        corr = target[g + c] if g + c < len(target) else END
                        cands = ([(JUNK, 12.0)] if json_mode else []) + [(corr, 10.0)]
                        others = [t for t in range(V) if t not in (JUNK, corr)]
                        rng.shuffle(others)
                        cands += [(t, 5.0 - i * 0.01) for i, t in enumerate(others if full else others[:62])]
                        w("K %d " % c + " ".join("%d:%.3f" % x for x in cands))
                    w("E")
                    r = rd()
                    if r == "W": full = True; continue
                    break
                if r == "X": reason = "stop"; break
                f = r.split(); n = int(f[1]); picks = [int(x) for x in f[2:2 + n]]
                # the host's picks: count consistency with drafts
                for i in range(n - 1):
                    assert picks[i] == drafts[i], (picks, drafts)
                for i, p in enumerate(picks):  # a different pick replaces the target token
                    if g + i < len(target): target = target[:g + i] + [p] + target[g + i + 1:]
            if target is LONG or len(target) > 300: time.sleep(0.01)
            passes += 1; drafted += T - 1; acc += len(picks) - 1
            outp = []; stop = False
            for p in picks:
                if ngen < maxn and not stop:
                    outp.append(p); ngen += 1
                    if p in stops: stop = True
            g += len(picks)
            w("T " + " ".join(map(str, outp)))
            if stop: reason = "stop"; break
            if ngen >= maxn: reason = "length"; break
            if mode == "G" and select.select([sys.stdin], [], [], 0)[0]:
                if rd().startswith("STOP"): reason = "stop"; break
        # FAKE_FAST=VAR=value (autotune dry runs): that setting is 10% faster, with a little noise
        ff = os.environ.get("FAKE_FAST", "=").split("=", 1); fast = 0.9 if ff[0] and os.environ.get(ff[0]) == ff[1] else 1.0
        jit = 1 + rng.uniform(-0.002, 0.002)
        w(f"DONE {ngen} {reason} {len(seqtoks)} {12.5 * fast * jit:.3f} {30.0 * fast * jit:.3f} {passes} {drafted} {acc} {len(seqtoks) + g}")
    elif l.startswith("RESET"):
        w("OK 0 reset")
    elif l.startswith("QUIT"):
        break
