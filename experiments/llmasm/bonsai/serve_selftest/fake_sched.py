#!/usr/bin/env python3
"""CPU stand-in for bonsai_serve's agent mode with a TIMING MODEL, for agent_scheduler_bench.py's self-test and for
trying scheduling ideas before a laptop run. NOT a measurement: pass times are a rough table from the 9B laptop runs
(mat-vec 1..4 columns 17.5 / 20.8 / 26.6 / 35.8 ms, GEMM 8 columns 45 ms, 16 columns 72 ms, prefill pass of 16 prompt
tokens 60 ms), multiplied by FAKE_TIME_SCALE (default 0.05, so a 30 s scenario runs in 1.5 s; the bench is told the
scale through the READY line's 5th field and scales its arrival times to match).

Protocol (the subset agent_scheduler_bench.py uses): ASEQ a n toks [K k] [C c] -> "OK a reused ms how"; AGEN a max
stops|- [S]; ASTOP a; ATEL / ATEL R / ATEL L 0|1; ASCHED R; AGEMM; QUIT. Emits "A a T id" per token and
"A a DONE n reason np prompt_ms decode_ms passes".

Scheduling copies the engine's policies coarsely, chosen by the same env variables: BONSAI_AGENT_FUSE (1), CHUNK_MS
(150), CHUNK (16), FIFO (1), SCHED (0), SRF (0). The last <= 16 prompt tokens go one per lockstep pass, as in the
engine. FAKE_SPLIT is not supported here (multi_bench's fake_agents.py covers exactness).
"""
import os
import select
import sys
import time

S = float(os.environ.get("FAKE_TIME_SCALE", "0.05"))
NA = int(os.environ.get("BONSAI_AGENTS") or 1)
CTX = int(os.environ.get("BONSAI_AGENT_CTX") or 8192)
ENV = lambda k, d: float(os.environ.get("BONSAI_AGENT_" + k) or d)
FUSE, CHUNK_MS, CHUNK, FIFO = int(ENV("FUSE", 1)), ENV("CHUNK_MS", 150), int(ENV("CHUNK", 16)), int(ENV("FIFO", 1))
SCHED, SRF, ITL = int(ENV("SCHED", 0)), int(ENV("SRF", 0)), ENV("ITL_MS", 250)
POLICY = int(ENV("POLICY", 0))   # the scheduling contract: background paused while interactive runs, HRRN prompt order
WIDTH = [int(ENV("WIDTH", 0)), ENV("WIDTH_GAIN", 3), ENV("WIDTH_SOON_MS", 5000), ENV("WIDTH_HOLD_MS", 5000)]   # adaptive concurrency
HELDN = [0]
POLTOK = [0]
TEL = [int(ENV("TEL", 0))]
DEC = {1: 17.5, 2: 20.8, 3: 26.6, 4: 35.8, 5: 38.0, 6: 40.2, 7: 42.6, 8: 45.1}
PF_MS = 60.0
V = 151680


def dec_ms(w):
    return DEC[w] if w in DEC else 45.1 + (w - 8) * (72.4 - 45.1) / 8


def nxt(seq):
    return (sum((i + 1) * t for i, t in enumerate(seq[-8:])) * 2654435761 + len(seq)) % 50000 + 100


def out(s):
    sys.stdout.write(s + "\n")
    sys.stdout.flush()


BUF = [b""]


def readline(timeout):
    while b"\n" not in BUF[0]:
        if timeout is not None and not select.select([0], [], [], timeout)[0]:
            return None
        d = os.read(0, 1 << 20)
        if not d:
            sys.exit(0)
        BUF[0] += d
        timeout = 0 if timeout is not None else None
    ln, BUF[0] = BUF[0].split(b"\n", 1)
    return ln.decode().strip()


CL = ["idle", "prompt", "prefill", "ready", "pick", "kvwait", "follow", "paused", "held"]


class Tel:
    def reset(self):
        self.t0 = self.last = time.time()
        self.p = dict(empty=0.0, pick=0.0, cmd=0.0, admit=0.0, pf=0.0, fused=0.0, dec=0.0, stall=0.0, narrow_ms=0.0)
        self.n = dict(narrow=0, gemm=0, req=0, dec_tok=0, pf_tok=0, pf_pass=0)
        self.ag = [0.0] * 9
        self.cls_tok, self.cls_pft, self.cls_ms = [0, 0], [0, 0], [0.0, 0.0]
        self.dw, self.fw = {}, {}
        HELDN[0] = 0


T = Tel()
ag = [dict(state=0, seq=[], live=0, c=0) for _ in range(NA)]
PFX = {}   # saved prefix length -> tokens (saved when the owner passes it)


def fg_active():
    return any(A["state"] == 2 and not A.get("bg") for A in ag)


FG_ITL_PCT, BG_MAX_PAUSE_MS = ENV("FG_ITL_PCT", 0), ENV("BG_MAX_PAUSE_MS", 0)


def pause_want(A):
    return POLICY and A["state"] == 2 and A.get("bg") and not A.get("nopause") and fg_active()


def paused(A):
    if A["state"] == 2 and A.get("held"):
        return True
    return A.get("pz", True) and pause_want(A)


PZ = dict(bank=0.0, busy0=0.0, lim=0.0, fgdec=False, np=0, np0=0)


def pause_update():   # as the engine's ma_pause_update (bank in engine ms)
    now = time.time()
    busy = (T.p["pf"] + T.p["fused"] + T.p["dec"]) / S
    PZ["busy0"] = min(PZ["busy0"], busy)
    if PZ["fgdec"]:
        PZ["bank"] = max(-500.0, min(2 * PF_MS, PZ["bank"] + PZ["lim"] * (PZ["np"] - PZ["np0"]) - (busy - PZ["busy0"])))
    PZ["busy0"], PZ["np0"], PZ["fgdec"] = busy, PZ["np"], False
    fgpf = any(not A.get("bg") and A["state"] == 2 and (A["pf"] > 0 or not A["n"]) for A in ag)   # until its first token
    wfg = sum(1 for A in ag if not A.get("bg") and A["state"] == 2 and A["pf"] <= 16)
    C = []
    for A in ag:
        A["pz"] = False
        if not pause_want(A):
            A["trun"], A["sg"] = now, False
            continue
        if A.get("sg"):
            A["trun"] = now
            continue
        A["pz"] = True
        C.append(A)
    if not C or (FG_ITL_PCT <= 0 and BG_MAX_PAUSE_MS <= 0):
        PZ["bank"] = 0.0
        return
    C.sort(key=lambda A: A.get("trun", 0))
    kmax, pfok = 0, False
    if FG_ITL_PCT > 0 and not fgpf and wfg:
        PZ["lim"], PZ["fgdec"] = dec_ms(wfg) * FG_ITL_PCT / 100, True
        while wfg + kmax + 1 <= NA and dec_ms(wfg + kmax + 1) <= PZ["lim"]:
            kmax += 1
        pfok = PZ["bank"] >= PF_MS
    else:
        PZ["bank"] = 0.0
    k = starve = 0
    for A in C:
        pf = A["pf"] > 16
        if not pf and k < kmax:
            A["pz"], A["trun"] = False, now
            k += 1
        elif pf and pfok:
            A["pz"], A["sg"], A["trun"], pfok = False, True, now, False
        elif not starve and BG_MAX_PAUSE_MS > 0 and (now - A.get("trun", now)) * 1e3 / S >= BG_MAX_PAUSE_MS and not (pf and fgpf):
            A["pz"], A["sg"], A["trun"], starve = False, True, now, 1


def cls(A):
    if A["state"] == 0:
        return 0
    if A["state"] == 1:
        return 1
    if A["state"] == 2 and A.get("held"):
        return 8
    if paused(A):
        return 7
    return 2 if A["pf"] > 16 else 3


def width_update():   # as the engine's ma_width_update (BONSAI_AGENT_WIDTH): hold new requests when widening adds < GAIN % tok/s
    on, gain, soon_ms, hold_ms = WIDTH
    R, soon, C = 0, None, []
    for a, A in enumerate(ag):
        if not on:
            A["held"] = False
            A["adm"] = A["state"] != 0
            continue
        if A.get("adm") and A["state"] == 2:
            A["held"] = False
            if not paused(A):
                R += 1
                left = max(1, A["max"] - A["n"])
                soon = left if soon is None else min(soon, left)
        elif A["state"] == 2 and not A.get("adm"):
            if POLICY and not A.get("bg"):
                A["adm"], A["held"] = True, False
                R += 1
            else:
                C.append(a)
    if not on or not C:
        return
    C.sort(key=pol_key if POLICY else (lambda a: ag[a]["t0"]))
    lo = max(R, 1)
    best = max(k / dec_ms(k) for k in range(lo, R + len(C) + 1))
    kw = lo
    while kw < R + len(C) and kw / dec_ms(kw) < best * (1 - gain / 100):
        kw += 1
    soon_t = soon * dec_ms(max(R, 1)) if soon is not None else 1e30
    now = time.time()
    for a in C:
        A = ag[a]
        if R < kw or soon_t > soon_ms or (now - A["t0"]) * 1e3 / S >= hold_ms:   # the engine's ms; fake time is scaled
            A["adm"], A["held"] = True, False
            R += 1
        elif not A.get("held"):
            A["held"] = True
            HELDN[0] += 1


def sample():
    t = time.time()
    dt = (t - T.last) * 1e3
    for A in ag:
        T.ag[A["c"]] += dt
        if A["state"]:
            A["tq"][A["c"]] += dt
        A["c"] = cls(A)
    T.last = t


def gpu(ms):   # a pass: the host waits for it
    time.sleep(ms * S / 1e3)
    return ms * S


def finish(a, reason):
    A = ag[a]
    sample()
    T.n["req"] += 1
    t1 = time.time()
    tf = A["tf"] or t1
    if TEL[0]:
        tq = A["tq"]
        out(f"[tel] req {a} np {A['np']} gen {A['n']} reason {reason} ms {(t1 - A['t0']) * 1e3:.1f} pf_queue {max(0, tq[2] - A['pfr']):.1f} "
            f"pf_run {A['pfr']:.1f} ready {tq[3]:.1f} pick 0.0 kvwait 0.0 follow 0.0 paused {tq[7]:.1f} held {tq[8]:.1f} bg {int(bool(A.get('bg')))}")
    out(f"A {a} DONE {A['n']} {reason} {A['np']} {(tf - A['t0']) * 1e3:.3f} {(t1 - tf) * 1e3:.3f} {A['n']}")
    A.update(state=0, live=1, adm=False, held=False)


def report():
    sample()
    p, n = T.p, T.n
    wall = (time.time() - T.t0) * 1e3
    host = wall - sum(p[k] for k in ("empty", "pick", "cmd", "admit", "pf", "fused", "dec"))
    s = (f"OK tel wall_ms {wall:.1f} empty_ms {p['empty']:.1f} pick_ms 0.0 cmd_ms {p['cmd']:.1f} admit_ms 0.0 pf_ms {p['pf']:.1f} "
         f"fused_ms {p['fused']:.1f} dec_ms {p['dec']:.1f} host_ms {host:.1f} stall_ms {p['stall']:.1f} narrow_n {n['narrow']} "
         f"narrow_ms {p['narrow_ms']:.1f} gemm_n {n['gemm']} req {n['req']} kvwait_req 0 reclaimed 0 agents {NA} "
         f"busy_ms {p['pf'] + p['fused'] + p['dec']:.1f} idle_ready_ms 0.0")
    s += "".join(f" ag_{c}_ms {T.ag[i]:.1f}" for i, c in enumerate(CL))
    s += " dec_w " + (",".join(f"{w}:{k}:{m:.1f}" for w, (k, m) in sorted(T.dw.items())) or "-")
    s += " fu_w " + (",".join(f"{w}:{k}:{m:.1f}:{t}" for w, (k, m, t) in sorted(T.fw.items())) or "-")
    s += f" dec_tok {n['dec_tok']} pf_tok {n['pf_tok']} pf_pass {n['pf_pass']} policy {POLICY}"
    s += f" fg_tok {T.cls_tok[0]} bg_tok {T.cls_tok[1]} fg_pf_tok {T.cls_pft[0]} bg_pf_tok {T.cls_pft[1]} fg_gpu_ms {T.cls_ms[0]:.1f} bg_gpu_ms {T.cls_ms[1]:.1f} width {WIDTH[0]} held_n {HELDN[0]}"
    out(s)


def command(ln):
    f = ln.split()
    if f[0] == "ASEQ":
        a, new = int(f[1]), [int(x) for x in f[3].split(",")]
        A = ag[a]
        old = A["seq"] if A["live"] else []
        reuse, how = 0, "none"
        if old and len(new) > len(old) - 1 and new[:len(old)] == old:
            reuse, how = len(old) - 1, "live"
        for k, toks in PFX.items():
            if k > reuse and len(new) > k and new[:k] == toks:
                reuse, how = k, "prefix"
        save = int(f[f.index("K", 4) + 1]) // 16 * 16 if "K" in f[4:] else 0
        ag[a] = dict(state=1, seq=new, np=len(new), pos=reuse, live=0, c=1, save=save, tq=[0.0] * 9, pfr=0.0, n=0, tf=0, t0=0)
        out(f"OK {a} {reuse} 0.0 {how}")
    elif f[0] == "AGEN":
        a = int(f[1])
        A = ag[a]
        sample()
        fl = f[4:]
        A.update(state=2, adm=False, held=False, sg=False, trun=time.time(), max=int(f[2]), n=0, t0=time.time(), tf=0, pf=A["np"] - A["pos"], tq=[0.0] * 9, pfr=0.0,
                 bg="B" in fl, nopause="N" in fl, rank=next((int(x[1:]) for x in fl if x[:1] == "R" and x[1:].isdigit()), 0), hr0=POLTOK[0])
        A["c"] = cls(A)
        if A["max"] == 0:
            finish(a, "length")
    elif f[0] == "ASTOP":
        a = int(f[1])
        if ag[a]["state"] >= 2:
            finish(a, "stop")
    elif f[0] == "ATEL":
        if len(f) > 1 and f[1] == "R":
            T.reset()
            out("OK tel reset")
        elif len(f) > 1 and f[1] == "L":
            TEL[0] = int(f[2])
            out(f"OK tel log {TEL[0]}")
        else:
            report()
    elif f[0] == "ASCHED":
        if len(f) > 1 and f[1] == "R":
            T.reset()
            out("OK sched reset")
        else:
            out("OK sched policy 0")
    elif f[0] == "ASPILL":   # host-RAM tier probe: invented numbers (shape of the reply only)
        nt = int(f[2])
        out(f"OK spill state_mb 50.3 save_ms 7.00 restore_ms 7.00 kv_tok {nt} kv_mb {nt * 0.0328:.1f} kv_save_ms {nt * 0.0045:.2f} "
            f"kv_restore_ms {nt * 0.0045:.2f} save_gbs 7.0 restore_gbs 7.0 us_per_tok_restore 4.50 roundtrip ok")
    elif f[0] == "AWIDTH":
        out(f"OK width {WIDTH[0]} gain {WIDTH[1]:.1f} soon {WIDTH[2]:.0f} hold {WIDTH[3]:.0f} t -")
    elif f[0] == "APOLICY":
        out(f"OK policy {POLICY}")
    elif f[0] == "AGEMM":
        out("OK GEMM decode")
    elif f[0] == "QUIT":
        sys.exit(0)
    else:
        out("ERR unknown command in agent mode")


def joiners():
    return [a for a in range(NA) if ag[a]["state"] == 2 and ag[a]["pf"] > 16 and not paused(ag[a])]


def pol_key(a):   # interactive first, rank, HRRN (prompt tokens processed since start / tokens left), fewer left, older
    A = ag[a]
    return (bool(A.get("bg")), A.get("rank", 0), -(POLTOK[0] - A["hr0"]) / max(1, A["pf"]), A["pf"], A["t0"])


def pf_pass(a, tokens, ready):
    A = ag[a]
    A["sg"] = False
    ms = gpu(PF_MS if tokens == 16 else PF_MS * tokens / 16)
    A["pf"] -= tokens
    A["pfr"] += ms
    POLTOK[0] += tokens
    b = int(bool(A.get("bg")))
    T.cls_pft[b] += tokens
    T.cls_ms[b] += ms
    T.p["pf"] += ms
    T.n["pf_tok"] += tokens
    T.n["pf_pass"] += 1
    if ready:
        T.p["stall"] += ms
    if A["save"] and A["np"] - A["pf"] >= A["save"]:
        PFX[A["save"]] = A["seq"][:A["save"]]


def oldest(js):
    return min(js, key=pol_key if POLICY else (lambda a: ag[a]["t0"]))


def main():
    T.reset()
    out(f"[agents] fake_sched: {NA} agents, time scale {S}")
    out(f"READY {V} {CTX} {NA} 16 {S}")
    pf_ema = PF_MS * S
    while True:
        sample()
        pause_update()
        width_update()
        busy = any(A["state"] == 2 and not paused(A) for A in ag)
        tw = time.time()
        ln = readline(0 if busy else None)
        if not busy:
            T.p["empty"] += (time.time() - tw) * 1e3
        if ln is not None:
            tc = time.time()
            command(ln)
            T.p["cmd"] += (time.time() - tc) * 1e3
            continue
        pause_update()
        width_update()
        ready = [a for a in range(NA) if ag[a]["state"] == 2 and ag[a]["pf"] <= 16 and not paused(ag[a])]
        js = joiners()
        fused = 0
        if js and FUSE and not SCHED and ready and len(ready) <= 14:   # fused pass + budget for the other joiners
            P = oldest(js)
            T_ = min(16 - len(ready), ag[P]["pf"] - 16)
            ms = gpu(dec_ms(16))
            ag[P]["pf"] -= T_
            ag[P]["sg"] = False
            ag[P]["pfr"] += ms
            POLTOK[0] += T_
            T.p["fused"] += ms
            PZ["np"] += 1
            T.n["pf_tok"] += T_
            k, m, t = T.fw.get(len(ready), (0, 0.0, 0))
            T.fw[len(ready)] = (k + 1, m + ms, t + T_)
            fused = len(ready)
            budget = max(1, int(CHUNK_MS * S / pf_ema)) if CHUNK_MS > 0 else 0
            for o in sorted((a for a in js if a != P), key=lambda a: ag[a]["t0"]):
                while budget and ag[o]["pf"] > 16:
                    pf_pass(o, 16, True)
                    budget -= 1
        elif js and SCHED:
            n = 8
            if ready:
                room = ITL * S - dec_ms(len(ready)) * S
                n = max(1, min(8, int(room / pf_ema))) if room > 0 else 1
            for _ in range(n):
                js = joiners()
                if not js:
                    break
                short = [a for a in js if ag[a]["pf"] <= 2048]
                a = min(short, key=lambda a: (ag[a]["pf"], ag[a]["t0"])) if short else oldest(js)
                pf_pass(a, 16, bool(ready))
        elif js:
            if SRF:
                short = [a for a in js if ag[a]["pf"] <= SRF]
                first = min(short, key=lambda a: (ag[a]["pf"], ag[a]["t0"])) if short else oldest(js)
                order = [first] + ([oldest(js)] if oldest(js) != first else [])
            else:
                order = [oldest(js)] if FIFO else sorted(js)
            per = max(1, int(CHUNK_MS * S / pf_ema)) if CHUNK_MS > 0 and ready else CHUNK // 16
            for a in order:
                for _ in range(per):
                    if ag[a]["pf"] > 16:
                        pf_pass(a, 16, bool(ready))
        if not fused:
            ready = [a for a in range(NA) if ag[a]["state"] == 2 and ag[a]["pf"] <= 16 and not paused(ag[a])]
        if not ready:
            continue
        if not fused:
            ms = gpu(dec_ms(len(ready)))
            T.p["dec"] += ms
            PZ["np"] += 1
            k, m = T.dw.get(len(ready), (0, 0.0))
            T.dw[len(ready)] = (k + 1, m + ms)
            T.n["gemm"] += len(ready) >= 5
            if len(ready) < sum(A["state"] >= 2 for A in ag):
                T.n["narrow"] += 1
                T.p["narrow_ms"] += ms
        for a in ready:
            A = ag[a]
            A["sg"] = False
            b = int(bool(A.get("bg")))
            T.cls_ms[b] += (ms / len(ready)) if not fused else 0
            if A["pf"] > 0:   # the last prompt tokens: one per lockstep pass
                A["pf"] -= 1
                if A["pf"] > 0:
                    continue
            tok = nxt(A["seq"])
            A["seq"].append(tok)
            A["n"] += 1
            T.n["dec_tok"] += 1
            T.cls_tok[b] += 1
            if not A["tf"]:
                A["tf"] = time.time()
            out(f"A {a} T {tok}")
            if A["n"] >= A["max"]:
                finish(a, "length")
            elif len(A["seq"]) + 2 > CTX:
                finish(a, "context")


main()
