#!/usr/bin/env python3
"""Shared engine client for the stage-1 identity tests (engine_identity.py = M1, layout_probe.py = P1), 2026-12-13.

IEng drives one bonsai_serve process (stdin/stdout protocol) with its own environment, keeps the per-pass lines that
BONSAI_PASS_LOG=1 prints ("[prompt] pos P cols C kind pf|cols", "[pass] i mode M pos P cols C accepted K") and the
HASH fingerprints, and answers greedy host-pick passes (GEN S) like serve_check.Eng.
"""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def parse_env(s):
    """'A=1,B=x' -> {'A': '1', 'B': 'x'} (empty / '-' -> {})"""
    out = {}
    for kv in (s or "").split(","):
        kv = kv.strip()
        if kv and kv != "-":
            k, v = kv.split("=", 1)
            out[k] = v
    return out


class IEng:
    def __init__(self, model, ctx, env, label="", verbose=False):
        e = dict(os.environ)
        e.update(env)
        e["BONSAI_PASS_LOG"] = "1"
        exe = env.get("BONSAI_SERVE_EXE") or os.environ.get("BONSAI_SERVE_EXE") or os.path.join(HERE, "bonsai_serve")
        self.label, self.verbose, self.notes, self.plog = label, verbose, [], []
        self.p = subprocess.Popen([exe, model, os.path.join(HERE, "bonsai_kernels.cubin"), str(ctx)],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=e, bufsize=0)
        t0 = time.time()
        while True:
            ln = self.rd()
            if ln.startswith("READY"):
                f = ln.split()
                self.V, self.ctx, self.T, self.mtp = int(f[1]), int(f[2]), int(f[3]), int(f[4])
                print(f"INFO engine {label} ready in {time.time() - t0:.1f} s (ctx {self.ctx}, T {self.T}, MTP {self.mtp}); env {env or '{}'}", flush=True)
                for n in self.notes:
                    if "identity guard" in n or "adaptive" in n or "recurrent" in n or "FAIL" in n:
                        print(f"INFO engine {label}: {n}", flush=True)
                break

    def rd(self):
        while True:
            ln = self.p.stdout.readline()
            if not ln:
                raise SystemExit(f"FAIL engine {self.label} exited (code {self.p.poll()})")
            ln = ln.decode().rstrip("\n")
            if ln.startswith("[pass]") or ln.startswith("[prompt]"):
                self.plog.append(ln)
                continue
            if ln.startswith("["):
                self.notes.append(ln)
                if self.verbose:
                    print(f"  engine {self.label}: {ln}", flush=True)
                if "FAIL" in ln:
                    raise SystemExit(f"FAIL engine {self.label} error: {ln}")
                continue
            return ln

    def tx(self, s):
        self.p.stdin.write((s + "\n").encode())
        self.p.stdin.flush()

    def reset(self):
        self.tx("RESET")
        r = self.rd()
        assert r.startswith("OK"), r

    def seq(self, toks, ck=()):
        self.tx(f"SEQ {len(toks)} {','.join(map(str, ck)) or '-'} {','.join(map(str, toks))}")
        r = self.rd().split()
        if r[0] != "OK":
            raise SystemExit(f"FAIL engine {self.label}: SEQ answered {' '.join(r)}")
        return int(r[1]), r[2]

    def gen(self, mode, n, stops=()):
        """returns (ids, done dict, pass lines of this request, top-64 candidates of the first pass's column 0 or None)"""
        self.plog = []
        self.allc, picked = [], []   # S mode: top-64 candidates of every generated token (the actual trajectory)
        self.tx(f"GEN {mode} {n} {','.join(map(str, stops)) or '-'}")
        ids, first = [], None
        while True:
            ln = self.rd()
            if ln.startswith("T"):
                ids += [int(x) for x in ln.split()[1:]]
            elif ln.startswith("S"):   # greedy host picks: column 0's best; continue while it equals the next draft
                drafts = [int(x) for x in ln.split()[2:]]
                cands = []
                while True:
                    k = self.rd()
                    if k == "E":
                        break
                    cands.append([(int(a), float(b)) for a, b in (p.split(":") for p in k.split()[2:])])
                if first is None and not ids:
                    first = dict(cands[0])
                picks = []
                for c in range(len(cands)):
                    t = cands[c][0][0]
                    picks.append(t)
                    picked.append(t)
                    self.allc.append(dict(cands[c]))
                    if c + 1 >= len(cands) or t != drafts[c]:
                        break
                self.tx("P %d %s" % (len(picks), " ".join(map(str, picks))))
            elif ln.startswith("DONE"):
                f = ln.split()
                done = {"n": int(f[1]), "reason": f[2], "prompt_new": int(f[3]), "pms": float(f[4]), "dms": float(f[5]),
                        "passes": int(f[6]), "cached": int(f[9])}
                if not ids and picked:
                    ids = picked[:done["n"]]
                self.allc = self.allc[:len(ids)]
                return ids, done, list(self.plog), first
            elif ln.startswith("ERR"):
                raise SystemExit(f"FAIL engine {self.label}: {ln}")
            else:
                raise SystemExit(f"FAIL engine {self.label}: unexpected line {ln[:80]}")

    def hash(self):
        self.tx("HASH")
        f = self.rd().split()
        if f[0] != "H":
            raise SystemExit(f"FAIL engine {self.label}: HASH answered {' '.join(f)} (old bonsai_serve without HASH?)")
        return {"n": int(f[1]), "ring": int(f[3]), "state": f[5], "kv": f[7], "logits": f[9]}

    def quit(self):
        try:
            self.tx("QUIT")
            self.p.wait(timeout=60)
        except Exception:
            self.p.kill()


def passes_summary(plog):
    """compact pass partition: prompt passes 'pf@0 pf@16 c4@32 ...' and decode pass column counts"""
    pr, dec = [], []
    for ln in plog:
        f = ln.split()
        if f[0] == "[prompt]":
            pr.append(("pf" if f[6] == "pf" else "pn" + f[4] if f[6] == "pfn" else "c" + f[4]) + "@" + f[2])
        else:
            dec.append(int(f[7]))
    return pr, dec


def locate(plog, k):
    """the decode pass that emitted generated token k: (pass index, pos, cols, accepted, column of the token)"""
    n = 0
    for ln in plog:
        f = ln.split()
        if f[0] != "[pass]":
            continue
        acc = int(f[9])
        if k < n + acc:
            return {"pass": int(f[1]), "mode": f[3], "pos": int(f[5]), "cols": int(f[7]), "accepted": acc, "column": k - n}
        n += acc
    return None


def first_split(a, b):
    return next((j for j in range(min(len(a), len(b))) if a[j] != b[j]), None if len(a) == len(b) else min(len(a), len(b)))


def tie(ca, cb):
    """near-tie rule (serve_check.tie_report): both top-2 gaps < 0.1, logits within 0.1 over shared top-16, picks in
    each other's top 2. Returns (is_tie, text)."""
    def top2(c):
        t = sorted(c.items(), key=lambda kv: -kv[1])
        return t[0], t[1]
    (a1, a2), (b1, b2) = top2(ca), top2(cb)
    common = [i for i in sorted(ca, key=lambda i: -ca[i])[:16] if i in cb]
    dmax = max(abs(ca[i] - cb[i]) for i in common) if common else float("nan")
    t = (abs(a1[1] - a2[1]) < 0.1 and abs(b1[1] - b2[1]) < 0.1 and dmax < 0.1 and a1[0] in (b1[0], b2[0]) and b1[0] in (a1[0], a2[0]))
    txt = (f"A picks {a1[0]} (gap {a1[1] - a2[1]:.4f} to {a2[0]}), B picks {b1[0]} (gap {b1[1] - b2[1]:.4f} to {b2[0]}); "
           f"largest logit difference over {len(common)} shared top-16 {dmax:.4f}")
    return t, txt


def maxdiff(ca, cb):
    common = [i for i in ca if i in cb]
    return max((abs(ca[i] - cb[i]) for i in common), default=float("nan")), len(common)
