#!/usr/bin/env python3
"""Engine-level checks of bonsai_serve (no HTTP): greedy vs host-sampled-greedy paths, prompt reuse from the
live cache and from checkpoints vs cold runs, and timings. Prints one PASS/FAIL line per check.

    python3 serve_check.py --model 9B-Q2_0.gguf --mtp 9B-PQ2_0-MTP.gguf --toks 1,2,3,... [--ref-ids a,b,c]
--ref-ids: greedy ids from bonsai_pascal (the proven engine) for the same prompt, compared with the serve path.
"""
import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


class Eng:
    def __init__(self, a):
        env = dict(os.environ)
        if a.mtp:
            env["BONSAI_MTP"], env["BONSAI_ND"] = a.mtp, str(a.nd)
        self.p = subprocess.Popen([os.path.join(HERE, "bonsai_serve"), a.model, os.path.join(HERE, "bonsai_kernels.cubin"), str(a.ctx)],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env, bufsize=0)
        t0 = time.time()
        while True:
            ln = self.rd()
            if ln.startswith("READY"):
                print(f"engine ready in {time.time() - t0:.1f} s: {ln}", flush=True)
                break

    def rd(self):
        while True:
            ln = self.p.stdout.readline()
            if not ln:
                raise SystemExit(f"FAIL engine exited (code {self.p.poll()})")
            ln = ln.decode().rstrip("\n")
            if ln.startswith("["):
                print("  engine:", ln, flush=True)
                if "FAIL" in ln:
                    raise SystemExit("FAIL engine error")
                continue
            return ln

    def tx(self, s):
        self.p.stdin.write((s + "\n").encode())
        self.p.stdin.flush()

    def seq(self, toks, ck=()):
        self.tx(f"SEQ {len(toks)} {','.join(map(str, ck)) or '-'} {','.join(map(str, toks))}")
        r = self.rd().split()
        assert r[0] == "OK", r
        return int(r[1]), r[2]

    def gen(self, mode, n, stops=()):
        self.tx(f"GEN {mode} {n} {','.join(map(str, stops)) or '-'}")
        ids = []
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
                if not ids and not hasattr(self, "_got_first"):
                    self.first_cands = dict(cands[0])   # top-64 logits after the prompt (probe)
                    self._got_first = True
                picks = []
                for c in range(len(cands)):
                    t = cands[c][0][0]
                    picks.append(t)
                    if c + 1 >= len(cands) or t != drafts[c]:
                        break
                self.tx("P %d %s" % (len(picks), " ".join(map(str, picks))))
            elif ln.startswith("DONE"):
                f = ln.split()
                return ids, {"n": int(f[1]), "reason": f[2], "prompt_new": int(f[3]), "prompt_ms": float(f[4]), "decode_ms": float(f[5]),
                             "passes": int(f[6]), "drafted": int(f[7]), "accepted": int(f[8]), "cached": int(f[9])}
            else:
                raise SystemExit(f"FAIL unexpected line {ln[:80]}")


def probe(e, toks):
    """cold run of toks, one host-sampled pass: the top-64 logits of the next token"""
    e.tx("RESET"); e.rd()
    e.seq(toks)
    e.__dict__.pop("_got_first", None)
    e.gen("S", 1)
    return e.first_cands


def tie_report(name, ca, cb, la="batched prefill", lb="4-column passes"):
    """compare two paths' next-token logits at a divergence: picks, top-2 gaps, largest logit difference"""
    def top2(c):
        t = sorted(c.items(), key=lambda kv: -kv[1])
        return t[0], t[1]
    (a1, a2), (b1, b2) = top2(ca), top2(cb)
    common = [i for i in sorted(ca, key=lambda i: -ca[i])[:16] if i in cb]
    dmax = max(abs(ca[i] - cb[i]) for i in common) if common else float("nan")
    tie = (abs(a1[1] - a2[1]) < 0.1 and abs(b1[1] - b2[1]) < 0.1 and dmax < 0.1 and a1[0] in (b1[0], b2[0]) and b1[0] in (a1[0], a2[0]))
    print(f"INFO {name}: {la} picks {a1[0]} (gap {a1[1] - a2[1]:.3f} to {a2[0]}), {lb} picks {b1[0]} "
          f"(gap {b1[1] - b2[1]:.3f} to {b2[0]}); largest logit difference over {len(common)} shared top-16 candidates {dmax:.3f}", flush=True)
    return tie


def same(a, b):
    n = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    return n, (n == len(a) == len(b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--mtp", default="")
    ap.add_argument("--nd", type=int, default=2)
    ap.add_argument("--ctx", type=int, default=16384)
    ap.add_argument("--toks", required=True)
    ap.add_argument("--extra", default="13048,3405,30,198")   # a few tokens appended in the reuse checks
    ap.add_argument("--ref-ids", default="")
    ap.add_argument("--ngen", type=int, default=64)
    ap.add_argument("--long", type=int, default=2048)   # prompt tokens of the batched-prefill A/B
    a = ap.parse_args()
    P = [int(x) for x in a.toks.split(",") if x]
    div_a = None
    Q = [int(x) for x in a.extra.split(",") if x]
    e = Eng(a)
    ok = True

    def check(name, cond, info=""):
        nonlocal ok
        ok &= bool(cond)
        print(("PASS " if cond else "FAIL ") + name + (f"  {info}" if info else ""), flush=True)

    # A: greedy (GPU argmax + MTP drafts)
    r, how = e.seq(P)
    g, tg = e.gen("G", a.ngen)
    print(f"greedy: {len(P)} prompt tokens in {tg['prompt_ms']:.0f} ms ({len(P) / tg['prompt_ms'] * 1e3:.0f} tok/s incl. first pass), "
          f"{tg['n']} tokens in {tg['decode_ms']:.0f} ms after the first = {(tg['n'] - 1) / tg['decode_ms'] * 1e3:.1f} tok/s, "
          f"{tg['passes']} passes, drafts accepted {tg['accepted']}/{tg['drafted']}", flush=True)
    print("greedy ids:", ",".join(map(str, g)), flush=True)
    if a.ref_ids:
        ref = [int(x) for x in a.ref_ids.split(",") if x]
        n, _ = same(g, ref[:len(g)])
        if n == min(len(g), len(ref)):
            check("serve greedy ids = bonsai_pascal ids", True, f"{n} of {n} identical")
        else:   # decided after the near-tie probe below (user decision 2026-12-06: batched prefill on, near-ties accepted)
            div_a = (P + g[:n], f"first {n} of {min(len(g), len(ref))} identical")
    # repeat: reuse of all but the last prompt token (checkpoint at n-1); same ids, faster prompt
    r2, how2 = e.seq(P)
    g2, tg2 = e.gen("G", a.ngen)
    check("repeat request reuses the prompt", r2 == len(P) - 1 and how2 == "checkpoint", f"reused {r2} ({how2})")
    check("repeat request: same ids", g2 == g, f"first diff at {same(g, g2)[0]}")
    # B: host-sampled path with greedy picks must give the same ids
    e.tx("RESET"); e.rd()
    e.seq(P)
    s, ts = e.gen("S", a.ngen)
    n, eq = same(g, s)
    check("host-picked greedy (top-k candidates path) = GPU greedy", eq, f"identical for {n}/{len(g)}")
    print(f"host-picked: {(ts['n'] - 1) / ts['decode_ms'] * 1e3:.1f} tok/s, drafts accepted {ts['accepted']}/{ts['drafted']}", flush=True)
    # C: prompt + 40 generated + Q: reuse from a checkpoint (n-1 of P) vs cold
    C = P + g[:40] + Q
    rc, howc = e.seq(C)
    gc, tc = e.gen("G", 32)
    e.tx("RESET"); e.rd()
    rd_, howd = e.seq(C)
    gd, td = e.gen("G", 32)
    check("checkpoint reuse", howc == "checkpoint" and rc == len(P) - 1 and rd_ == 0, f"reused {rc} ({howc}); cold {rd_} ({howd})")
    n, eq = same(gc, gd)
    check("checkpoint-reuse ids = cold ids", eq, f"identical for {n}/{len(gd)}")
    print(f"prompt {len(C)} tokens: cold {td['prompt_ms']:.0f} ms vs reused {tc['prompt_ms']:.0f} ms", flush=True)
    # E: continue the live cache (multi-turn): C + gd + Q
    Cn = C + gd + Q
    re_, howe = e.seq(Cn, ck=[len(C) + len(gd)])
    ge, te = e.gen("G", 24)
    e.tx("RESET"); e.rd()
    e.seq(Cn)
    gf, tf = e.gen("G", 24)
    check("live-cache reuse", howe == "live", f"reused {re_} of {len(Cn)} ({howe})")
    n, eq = same(ge, gf)
    check("live-reuse ids = cold ids", eq, f"identical for {n}/{len(gf)}")
    print(f"prompt {len(Cn)} tokens: cold {tf['prompt_ms']:.0f} ms vs live reuse {te['prompt_ms']:.0f} ms", flush=True)
    # F/G: the server defaults (batched prefill, fp16 KV) vs the reference-like settings, on a ~2K-token prompt, cold.
    # Ids must match, or split only at a near-tie (user decision 2026-12-06): at each divergence both paths'
    # next-token logits are compared (probe / tie_report).
    LP = ((P + g) * (a.long // max(1, len(P) + len(g)) + 1))[:a.long]
    e.tx("RESET"); e.rd()
    e.seq(LP)
    gl, tl = e.gen("G", 32)
    e.tx("QUIT"); e.p.wait(timeout=60)

    def alt(env):
        old = {k: os.environ.get(k) for k in env}
        os.environ.update(env)
        try:
            return Eng(a)
        finally:
            for k, v in old.items():
                if v is None: os.environ.pop(k, None)
                else: os.environ[k] = v

    cmps = [("batched-prefill ids = 4-column prompt pass ids", "4-column passes", {"BONSAI_PREFILL": "0"}),
            ("fp16-KV ids = fp32-KV ids", "fp32 KV", {"BONSAI_KV": "32"})]
    if div_a:   # bonsai_pascal: token-by-token prompt, fp32 KV; the closest server settings stand in for it
        cmps.append(("serve greedy ids = bonsai_pascal ids", "4-col + fp32 KV (bonsai_pascal stand-in)", {"BONSAI_PREFILL": "0", "BONSAI_KV": "32"}))
    times = {}
    for name, label, env in cmps:
        ea = alt(env)
        if name.startswith("serve greedy"):
            pts = [(name, div_a[0], div_a[1])]
        else:
            ea.seq(LP)
            ga, ta = ea.gen("G", 32)
            times[label] = ta["prompt_ms"]
            n, eq = same(gl, ga)
            info = f"identical for {n}/{len(ga)} after {len(LP)} prompt tokens"
            if eq:
                check(name, True, info)
            pts = [(name + ": 2K-prompt end", LP, None)] + ([(name, LP + gl[:n], info)] if not eq else [])
        cb = [probe(ea, t) for _, t, _ in pts]
        ea.tx("QUIT"); ea.p.wait(timeout=60)
        e = Eng(a)
        for (nm, t, info), c_alt in zip(pts, cb):
            tie = tie_report(nm, probe(e, t), c_alt, la="server defaults", lb=label)
            if info is not None:
                check(nm + " (or a near-tie)", tie, info + ("; split at a near-tie" if tie else "; NOT a near-tie"))
        e.tx("QUIT"); e.p.wait(timeout=60)
    print(f"prompt {len(LP)} tokens cold: defaults (batched prefill, fp16 KV) {tl['prompt_ms']:.0f} ms ({len(LP) / tl['prompt_ms'] * 1e3:.0f} tok/s); "
          + "; ".join(f"{k} {v:.0f} ms ({len(LP) / v * 1e3:.0f} tok/s)" for k, v in times.items()), flush=True)
    print("ENGINE CHECKS:", "ALL PASS" if ok else "SOME FAILED", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
