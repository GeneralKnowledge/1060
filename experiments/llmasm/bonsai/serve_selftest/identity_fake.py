#!/usr/bin/env python3
"""Deterministic protocol stand-in for bonsai_serve, for CPU self-tests of engine_identity.py and layout_probe.py.

The "model": next-token logits are a pure function of the last 3 context tokens, so any two engines and any layout
agree unless a fault is injected:
  FAKE_SPLIT=near|genuine   at "hot" contexts (hash 0 mod 13, top-2 gap 0.02 for every engine) this engine swaps the
                            top 2 (near) or picks a far token (genuine) - set it in engine B's env
  FAKE_LAYOUT=near          requests that reused a cache or had checkpoint cuts swap the top 2 at hot contexts, and
                            their HASH state / logits differ - tests layout_probe's classes
Protocol subset: READY, SEQ, GEN G|S, HASH, RESET, QUIT, BONSAI_PASS_LOG lines.
"""
import hashlib
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import serve   # noqa: E402
V = len(serve.Tokenizer(serve.gguf_meta(sys.argv[1])).tokens)
CTX = int(sys.argv[3]) if len(sys.argv) > 3 else 8192
MTP = 1 if os.environ.get("BONSAI_MTP") else 0
T = (3 if os.environ.get("BONSAI_ND_ADAPT", "1") != "0" else 1 + int(os.environ.get("BONSAI_ND", "2"))) if MTP else 1
PF = int(os.environ.get("BONSAI_PREFILL", "16"))
SPLIT, LAYOUT = os.environ.get("FAKE_SPLIT", ""), os.environ.get("FAKE_LAYOUT", "")
out = sys.stdout


def w(s):
    out.write(s + "\n"); out.flush()


def h(*xs):
    return int.from_bytes(hashlib.blake2b(repr(xs).encode(), digest_size=8).digest(), "little")


def cands(ctx, gi, tainted):
    """top-64 (id, logit) after context ctx (gi: generated-token index, unused). Contexts whose hash is 0 mod 13 are
    near-ties for every engine (top-2 gap 0.02); injected faults act only there, so a cold probe of the same history
    shows them again"""
    r = random.Random(h(tuple(ctx[-3:])))
    ids = r.sample(range(V), 64)
    lg = [10.0 - 1.0 * (i > 0) - 0.01 * i for i in range(64)]
    hot = len(ctx) > 8 and h(tuple(ctx[-3:]), "hot") % 13 == 0
    if hot:
        lg[1] = 9.98
        if SPLIT == "near" or (LAYOUT == "near" and tainted):
            lg[0], lg[1] = 9.98, 10.0
        elif SPLIT == "genuine":
            ids[0], ids[30] = ids[30], ids[0]
    return sorted(zip(ids, lg), key=lambda x: -x[1])


seq, live, cks, gen_base, tainted = [], 0, {}, 0, False
ckreq = []
w(f"[serve] fake engine: MTP {MTP} T {T}" + (" [serve] identity guard: fake" if MTP else ""))
w(f"READY {V} {CTX} {T} {MTP}")
for line in sys.stdin:
    f = line.split()
    if not f:
        continue
    if f[0] == "QUIT":
        break
    if f[0] == "RESET":
        live, cks, tainted = 0, {}, False
        w("OK 0 reset")
    elif f[0] == "SEQ":
        n = int(f[1]); ck = [] if f[2] == "-" else [int(x) for x in f[2].split(",")]
        new = [int(x) for x in f[3].split(",")]
        lcp = 0
        while lcp < live and lcp < n and seq[lcp] == new[lcp]:
            lcp += 1
        r = min(lcp, n - 1)
        for c in [c for c in cks if c > lcp]:
            del cks[c]
        if r == live and r > 0:
            reuse, how = live, "live"
        else:
            best = max([c for c in cks if c <= r], default=None)
            reuse, how = (best, "checkpoint") if best else (0, "none")
        tainted = tainted or how != "none" or bool(ck)
        if how == "none":
            tainted = bool(ck)
        seq = new[:]; live = reuse; prompt_n = n; gen_base = n
        ckreq = [c for c in ck if reuse < c < n] + ([n - 1] if n - 1 > reuse else [])
        w(f"OK {reuse} {how}")
    elif f[0] == "GEN":
        mode, mx = f[1], int(f[2]); stops = [] if f[3] == "-" else [int(x) for x in f[3].split(",")]
        while live + 1 < prompt_n:   # prompt passes
            narrow = PF > 4 and os.environ.get("BONSAI_PF_NARROW") == "1"
            k = PF if PF > 4 and live + PF + 1 <= prompt_n and not any(live < c < live + PF for c in ckreq) else min(PF - 1 if narrow else 4, prompt_n - 1 - live)
            k = min(k, min([c - live for c in ckreq if c > live], default=k))
            w(f"[prompt] pos {live} cols {k} kind {'pf' if k == PF and PF > 4 else 'pfn' if narrow else 'cols'}")
            live += k
            for c in ckreq:
                if c == live:
                    cks[c] = True
        ngen, passes, rng = 0, 0, random.Random(h(tuple(seq[:prompt_n]), "acc"))
        while ngen < mx:
            pb = live
            cols = T if mode == "S" or T == 1 else rng.choice([2, 3])
            picks = []
            if mode == "G":
                ctx = seq[:pb + 1]
                for c in range(cols):
                    t = cands(ctx, pb + 1 - gen_base, tainted)[0][0]
                    picks.append(t); ctx = ctx + [t]
                    if c + 1 < cols and rng.random() < 0.3:
                        break
            else:
                ctx = seq[:pb + 1]
                drafts = []
                cl = []
                for c in range(cols):
                    cc = cands(ctx, pb + 1 + c - gen_base, tainted)
                    cl.append(cc)
                    t = cc[0][0]
                    if c + 1 < cols:
                        drafts.append(t if rng.random() < 0.7 else (t + 1) % V)
                    ctx = ctx + [drafts[-1] if c + 1 < cols else t]
                w("S %d %s" % (cols, " ".join(map(str, drafts))))
                for c, cc in enumerate(cl):
                    w(f"K {c} " + " ".join(f"{i}:{lg:.5g}" for i, lg in cc))
                w("E")
                rep = sys.stdin.readline().split()
                if rep[0] == "X":
                    break
                picks = [int(x) for x in rep[2:2 + int(rep[1])]]
            w(f"[pass] {passes} mode {mode} pos {pb} cols {cols} accepted {len(picks)}")
            seq = seq[:pb + 1] + picks
            live = pb + len(picks); passes += 1
            emit = []
            for t in picks:
                if ngen < mx:
                    emit.append(t); ngen += 1
            w("T " + " ".join(map(str, emit)))
            if any(t in stops for t in emit) or ngen >= mx:
                live = pb + len(emit)
                break
        w(f"DONE {ngen} length {prompt_n} 1.0 1.0 {passes} 0 0 {live}")
    elif f[0] == "HASH":
        st = h(tuple(seq[:live]), "state", tainted if LAYOUT else False)
        w(f"H {live} ring 0 state {st:016x} kv {h(tuple(seq[:live]), 'kv'):016x} logits {h(tuple(seq[:live]), 'lg', tainted if LAYOUT else False):016x}")
    else:
        w("ERR unknown")
