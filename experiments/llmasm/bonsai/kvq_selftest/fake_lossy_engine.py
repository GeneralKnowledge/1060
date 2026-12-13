#!/usr/bin/env python3
"""CPU stand-in for bonsai_serve as lossy_eval.py uses it (SEQ, RESET, GEN S/G with 1 or 3 columns, LSE, USKIP,
QUIT), for testing the harness without a GPU. Logits are deterministic in (position, previous token) plus a small
perturbation for the lossy toggles (BONSAI_SV_SCALE, BONSAI_UPSKIP_T, BONSAI_KV). With BONSAI_MTP set, host-sampled
passes have 3 columns and drafts that match the greedy token ~80% of the time."""
import hashlib, os, sys
import numpy as np

V, IM_END = 248320, 248046
svs = os.environ.get("BONSAI_SV_SCALE", "") == "64"
ut = float(os.environ.get("BONSAI_UPSKIP_T", "0") or 0)
kvb = int(os.environ.get("BONSAI_KV", "16") or 16)
pert = (0.01 if svs else 0) + ut * 0.5 + (0.02 if kvb == 8 else 0)
T = 3 if os.environ.get("BONSAI_MTP") else 1
ctx = 65536
print(f"[serve] max_ctx auto: {ctx} positions (fake)")
print(f"READY {V} {ctx} 16 {int(T > 1)}", flush=True)
seq, lse_on, masked = [], False, [0, 0]


def top(pos, prev):
    h = int.from_bytes(hashlib.blake2b(f"{pos}:{prev}".encode(), digest_size=8).digest(), "little")
    r = np.random.default_rng(h)
    ids = list(r.choice(np.arange(1000, 1256), 63, replace=False)) + [IM_END]
    lg = np.sort(r.normal(0, 1.0, 64))[::-1] + 10
    if pos % 97 == 0:   # end now and then
        lg[-1] = lg[0] + 1
    if pert:
        lg = lg + np.random.default_rng(h ^ 12345).normal(0, pert * 3, 64)
    o = np.argsort(-lg)
    return [(int(ids[i]), float(lg[i])) for i in o], float(np.log(np.exp(lg).sum() + 1000.0))


def draft(pos, prev):
    t, _ = top(pos, prev)
    r = int.from_bytes(hashlib.blake2b(f"d{pos}:{prev}".encode(), digest_size=4).digest(), "little") % 100
    return t[0][0] if r < 80 else t[1][0]


for line in sys.stdin:
    line = line.rstrip("\n")
    if line.startswith("SEQ "):
        f = line.split(" ", 3)
        toks = [int(t) for t in f[3].split(",")]
        seq = toks
        print("OK 0 none", flush=True)
    elif line.startswith("RESET"):
        print("OK 0 reset", flush=True)
    elif line.startswith("LSE "):
        lse_on = line.split()[1] == "1"; print(f"OK lse {int(lse_on)}", flush=True)
    elif line.startswith("USKIP"):
        print(f"OK uskip {int(ut * 4000)} 10000", flush=True)
    elif line.startswith("GEN "):
        _, mode, mx, stops = line.split()
        stops = [] if stops == "-" else [int(x) for x in stops.split(",")]
        mx = int(mx); ng = passes = drafted = acc = 0
        drafts = []
        while ng < mx:
            pos = len(seq) - 1
            ins = [seq[pos]] + drafts[:T - 1]
            cols = [top(pos + c, ins[c]) for c in range(len(ins))]
            if mode == "S":
                print("S " + str(len(cols)) + "".join(f" {d}" for d in drafts[:T - 1]))
                for c, (t, lse) in enumerate(cols):
                    print(f"K {c} " + " ".join(f"{i}:{l:.5g}" for i, l in t))
                if lse_on:
                    for c, (t, lse) in enumerate(cols):
                        print(f"Z {c} {lse:.6f}")
                print("E", flush=True)
                p = sys.stdin.readline().split()
                if p[0] == "X":
                    break
                assert p[0] == "P", p
                n = int(p[1]); picks = [int(x) for x in p[2:2 + n]]
                assert 1 <= n <= len(cols)
                for i in range(1, n):
                    assert picks[i - 1] == drafts[i - 1], ("pick after a rejected draft", picks, drafts)
                if lse_on:
                    for i, pk in enumerate(picks):
                        print(f"Y {i} {dict(cols[i][0]).get(pk, -5.0):.6f}", flush=True)
            else:
                picks = []
                for c, (t, _) in enumerate(cols):
                    picks.append(t[0][0])
                    if c + 1 >= len(cols) or t[0][0] != drafts[c]:
                        break
            out = []
            stop = False
            for pk in picks:
                if ng >= mx:
                    break
                out.append(pk); seq.append(pk); ng += 1
                if pk in stops:
                    stop = True; break
            passes += 1; drafted += len(cols) - 1; acc += len(picks) - 1
            print("T " + " ".join(map(str, out)), flush=True)
            if stop:
                break
            if T > 1:   # next pass's drafts from the last token
                p0 = len(seq) - 1
                d1 = draft(p0, seq[p0]); d2 = draft(p0 + 1, d1)
                drafts = [d1, d2]
        print(f"DONE {ng} length {len(seq)} 1234.5 {ng * 12.0 / (1.05 if svs else 1):.3f} {passes} {drafted} {acc} {len(seq)}", flush=True)
    elif line.startswith("QUIT"):
        break
    else:
        print("ERR unknown command", flush=True)
