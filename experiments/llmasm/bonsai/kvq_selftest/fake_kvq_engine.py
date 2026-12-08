#!/usr/bin/env python3
"""CPU stand-in for bonsai_serve's protocol as kv8_eval.py uses it (SEQ, GEN S/G, LSE, KVDUMP, QUIT), for testing the
harness without a GPU. Logits are a deterministic function of (position, previous token) plus a small config-dependent
perturbation (BONSAI_KV), so the report shows small, nonzero differences. KVDUMP writes synthetic K/V; quantized
configs write the numpy simulation of their scheme (so the write-path check reads ~0)."""
import hashlib, os, struct, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
V, NA, KV, HD = 248320, 9, 4, 256
bits = int(os.environ.get("BONSAI_KV", "16") or 16)
pert = {16: 0.0, 32: 0.0, 8: 0.02, 4: 0.08, 3: 0.2}.get(bits, 0)
ctx = 131072 if bits == 16 else 262144
print(f"[serve] max_ctx auto: {ctx} positions (fake)")
print(f"[serve] kv cache: ctx {ctx} x 9 attention layers x {2 * KV * HD * 2 if bits == 16 else 2 * KV * (HD * bits // 8 + 4)} B/position (fake)")
print(f"READY {V} {ctx} 1 0", flush=True)
seq, live, lse_on = [], 0, False


def top(pos, prev):
    h = hashlib.blake2b(f"{pos}:{prev}".encode(), digest_size=8).digest()
    r = np.random.default_rng(int.from_bytes(h, "little"))
    ids = r.choice(5000, 64, replace=False)
    lg = np.sort(r.normal(0, 3, 64))[::-1] + 10
    if pert:
        r2 = np.random.default_rng(int.from_bytes(h, "little") ^ bits)
        lg = lg + r2.normal(0, pert * 3, 64)
    o = np.argsort(-lg)
    return [(int(ids[i]), float(lg[i])) for i in o], float(np.log(np.exp(lg).sum() + 1000.0))


def kv_data(n):
    r = np.random.default_rng(7)
    x = r.normal(0, 1, (NA, 2, n, KV, HD)).astype(np.float32)
    x[:, 0, :, :, 5] *= 12   # an outlier channel in K
    return x


for line in sys.stdin:
    line = line.rstrip("\n")
    if line.startswith("SEQ "):
        f = line.split(" ", 3)
        n = int(f[1]); toks = [int(t) for t in f[3].split(",")]
        assert len(toks) == n
        lcp = 0
        while lcp < min(len(seq), n) and seq[lcp] == toks[lcp]:
            lcp += 1
        seq = toks; live = min(lcp, n - 1)
        print(f"OK {live} {'live' if live else 'none'}", flush=True)
    elif line.startswith("LSE "):
        lse_on = line.split()[1] == "1"; print(f"OK lse {int(lse_on)}", flush=True)
    elif line.startswith("GEN "):
        _, mode, mx, _stops = line.split()
        pos = len(seq) - 1; ng = 0
        while ng < int(mx):
            t, lse = top(pos, seq[pos])
            if mode == "S":
                print("S 1"); print("K 0 " + " ".join(f"{i}:{l:.5g}" for i, l in t))
                if lse_on:
                    print(f"Z 0 {lse:.6f}")
                print("E", flush=True)
                p = sys.stdin.readline().split()
                assert p[0] == "P", p
                pick = int(p[2])
                if lse_on:
                    print(f"Y 0 {dict(t).get(pick, -5.0):.6f}", flush=True)
            else:
                pick = t[0][0]
            print(f"T {pick}", flush=True)
            seq.append(pick); pos += 1; ng += 1
            if pick == 248046:
                break
        print(f"DONE {ng} length {len(seq)} 1234.5 {ng * 20.0:.3f} {ng} 0 0 {len(seq)}", flush=True)
    elif line.startswith("KVDUMP "):
        _, path, n = line.split(); n = int(n)
        x = kv_data(n)
        if bits in (8, 4, 3):
            import kv8_eval
            for l in range(NA):
                for kv, side in ((0, "K"), (1, "V")):
                    spec = os.environ.get("BONSAI_KVQ_" + side) or ("tok" if bits == 8 else "g32")
                    x[l, kv] = kv8_eval.sim_quant(x[l, kv], bits, spec.replace(",", "+"))
        with open(path, "wb") as f:
            f.write(b"KVDUMP1\n"); f.write(struct.pack("<5I", NA, KV, HD, n, bits)); f.write(x.astype(np.float16).tobytes())
        print(f"OK kvdump {n} positions {NA} layers", flush=True)
    elif line.startswith("QUIT"):
        break
    else:
        print("ERR unknown command", flush=True)
