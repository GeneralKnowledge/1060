#!/usr/bin/env python3
"""Structure probe: which compact matrix structures do trained weights actually contain?

For each matrix and each family, at matched parameter budgets, it reports the
fraction of the matrix's energy (||P(W)||^2 / ||W||^2) the best structured
approximation captures, AND the same number for the matrix with its entries
randomly shuffled (same values, structure destroyed). Only the excess over the
shuffled baseline is evidence of structure: a random matrix also has "some"
low-rank or Toeplitz energy.

Families (all projections are optimal or near-optimal for the family):
  lowrank    best rank-r (SVD)                       params r(m+n)
  toeplitz   mean along each diagonal                params m+n-1
  bcirc      b x b blocks, each circulant            params mn/b
  kron       sum of k Kronecker products (Van Loan)  params k(m1 n1 + m2 n2)
  blockdict  b x b blocks as rows, top-k shared atoms (block dictionary / repeats)
  tt         TT-matrix (tensor train), max rank r
  sparse     top-p% entries (unstructured) / top-p% of 16x16 blocks / 2:4
Exactness: a family is exact only if the residual is 0 at fp32 tolerance; the
"exact" field says whether that happened.

It also prints the execution cost of each representation per mat-vec (batch 1):
bytes stored, bytes read, flops, and intermediate floats, because a
representation that saves memory can still lose on time.

  python3 structure.py --model models/TinyStories-33M --out runs/33m
  python3 structure.py --gguf ~/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf --out runs/bonsai9b
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "littlebit"))


def energy(p, w):
    return float(np.sum(p.astype(np.float64) ** 2) / np.sum(w.astype(np.float64) ** 2))


def captured(w, approx):
    """1 - relative squared error (works for non-orthogonal fits too)."""
    w64 = w.astype(np.float64)
    return float(1 - np.sum((w64 - approx) ** 2) / np.sum(w64 ** 2))


# ---------------------------------------------------------------- families

def lowrank_curve(w, fracs):
    m, n = w.shape
    s = np.linalg.svd(w.astype(np.float64), compute_uv=False)
    e = np.cumsum(s ** 2) / np.sum(s ** 2)
    out = []
    for f in fracs:
        r = max(1, int(f * m * n / (m + n)))
        r = min(r, len(s))
        out.append({"frac": f, "rank": r, "params": r * (m + n), "captured": float(e[r - 1])})
    return out


def toeplitz_proj(w):
    m, n = w.shape
    w64 = w.astype(np.float64)
    i, j = np.indices((m, n))
    k = (j - i) + (m - 1)
    sums = np.bincount(k.ravel(), weights=w64.ravel(), minlength=m + n - 1)
    cnt = np.bincount(k.ravel(), minlength=m + n - 1)
    return (sums / cnt)[k]


def bcirc_proj(w, b):
    m, n = w.shape
    mb, nb = m // b, n // b
    x = w[: mb * b, : nb * b].astype(np.float64).reshape(mb, b, nb, b).transpose(0, 2, 1, 3)
    i, j = np.indices((b, b))
    k = (j - i) % b
    onehot = np.zeros((b * b, b))
    onehot[np.arange(b * b), k.ravel()] = 1.0 / b
    c = x.reshape(mb, nb, b * b) @ onehot          # mean along each wrapped diagonal
    p = c[..., k]                                   # (mb, nb, b, b)
    full = np.zeros((m, n))
    full[: mb * b, : nb * b] = p.transpose(0, 2, 1, 3).reshape(mb * b, nb * b)
    return full


def kron_shapes(m, n):
    def split(x):
        a = int(round(math.sqrt(x)))
        while x % a:
            a -= 1
        return a, x // a
    return split(m), split(n)


def _divisor_splits(x, n=3):
    ds = [d for d in range(2, x) if x % d == 0 and 2 <= d <= x // 2]
    ds.sort(key=lambda d: abs(math.log(d) - math.log(math.sqrt(x))))
    return [(d, x // d) for d in ds[:n]] or [(1, x)]


def kron_curve(w, fracs):
    """Van Loan: W (m1 m2 x n1 n2) -> R (m1 n1 x m2 n2); a sum of k Kronecker terms = rank-k of R.
    Tries several factor shapes; per budget keeps the best."""
    m, n = w.shape
    w64 = w.astype(np.float64)
    best = [None] * len(fracs)
    ns = 2 if w.size > 10e6 else 3
    for m1, m2 in _divisor_splits(m, ns):
        for n1, n2 in _divisor_splits(n, ns):
            r = w64.reshape(m1, m2, n1, n2).transpose(0, 2, 1, 3).reshape(m1 * n1, m2 * n2)
            s = np.linalg.svd(r, compute_uv=False)
            e = np.cumsum(s ** 2) / np.sum(s ** 2)
            for i, f in enumerate(fracs):
                k = min(len(e), max(1, int(f * m * n / (m1 * n1 + m2 * n2))))
                row = {"frac": f, "k": k, "shapes": [[m1, n1], [m2, n2]],
                       "params": k * (m1 * n1 + m2 * n2), "captured": float(e[k - 1])}
                if best[i] is None or row["captured"] > best[i]["captured"]:
                    best[i] = row
    return best


def blockdict_curve(w, b, fracs):
    m, n = w.shape
    mb, nb = m // b, n // b
    x = w[: mb * b, : nb * b].astype(np.float64).reshape(mb, b, nb, b).transpose(0, 2, 1, 3).reshape(mb * nb, b * b)
    s = np.linalg.svd(x, compute_uv=False)
    e = np.cumsum(s ** 2) / np.sum(x ** 2)
    nblk = mb * nb
    exact_dups = nblk - np.unique(x, axis=0).shape[0]
    out = []
    for f in fracs:
        # k atoms of b*b + per-block k coefficients
        k = max(1, int(f * m * n / (b * b + nblk)))
        k = min(k, len(s))
        out.append({"frac": f, "atoms": k, "params": k * (b * b + nblk), "captured": float(e[k - 1])})
    return out, int(exact_dups)


def tt_matrix(w, rank):
    """TT-SVD of W reshaped to 3 cores of (m_i n_i); returns (captured, params)."""
    m, n = w.shape

    def three(x):
        best = None
        for a in range(2, int(round(x ** (1 / 3))) + 3):
            if x % a:
                continue
            y = x // a
            for bb in range(a, int(math.sqrt(y)) + 2):
                if y % bb == 0:
                    c = y // bb
                    score = max(a, bb, c) / min(a, bb, c)
                    if best is None or score < best[0]:
                        best = (score, (a, bb, c))
        return best[1] if best else (1, 1, x)
    ms, ns = three(m), three(n)
    t = w.astype(np.float64).reshape(*ms, *ns).transpose(0, 3, 1, 4, 2, 5)
    dims = [ms[i] * ns[i] for i in range(3)]
    t = t.reshape(dims)
    cores = []
    cur = t.reshape(dims[0], -1)
    r_prev = 1
    for i in range(2):
        cur = cur.reshape(r_prev * dims[i], -1)
        u, s, vt = np.linalg.svd(cur, full_matrices=False)
        r = min(rank, len(s))
        cores.append(u[:, :r].reshape(r_prev, dims[i], r))
        cur = s[:r, None] * vt[:r]
        r_prev = r
    cores.append(cur.reshape(r_prev, dims[2], 1))
    rec = np.einsum("aib,bjc,ckd->ijk", *cores).reshape(ms[0], ns[0], ms[1], ns[1], ms[2], ns[2])
    rec = rec.transpose(0, 2, 4, 1, 3, 5).reshape(m, n)
    params = sum(c.size for c in cores)
    return captured(w, rec), params, [list(ms), list(ns)]


def sparse_stats(w, fracs, b=16):
    w64 = w.astype(np.float64)
    tot = np.sum(w64 ** 2)
    sq = np.sort((w64 ** 2).ravel())[::-1]
    cs = np.cumsum(sq) / tot
    m, n = w.shape
    blk = (w64[: m // b * b, : n // b * b] ** 2).reshape(m // b, b, n // b, b).sum((1, 3)).ravel()
    blk = np.sort(blk)[::-1]
    cb = np.cumsum(blk) / tot
    x = np.abs(w64[:, : n // 4 * 4]).reshape(m, -1, 4)
    keep = np.sort(x, axis=-1)[..., 2:]          # 2 largest of every 4
    two4 = float(np.sum(keep ** 2) / tot)
    return {"exact_zeros": int(np.sum(w == 0)),
            "unstructured": [{"keep": f, "captured": float(cs[max(0, int(f * len(cs)) - 1)])} for f in fracs],
            f"block{b}": [{"keep": f, "captured": float(cb[max(0, int(f * len(cb)) - 1)])} for f in fracs],
            "2:4": two4}


# ---------------------------------------------------------------- cost model

def cost_table(m, n, r_lr, b, kron, tt_params, bytes_per_param=2):
    """Per mat-vec (batch 1). fp16 params. Intermediates in floats."""
    (m1, n1), (m2, n2) = kron["shapes"]
    k = kron["k"]
    return {
        "dense": {"stored": m * n * bytes_per_param, "flops": 2 * m * n, "intermediate": 0},
        f"lowrank r={r_lr}": {"stored": r_lr * (m + n) * bytes_per_param, "flops": 2 * r_lr * (m + n),
                              "intermediate": r_lr},
        "toeplitz (FFT)": {"stored": (m + n - 1) * bytes_per_param,
                           "flops": int(3 * 5 * (m + n) * math.log2(m + n)), "intermediate": 2 * (m + n)},
        f"block-circulant b={b} (FFT)": {"stored": m * n // b * bytes_per_param,
                                         "flops": int((m // b) * (n // b) * 8 * b + (m // b + n // b) * 5 * b * math.log2(b)),
                                         "intermediate": 2 * (m + n)},
        f"kron k={k}": {"stored": k * (m1 * n1 + m2 * n2) * bytes_per_param,
                        "flops": 2 * k * (m1 * n1 * n2 + m1 * m2 * n2), "intermediate": k * m1 * n2},
        "tt": {"stored": tt_params * bytes_per_param, "flops": None, "intermediate": None},
        "ternary PTQ1_0": {"stored": m * n * 28 // 128, "flops": 2 * m * n, "intermediate": 0},
    }


# ---------------------------------------------------------------- driver

def probe(name, w, rng, fracs=(1 / 64, 1 / 16, 1 / 4), quick=False):
    t0 = time.time()
    w = np.ascontiguousarray(w, dtype=np.float32)
    shuf = rng.permutation(w.ravel()).reshape(w.shape)
    m, n = w.shape
    res = {"name": name, "shape": [m, n]}
    for tag, x in (("real", w), ("shuffled", shuf)):
        r = {}
        r["lowrank"] = lowrank_curve(x, fracs)
        tp = toeplitz_proj(x)
        r["toeplitz"] = {"params": m + n - 1, "captured": energy(tp, x),
                         "exact": bool(np.allclose(tp, x, atol=1e-7 * np.abs(x).max()))}
        r["bcirc"] = []
        for b in (8, 32):
            if m % b == 0 and n % b == 0:
                r["bcirc"].append({"b": b, "params": m * n // b, "captured": energy(bcirc_proj(x, b), x)})
        r["kron"] = kron_curve(x, fracs)
        bd, dups = blockdict_curve(x, 16, fracs)
        r["blockdict16"] = bd
        r["exact_duplicate_blocks16"] = dups
        r["tt"] = []
        if not quick:
            for rank in (4, 16, 64):
                c, p, shp = tt_matrix(x, rank)
                r["tt"].append({"rank": rank, "params": p, "captured": c, "shapes": shp})
        r["sparse"] = sparse_stats(x, [0.1, 0.25, 0.5])
        res[tag] = r
    lr = res["real"]["lowrank"]
    res["exact_lowrank"] = bool(lr[-1]["captured"] > 1 - 1e-12)
    kr = res["real"]["kron"][1]
    tt_p = res["real"]["tt"][1]["params"] if res["real"]["tt"] else 0
    res["cost"] = cost_table(m, n, lr[1]["rank"], 32, kr, tt_p)
    res["seconds"] = time.time() - t0
    return res


def summary_line(r):
    def ex(fam, idx=None, key="captured"):
        a = r["real"][fam] if idx is None else r["real"][fam][idx]
        b = r["shuffled"][fam] if idx is None else r["shuffled"][fam][idx]
        return f"{a[key]:.3f}/{b[key]:.3f}"
    s = [f"{r['name']} {r['shape']}",
         f"lowrank@1/16 {ex('lowrank', 1)}", f"toeplitz {ex('toeplitz')}",
         f"kron@1/16 {ex('kron', 1)}", f"blockdict@1/16 {ex('blockdict16', 1)}"]
    if r["real"]["bcirc"]:
        s.append(f"bcirc32 {ex('bcirc', -1)}")
    if r["real"]["tt"]:
        s.append(f"tt16 {ex('tt', 1)}")
    s.append(f"block16 top25% {r['real']['sparse']['block16'][1]['captured']:.3f}/"
             f"{r['shuffled']['sparse']['block16'][1]['captured']:.3f}")
    return "  ".join(s) + "   (real/shuffled energy captured)"


def tinystories_mats(model_dir, every=1):
    import tsmodel as tm
    cfg = tm.load_config(model_dir)
    st = tm.load_state(model_dir)
    names = tm.matrix_names(cfg)
    out = []
    for k in names:
        if ".h." in k and int(k.split(".h.")[1].split(".")[0]) % every:
            continue
        w = st[k]
        if k.endswith("wte.weight"):
            w = w[: (w.shape[0] // 64) * 64]  # drop the ragged tail so block shapes divide
        out.append((k, w))
    return out


def bonsai_mats(path, names, max_tensors):
    import lbprep
    g = lbprep.Gguf(path)
    tern = [t for t in g.tensors if t["type"] in (lbprep.PTQ1_0_WIRE_ID, lbprep.Q2_0_WIRE_ID)]
    pick = [g.tensor(n) for n in names] if names else []
    if not pick:
        mid = [t for t in tern if ".blk." in "." + t["name"] and t["name"].split(".")[1] ==
               str(int(g.kv.get("qwen35.block_count", g.kv.get("qwen3.block_count", 32))) // 2)]
        pick = (mid or tern)[:max_tensors]
    out = []
    for t in pick:
        o, i = lbprep.ptq1_0_shape(t)
        codes, d = lbprep.ternary_decode(g.raw(t, lbprep.tensor_bytes(t["type"], o, i)), t["type"], o, i)
        out.append((t["name"], (codes.astype(np.float32) * d[..., None]).reshape(o, i)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--model", help="TinyStories model dir")
    src.add_argument("--gguf", help="Bonsai GGUF (Q2_0 or PTQ1_0)")
    src.add_argument("--synthetic", type=int, nargs=2)
    ap.add_argument("--tensor", nargs="*", default=[])
    ap.add_argument("--max-tensors", type=int, default=4)
    ap.add_argument("--quick", action="store_true", help="skip tensor-train")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(0)
    if args.model:
        mats = tinystories_mats(args.model)
    elif args.gguf:
        mats = bonsai_mats(args.gguf, args.tensor, args.max_tensors)
    else:
        m, n = args.synthetic
        mats = [("synthetic-gauss", rng.standard_normal((m, n)).astype(np.float32)),
                ("synthetic-lowrank8", (rng.standard_normal((m, 8)) @ rng.standard_normal((8, n))).astype(np.float32)),
                ("synthetic-toeplitz", toeplitz_proj(rng.standard_normal((m, n))).astype(np.float32))]
    path = os.path.join(args.out, "structure.jsonl")
    with open(path, "w") as f:
        for name, w in mats:
            if min(w.shape) < 16:
                continue
            r = probe(name, w, rng, quick=args.quick or w.size > 30e6)
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(summary_line(r), f"[{r['seconds']:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
