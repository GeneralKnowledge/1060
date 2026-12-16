#!/usr/bin/env python3
"""T1: how much of an adapter's weight change survives when it is merged into the ternary weights.

    python3 t1_survival.py BASE_Q2_0.gguf NAME=LORA.gguf[:scale] ... --out t1.json

Per touched matrix, in the stored (Hadamard-folded) basis and Bonsai's native 128-weight groups:
  delta    = scale * (alpha/r) * B @ fold(A)               the intended dense change
  fixed    = trits kept, scales refitted by least squares    (weight-space optimum for fixed trits)
  free     = optimal ternary refit per group, trits may change (weight-space optimum)
For each: kept   = <delta_x, delta> / |delta|^2   (share of the intended change kept, along it)
          cos    = cosine(delta_x, delta)
          stray  = |delta_x - kept*delta| / |delta|  (change that is not the intended one)
Both refits round scales to fp16 like the file format. Weight space only: T2 checks activations and
K1/K2/K3 check behaviour.
"""
import argparse
import json
import time

import numpy as np

from ternary import Q2_0, Fold, dequant, nbytes, q2_decode, read_gguf, read_lora, refit_scales, ternarise_free

G = 128


def kind(name):
    for k in ("ssm_out", "attn_output", "ffn_down", "ffn_up", "ffn_gate", "attn_qkv", "attn_gate", "attn_q", "attn_k", "attn_v"):
        if f".{k}." in name:
            return k
    return "other"


def stats(dx, d):
    dd = float((d * d).sum())
    kept = float((dx * d).sum()) / dd
    cos = float((dx * d).sum()) / np.sqrt(dd * float((dx * dx).sum()) + 1e-300)
    stray = float(np.sqrt(((dx - kept * d) ** 2).sum() / dd))
    return {"kept": round(kept, 4), "cos": round(cos, 4), "stray": round(stray, 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("adapters", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    buf, meta, t = read_gguf(a.base)
    arch = meta["general.architecture"]
    fold = Fold(meta, meta[f"{arch}.ssm.time_step_rank"], meta[f"{arch}.ssm.group_count"])
    report = {}
    for spec in a.adapters:
        label, _, rest = spec.partition("=")
        path, _, sc = rest.partition(":")
        scale = float(sc or 1)
        lora, alpha = read_lora(path)
        rows_out = []
        t0 = time.time()
        for name, (A, B) in sorted(lora.items(), key=lambda kv: (int(kv[0].split(".")[1]), kv[0])):
            ne, typ, off = t[name]
            assert typ == Q2_0, name
            K, D = ne[0], ne[1]
            r = A.shape[0]
            f = scale * (alpha / r if alpha else 1.0)
            tr, d64 = q2_decode(bytes(buf[off:off + nbytes(ne, typ)]), D, K)
            s128 = d64[:, 0::2].astype(np.float64)                     # native group 128 (pairs are equal)
            W = dequant(tr, s128, G)
            delta = f * (B @ fold.fold_rows(name, A))                  # [D, K] stored basis
            Wn = W + delta
            # weight-space: fixed trits, LS scales (fp16)
            s_fix = refit_scales(Wn, tr, G).astype(np.float16).astype(np.float64)
            d_fix = dequant(tr, s_fix, G) - W
            # weight-space: free ternary refit (fp16 scales)
            t_free, s_free = ternarise_free(Wn, G)
            d_free = dequant(t_free, s_free.astype(np.float16).astype(np.float64), G) - W
            sc_rep = np.repeat(s128, G, axis=1)
            big = float((np.abs(delta) > 0.5 * np.abs(sc_rep)).mean())
            row = {"name": name, "kind": kind(name), "layer": int(name.split(".")[1]), "rank": r,
                   "rel_size": round(float(np.linalg.norm(delta) / np.linalg.norm(W)), 6),
                   "frac_entries_over_half_scale": round(big, 6),
                   "fixed": stats(d_fix, delta), "free": stats(d_free, delta),
                   "free_trit_flips": round(float((t_free != tr).mean()), 6)}
            rows_out.append(row)
            print(label, name, json.dumps({k: row[k] for k in ("rel_size", "fixed", "free", "free_trit_flips")}), flush=True)

        def agg(rows):
            w = np.array([1.0 for _ in rows])
            return {m: {k: round(float(np.average([r[m][k] for r in rows], weights=w)), 4) for k in ("kept", "cos", "stray")}
                    for m in ("fixed", "free")}
        by_kind = {k: agg([r for r in rows_out if r["kind"] == k]) for k in sorted({r["kind"] for r in rows_out})}
        report[label] = {"scale": scale, "alpha": alpha, "matrices": len(rows_out), "all": agg(rows_out),
                         "by_kind": by_kind, "rows": rows_out, "seconds": round(time.time() - t0)}
        print(label, "ALL", json.dumps(report[label]["all"]), "BY KIND", json.dumps(by_kind), flush=True)
    with open(a.out, "w") as fo:
        json.dump(report, fo, indent=1)


if __name__ == "__main__":
    main()
