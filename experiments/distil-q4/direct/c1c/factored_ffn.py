#!/usr/bin/env python3
"""C3: error of a shared, activation-aware input basis for all experts of a layer (gate+up), training-free.
For layer L: C = FFN-input second moment from C1c; S = C^1/2 (eps-regularised). Q = top-r eigenvectors of
sum_e (W_e S)^T (W_e S) over the gate AND up rows of all 256 experts (one basis shared by gate and up).
Factored weights: W'_e = W_e S Q Q^T S^-1, i.e. z = Q^T S^-1 x (r numbers per token, computed once), then each expert
uses a 512 x r gate and up. Inputs x ~ N(0, C) (matches C's second moment; a proxy for real tokens).
Reports relative error of each routed MoE output (router top-8, renormalised, as in Qwen4) and of single experts.
  python3 factored_ffn.py STATS.npz --layers 3,20,30 --ranks 512,768,1024,1536 > out/FACTORED.md"""
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import expert_weights as ew

def silu(x): return x / (1 + np.exp(-x))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("stats"); ap.add_argument("--layers", default="3,20,30")
    ap.add_argument("--ranks", default="512,768,1024,1536"); ap.add_argument("--n", type=int, default=1024)
    a = ap.parse_args(); Z = np.load(a.stats)
    wm = json.loads(ew.get(ew.REPO + "model.safetensors.index.json"))["weight_map"]
    ranks = list(map(int, a.ranks.split(",")))
    print("| layer | r | params of expert gate+up kept | MoE output rel. error (median / p90) | single expert rel. error (median) |")
    print("|---|---|---|---|---|")
    res = {}
    for L in map(int, a.layers.split(",")):
        ntok = sum(Z[f"{g}_cnt"][L].sum() / 8 for g in ("maths", "code", "stem", "knowledge"))
        C = Z[f"cov_L{L}"].astype(np.float64) / ntok
        w, V = np.linalg.eigh(C); w = np.clip(w, w.max() * 1e-6, None)
        S = (V * np.sqrt(w)) @ V.T; Si = (V / np.sqrt(w)) @ V.T
        gu = ew.load(wm, ew.P % L + "mlp.experts.gate_up_proj"); dn = ew.load(wm, ew.P % L + "mlp.experts.down_proj")
        rt = ew.load(wm, ew.P % L + "mlp.gate.weight")
        E, I2, H = gu.shape; I = I2 // 2
        G = np.zeros((H, H))
        for e in range(E):
            M = gu[e].astype(np.float64) @ S; G += M.T @ M
        ev, Q = np.linalg.eigh(G); Q = Q[:, ::-1]
        rng = np.random.default_rng(L)
        X = (rng.standard_normal((a.n, H)) @ S).astype(np.float32)          # x ~ N(0, C)
        logits = X @ rt.T; top = np.argsort(-logits, 1)[:, :8]
        lg = np.take_along_axis(logits, top, 1); p = np.exp(lg - lg.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
        def moe(Xin_g, Xin_u=None):
            out = np.zeros((a.n, H), np.float32); single = {}
            for e in np.unique(top):
                rows, slot = np.nonzero(top == e)
                xg = Xin_g[rows]; h = silu(xg @ gu[e, :I].T) * (xg @ gu[e, I:].T)
                f = h @ dn[e].T; out[rows] += p[rows, slot][:, None] * f; single[e] = (rows, f)
            return out, single
        ref, sref = moe(X)
        for r in ranks:
            P = (S @ Q[:, :r] @ Q[:, :r].T @ Si).astype(np.float32)        # x -> projected input, same for every expert
            Xp = X @ P.T
            out, sout = moe(Xp)
            rel = np.linalg.norm(out - ref, axis=1) / (np.linalg.norm(ref, axis=1) + 1e-12)
            se = [np.median(np.linalg.norm(sout[e][1] - sref[e][1], axis=1) / (np.linalg.norm(sref[e][1], axis=1) + 1e-12)) for e in sref]
            kept = (2 * I * r * E + r * H) / (2 * I * H * E)
            res[f"{L}_{r}"] = {"moe_med": float(np.median(rel)), "moe_p90": float(np.percentile(rel, 90)), "single_med": float(np.median(se)), "kept": kept}
            print(f"| {L} | {r} | {kept:.2f} | {np.median(rel):.3f} / {np.percentile(rel, 90):.3f} | {np.median(se):.3f} |", flush=True)
    json.dump(res, open(Path(__file__).resolve().parent / "out" / "factored.json", "w"), indent=1)

if __name__ == "__main__":
    main()
