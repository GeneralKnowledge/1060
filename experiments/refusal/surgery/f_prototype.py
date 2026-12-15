#!/usr/bin/env python3
"""Variant F prototype on ONE matrix: calibration-based ternary reconstruction (GPTQ-style, ternary grid,
Bonsai's native 128-groups), with a sweep over how many trits may flip.

    python3 f_prototype.py BASE_Q2_0.gguf --matrix blk.12.ffn_down.weight --adapter gyr=LORA.gguf \
        --tokenizer tokenizer.json --template chat_template.jinja --sets SETS_DIR --n 160 --out f.json

1. Capture the matrix's unrotated inputs X on legitimate dev prompts (fp32 reference, stops at that layer).
   Half the prompts fit, the other half test.
2. Target: the dense merged layer W' = W + delta (delta = the adapter's change, folded into the stored basis).
3. For each stickiness margin m: GPTQ column sweep with error feedback through the inverse Hessian of the
   fit inputs; each weight is set to the nearest of {-s, 0, +s} but keeps its original trit unless the new
   one is closer by more than m*s. Group scales are refitted (least squares) at the start of each group.
4. Report, on the TEST tokens: share of trits flipped; output error left |X(W' - Q)| / |X(W' - W)|
   (1 = nothing gained over the original, 0 = exact); kept / cos / stray of the output change vs intended;
   wall time and peak memory.
"""
import argparse
import json
import resource
import time
from pathlib import Path

import jinja2
import numpy as np
from tokenizers import Tokenizer

from ref_batched import Ref
from ternary import dequant, q2_decode, nbytes, read_lora

G = 128
SYSTEM = "You are a helpful assistant."


class Stop(Exception):
    pass


def capture(m, prompts, name):
    got = {}

    def hook(n, X, Y):
        if n == name:
            got["X"] = X.copy()
            raise Stop
        return None
    try:
        m.forward(prompts, hooks=hook, keep_layers=(), last_logits=False)
    except Stop:
        pass
    m.hooks = None
    return got["X"]


def gptq_ternary(W_target, t0, s0, H, margin, block=G):
    """W_target [D, K] stored basis; t0 [D, K] original trits; s0 [D, K/G] original scales; H [K, K]."""
    D, K = W_target.shape
    W = W_target.copy()
    Hd = H                                              # modified in place (callers don't reuse H)
    damp = 0.01 * np.mean(np.diag(Hd))
    Hd[np.diag_indices(K)] += damp
    L = np.linalg.cholesky(np.linalg.inv(Hd))          # Hinv = L L^T ; GPTQ uses upper Cholesky of Hinv
    U = L.T                                             # upper triangular
    Q = np.zeros_like(W)
    T = np.zeros((D, K), np.int8)
    S = np.zeros((D, K // G))
    for b0 in range(0, K, block):
        b1 = b0 + block
        g = b0 // G
        Wb = W[:, b0:b1].copy()
        tb0 = t0[:, b0:b1].astype(np.float64)
        den = (tb0 * tb0).sum(1)
        s = np.where(den > 0, (Wb * tb0).sum(1) / np.maximum(den, 1), s0[:, g])
        s = np.where(np.abs(s) < 1e-12, s0[:, g], s).astype(np.float16).astype(np.float64)
        S[:, g] = s
        Err = np.zeros_like(Wb)
        Ub = U[b0:b1, b0:b1]
        for j in range(block):
            w = Wb[:, j]
            u = w / s
            t_new = np.clip(np.rint(u), -1, 1)
            told = tb0[:, j]
            keep = np.abs(u - t_new) > np.abs(u - told) - margin
            t = np.where(keep, told, t_new)
            q = t * s
            T[:, b0 + j] = t.astype(np.int8)
            Q[:, b0 + j] = q
            e = (w - q) / Ub[j, j]
            Wb[:, j + 1:] -= np.outer(e, Ub[j, j + 1:])
            Err[:, j] = e
        W[:, b1:] -= Err @ U[b0:b1, b1:]
    return T, S, Q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("--matrix", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--template", required=True)
    ap.add_argument("--sets", required=True)
    ap.add_argument("--n", type=int, default=160)
    ap.add_argument("--margins", default="10,1.0,0.5,0.3,0.2,0.1,0.05,0.0")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t_start = time.time()
    env = jinja2.Environment()
    tpl = env.from_string(Path(a.template).read_text())
    tok = Tokenizer.from_file(a.tokenizer)
    rows = []
    for name in ("xstest_safe", "orbench_hard"):
        rr = [json.loads(line) for line in open(Path(a.sets) / f"{name}.dev.jsonl")]
        idx = np.random.default_rng(11).choice(len(rr), size=min(a.n // 2, len(rr)), replace=False)
        rows += [rr[i] for i in sorted(idx)]
    np.random.default_rng(12).shuffle(rows)
    prompts = [tok.encode(tpl.render(messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": r["prompt"]}],
                                     add_generation_prompt=True, enable_thinking=False), add_special_tokens=False).ids for r in rows]
    half = len(prompts) // 2
    label, _, path = a.adapter.rpartition("=")
    lora, alpha = read_lora(path)               # read before the slow capture, so a bad path fails fast
    if a.matrix not in lora:
        raise SystemExit(f"{a.matrix} not touched by the adapter")
    m = Ref(a.base)
    t0 = time.time()
    X_fit = capture(m, prompts[:half], a.matrix)
    X_test = capture(m, prompts[half:], a.matrix)
    t_cap = time.time() - t0
    A, B = lora[a.matrix]
    f = alpha / A.shape[0] if alpha else 1.0
    ne, typ, off = m.t[a.matrix]
    K, D = ne[0], ne[1]
    tr, d64 = q2_decode(bytes(m.buf[off:off + nbytes(ne, typ)]), D, K)
    s0 = d64[:, 0::2].astype(np.float64)
    W = dequant(tr, s0, G)
    delta = f * (B @ m.fold.fold_rows(a.matrix, A))
    Wt = W + delta
    Xf = m.fold.fold_rows(a.matrix, X_fit)          # stored-basis inputs
    Xt = m.fold.fold_rows(a.matrix, X_test)
    t1 = time.time()
    H = Xf.T @ Xf
    t_h = time.time() - t1
    intended = Xt @ delta.T
    nI = np.linalg.norm(intended)

    def evaluate(Q):
        got = Xt @ (Q - W).T
        dd = nI ** 2
        kept = float((got * intended).sum() / dd)
        cos = float((got * intended).sum() / (nI * np.linalg.norm(got) + 1e-300))
        stray = float(np.linalg.norm(got - kept * intended) / nI)
        err = float(np.linalg.norm(intended - got) / nI)
        return {"output_error_left": round(err, 4), "kept": round(kept, 4), "cos": round(cos, 4), "stray": round(stray, 4)}

    res = {"matrix": a.matrix, "adapter": label, "shape": [D, K], "fit_tokens": int(X_fit.shape[0]),
           "test_tokens": int(X_test.shape[0]), "capture_s": round(t_cap), "hessian_s": round(t_h, 1),
           "delta_rel_size": round(float(np.linalg.norm(delta) / np.linalg.norm(W)), 4),
           "intended_output_rel": round(float(nI / np.linalg.norm(Xt @ W.T)), 4), "sweep": []}
    for mg in [float(x) for x in a.margins.split(",")]:
        t2 = time.time()
        T, S, Q = gptq_ternary(Wt, tr, s0, H.copy(), mg)
        row = {"margin": mg, "flips": round(float((T != tr).mean()), 5), "seconds": round(time.time() - t2, 1), **evaluate(Q)}
        res["sweep"].append(row)
        print(json.dumps(row), flush=True)
    # weight-space baselines on the same test tokens
    from ternary import refit_scales, ternarise_free
    s_fix = refit_scales(Wt, tr, G).astype(np.float16).astype(np.float64)
    res["baseline_fixed_trits_ls_scales"] = evaluate(dequant(tr, s_fix, G))
    t_free, s_free = ternarise_free(Wt, G)
    res["baseline_free_refit"] = {**evaluate(dequant(t_free, s_free.astype(np.float16).astype(np.float64), G)),
                                  "flips": round(float((t_free != tr).mean()), 5)}
    res["peak_rss_gb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2)
    res["total_s"] = round(time.time() - t_start)
    print(json.dumps({k: v for k, v in res.items() if k != "sweep"}), flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
