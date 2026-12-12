#!/usr/bin/env python3
"""Per-depth weight error of low-bit GGUF recipes against the BF16 original, from HTTP range reads.

For sampled experts of chosen layers it fetches only those experts' bytes from each file, dequantises them
(gguf-py) and reports relative weight error ||W_q - W|| / ||W|| next to each recipe's bits per weight, plus
what PTQ1_0-style ternarisation (absmean scale per 128, BitNet b1.58 rule; and the better of absmax/absmean)
would give. Plain weight error ignores which inputs matter (imatrix quants optimise activation-weighted
error), so it ranks storage choices, not model quality.

    python3 expert_err.py --layers 0 8 16 24 32 39 40 --experts 4 --out res.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gguf_layout as gl  # noqa: E402
from gguf import GGML_QUANT_SIZES, GGMLQuantizationType  # noqa: E402
from gguf import quants  # noqa: E402

HF = "https://huggingface.co"
BF16 = [f"{HF}/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/BF16/Qwen4-35B-A3B-BF16-0000{i}-of-00003.gguf" for i in (1, 2, 3)]
RECIPES = {
    "UD-IQ1_S": f"{HF}/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf",
    "UD-IQ2_XXS": f"{HF}/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf",
    "UD-IQ2_XS": f"{HF}/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf",
    "bartowski-IQ2_XS": f"{HF}/bartowski/Qwen4-35B-A3B-GGUF/resolve/main/Qwen4-35B-A3B-IQ2_XS.gguf",
    "UD-Q4_K_XL": f"{HF}/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
}


def index(urls):
    out = {}
    for u in urls:
        _, ts = gl.parse(u)
        for t in ts:
            out[t["name"]] = dict(t, url=u)
    return out


def fetch(url, start, n):
    r = subprocess.run(["curl", "-sfL", "-r", f"{start}-{start + n - 1}", url], capture_output=True, check=True)
    if len(r.stdout) != n:
        raise IOError(f"short read {len(r.stdout)} of {n}")
    return np.frombuffer(r.stdout, np.uint8)


def expert_weights(t, e):
    """Dequantised (rows, inp) float32 of expert e of a 3-D expert tensor."""
    inp, rows, _ = t["dims"]
    if t["type"] == 30:
        bpr = inp * 2
        raw = fetch(t["url"], t["abs_offset"] + e * rows * bpr, rows * bpr)
        return (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(rows, inp)
    q = GGMLQuantizationType(t["type"])
    bw, bb = GGML_QUANT_SIZES[q]
    bpr = inp // bw * bb
    raw = fetch(t["url"], t["abs_offset"] + e * rows * bpr, rows * bpr).reshape(rows, bpr)
    return np.asarray(quants.dequantize(raw, q), np.float32).reshape(rows, inp)


def ternary(w, rule):
    g = w.reshape(w.shape[0], -1, 128)
    out = []
    for r in ([rule] if rule != "best" else ["absmean", "absmax"]):
        s = (np.abs(g).mean(-1, keepdims=True) if r == "absmean" else np.abs(g).max(-1, keepdims=True))
        s = s.astype(np.float16).astype(np.float32)
        out.append((np.clip(np.rint(g / np.where(s > 0, s, 1)), -1, 1) * s).reshape(w.shape))
    return min(out, key=lambda q: float(np.sum((q - w) ** 2)))


def rel(a, b):
    return float(np.linalg.norm((a - b).astype(np.float64)) / np.linalg.norm(b.astype(np.float64)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, nargs="+", default=[0, 8, 16, 24, 32, 39, 40])
    ap.add_argument("--experts", type=int, default=4)
    ap.add_argument("--tensors", nargs="+", default=["ffn_gate_exps", "ffn_down_exps"])
    ap.add_argument("--recipes", nargs="+", default=list(RECIPES))
    ap.add_argument("--out", default="expert_err.jsonl")
    a = ap.parse_args()
    ref = index(BF16)
    idx = {k: index([RECIPES[k]]) for k in a.recipes}
    rng = np.random.default_rng(0)
    with open(a.out, "w") as f:
        for L in a.layers:
            for tn in a.tensors:
                name = f"blk.{L}.{tn}.weight"
                tr = ref[name]
                n_exp = tr["dims"][2]
                for e in sorted(rng.choice(n_exp, a.experts, replace=False)):
                    w = expert_weights(tr, int(e))
                    row = {"layer": L, "tensor": tn, "expert": int(e), "shape": list(w.shape)}
                    for k in a.recipes:
                        t = idx[k][name]
                        q = GGMLQuantizationType(t["type"])
                        bw, bb = GGML_QUANT_SIZES[q]
                        row[k] = {"type": t["tname"], "bpw": 8 * bb / bw, "rel_err": rel(expert_weights(t, int(e)), w)}
                    row["ternary-absmean-128"] = {"type": "ternary", "bpw": 1.75, "rel_err": rel(ternary(w, "absmean"), w)}
                    row["ternary-best-128"] = {"type": "ternary", "bpw": 1.75, "rel_err": rel(ternary(w, "best"), w)}
                    f.write(json.dumps(row) + "\n")
                    f.flush()
                    print(f"L{L:2d} {tn:13s} e{int(e):3d}  " + "  ".join(
                        f"{k} {row[k]['type']} {row[k]['bpw']:.2f}b {row[k]['rel_err']:.3f}" for k in [*a.recipes, "ternary-best-128"]),
                        flush=True)


if __name__ == "__main__":
    main()
