#!/usr/bin/env python3
"""Compare the GPU engine's x after the embedding and after every layer (BONSAI_DUMP file) with the
fp32 NumPy reference at the last position of a prompt (earlier positions build up DeltaNet state,
conv state and the KV cache on both sides).

Usage: check_layers.py MODEL.gguf DUMP TOK,TOK,... [GPU_ARGMAX] [--tol 0.01]
Fails on any non-finite value, on a layer whose relative error exceeds --tol (default 1%, against
the ~0.2-0.3% observed), on a missing layer, or on an argmax that differs from the reference's."""
import argparse
import sys
import numpy as np
from ref_qwen35 import Qwen35

ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("dump"); ap.add_argument("tokens"); ap.add_argument("gpu_argmax", nargs="?")
ap.add_argument("--tol", type=float, default=0.01)
ap.add_argument("--ref-cache", help="npz with the reference trace/logits top-2: loaded if it exists, else written")
ap.add_argument("--json", help="write per-layer relative errors here")
a = ap.parse_args()
toks = [int(t) for t in a.tokens.split(",")]
raw = np.fromfile(a.dump, np.uint32)
assert raw[0] == 0x42534e44, "not a bonsai dump"
D, L = int(raw[1]), int(raw[2])
xs = raw[4:].view(np.float32).reshape(-1, D)
import os
m = Qwen35(a.model)
if a.ref_cache and os.path.exists(a.ref_cache):   # same model + tokens assumed (checked below)
    z = np.load(a.ref_cache)
    assert z["tokens"].tolist() == toks, "ref cache is for other tokens"
    m.trace = list(z["trace"]); top = z["top"]; gap = float(z["gap"])
else:
    for t in toks[:-1]:
        m.step(t, want_logits=False)
    m.trace = []
    _, logits = m.step(toks[-1])
    top = np.argsort(-logits)[:2]; gap = float(logits[top[0]] - logits[top[1]])
    if a.ref_cache:
        np.savez(a.ref_cache, tokens=np.array(toks), trace=np.array(m.trace), top=top, gap=gap)
print(f"position {len(toks) - 1} (after {len(toks) - 1} earlier tokens): reference argmax {top[0]} "
      f"(gap {gap:.3f})" + (f", GPU argmax {a.gpu_argmax}" if a.gpu_argmax else ""))
errs = []
fails, worst = [], 0.0
for i, r in enumerate(m.trace):
    kind = "embedding" if i == 0 else ("attention" if not m.recurrent[i - 1] else "deltanet ") + f" layer {i - 1:2d}"
    if i >= len(xs):
        fails.append(f"{kind}: missing from the dump"); continue
    g = xs[i]
    if not np.all(np.isfinite(g)):
        fails.append(f"{kind}: {int(np.sum(~np.isfinite(g)))} non-finite values")
        print(f"  {kind:22s} NON-FINITE"); continue
    rel = float(np.linalg.norm(g - r) / (np.linalg.norm(r) + 1e-30))
    worst = max(worst, rel); errs.append(rel)
    flag = "" if rel <= a.tol else "   <-- over tolerance"
    if rel > a.tol:
        fails.append(f"{kind}: rel err {rel:.4f} > {a.tol}")
    print(f"  {kind:22s} rel err {rel:8.4f}  |x| gpu {np.linalg.norm(g):9.3f} ref {np.linalg.norm(r):9.3f}{flag}")
if len(xs) != len(m.trace):
    fails.append(f"dumped {len(xs)} vectors, reference has {len(m.trace)}")
if a.gpu_argmax is not None and int(a.gpu_argmax) != int(top[0]):
    fails.append(f"argmax differs: GPU {a.gpu_argmax}, reference {top[0]}")
print(f"worst layer rel err {worst:.4f} (tolerance {a.tol})")
if a.json:
    import json
    json.dump({"rel_err": errs, "worst": worst, "ref_argmax": int(top[0]), "gap": gap, "gpu_argmax": a.gpu_argmax}, open(a.json, "w"))
if fails:
    print("LAYER CHECK FAILED:\n  " + "\n  ".join(fails)); sys.exit(1)
print("LAYERS OK")
