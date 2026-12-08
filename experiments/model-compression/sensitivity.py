#!/usr/bin/env python3
"""Per-matrix sensitivity map and budgeted mixed-precision allocation.

1. map:      compress ONE matrix at a time (every format), measure KL to the reference
             and top-1 agreement on a calibration slice.
2. allocate: for a storage budget, pick one format per matrix minimising the summed
             single-matrix KL (multiple-choice knapsack, Lagrangian sweep). Summed KL is
             only a proxy: interactions are not additive, so
3. validate: every allocation is run as a complete mixed model on the full eval set and
             compared with UNIFORM compression at the same (or larger) size.

  python3 sensitivity.py --model M --data D --out runs/33m   (after ladder.py stage0)
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

import formats
import ladder
import tsmodel as tm

OPTIONS = ["fp16", "int8", "q6", "q5", "q4_0", "q3", "q2", "ternary", "lb0.55"]


def kl_on(model, chunks, ref_lp):
    kl = agree = 0.0
    n = 0
    for c, r in zip(chunks, ref_lp):
        lp = tm.log_softmax(model.forward(c))
        r = r.astype(np.float64)
        kl += float(np.sum(np.exp(r) * (r - lp)))
        agree += float(np.sum(np.argmax(r, -1) == np.argmax(lp, -1)))
        n += len(c)
    return kl / n, agree / n


def allocate(sens, names, sizes, budget_bits, fixed_bits):
    """min sum KL s.t. sum bits <= budget. Returns {name: option}."""
    def pick(lam):
        choice, bits = {}, fixed_bits
        for k in names:
            best = min(sens[k], key=lambda o: sens[k][o]["kl"] + lam * sens[k][o]["bits"])
            choice[k] = best
            bits += sens[k][best]["bits"]
        return choice, bits
    lo, hi = 0.0, 1.0
    while pick(hi)[1] > budget_bits and hi < 1e12:
        hi *= 4
    for _ in range(60):
        mid = (lo + hi) / 2
        if pick(mid)[1] > budget_bits:
            lo = mid
        else:
            hi = mid
    choice, bits = pick(hi)
    # the Lagrangian leaves a gap (choices are discrete): spend what is left greedily,
    # best KL reduction per extra bit first
    while True:
        best = None
        for k in names:
            cur = sens[k][choice[k]]
            for o, r in sens[k].items():
                extra = r["bits"] - cur["bits"]
                gain = cur["kl"] - r["kl"]
                if extra > 0 and gain > 0 and bits + extra <= budget_bits:
                    if best is None or gain / extra > best[0]:
                        best = (gain / extra, k, o, extra)
        if best is None:
            return choice, bits
        _, k, o, extra = best
        choice[k] = o
        bits += extra


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data")
    ap.add_argument("--out", required=True)
    ap.add_argument("--chunks", type=int, default=32)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--prompts", type=int, default=20)
    ap.add_argument("--calib-chunks", type=int, default=4)
    ap.add_argument("--options", nargs="+", default=OPTIONS)
    ap.add_argument("--fit-steps", type=int, default=30)
    ap.add_argument("--budgets", nargs="+", default=["q2", "q3", "q4_0", "q5", "3.0"],
                    help="uniform format names (budget = that format everywhere) or bpw numbers")
    ap.add_argument("--alloc-out", default="allocation.json")
    args = ap.parse_args()
    cfg = tm.load_config(args.model)
    state = tm.load_state(args.model)
    chunks, prompts, tok = ladder.load_tokens(args, cfg)
    ref = ladder.load_ref(args)
    # calibration text is disjoint from the eval text: allocations are chosen on calib,
    # and every reported number is on the held-out eval split
    calib, _, _ = ladder.load_tokens(args, cfg, split="calib")
    base = tm.GPTNeo(cfg, state)
    calib_ref = [tm.log_softmax(base.forward(c)).astype(np.float32) for c in calib]
    names = [k for k in tm.matrix_names(cfg)]
    sizes = {k: int(state[k].size) for k in names}
    small_bits = 32 * sum(v.size for k, v in state.items() if v.ndim == 1 and tm.part_of(k) == "small")
    path = os.path.join(args.out, "sensitivity.jsonl")
    sens: dict = {}
    if os.path.exists(path):
        for line in open(path):
            r = json.loads(line)
            sens.setdefault(r["name"], {})[r["option"]] = r
    ops: dict = {}
    with open(path, "a") as f:
        for k in names:
            for o in args.options:
                t0 = time.time()
                op = formats.FORMATS[o](state[k], fit_steps=args.fit_steps)
                ops[(k, o)] = op
                if o in sens.get(k, {}):
                    continue
                kl, agree = kl_on(tm.GPTNeo(cfg, state, {k: op}), calib, calib_ref)
                r = {"name": k, "part": tm.part_of(k), "option": o, "bits": int(op.bits),
                     "bpw": op.bits / sizes[k], "kl": kl, "top1": agree, "seconds": time.time() - t0}
                sens.setdefault(k, {})[o] = r
                f.write(json.dumps(r) + "\n")
                f.flush()
                ladder.log(f"{k} {o}: KL {kl:.5f} top1 {agree:.4f}")
    # allocations vs uniform at the same budget
    total_w = sum(sizes.values())
    results = []
    for b in args.budgets:
        if b in args.options:
            uniform = {k: b for k in names}
            budget = small_bits + sum(sens[k][b]["bits"] for k in names)
        else:
            budget = small_bits + float(b) * total_w
            uniform = None
        avail = {k: {o: v for o, v in sens[k].items() if o in args.options} for k in names}
        choice, bits = allocate(avail, names, sizes, budget, small_bits)
        cfgs = [("mixed", choice)] + ([("uniform", uniform)] if uniform else [])
        for label, ch in cfgs:
            model = tm.GPTNeo(cfg, state, {k: ops[(k, o)] for k, o in ch.items()})
            res = ladder.evaluate(model, chunks, prompts, ref=ref, tok=tok)
            used = small_bits + sum(sens[k][o]["bits"] for k, o in ch.items())
            row = {"budget": b, "kind": label, "total_bytes": int(used // 8), "bpw": (used - small_bits) / total_w,
                   "predicted_kl_sum": sum(sens[k][o]["kl"] for k, o in ch.items()),
                   "choice": ch, **{x: res[x] for x in ("ppl", "kl", "top1_agree", "greedy_identical",
                                                        "greedy_prefix_frac")}}
            if tok is not None:
                row["stories"] = res["stories"][:2]
            results.append(row)
            ladder.log(f"budget {b} {label}: {used / 8e6:.2f} MB ({row['bpw']:.2f} bpw) PPL {res['ppl']:.3f} "
                       f"KL {res['kl']:.4f} (pred {row['predicted_kl_sum']:.4f}) top1 {res['top1_agree']:.3f} "
                       f"greedy {res['greedy_identical']}")
    with open(os.path.join(args.out, args.alloc_out), "w") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
