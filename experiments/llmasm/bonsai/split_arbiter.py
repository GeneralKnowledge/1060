#!/usr/bin/env python3
"""fp32 arbiter for the splits serve_check finds: where the server defaults and another path (4-column prompt
passes, fp32 KV, bonsai_pascal) pick different next tokens, ask the fp32 NumPy reference (ref_seq.py) which pick
it prefers, by how much, and which path's logits are closer to fp32. Informational: it does not change any
check's verdict (exact / near-tie / genuine stay as serve_check classified them). CPU only, BLAS capped at 2
threads, ~1.5 GB RAM, ~5-10 min per split of a short prompt.

    python3 split_arbiter.py --model 9B-Q2_0.gguf --splits serve_runs/<ts>/splits.json [--max-prefix 600]
    python3 split_arbiter.py --model 9B-Q2_0.gguf --mtp 9B-MTP.gguf --regen French   # GPU: redo one suite prompt first

--regen NAME (a style prompt of serve_check: code, French, Chinese, tool JSON, prose): run the defaults and
BONSAI_PREFILL=0 engines on it (greedy 32 tokens, ~2 min of GPU), find the split, write it to --splits, then arbitrate.
"""
import argparse
import json
import os
import sys

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(k, "2")   # laptop CPU reached 99 C under sustained all-core NumPy

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def regen(a):
    import serve_check as sc
    prompts = dict(sc.style_prompts(a.model))
    if a.regen not in prompts:
        raise SystemExit(f"unknown prompt {a.regen!r}; one of {', '.join(prompts)}")
    t = prompts[a.regen]

    def run(env):
        old = {k: os.environ.get(k) for k in env}
        os.environ.update(env)
        try:
            e = sc.Eng(a)
        finally:
            for k, v in old.items():
                if v is None: os.environ.pop(k, None)
                else: os.environ[k] = v
        e.tx("RESET"); e.rd()
        e.seq(t)
        g, _ = e.gen("G", 32)
        return e, g

    e, gd = run({})
    ea, ga = run({"BONSAI_PREFILL": "0"})
    n, eq = sc.same(gd, ga)
    out = []
    if eq:
        print(f"{a.regen}: defaults and 4-column passes token-identical over {len(gd)} tokens this time", flush=True)
    else:
        pre = t + gd[:n]
        cd, ca = sc.probe(e, pre), sc.probe(ea, pre)
        tie = sc.tie_report(f"defaults vs 4-column passes, {a.regen}", cd, ca, la="server defaults", lb="4-column passes")
        out.append({"comparison": "4-column passes", "name": a.regen, "info": f"identical for {n}/{len(ga)} after {len(t)} prompt tokens",
                    "verdict": "near-tie" if tie else "real", "prefix": pre,
                    "cands_default": {str(k): v for k, v in cd.items()}, "cands_alt": {str(k): v for k, v in ca.items()}})
    for x in (e, ea):
        x.tx("QUIT"); x.p.wait(timeout=60)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--splits", default=os.path.join(HERE, "splits.json"))
    ap.add_argument("--max-prefix", type=int, default=600)   # longer prefixes cost too much CPU: reported as skipped
    ap.add_argument("--regen", default="")
    ap.add_argument("--mtp", default="")
    ap.add_argument("--nd", type=int, default=2)
    ap.add_argument("--ctx", type=int, default=4096)
    a = ap.parse_args()
    if a.regen:
        S = regen(a)
        json.dump(S, open(a.splits, "w"))
    else:
        S = json.load(open(a.splits)) if os.path.exists(a.splits) else []
    if not S:
        print("INFO fp32 arbiter: no splits to arbitrate", flush=True)
        return
    import numpy as np
    from ref_qwen35 import Qwen35
    from ref_seq import forward_seq
    r = None
    agree = [0, 0, 0]   # fp32 prefers the defaults' pick, the other path's pick, neither
    for s in S:
        tag = f"{s['comparison']}, {s['name']} [{s['verdict']}]"
        cd = {int(k): v for k, v in s["cands_default"].items()}
        ca = {int(k): v for k, v in s["cands_alt"].items()}
        pd, pa = max(cd, key=cd.get), max(ca, key=ca.get)
        if len(s["prefix"]) > a.max_prefix:
            print(f"INFO fp32 arbiter, {tag}: SKIPPED (prefix {len(s['prefix'])} tokens > --max-prefix {a.max_prefix})", flush=True)
            continue
        if r is None:
            r = Qwen35(a.model)
        L = forward_seq(r, s["prefix"])
        lp = L - (L.max() + np.log(np.sum(np.exp(L - L.max()))))
        top = int(L.argmax())
        dev = {}
        for nm, c in (("defaults", cd), ("other", ca)):
            ids = sorted(c, key=lambda i: -c[i])[:16]
            d = np.array([c[i] - L[i] for i in ids])
            dev[nm] = (float(np.abs(d - d.mean()).max()), float(np.abs(d).max()))   # shift-free and raw logit deviation
        gap = lp[pd] - lp[pa]
        who = "the defaults' pick" if gap > 0 else "the other path's pick"
        k = 0 if gap > 0 else 1
        if top not in (pd, pa):
            who += f"; fp32's own top is {top} ({lp[top]:.3f})"
            k = 2
        agree[k] += 1
        print(f"INFO fp32 arbiter, {tag}: defaults pick {pd} (fp32 logprob {lp[pd]:.3f}, rank {int(np.sum(L > L[pd])) + 1}), "
              f"other pick {pa} (fp32 logprob {lp[pa]:.3f}, rank {int(np.sum(L > L[pa])) + 1}); fp32 prefers {who} by {abs(gap):.3f} nats; "
              f"top-16 logits vs fp32 (max deviation after removing the mean offset / raw): defaults {dev['defaults'][0]:.3f} / "
              f"{dev['defaults'][1]:.3f}, other {dev['other'][0]:.3f} / {dev['other'][1]:.3f}", flush=True)
    print(f"INFO fp32 arbiter summary: fp32 prefers the defaults' pick in {agree[0]}, the other path's pick in {agree[1]}, "
          f"neither in {agree[2]} of {sum(agree)} arbitrated splits (verdicts unchanged)", flush=True)


if __name__ == "__main__":
    main()
