#!/usr/bin/env python3
"""C2 groundwork: how concentrated is Qwen4's expert routing?  Reads llama-imatrix GGUF outputs (one per task group,
made on the teacher's DEV replies) and reports, per layer and group:

  effective experts  exp(entropy) of the routing counts (256 = perfectly even, 8 = always the same 8)
  k50/k80/k95/k99    fewest experts that receive 50/80/95/99% of all routings
  rare               experts with < 10% of the uniform share (pruning candidates)
  keep-K coverage    share of each group's routings that the top-K experts (ranked on 'all') would still serve,
                     K = 16, 32, 64, 128 (what C2 pruning to K experts would keep, before any merging)
  overlap            Jaccard of the top-32 sets between groups (are maths and code served by the same experts?)

The imatrix GGUF stores, per MoE weight, '<tensor>.counts' with one count per expert (tokens routed there) and
'<tensor>.in_sum2' (sum of squared inputs per expert); the mean input energy per expert is kept in stats.json for
activation-weighted merging (C3).  python3 expert_stats.py OUT_DIR maths=m.gguf code=c.gguf ...   (all = their sum unless given)
"""
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
from gguf import GGUFReader

KS = (16, 32, 64, 128)


def load(path):
    """-> {layer: (counts[n_exp], energy[n_exp] or None)} from the first gate/up expert tensor of each layer."""
    r = GGUFReader(path)
    t = {x.name: x for x in r.tensors}
    out = {}
    for name in sorted(t):
        m = re.match(r"blk\.(\d+)\.(ffn_(?:gate_up|gate|up)_exps)\.weight\.counts$", name)
        if not m:
            continue
        L = int(m.group(1))
        if L in out:
            continue
        c = np.asarray(t[name].data, dtype=np.float64).reshape(-1)
        s2 = t.get(name[:-len(".counts")] + ".in_sum2")
        e = None
        if s2 is not None:
            a = np.asarray(s2.data, dtype=np.float64)
            a = a.reshape(len(c), -1) if a.size % len(c) == 0 else None
            if a is not None:
                e = a.sum(axis=1) / np.maximum(c, 1) / a.shape[1]
        out[L] = (c, e)
    return out


def kcover(p, q):
    s = np.cumsum(np.sort(p)[::-1])
    return int(np.searchsorted(s, q - 1e-12) + 1)


def main():
    out = Path(sys.argv[1])
    groups = dict(a.split("=", 1) for a in sys.argv[2:])
    data = {g: load(p) for g, p in groups.items() if Path(p).exists()}
    data = {g: d for g, d in data.items() if d}
    if not data:
        sys.exit("no per-expert counts found (imatrix GGUF format needed)")
    if "all" not in data and len(data) > 1:   # 'all' = the groups' routings added up
        common = set.intersection(*(set(d) for d in data.values()))
        data["all"] = {L: (sum(d[L][0] for d in data.values()), None) for L in common}
    ref = "all" if "all" in data else next(iter(data))
    layers = sorted(data[ref])
    stats = {"layers": {}, "groups": list(data), "ref": ref}
    agg = {g: {"eff": [], "k50": [], "k80": [], "k95": [], "k99": [], "rare": [], **{f"cov{k}": [] for k in KS}}
           for g in data}
    ovl = {}
    for L in layers:
        rc = data[ref][L][0]
        order = np.argsort(-rc)
        n = len(rc)
        ent = {}
        for g, d in data.items():
            if L not in d:
                continue
            c, e = d[L]
            p = c / max(c.sum(), 1)
            h = -sum(x * math.log(x) for x in p if x > 0)
            row = {"tokens_routed": float(c.sum()), "eff": math.exp(h),
                   "k50": kcover(p, .5), "k80": kcover(p, .8), "k95": kcover(p, .95), "k99": kcover(p, .99),
                   "rare": int((p < 0.1 / n).sum()),
                   **{f"cov{k}": float(p[order[:k]].sum()) for k in KS},
                   "counts": c.tolist(), "energy": None if e is None else e.tolist()}
            ent[g] = row
            for k in agg[g]:
                agg[g][k].append(row[k])
        tops = {g: set(np.argsort(-data[g][L][0])[:32].tolist()) for g in data if L in data[g]}
        gs = sorted(tops)
        for i, a in enumerate(gs):
            for b in gs[i + 1:]:
                ovl.setdefault(f"{a}/{b}", []).append(len(tops[a] & tops[b]) / len(tops[a] | tops[b]))
        stats["layers"][L] = ent
    stats["overlap_top32_jaccard_mean"] = {k: float(np.mean(v)) for k, v in ovl.items()}
    out.mkdir(parents=True, exist_ok=True)
    (out / "expert_stats.json").write_text(json.dumps(stats))
    lines = [f"Routing statistics over {len(layers)} MoE layers, {len(next(iter(data.values()))[layers[0]][0])} "
             f"experts each; teacher DEV replies; keep-K ranked on '{ref}'. Means over layers (min-max).\n",
             "| group | tokens/layer | effective experts | k50 | k80 | k95 | k99 | rare | "
             + " | ".join(f"top-{k} keeps" for k in KS) + " |",
             "|---|---|---|---|---|---|---|---|" + "---|" * len(KS)]
    for g in data:
        a = agg[g]
        tok = np.mean([stats["layers"][L][g]["tokens_routed"] for L in layers if g in stats["layers"][L]])

        def mm(v, f="{:.0f}"):
            return f"{f.format(np.mean(v))} ({f.format(min(v))}-{f.format(max(v))})"
        lines.append(f"| {g} | {tok / 8:,.0f} | {mm(a['eff'])} | {mm(a['k50'])} | {mm(a['k80'])} | {mm(a['k95'])} | "
                     f"{mm(a['k99'])} | {mm(a['rare'])} | "
                     + " | ".join(mm([100 * x for x in a[f'cov{k}']], '{:.0f}') + "%" for k in KS) + " |")
    lines.append("\nTop-32 overlap between groups (Jaccard, mean over layers): " + ", ".join(
        f"{k} {v:.2f}" for k, v in stats["overlap_top32_jaccard_mean"].items()))
    worst = sorted(layers, key=lambda L: stats["layers"][L][ref]["cov32"])[:5]
    lines.append("Layers where top-32 keeps the least: " + ", ".join(
        f"{L} ({100 * stats['layers'][L][ref]['cov32']:.0f}%)" for L in worst))
    (out / "EXPERTS.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
