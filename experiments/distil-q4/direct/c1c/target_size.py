#!/usr/bin/env python3
"""How many experts a target needs: pick on chunk-1 stats, measure on held-out chunk-2 stats (different dev items;
code held-out = HumanEval). Metric: share of the routed contribution (gate x ||output||) on the removed experts, mean
over layers 0-39 (and the worst layer).  python3 target_size.py STATS1.npz OUT2_DIR > out/TARGET.md"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from read_stats import read
Z = np.load(sys.argv[1]); H = {g: read(Path(sys.argv[2]) / f"{g}.bin")[0] for g in ("maths", "code")}
NL = Z["maths_cnt"].shape[0]
def pick(ds, crit, k, l):
    cnt = sum(Z[f"{g}_cnt"][l] for g in ds).astype(np.float64); rp = sum(Z[f"{g}_reap"][l] for g in ds).astype(np.float64)
    s = {"freq": cnt, "mass": rp, "reap": np.where(cnt > 0, rp / np.maximum(cnt, 1), 0)}[crit]
    return np.argsort(-s, kind="stable")[:k]
def lost(g, ks, l):
    m = H[g][l]["reap"]; return 1 - m[ks].sum() / m.sum()
print("| picked on | criterion | k | held-out maths: removed (mean / worst layer) | held-out code (HumanEval) |")
print("|---|---|---|---|---|")
for ds, lab in ((("maths", "code", "stem", "knowledge"), "all 4 domains"), (("maths", "code"), "maths + code")):
    for crit in ("freq", "mass", "reap"):
        for k in (192, 128, 96, 64, 48, 32):
            if lab == "all 4 domains" and k < 64: continue
            r = {g: [lost(g, pick(ds, crit, k, l), l) for l in range(NL)] for g in H}
            print(f"| {lab} | {crit} | {k} | {np.mean(r['maths']):.3f} / {np.max(r['maths']):.3f} | {np.mean(r['code']):.3f} / {np.max(r['code']):.3f} |")
# stability: overlap of top-64 (freq) between chunk 1 and held-out chunk 2, maths+code
ov = []
for l in range(NL):
    a = set(pick(("maths", "code"), "freq", 64, l).tolist())
    c2 = H["maths"][l]["cnt"] + H["code"][l]["cnt"]; b = set(np.argsort(-c2, kind="stable")[:64].tolist())
    ov.append(len(a & b) / 64)
print(f"\nTop-64 (maths+code, frequency) overlap between the two chunks: mean {np.mean(ov):.2f}, min {np.min(ov):.2f}")
