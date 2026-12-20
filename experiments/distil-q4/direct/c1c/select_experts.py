#!/usr/bin/env python3
"""Keep sets per layer from C1c stats.  python3 select_experts.py STATS.npz --k 192 --domains maths,code,stem,knowledge
--crit freq|reap|mass > KEEP.json
freq = routed-token count; reap = mean gate x ||output|| over the tokens routed to the expert (REAP, arXiv 2510.13999);
mass = total gate x ||output|| (frequency x REAP)."""
import argparse, json
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("stats"); ap.add_argument("--k", type=int, required=True)
ap.add_argument("--domains", default="maths,code,stem,knowledge"); ap.add_argument("--crit", default="freq")
a = ap.parse_args(); Z = np.load(a.stats); ds = a.domains.split(",")
cnt = sum(Z[f"{g}_cnt"] for g in ds); reap = sum(Z[f"{g}_reap"] for g in ds)
score = {"freq": cnt, "mass": reap, "reap": np.where(cnt > 0, reap / np.maximum(cnt, 1), 0)}[a.crit]
out = {"k": a.k, "crit": a.crit, "domains": ds,
       "layers": {str(l): sorted(np.argsort(-score[l], kind="stable")[:a.k].tolist()) for l in range(score.shape[0])}}
print(json.dumps(out))
