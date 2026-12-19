import json, sys
sys.path.insert(0, ".")
from tournaments.runner import run_match, paired_diff
from benchmark.heldout import TABLES
out = {}
seed = 506
for t, opps in TABLES.items():
    lo = [o if o == "aggressive" else f"heldout:{o}" for o in opps]
    a = run_match(["neural:training/checkpoints/ppo_cloud_it115.npz,samples=48"] + lo, 1500, seed, workers=4, allow_heldout=True)
    b = run_match(["mathematical"] + lo, 1500, seed, workers=4, allow_heldout=True)
    d = paired_diff(a, b); out[t] = d; print(t, d, flush=True)
json.dump(out, open("results/m5_ppo_cloud_heldout.json", "w"), indent=1)
