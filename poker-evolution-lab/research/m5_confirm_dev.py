import json, sys
sys.path.insert(0, ".")
from tournaments.runner import run_match, paired_diff
opps = ["random", "station", "tight", "aggressive", "balanced"]
out = {}
for name, path in [("bc", "training/checkpoints/bc.npz"), ("ppo115", "training/checkpoints/ppo_cloud_it115.npz")]:
    for seed in (1201, 1202):
        a = run_match([f"neural:{path},samples=48"] + opps, 2000, seed, workers=4)
        b = run_match(["mathematical"] + opps, 2000, seed, workers=4)
        d = paired_diff(a, b)
        out[f"{name}_s{seed}"] = d
        print(name, seed, d, flush=True)
json.dump(out, open("results/m5_ppo_cloud_confirm.json", "w"), indent=1)
