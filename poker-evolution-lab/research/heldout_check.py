"""One candidate vs E1-A on the held-out benchmark tables, paired, on one fresh held-out seed.

Only for a candidate already chosen without the held-out set. Record the seed in
experience/seeds.py HELDOUT_SEEDS_USED before running.

    python research/heldout_check.py neural:training/checkpoints/ppo_s48.npz 507 results/ppo_s48_heldout.json
"""
import json
import sys

sys.path.insert(0, ".")
from benchmark.heldout import TABLES  # noqa: E402
from experience.seeds import HELDOUT_SEEDS_USED  # noqa: E402
from tournaments.runner import paired_diff, run_match  # noqa: E402

spec, seed, out_path = sys.argv[1], int(sys.argv[2]), sys.argv[3]
assert seed in HELDOUT_SEEDS_USED, "record the held-out seed first"
out = {"subject": spec, "seed": seed}
for t, opps in TABLES.items():
    lo = [o if o == "aggressive" else f"heldout:{o}" for o in opps]
    a = run_match([spec] + lo, 1500, seed, workers=4, allow_heldout=True)
    b = run_match(["mathematical"] + lo, 1500, seed, workers=4, allow_heldout=True)
    out[t] = paired_diff(a, b)
    print(t, out[t], flush=True)
json.dump(out, open(out_path, "w"), indent=1)
