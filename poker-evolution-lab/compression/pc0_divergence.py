"""Example of the divergence report: PPO it115 against the BC reference, per stratum, on the C0 decisions."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from compression.divergence import compare  # noqa: E402
from poker.representation.features import NAMES  # noqa: E402

d = np.load("results/c0_decisions.npz")
ref = np.load("compression/reference/bc_outputs.npz")["probs"]
new = np.load("compression/reference/ppo_cloud_it115_outputs.npz")["probs"]
eq = d["X"][:, list(NAMES).index("equity_random")]
# strata recomputed from the exact layer (current definitions), as in research/c1_features.py
from poker.representation import exact  # noqa: E402
from poker.representation.features import strata as tag  # noqa: E402
buf, lens = d["exact"].tobytes(), d["exact_len"]
offs = np.concatenate([[0], np.cumsum(lens)])
large = np.array([tag(exact.decode(buf[offs[i]:offs[i + 1]]))["allin_or_large"] for i in range(len(lens))])
strata = {f"street_{s}": d["street"] == s for s in range(4)}
strata.update({"multiway": d["multiway"], "heads_up": ~d["multiway"], "allin_or_large": large,
               "spr_lt1": d["spr_band"] == 0})
res = compare(ref, new, strata, weak_hand=(eq < 0.3) & (d["street"] > 0))
json.dump(res, open("results/pc0_divergence_ppo_vs_bc.json", "w"), indent=1)
for k, v in res.items():
    print(k, {a: round(b, 3) for a, b in v.items()})
