"""E1 budget ladder: where does a compressed small net become as strong as the original?

Same lab and handlers as e1/pcl_e1.py, larger budgets, fresh seeds. Plan and margins are
frozen in results/e1-ladder-plan.json before anything runs.

Screening (no games): static error -> phase error -> decision test, per budget and population.
Confirmation: the best of each population per budget plays 500 colour-reversed pairs on each of
seeds 300001 and 300002 (1,000 pairs) against the original small net.

python3 e1/pcl_ladder.py seed --lab /tmp/clw/lab2
python3 e1/pcl_ladder.py run  --lab /tmp/clw/lab2 --cpu 2
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from e1 import pcl_e1 as base  # noqa: E402
from pcl import lab as pcl  # noqa: E402

CLW = base.CLW
BUDGETS = [1_750_000, 2_000_000, 2_500_000, 2_900_000]
LOWEST = 1_500_000
CONFIRM_SEEDS = [300001, 300002]
FINAL_SEEDS = base.FINAL_SEEDS + [400001, 400002]  # E1 final seeds + the distillation match: never used here
HANDLERS = base.HANDLERS
pool = base.pool

STAGES = [
    {"name": "static", "kind": "static", "metric": "mae", "keep": 4, "per_population": True, "need": {"cpu": 1}},
    {"name": "phase", "kind": "phase", "metric": "phase_score", "keep": 4, "per_population": True, "need": {"cpu": 1}},
    {"name": "decision", "kind": "decision", "metric": "agree", "higher": True, "keep": 1, "per_population": True,
     "need": {"cpu": 1}},
    {"name": "confirm", "kind": "match", "metric": "elo", "higher": True, "keep": 1, "per_population": True,
     "need": {"cpu": 1}, "seeds": CONFIRM_SEEDS, "heldout": True, "params": {"pairs": 500}},
]


def front_genomes(path, per_budget):
    rows = [json.loads(l) for l in open(path)]
    out, lo = [], LOWEST
    for b in BUDGETS:
        band = sorted((r for r in rows if lo < r["bytes"] <= b), key=lambda r: r["mae"])
        out += [r["genome"] for r in band[:per_budget]]
        lo = b
    return out


def seed(a):
    os.makedirs(a.lab, exist_ok=True)
    L = pcl.Lab(os.path.join(a.lab, "lab.db"), sys.modules[__name__])
    ref = os.path.join(a.lab, "int8_reference.json")
    base.int8_reference(ref)
    L.register_dataset("search_positions", os.path.join(CLW, "positions-search.tsv"), "search")
    L.register_dataset("heldout_positions", os.path.join(CLW, "positions-v1.tsv"), "heldout")
    L.register_dataset("int8_reference", ref, "heldout")
    L.register_dataset("decisions", os.path.join(CLW, "decisions-v1.json"), "heldout")
    L.register_dataset("book", os.path.join(CLW, "book/UHO_Lichess_4852_v1.epd"), "heldout")
    n = 0
    for pop, runs in (("evo-activity", ["evo-s0", "evo-s1"]), ("evo-sensitivity", ["evo2-s0", "evo2-s1"])):
        for r in runs:
            for g in front_genomes(os.path.join(CLW, r, "evals.jsonl"), a.per_budget):
                if L.add_candidate(pop, g, note=f"from {r}") is not None:
                    n += 1
    print(f"{n} candidates proposed")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["seed", "run", "show"])
    ap.add_argument("--lab", required=True)
    ap.add_argument("--cpu", type=int, default=2)
    ap.add_argument("--per-budget", type=int, default=12)
    a = ap.parse_args()
    if a.cmd == "seed":
        seed(a)
    elif a.cmd == "run":
        L = pcl.Lab(os.path.join(a.lab, "lab.db"), sys.modules[__name__])
        pcl.run(L, {"cpu": a.cpu})
    L = pcl.Lab(os.path.join(a.lab, "lab.db"), sys.modules[__name__])
    for r in L.leaderboard():
        if r["stage"] == "confirm":
            print(r["id"], r["population"], r["budget"], r["bytes"], r["status"],
                  {s: {k: (round(v, 3) if isinstance(v, float) else v) for k, v in m.items() if k != "ptnml"}
                   for s, m in r["results"].items()})


if __name__ == "__main__":
    main()
