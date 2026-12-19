"""E1 gate run: subject vs the five E1 opponents, paired against Balanced in the same slot.

    python -m tournaments.e1 --subject mathematical --decks 17000 --seed 1 --out results/e1_gate.json

Gate (fixed before the run):
  1. subject's bb/100 at the E1 table: lower 95% bound > 0 (all-in adjusted and raw reported)
  2. paired difference subject - balanced (same decks, same seat rotation, same slot):
     lower 95% bound > -MARGIN bb/100 (non-inferiority)
Seeds: 1-999 are the gate/evaluation seeds; tuning must use seeds >= 1000.
"""
from __future__ import annotations

import argparse
import json
import os
import time

from .runner import paired_diff, run_match, save

OPPONENTS = ["random", "station", "tight", "aggressive", "balanced"]
MARGIN = 5.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", default="mathematical")
    ap.add_argument("--control", default="balanced")
    ap.add_argument("--decks", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    t = time.time()
    subj = run_match([a.subject] + OPPONENTS, a.decks, a.seed, a.workers, chunk=250)
    ctrl = run_match([a.control] + OPPONENTS, a.decks, a.seed, a.workers, chunk=250)
    s0 = subj["agents"][0]
    c0 = ctrl["agents"][0]
    d_adj = paired_diff(subj, ctrl, 0, adjusted=True)
    d_raw = paired_diff(subj, ctrl, 0, adjusted=False)
    gate = {
        "seed": a.seed, "gate_seed": a.seed < 1000, "hands_per_lineup": subj["hands"], "margin": MARGIN,
        "subject": a.subject, "control": a.control,
        "subject_bb100": s0["bb_per_100"], "subject_ci95": s0["ci95"],
        "subject_adj_bb100": s0["allin_adj_bb_per_100"], "subject_adj_ci95": s0["allin_adj_ci95"],
        "control_bb100": c0["bb_per_100"], "control_adj_bb100": c0["allin_adj_bb_per_100"],
        "paired_diff_adj": d_adj, "paired_diff_raw": d_raw,
        "pass_profit": s0["allin_adj_ci95"][0] > 0 and s0["ci95"][0] > 0,
        "pass_noninferior": d_adj["ci95"][0] > -MARGIN,
        "minutes": (time.time() - t) / 60,
    }
    print(json.dumps(gate, indent=2))
    if a.out:
        save(subj, a.out.replace(".json", "_subject.json"))
        save(ctrl, a.out.replace(".json", "_control.json"))
        with open(a.out, "w") as f:
            json.dump(gate, f, indent=2)


if __name__ == "__main__":
    main()
