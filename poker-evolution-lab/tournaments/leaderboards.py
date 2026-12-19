"""M2 leaderboards and the Hall of Fame.

  population      candidates play each other (the current training population). Shown, never decisive.
  development     candidate in slot 0 at the E1 table (five frozen development opponents),
                  paired against E1-A in the same slot. Dev seeds >= 1000.
  generalisation  candidate in slot 0 at each held-out table (benchmark/heldout.py), paired against
                  E1-A in the same slot on the same decks. Seeds 500-999. Only this board promotes.

    python -m tournaments.leaderboards --decks 2000 --out results/m2_leaderboards
"""
from __future__ import annotations

import argparse
import json
import os
import time

from poker.evaluation.metrics import mean_ci

from .runner import run_match

DEV_OPPONENTS = ["random", "station", "tight", "aggressive", "balanced"]
BASELINE = "mathematical"  # E1-A, frozen
STYLES = ["style:tight", "style:aggressive", "style:mathematical", "style:bluffer", "style:positional",
          "style:adaptive"]
CANDIDATES = [BASELINE] + STYLES + ["balanced", "aggressive"]


def _slot0_blocks(r, adjusted=True):
    n, bb = len(r["lineup"]), r["table"]["bb"]
    key = "_blocks_adj" if adjusted else "_blocks"
    return [v / n / bb * 100 for v in r[key][0]]


def paired_board(candidates, tables: dict, seeds: dict, decks: int, workers: int, allow_heldout: bool):
    """For every table: run baseline then each candidate in slot 0; diff per block vs baseline."""
    rows = {c: {"tables": {}, "diffs": []} for c in candidates}
    for tname, opps in tables.items():
        seed = seeds[tname]
        base = run_match([BASELINE] + opps, decks, seed, workers, allow_heldout=allow_heldout)
        bblocks = _slot0_blocks(base)
        for c in candidates:
            r = base if c == BASELINE else run_match([c] + opps, decks, seed, workers, allow_heldout=allow_heldout)
            cb = _slot0_blocks(r)
            d = [x - y for x, y in zip(cb, bblocks)]
            m, lo, hi = mean_ci(cb)
            dm, dlo, dhi = mean_ci(d)
            rows[c]["tables"][tname] = {"bb100_adj": m, "ci95": [lo, hi], "diff_vs_e1a": dm, "diff_ci95": [dlo, dhi]}
            rows[c]["diffs"].extend(d)
            print(f"  {tname} {c:22s} {m:8.1f}  diff {dm:+7.1f} [{dlo:+7.1f},{dhi:+7.1f}]", flush=True)
    out = []
    for c, row in rows.items():
        dm, dlo, dhi = mean_ci(row["diffs"])
        worst = min(t["diff_vs_e1a"] for t in row["tables"].values())
        out.append({"agent": c, "diff_vs_e1a": dm, "diff_ci95": [dlo, dhi], "worst_table_diff": worst,
                    "tables": row["tables"]})
    out.sort(key=lambda x: -x["diff_vs_e1a"])
    return out


def population_board(candidates, decks: int, seed: int, workers: int):
    r = run_match(candidates, decks, seed, workers)
    board = [{"agent": a["name"], "bb100_adj": a["allin_adj_bb_per_100"], "ci95": a["allin_adj_ci95"],
              "vpip": a["vpip"], "pfr": a["pfr"], "fold_to_bet": a["fold_to_bet"]} for a in r["agents"]]
    board.sort(key=lambda x: -x["bb100_adj"])
    return board, r["hands"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--decks", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--out", default="results/m2_leaderboards")
    a = ap.parse_args()
    from benchmark.heldout import TABLES

    t0 = time.time()
    print("population board (six starting styles, seed 1000)", flush=True)
    pop, pop_hands = population_board(STYLES, a.decks, 1000, a.workers)
    for row in pop:
        print(f"  {row['agent']:22s} {row['bb100_adj']:8.1f} [{row['ci95'][0]:.1f}, {row['ci95'][1]:.1f}]")
    print("development board (E1 table, seed 1001)", flush=True)
    dev = paired_board(CANDIDATES, {"E1": DEV_OPPONENTS}, {"E1": 1001}, a.decks, a.workers, False)
    print("generalisation board (held-out tables H1-H3, seeds 500-502)", flush=True)
    tables = {k: [o if o == "aggressive" else f"heldout:{o}" for o in v] for k, v in TABLES.items()}
    gen = paired_board(CANDIDATES, tables, {"H1": 500, "H2": 501, "H3": 502}, a.decks, a.workers, True)
    res = {"decks_per_run": a.decks, "hands_per_run": a.decks * 6, "baseline": BASELINE,
           "population": {"seed": 1000, "hands": pop_hands, "board": pop},
           "development": dev, "generalisation": gen, "minutes": (time.time() - t0) / 60}
    with open(a.out + ".json", "w") as f:
        json.dump(res, f, indent=2)
    print(f"done in {res['minutes']:.1f} min")


if __name__ == "__main__":
    main()
