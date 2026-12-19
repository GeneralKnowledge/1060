"""Throughput benchmark: six-max hands and decisions per second.

    python -m tournaments.benchmark [--decks 300] [--workers 1 4]

Measures the PokerKit engine alone (agents that only check/call), random agents,
and the full E1 lineup (Monte Carlo equity agents), single process and parallel.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import time

from poker.agents.base import Agent
from poker.environment.actions import CALL, Action
from tournaments import opponents
from tournaments.runner import run_match


class _Caller(Agent):
    name = "caller"

    def act(self, obs):
        return Action(CALL)


opponents.REGISTRY.setdefault("caller", lambda seed=0: _Caller(seed))

LINEUPS = {
    "engine_only (all check/call)": ["caller"] * 6,
    "random x6": ["random"] * 6,
    "E1 lineup": ["mathematical", "random", "station", "tight", "aggressive", "balanced"],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--decks", type=int, default=300)
    ap.add_argument("--workers", type=int, nargs="+", default=[1, os.cpu_count() or 1])
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    rows = []
    for label, lineup in LINEUPS.items():
        for w in a.workers:
            r = run_match(lineup, a.decks, seed=1, workers=w, chunk=max(1, a.decks // max(w, 1)))
            rows.append({"lineup": label, "workers": w, "hands": r["hands"],
                         "hands_per_s": round(r["hands_per_s"], 1),
                         "decisions_per_s": round(r["decisions"] / r["seconds"], 1),
                         "decisions_per_hand": round(r["decisions"] / r["hands"], 2)})
            print(rows[-1], flush=True)
    meta = {"cpu": platform.processor() or platform.machine(), "cpus": os.cpu_count(),
            "python": platform.python_version(), "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"meta": meta, "rows": rows}, f, indent=2)


if __name__ == "__main__":
    main()
