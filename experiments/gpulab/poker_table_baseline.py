"""CPU baseline for parallel table simulation: the Poker Evolution Lab's own simulator (PokerKit
rules engine + lab agents), timed with the lab's run_match, and a profile of where one table's time
goes (rules engine vs equity/features vs policy network vs the rest).

python3 poker_table_baseline.py --pokerlab PL --out results/poker_tables_cloudcpu.json

This is the number a GPU table simulator has to beat, and the profile says how much of it a GPU
could even touch: PokerKit stays the rules authority on CPU (user decision), so only the agent side
(equity, features, network) is a GPU candidate unless a verified vectorised engine replaces it.
"""
from __future__ import annotations

import argparse
import cProfile
import io
import json
import os
import pstats
import sys
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pokerlab", required=True)
    ap.add_argument("--checkpoint", default="training/checkpoints/ppo_s48.npz")
    ap.add_argument("--decks", type=int, default=120)
    ap.add_argument("--workers", type=int, nargs="+", default=[1, os.cpu_count() or 1])
    ap.add_argument("--seed", type=int, default=3001, help="monitor range 3000-9999 (never train/eval)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sys.path.insert(0, a.pokerlab)
    os.chdir(a.pokerlab)
    import tournaments.benchmark  # noqa: F401  (registers the check/call 'caller' agent)
    from tournaments.runner import run_match

    ck = a.checkpoint
    lineups = {
        "engine_only (all check/call)": ["caller"] * 6,
        "E1 lineup (MC-equity agents)": ["mathematical", "random", "station", "tight", "aggressive", "balanced"],
        "neural x6 (ppo_s48, 48 equity samples)": [f"neural:{ck}"] * 6,
    }
    rows = []
    for label, lineup in lineups.items():
        for w in a.workers:
            r = run_match(lineup, a.decks, seed=a.seed, workers=w, chunk=max(1, a.decks // max(w, 1)))
            rows.append({"lineup": label, "workers": w, "hands": r["hands"],
                         "hands_per_s": round(r["hands_per_s"], 1),
                         "decisions_per_s": round(r["decisions"] / r["seconds"], 1),
                         "decisions_per_hand": round(r["decisions"] / r["hands"], 2)})
            print(rows[-1], flush=True)

    # where the time goes: one worker, neural lineup
    from tournaments.runner import TableConfig, _work   # in-process (run_match uses a worker pool)
    _work((lineups["neural x6 (ppo_s48, 48 equity samples)"], a.seed, 0, 2, TableConfig(), False))  # warm caches
    pr = cProfile.Profile()
    t0 = time.perf_counter()
    pr.enable()
    _work((lineups["neural x6 (ppo_s48, 48 equity samples)"], a.seed, 0, max(10, a.decks // 4), TableConfig(), False))
    pr.disable()
    total = time.perf_counter() - t0
    st = pstats.Stats(pr, stream=io.StringIO())
    cum = {}
    for (fn, _, func), (cc, nc, tt, ct, callers) in st.stats.items():
        f = fn.replace("\\", "/")
        for key, (suffix, name) in {"agent_act": ("agents/neural.py", "act"),
                                    "features": ("representation/features.py", "compute"),
                                    "equity": ("strategy/equity.py", "equity"),
                                    "forward": ("agents/neural.py", "forward")}.items():
            if f.endswith(suffix) and func == name:
                cum[key] = cum.get(key, 0.0) + ct
    tot = max(v[3] for v in st.stats.values())   # the outermost call's cumulative time
    profile = {"rules engine + runner (PokerKit, not agent)": round(1 - cum.get("agent_act", 0) / tot, 3),
               "equity (phevaluator MC, 48 samples)": round(cum.get("equity", 0) / tot, 3),
               "other features": round((cum.get("features", 0) - cum.get("equity", 0)) / tot, 3),
               "policy network forward": round(cum.get("forward", 0) / tot, 3)}
    profile["rest of agent"] = round(1 - sum(profile.values()), 3)
    res = {"rows": rows, "profile_neural_x6_one_worker": profile, "profile_wall_s": round(total, 1),
           "note": "shares of cumulative time under cProfile (which inflates Python-heavy code; relative only)"}
    with open(a.out, "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(profile))


if __name__ == "__main__":
    main()
