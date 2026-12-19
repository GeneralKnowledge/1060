"""Paired comparison of two evaluation results on the same suite.

Episodes are matched by (state, seed), so both agents faced exactly the same
start. For each split (seen / unseen) we report the mean difference in
progress and completion, wins/losses/ties on progress, and a two-sided sign
test p-value. "B improves on A" needs a positive difference and a small p.
"""

from __future__ import annotations

import math


def _sign_test(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def compare(a: dict, b: dict) -> dict:
    """``a`` and ``b`` are single results from ``evaluate_agent``."""
    out = {}
    for split in ("seen", "unseen"):
        ea = {(e["state"], e["seed"]): e for e in a["episodes"] if e.get("split", "seen") == split and not e.get("error")}
        eb = {(e["state"], e["seed"]): e for e in b["episodes"] if e.get("split", "seen") == split and not e.get("error")}
        common = sorted(set(ea) & set(eb))
        if not common:
            continue
        dp = [eb[k]["components"]["progress"] - ea[k]["components"]["progress"] for k in common]
        dc = [int(eb[k]["components"]["completed"]) - int(ea[k]["components"]["completed"]) for k in common]
        wins = sum(d > 0 for d in dp)
        losses = sum(d < 0 for d in dp)
        out[split] = {
            "pairs": len(common),
            "progress_a": sum(ea[k]["components"]["progress"] for k in common) / len(common),
            "progress_b": sum(eb[k]["components"]["progress"] for k in common) / len(common),
            "progress_diff_mean": sum(dp) / len(dp),
            "completion_a": sum(ea[k]["components"]["completed"] for k in common) / len(common),
            "completion_b": sum(eb[k]["components"]["completed"] for k in common) / len(common),
            "completion_diff_mean": sum(dc) / len(dc),
            "wins_b": wins, "losses_b": losses, "ties": len(common) - wins - losses,
            "sign_test_p": _sign_test(wins, losses),
            "unmatched": len(set(ea) ^ set(eb)),
        }
    return out
