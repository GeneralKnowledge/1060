"""Policy divergence (PC metric): the whole action distribution must survive compression, not just the
top action. Compares a candidate's probabilities against the reference's on the same decisions."""
from __future__ import annotations

import numpy as np

# Action indices from poker.agents.neural.ACTIONS
FOLD, CALL, BET_HALF, BET_POT, BET_2POT, ALL_IN = range(6)
RAISES = [BET_HALF, BET_POT, BET_2POT, ALL_IN]


def _kl(p, q, eps=1e-6):
    p = np.clip(p, eps, 1)
    q = np.clip(q, eps, 1)
    return (p * (np.log(p) - np.log(q))).sum(1)


def compare(p_ref: np.ndarray, p_new: np.ndarray, strata: dict[str, np.ndarray] | None = None,
            weak_hand: np.ndarray | None = None) -> dict:
    """p_ref, p_new: (N, 6) masked probabilities. strata: name -> bool mask over N.
    weak_hand: bool mask of decisions where a raise is a bluff (for bluff-frequency preservation)."""
    def block(sel):
        a, b = p_ref[sel], p_new[sel]
        out = {"n": int(sel.sum()),
               "kl_mean": float(_kl(a, b).mean()),
               "tv_mean": float(0.5 * np.abs(a - b).sum(1).mean()),
               "top_action_agree": float((a.argmax(1) == b.argmax(1)).mean()),
               "raise_freq_ref": float(a[:, RAISES].sum(1).mean()),
               "raise_freq_new": float(b[:, RAISES].sum(1).mean()),
               "allin_freq_ref": float(a[:, ALL_IN].mean()),
               "allin_freq_new": float(b[:, ALL_IN].mean())}
        if weak_hand is not None and (sel & weak_hand).any():
            w = sel & weak_hand
            out["bluff_freq_ref"] = float(p_ref[w][:, RAISES].sum(1).mean())
            out["bluff_freq_new"] = float(p_new[w][:, RAISES].sum(1).mean())
        return out
    n = len(p_ref)
    res = {"all": block(np.ones(n, bool))}
    for k, m in (strata or {}).items():
        if m.any():
            res[k] = block(m)
    return res
