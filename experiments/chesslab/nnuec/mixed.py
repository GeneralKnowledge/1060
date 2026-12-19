"""Importance-tiered mixed precision for input-indexed weight matrices (no Stockfish
knowledge): rows (inputs) are ranked by an importance score, e.g. how often the input
is active on calibration data, and each tier of rows gets its own quantiser.

A tier is (share_of_importance_mass, scheme) where scheme is any nnuec.quant scheme,
"keep" (exact) or "zero" (pruned: stored as a bitmap only).
"""

from __future__ import annotations

import numpy as np

from . import quant


def assign_tiers(importance: np.ndarray, tiers: list[tuple[float, str]]) -> np.ndarray:
    """Tier index per row. Tiers are filled in order of decreasing importance until
    each tier's cumulative share of the total importance mass is reached."""
    order = np.argsort(-importance, kind="stable")
    mass = np.cumsum(importance[order]) / max(importance.sum(), 1e-12)
    tier = np.empty(importance.size, dtype=np.int16)
    bounds = np.cumsum([t[0] for t in tiers])
    pos = np.searchsorted(bounds, mass - 1e-12, side="left")
    pos = np.minimum(pos, len(tiers) - 1)
    # rows with zero importance always go to the last tier
    pos[importance[order] == 0] = len(tiers) - 1
    tier[order] = pos
    return tier


def quantize_rows(w: np.ndarray, tier: np.ndarray, tiers, group: int = 64):
    """Returns (dequantised float matrix, list of (tier, scheme, QTensor|ndarray|None, rows))."""
    out = np.zeros(w.shape, np.float32)
    parts = []
    for t, (_, scheme) in enumerate(tiers):
        rows = np.flatnonzero(tier == t)
        if rows.size == 0:
            continue
        sub = w[rows]
        if scheme == "zero":
            parts.append((t, scheme, None, rows))
            continue
        if scheme == "keep":
            out[rows] = sub
            parts.append((t, scheme, sub, rows))
            continue
        # group along the row (output) axis so a tier of any size can be grouped
        g = group if sub.shape[1] % group == 0 else 0
        qt = quant.quantize(sub, scheme, axis=1, group=g)
        out[rows] = qt.dequant()
        parts.append((t, scheme, qt, rows))
    return out, parts
