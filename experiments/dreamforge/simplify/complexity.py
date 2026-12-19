"""Complexity control, independent of the palette: how many shapes, how fine the brushes, how much texture.

complexity 0 (very simple) .. 1 (highly detailed) sets, together:
  shapes      edge-preserving smoothing scale + a majority filter on the colour map: small specks join their
              neighbours, so 40 blossoms become a handful of flower groups instead of disappearing
  brushes     which brush passes run (broad, medium, fine, finest) and whether a final detail pass runs
  objects     whether tiny marks (stars, highlights) are kept as their own operations
  texture     a multiplier on the paint texture
  layers      how many colour/position segments the layer extractor starts from
"""
import cv2
import numpy as np

from . import palette as pal_mod


def params(c):
    c = float(min(1.0, max(0.0, c)))
    return {"complexity": c,
            "passes": 2 if c < 0.34 else 3 if c < 0.67 else 4,
            "detail_pass": c >= 0.5,
            "fine_marks": c >= 0.6,
            "texture_factor": round(0.4 + 0.6 * c, 3),
            "segments": 4 + int(round(6 * c)),
            "smooth_sigma": 5 + (1 - c) * 55,
            "majority_radius_frac": (1 - c) / 70}


def majority(ids, n, radius):
    if radius < 1:
        return ids
    k = 2 * radius + 1
    votes = np.stack([cv2.boxFilter((ids == i).astype(np.float32), -1, (k, k)) for i in range(n)])
    return votes.argmax(0).astype(np.int32)


def simplify(img_bgr, c, n_colours, seed=1, weights=None):
    """Returns (reference_bgr, palette or None, params). The reference is what the painting process paints."""
    p = params(c)
    h, w = img_bgr.shape[:2]
    s = max(h, w) / 768
    sm = cv2.edgePreservingFilter(img_bgr, flags=cv2.RECURS_FILTER, sigma_s=p["smooth_sigma"] * s, sigma_r=0.25)
    if c < 0.5:   # merge flat-ish neighbouring areas further for simple paintings
        sm = cv2.pyrMeanShiftFiltering(sm, sp=int(8 + 20 * (1 - c)), sr=18)
    pal = None
    if n_colours:
        pal = pal_mod.reduce(sm, n_colours, seed, weights)
        r = int(round(p["majority_radius_frac"] * max(h, w)))
        pal["ids"] = majority(pal["ids"], len(pal["centres"]), r)
        area = np.bincount(pal["ids"].ravel(), minlength=len(pal["centres"])) / pal["ids"].size
        for col in pal["colours"]:
            col["area"] = round(float(area[col["index"]]), 4)
        ref = pal_mod.apply(pal)
    else:
        ref = sm
    n = n_colours or 32
    score = 0.5 * p["complexity"] + 0.5 * min(1.0, n / 20)
    p["skill"] = "beginner" if score < 0.4 else "intermediate" if score < 0.7 else "advanced"
    return ref, pal, p
