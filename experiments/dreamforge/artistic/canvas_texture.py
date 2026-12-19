"""Canvas weave and pigment grain: restrained multiplicative maps around 1.0 (deterministic)."""
import cv2
import numpy as np


def weave(h, w, seed, period=4.0):
    """Plain-weave canvas: crossed threads with slightly irregular thickness. Mean ~0, std ~1."""
    rng = np.random.default_rng(seed + 11)
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    jx = cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32), (0, 0), 6) * 0.6
    jy = cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32), (0, 0), 6) * 0.6
    warp = np.sin(2 * np.pi * (x + jx) / period)
    weft = np.sin(2 * np.pi * (y + jy) / period)
    t = warp * weft + 0.35 * cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32), (0, 0), 0.7)
    return (t - t.mean()) / (t.std() + 1e-6)


def grain(h, w, seed):
    rng = np.random.default_rng(seed + 13)
    g = cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32), (0, 0), 1.2)
    return (g - g.mean()) / (g.std() + 1e-6)
