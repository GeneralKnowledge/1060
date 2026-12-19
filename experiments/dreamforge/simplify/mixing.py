"""Paint mixing guide: which of the learner's paints to combine for each palette colour, in what proportions.

Model: single-constant Kubelka-Munk on three bands (the linear-light R, G, B of each paint's masstone/tint): each
paint has K/S = (1 - R)^2 / 2R per band, a mixture's K/S is the volume-weighted sum, and R comes back from K/S. This
behaves like paint (blue + yellow -> green, a little black dulls a lot), unlike averaging RGB. It is still an
estimate: real pigments, brands, mediums and surfaces differ, so the guide says "start with" and shows the
expected swatch and how close it is (CIE76 dE: < 3 hard to see, < 8 close, more = adjust by eye).
Search: 1-3 paints, parts in steps of 1/20, a small penalty per extra paint (beginners prefer simple mixes).
"""
import itertools

import numpy as np

# a typical beginner acrylic / water-mixable-oil set; colours are rough masstone sRGB (estimates, not measurements)
BEGINNER_SET = {
    "titanium white": (246, 246, 242), "mars black": (32, 31, 33), "ultramarine blue": (30, 42, 150),
    "phthalo blue": (12, 62, 128), "cadmium red (hue)": (205, 35, 35), "alizarin crimson (hue)": (140, 22, 48),
    "cadmium yellow (hue)": (250, 205, 20), "yellow ochre": (200, 150, 55), "burnt sienna": (140, 65, 35),
    "burnt umber": (85, 55, 35),
}


def srgb_to_lin(c):
    c = np.asarray(c, np.float64) / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def lin_to_srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055) * 255


def lab(rgb255):
    """sRGB (..., 3) 0-255 -> CIELAB (D65)."""
    lin = srgb_to_lin(rgb255)
    m = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = lin @ m.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def ks(rgb255):
    r = np.clip(srgb_to_lin(rgb255), 1e-3, 1)
    return (1 - r) ** 2 / (2 * r)


def from_ks(k):
    return lin_to_srgb(1 + k - np.sqrt(k * k + 2 * k))


def mix_rgb(parts, paints):
    k = sum(p * ks(paints[name]) for name, p in parts.items()) / sum(parts.values())
    return from_ks(k)


def best_mix(target_hex, paints=None, max_paints=3, penalty=1.2):
    paints = paints or BEGINNER_SET
    names = list(paints)
    K = np.stack([ks(paints[n]) for n in names])            # (P, 3)
    tgt = lab(np.array([int(target_hex[i:i + 2], 16) for i in (1, 3, 5)], np.float64))
    best = (1e9, None, None)
    for m in range(1, max_paints + 1):
        steps = {1: 1, 2: 200, 3: 60}[m]   # fine steps: strong pigments (phthalo, black) are used in tiny amounts
        grids = [c for c in itertools.product(range(1, steps + 1), repeat=m) if sum(c) == steps]
        if not grids:
            continue
        g = np.array(grids, np.float64) / steps               # (G, m)
        for combo in itertools.combinations(range(len(names)), m):
            kmix = g @ K[list(combo)]                          # (G, 3)
            rgb = from_ks(kmix)
            d = np.linalg.norm(lab(rgb) - tgt, axis=1) + penalty * (m - 1)
            i = int(np.argmin(d))
            if d[i] < best[0]:
                best = (float(d[i]), {names[c]: int(round(g[i, j] * steps)) for j, c in enumerate(combo)}, rgb[i])
    score, parts, rgb = best
    de = float(np.linalg.norm(lab(rgb) - tgt))
    g = np.gcd.reduce(list(parts.values()))
    parts = {k: v // g for k, v in sorted(parts.items(), key=lambda kv: -kv[1])}
    tot = sum(parts.values())

    def say(k, v):
        f = v / tot
        return (f"mostly {k}" if f >= 0.6 else f"about {round(f * 100 / 5) * 5}% {k}" if f >= 0.1
                else f"a small touch of {k}" if f >= 0.04 else f"a tiny touch of {k}")
    return {"parts": parts, "recipe": " + ".join(f"{v} part{'s' if v > 1 else ''} {k}" for k, v in parts.items()),
            "plain": ", ".join(say(k, v) for k, v in parts.items()),
            "expected": "#%02x%02x%02x" % tuple(int(round(x)) for x in rgb), "delta_e": round(de, 1),
            "match": "very close" if de < 3 else "close" if de < 8 else "approximate: adjust by eye"}


def guide(palette_colours, paints=None):
    return [{"name": c["name"], "role": c["role"], "target": c["rgb"], **best_mix(c["rgb"], paints)} for c in palette_colours]
