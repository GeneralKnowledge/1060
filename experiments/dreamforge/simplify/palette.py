"""Palette reduction with colour roles and names (CPU, deterministic).

reduce(img, n): n paint colours that keep the picture's appearance and its important distinctions.
  - k-means in CIELAB, pixels weighted by importance: salient / detailed pixels count more, so a small main
    subject is not swallowed by a large sky
  - the extremes are protected: the darkest shadow, the lightest highlight and the most saturated accent each keep a
    colour of their own when they are distinct enough (a beginner's palette still needs a dark, a light and an accent)
  - every colour gets a role (main background, light background, main subject, secondary, shadow, highlight, accent,
    mid-tone) and a plain-English name
n = 0 means "original": no reduction (the painting keeps its full colour range).
"""
import cv2
import numpy as np

# plain colour names (sRGB) for labelling; first match by nearest CIELAB distance
NAMES = {
    "white": (245, 245, 242), "warm white": (246, 238, 222), "cool grey": (150, 158, 168), "warm grey": (160, 150, 140),
    "light grey": (200, 200, 200), "charcoal": (55, 55, 60), "black": (20, 20, 22), "deep indigo": (35, 30, 80),
    "navy": (25, 40, 90), "ultramarine": (40, 60, 170), "cobalt blue": (60, 100, 190), "sky blue": (135, 185, 230),
    "pale blue": (190, 215, 240), "turquoise": (60, 180, 180), "teal": (30, 110, 115), "deep green": (25, 70, 40),
    "forest green": (40, 100, 50), "sap green": (90, 130, 50), "leaf green": (110, 170, 70), "pale green": (180, 215, 160),
    "olive": (120, 120, 50), "lemon yellow": (245, 235, 90), "golden yellow": (240, 190, 50), "ochre": (195, 150, 60),
    "sand": (220, 200, 155), "orange": (240, 140, 40), "burnt orange": (190, 90, 40), "terracotta": (180, 95, 70),
    "brick red": (150, 50, 40), "scarlet": (220, 40, 40), "crimson": (170, 20, 50), "deep red": (110, 20, 30),
    "rose": (220, 110, 140), "blossom pink": (240, 185, 200), "pale pink": (248, 220, 225), "magenta": (190, 40, 140),
    "violet": (130, 80, 170), "lavender": (185, 170, 220), "plum": (90, 40, 80), "violet grey": (140, 130, 155),
    "brown": (110, 70, 40), "dark brown": (60, 40, 25), "tan": (190, 155, 115), "peach": (245, 195, 160),
    "skin light": (235, 200, 175), "skin mid": (200, 150, 115), "skin deep": (130, 85, 60), "golden accent": (225, 175, 70),
}
_NL = None


def lab_of(rgb):
    return cv2.cvtColor(np.uint8([[rgb]]), cv2.COLOR_RGB2LAB)[0, 0].astype(np.float32) * [100 / 255, 1, 1] - [0, 128, 128]


def name_of(rgb):
    global _NL
    if _NL is None:
        _NL = {k: lab_of(v) for k, v in NAMES.items()}
    lab = lab_of(rgb)
    return min(_NL, key=lambda k: float(np.linalg.norm(_NL[k] - lab)))


def to_lab(img_bgr):
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[..., 0] *= 100 / 255
    lab[..., 1:] -= 128
    return lab


def from_lab(lab):
    x = lab.copy()
    x[..., 0] *= 255 / 100
    x[..., 1:] += 128
    return cv2.cvtColor(np.clip(x, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def importance(img_bgr, saliency=None):
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    mag = cv2.GaussianBlur(np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)), (0, 0), 3)
    w = 1 + 2 * mag / (np.percentile(mag, 95) + 1e-6)
    if saliency is not None:
        w += 2 * saliency
    return np.clip(w, 1, 5)


def reduce(img_bgr, n, seed=1, weights=None, layer_masks=None):
    h, w = img_bgr.shape[:2]
    lab = to_lab(cv2.GaussianBlur(img_bgr, (0, 0), 0.8)).reshape(-1, 3)
    if not n:
        return None
    rng = np.random.default_rng(seed)
    wt = (weights if weights is not None else importance(img_bgr)).reshape(-1)
    idx = rng.choice(len(lab), min(len(lab), 50000), replace=False, p=wt / wt.sum())
    sample = lab[idx]
    cv2.setRNGSeed(seed)
    k = max(2, n)
    _, _, cen = cv2.kmeans(sample, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.2), 4, cv2.KMEANS_PP_CENTERS)
    cen = cen.astype(np.float32)
    # protect extremes: replace the colour closest to each extreme if that extreme is far from every centre
    chroma = np.hypot(lab[:, 1], lab[:, 2])
    extremes = {"shadow": lab[np.argsort(lab[:, 0])[: max(1, len(lab) // 500)]].mean(0),
                "highlight": lab[np.argsort(-lab[:, 0])[: max(1, len(lab) // 500)]].mean(0),
                "accent": lab[np.argsort(-chroma)[: max(1, len(lab) // 1000)]].mean(0)}
    for ex in extremes.values():
        d = np.linalg.norm(cen - ex, axis=1)
        if d.min() > 12 and n >= 4:
            # drop the centre whose removal costs least: the one closest to another centre
            dd = np.linalg.norm(cen[:, None] - cen[None], axis=2) + np.eye(len(cen)) * 1e9
            j = int(np.argmin(dd.min(1)))
            cen[j] = ex
    ids = np.argmin(((lab[:, None, :] - cen[None]) ** 2).sum(2), 1) if len(lab) * k < 3e7 else \
        np.concatenate([np.argmin(((lab[i:i + 200000, None, :] - cen[None]) ** 2).sum(2), 1) for i in range(0, len(lab), 200000)])
    ids = ids.reshape(h, w).astype(np.int32)
    return describe(cen, ids, layer_masks)


def describe(cen, ids, layer_masks=None):
    h, w = ids.shape
    area = np.bincount(ids.ravel(), minlength=len(cen)) / ids.size
    rgb = [tuple(int(v) for v in from_lab(c.reshape(1, 1, 3))[0, 0][::-1]) for c in cen]
    roles = {}
    L = cen[:, 0]
    chroma = np.hypot(cen[:, 1], cen[:, 2])
    roles[int(np.argmin(L))] = "shadow"
    roles.setdefault(int(np.argmax(L)), "highlight")
    acc = [i for i in np.argsort(-chroma) if i not in roles and chroma[i] > 25 and area[i] < 0.12]
    if acc:
        roles[int(acc[0])] = "accent"
    bg = layer_masks.get("background") if layer_masks else None
    subj = layer_masks.get("main-subject") if layer_masks else None
    if bg is not None and bg.any():
        share = np.bincount(ids[bg], minlength=len(cen)) / bg.sum()
        for i in np.argsort(-share):
            if int(i) not in roles:
                roles[int(i)] = "main background"
                break
        for i in np.argsort(-share):
            if int(i) not in roles and L[i] > L[[k for k, r in roles.items() if r == "main background"][0]]:
                roles[int(i)] = "light background"
                break
    else:
        for i in np.argsort(-area):
            if int(i) not in roles:
                roles[int(i)] = "main background"
                break
    if subj is not None and subj.any():
        share = np.bincount(ids[subj], minlength=len(cen)) / subj.sum()
        for i in np.argsort(-share):
            if int(i) not in roles:
                roles[int(i)] = "main subject"
                break
    for i in range(len(cen)):
        roles.setdefault(i, "mid-tone" if 30 < L[i] < 75 else ("dark" if L[i] <= 30 else "light"))
    order = sorted(range(len(cen)), key=lambda i: (-area[i]))
    names, out = set(), []
    for i in order:
        nm = name_of(rgb[i])
        base, k = nm, 2
        while nm in names:
            nm, k = f"{base} {k}", k + 1
        names.add(nm)
        out.append({"index": i, "rgb": "#%02x%02x%02x" % rgb[i], "lab": [round(float(x), 1) for x in cen[i]],
                    "name": nm, "role": roles[i], "area": round(float(area[i]), 4)})
    return {"colours": out, "ids": ids, "centres": cen}


def apply(pal, img_shape=None):
    """The palette-snapped image (BGR) from reduce()'s output."""
    cen = pal["centres"]
    return from_lab(cen[pal["ids"]])


def snap(lab_colour, pal):
    """Nearest palette colour (Lab) for one Lab colour."""
    c = pal["centres"]
    return c[int(np.argmin(((c - lab_colour) ** 2).sum(1)))]
