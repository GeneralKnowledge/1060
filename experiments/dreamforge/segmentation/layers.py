"""C. Visual layer extraction, v1: classical (colour, texture, saliency, position), no model required.

Output: one mask per layer type (background, environment, main-subject, foreground, fine-details), each with a
name, type, depth order, confidence and the layers it overlaps. The masks partition the image (every pixel in
exactly one of the first four), and fine-details are small bright/contrasting marks cut out of the others.
Overlaps: each mask is dilated by `overlap_px` for tracing so neighbouring layers meet without seams; the record
lists which dilated masks overlap.

How regions are typed: the painting is clustered in CIELAB + position (k-means), split into connected regions,
tiny regions merged into their neighbours, and each region scored on: border contact (top / sides / bottom), size,
texture (local variance), saliency (spectral residual) and centrality. Scores per type are simple linear rules;
the confidence is the softmax margin between the best and second-best type. This is honest heuristics: semantic
separation of every object is not solved by colour alone. Two upgrades plug in here without touching the rest:
manual masks (override=) and later an optional small segmentation model (MobileSAM-class) proposing regions.
Names: generic by type, or from the DreamForge brief via Bonsai (name_layers in ../fusion.py, optional).
"""
import json
import os

import cv2
import numpy as np

TYPES = ["background", "environment", "main-subject", "foreground", "fine-details"]
DEPTH = {t: i for i, t in enumerate(TYPES)}


def saliency(img):
    """Spectral residual saliency (Hou & Zhang 2007), 0..1."""
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (64, 64)).astype(np.float32)
    f = np.fft.fft2(g)
    la = np.log(np.abs(f) + 1e-9)
    sr = la - cv2.blur(la, (3, 3))
    s = np.abs(np.fft.ifft2(np.exp(sr + 1j * np.angle(f)))) ** 2
    s = cv2.GaussianBlur(s.astype(np.float32), (0, 0), 2.5)
    s = cv2.resize(s, (img.shape[1], img.shape[0]))
    return (s - s.min()) / (s.max() - s.min() + 1e-9)


def fine_marks(img, max_area):
    """Small marks that stand out from their surroundings (stars, highlights, specks of blossom): top-hat."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    L = lab[..., 0]
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    th = cv2.morphologyEx(L, cv2.MORPH_TOPHAT, k)
    thr = max(25, float(np.percentile(th, 99.3)))
    m = (th > thr).astype(np.uint8)
    n, lab_ids, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    keep = np.zeros(n, bool)
    keep[1:] = (stats[1:, cv2.CC_STAT_AREA] >= 2) & (stats[1:, cv2.CC_STAT_AREA] <= max_area)
    return keep[lab_ids]


def thin_structures(img, min_len):
    """Thin dark lines (branches, wires, outlines) that colour clustering at low resolution swallows: black-hat,
    then keep long, thin components."""
    L = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[..., 0]
    bh = cv2.morphologyEx(L, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    m = (bh > max(18, float(np.percentile(bh, 97)))).astype(np.uint8)
    n, ids, st, _ = cv2.connectedComponentsWithStats(m, 8)
    span = np.maximum(st[:, cv2.CC_STAT_WIDTH], st[:, cv2.CC_STAT_HEIGHT])
    fill = st[:, cv2.CC_STAT_AREA] / np.maximum(1, st[:, cv2.CC_STAT_WIDTH] * st[:, cv2.CC_STAT_HEIGHT])
    keep = (span >= min_len) & (fill < 0.35)
    keep[0] = False
    return keep[ids]


def regions(img, k, seed, merge_de=9.0):
    h, w = img.shape[:2]
    sc = 256 / max(h, w)
    small = cv2.resize(img, (max(8, int(w * sc)), max(8, int(h * sc))), interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]
    lab = cv2.cvtColor(cv2.GaussianBlur(small, (0, 0), 1.5), cv2.COLOR_BGR2LAB).astype(np.float32)
    yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
    feat = np.concatenate([lab.reshape(-1, 3), (xx.reshape(-1, 1) / sw * 25), (yy.reshape(-1, 1) / sh * 25)], 1)
    cv2.setRNGSeed(seed)
    _, ids, _ = cv2.kmeans(feat, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.5), 3, cv2.KMEANS_PP_CENTERS)
    ids = cv2.medianBlur(ids.reshape(sh, sw).astype(np.uint8), 5)
    # connected regions; anything under 1% of the image joins its most common neighbour
    out = np.zeros((sh, sw), np.int32)
    nxt = 1
    for c in range(k):
        n, cc = cv2.connectedComponents((ids == c).astype(np.uint8), connectivity=4)
        for j in range(1, n):
            out[cc == j] = nxt
            nxt += 1
    for _ in range(3):
        areas = np.bincount(out.ravel(), minlength=nxt)
        small_ids = [i for i in range(1, nxt) if 0 < areas[i] < 0.01 * sh * sw]
        if not small_ids:
            break
        for i in small_ids:
            m = out == i
            ring = cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~m
            if ring.any():
                out[m] = np.bincount(out[ring]).argmax()
    # merge neighbours of the same colour (k-means splits a large even sky by position)
    labf = lab.reshape(sh, sw, 3)
    for _ in range(20):
        ids_u = [i for i in np.unique(out) if i]
        mean = {i: labf[out == i].mean(0) for i in ids_u}
        merged = False
        for i in ids_u:
            m = out == i
            if not m.any():
                continue
            ring = cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~m
            for j in np.unique(out[ring]):
                if j and j != i and np.linalg.norm(mean[i] - mean[j]) < merge_de:
                    out[out == j] = i
                    mean[i] = labf[out == i].mean(0)
                    merged = True
        if not merged:
            break
    return cv2.resize(out.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST).astype(np.int32)


def score(feat):
    """Linear rules per type; feat values are 0..1."""
    return {
        "background": 1.6 * feat["border_top"] + 0.8 * feat["border_sides"] + 0.9 * feat["size"] - 1.2 * feat["texture"]
                      - 1.0 * feat["saliency"] - 0.6 * feat["low"],
        "environment": 0.5 + 0.4 * feat["texture"] + 0.3 * feat["border_sides"] - 0.3 * feat["centre"],
        "main-subject": 1.6 * feat["saliency"] + 1.0 * feat["centre"] + 0.4 * feat["texture"] - 1.0 * feat["border_all"]
                        - 0.6 * feat["size"],
        "foreground": 1.2 * feat["border_bottom"] + 0.5 * feat["low"] + 1.0 * feat["texture"] - 1.0 * feat["border_top"]
                      - 0.5 * feat["size"],
    }


def extract(paint_path, out_dir, k=8, seed=1, overlap_px=2, fine_max_area_frac=0.0004, override=None):
    os.makedirs(out_dir, exist_ok=True)
    img = cv2.imread(paint_path, cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    reg = regions(img, k, seed)
    sal = saliency(img)
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    tex = np.sqrt(np.maximum(cv2.blur(g * g, (9, 9)) - cv2.blur(g, (9, 9)) ** 2, 0))
    tex /= np.percentile(tex, 98) + 1e-6
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rmax = np.hypot(w / 2, h / 2)
    region_info, typed = [], np.zeros((h, w), np.int8)
    for rid in np.unique(reg):
        m = reg == rid
        area = m.sum()
        top, bot, left, right = m[0].mean(), m[-1].mean(), m[:, 0].mean(), m[:, -1].mean()
        cy, cx = yy[m].mean(), xx[m].mean()
        f = {"size": min(1.0, area / (0.35 * h * w)), "border_top": top, "border_bottom": bot,
             "border_sides": (left + right) / 2, "border_all": (top + bot + left + right) / 4,
             "texture": float(np.clip(tex[m].mean(), 0, 1)), "saliency": float(sal[m].mean()),
             "centre": float(1 - np.hypot(cx - w / 2, cy - h / 2) / rmax), "low": float(cy / h)}
        s = score(f)
        best = sorted(s, key=s.get, reverse=True)
        e = np.exp(np.array([s[t] for t in best]) * 3)
        conf = float(e[0] / e.sum())
        typed[m] = DEPTH[best[0]]
        region_info.append({"region": int(rid), "type": best[0], "confidence": round(conf, 3), "area": round(float(area / (h * w)), 4),
                            **{k2: round(float(v), 3) for k2, v in f.items()}})
    # guarantee a background: the region type with the most top-border contact if none was chosen
    if not (typed == DEPTH["background"]).any() and region_info:
        r0 = max(region_info, key=lambda r: r["border_top"] + r["size"])
        typed[reg == r0["region"]] = DEPTH["background"]
        r0["type"] = "background"
    thin = thin_structures(img, max(12, max(h, w) // 40))
    typed[thin & (typed == DEPTH["background"])] = DEPTH["environment"]   # branches in front of the sky
    fine = fine_marks(img, max(4, int(fine_max_area_frac * h * w)))
    typed[fine] = DEPTH["fine-details"]
    masks = {t: (typed == DEPTH[t]) for t in TYPES}
    for name, path in (override or {}).items():   # manual correction: a white-on-black PNG per layer type
        mm = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        mm = cv2.resize(mm, (w, h), interpolation=cv2.INTER_NEAREST) > 127
        for t in TYPES:
            masks[t] &= ~mm
        masks[name] = mm | (masks.get(name, np.zeros_like(mm)))
    layers, dil = [], {}
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * overlap_px + 1, 2 * overlap_px + 1))
    for t in TYPES:
        m = masks[t]
        if m.sum() < 16:
            continue
        cv2.imwrite(os.path.join(out_dir, f"{t}.png"), m.astype(np.uint8) * 255)
        dil[t] = cv2.dilate(m.astype(np.uint8), kern).astype(bool) if t != "fine-details" else m
        rs = [r for r in region_info if r["type"] == t]
        conf = (sum(r["confidence"] * r["area"] for r in rs) / max(1e-9, sum(r["area"] for r in rs))) if rs else 1.0
        layers.append({"id": t, "name": t.replace("-", " "), "type": t, "depth": DEPTH[t],
                       "area": round(float(m.mean()), 4), "confidence": round(conf, 3), "regions": len(rs),
                       "source": "override" if t in (override or {}) else "heuristic"})
    for L in layers:
        L["overlaps"] = [o["id"] for o in layers if o["id"] != L["id"] and (dil[L["id"]] & dil[o["id"]]).any()]
    cover = np.zeros((h, w), bool)
    for t in TYPES:
        cover |= masks[t]
    rec = {"layers": layers, "regions": region_info, "coverage": round(float(cover.mean()), 4), "overlap_px": overlap_px,
           "k": k, "seed": seed}
    json.dump(rec, open(os.path.join(out_dir, "layers.json"), "w"), indent=1)
    return rec
