"""A. Image preparation: an untouched copy of the source, a working copy, light denoising, palette and edge map.

The source is never modified or replaced: it is copied byte for byte into the conversion directory. The working
copy is at the source resolution unless the profile sets max_side; any reduction is recorded in prepared.json
and the final PNG preview is written at the source resolution again (no silent loss of resolution).
"""
import hashlib
import json
import os
import shutil

import cv2
import numpy as np


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def load_bgr(path):
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"cannot read {path}")
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:   # flatten transparency onto white, the canvas colour
        a = img[..., 3:4].astype(np.float32) / 255
        img = (img[..., :3].astype(np.float32) * a + 255 * (1 - a)).astype(np.uint8)
    if img.dtype != np.uint8:   # 16-bit PNG/TIFF -> 8-bit working colour
        img = (img / 257).astype(np.uint8)
    return img


def palette(img, k=16, seed=1):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    rng = np.random.default_rng(seed)
    sample = lab[rng.choice(len(lab), min(len(lab), 40000), replace=False)]
    cv2.setRNGSeed(seed)
    _, lab_ids, cen = cv2.kmeans(sample, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5), 3,
                                 cv2.KMEANS_PP_CENTERS)
    share = np.bincount(lab_ids.ravel(), minlength=k) / len(lab_ids)
    rgb = cv2.cvtColor(cen.reshape(1, -1, 3).astype(np.uint8), cv2.COLOR_LAB2RGB).reshape(-1, 3)
    order = np.argsort(-share)
    return [{"rgb": "#%02x%02x%02x" % tuple(int(v) for v in rgb[i]), "share": round(float(share[i]), 4)} for i in order]


def prepare(src, out_dir, max_side=0, denoise=3):
    os.makedirs(out_dir, exist_ok=True)
    ext = os.path.splitext(src)[1].lower() or ".png"
    kept = os.path.join(out_dir, "source" + ext)
    if not os.path.exists(kept) or sha(kept) != sha(src):
        shutil.copyfile(src, kept)
    img = load_bgr(kept)
    h, w = img.shape[:2]
    scale = 1.0
    if max_side and max(h, w) > max_side:
        scale = max_side / max(h, w)
        img = cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    if denoise:   # removes JPEG blocking; h=3 keeps fine detail
        img = cv2.fastNlMeansDenoisingColored(img, None, denoise, denoise, 5, 15)
    cv2.imwrite(os.path.join(out_dir, "prepared.png"), img)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    med = float(np.median(gray))
    edges = cv2.Canny(cv2.GaussianBlur(gray, (0, 0), 1.0), int(max(10, 0.5 * med)), int(min(250, 1.2 * med + 30)))
    cv2.imwrite(os.path.join(out_dir, "edges.png"), edges)
    meta = {"source": os.path.basename(kept), "source_sha256": sha(kept), "source_size": [w, h],
            "working_size": [img.shape[1], img.shape[0]], "scale": scale, "reduced": scale < 1,
            "colour": "sRGB 8-bit (working); analysis in CIELAB", "denoise_h": denoise, "palette": palette(img)}
    json.dump(meta, open(os.path.join(out_dir, "prepared.json"), "w"), indent=1)
    return meta
