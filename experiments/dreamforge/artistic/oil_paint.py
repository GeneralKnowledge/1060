"""B. Oil-paint transformation (CPU, deterministic).

    prepared ── edge-preserving smoothing + colour grouping ──> pigment reference
       │                                                         │
       │                structure tensor ──> Hertzmann strokes (broad, medium, fine; colours jittered = pigment)
       │                                                         │
       └── edge map ──> edge recovery (fine detail only) ───────>│ paint (flat strokes)
                                                                 │
          base = edge-preserving smoothing of the paint  ────────┼──> vectorised (D)
          oil  = paint x relief x bristle streaks x canvas x grain   (the painting)
          texture = what turns base into oil under SVG overlay blending  (raster, E)

texture (0-1, the preset's "paint texture") drives stroke relief, bristle streaks, pigment variation and canvas
together, and is stronger on broad surfaces than on fine detail. brush_detail adds the finest brush.
"""
import json
import os
import time

import cv2
import numpy as np

from . import brush_strokes, canvas_texture


def overlay_inverse(base, target):
    """Per channel T so that overlay(base, T) = target (SVG mix-blend-mode: overlay; 0.5 = no change)."""
    b, t = base.astype(np.float32) / 255, target.astype(np.float32) / 255
    lo = t / np.maximum(2 * b, 1e-3)
    hi = 1 - (1 - t) / np.maximum(2 * (1 - b), 1e-3)
    return (np.clip(np.where(b < 0.5, lo, hi), 0, 1) * 255 + 0.5).astype(np.uint8)


def overlay(base, tex):
    b, s = base.astype(np.float32) / 255, tex.astype(np.float32) / 255
    out = np.where(b < 0.5, 2 * b * s, 1 - 2 * (1 - b) * (1 - s))
    return (np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8)


def detail_map(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    mag = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    m = cv2.GaussianBlur(mag, (0, 0), max(2.0, max(img.shape[:2]) / 160))
    return np.clip(m / (np.percentile(m, 95) + 1e-6), 0, 1)


def paint(prepared_path, edges_path, out_dir, texture=0.7, brush_detail=0.85, edge_recovery=0.5, seed=1, colours=32):
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    img = cv2.imread(prepared_path, cv2.IMREAD_COLOR)
    edges = cv2.imread(edges_path, cv2.IMREAD_GRAYSCALE)
    h, w = img.shape[:2]
    s = max(h, w) / 768
    # 1. edge-preserving smoothing + colour grouping -> coherent pigment regions that keep their boundaries
    smooth = cv2.edgePreservingFilter(img, flags=cv2.RECURS_FILTER, sigma_s=20 * s + 5, sigma_r=0.25)
    lab = cv2.cvtColor(smooth, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    cv2.setRNGSeed(seed)
    rng = np.random.default_rng(seed)
    sample = lab[rng.choice(len(lab), min(len(lab), 60000), replace=False)]
    _, _, cen = cv2.kmeans(sample, colours, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5), 2,
                           cv2.KMEANS_PP_CENTERS)
    d = ((lab[:, None, :] - cen[None, :, :]) ** 2).sum(2) if len(lab) * colours < 4e7 else None
    if d is None:   # large images: assign in chunks
        ids = np.concatenate([((lab[i:i + 200000, None, :] - cen[None]) ** 2).sum(2).argmin(1) for i in range(0, len(lab), 200000)])
    else:
        ids = d.argmin(1)
    quant = cv2.cvtColor(cen[ids].reshape(h, w, 3).astype(np.uint8), cv2.COLOR_LAB2BGR)
    pigment = cv2.addWeighted(smooth, 0.55, quant, 0.45, 0)
    # 2. strokes along the structure, pigment variation scaled by the texture setting
    strokes_img, height, strokes = brush_strokes.render(pigment, detail=brush_detail, seed=seed,
                                                        colour_jitter=0.6 + 1.2 * texture)
    # 3. edge recovery: bring back crisp detail softened by broad strokes, only on strong edges in detailed areas
    det = detail_map(img)
    e = cv2.GaussianBlur(cv2.dilate(edges, np.ones((3, 3), np.uint8)).astype(np.float32) / 255, (0, 0), 1.0)
    a = (edge_recovery * e * det)[..., None]
    paint_img = (strokes_img.astype(np.float32) * (1 - a) + smooth.astype(np.float32) * a).astype(np.uint8)
    # 4. surface: relief from stroke bodies, bristle streaks along the flow, canvas weave, pigment grain
    amp = texture * (0.35 + 0.65 * (1 - det))          # stronger on broad surfaces than on fine detail
    hm = cv2.GaussianBlur(height, (0, 0), 1.5 + 1.5 * s)
    gx, gy = cv2.Sobel(hm, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(hm, cv2.CV_32F, 0, 1, ksize=3)
    tx, ty, _ = brush_strokes.flow_field(pigment, 2.0 + 2 * s)
    surf = (1 + amp * (0.10 * np.clip(-(gx + gy), -1, 1)
                       + 0.035 * brush_strokes.streaks(tx, ty, seed, length=int(9 + 8 * s))
                       + 0.022 * canvas_texture.weave(h, w, seed, period=3.5 * max(1.0, s))
                       + 0.018 * canvas_texture.grain(h, w, seed)))
    oil = np.clip(paint_img.astype(np.float32) * surf[..., None], 0, 255).astype(np.uint8)
    # 5. base for vectorisation: the painting's colours without the fine brushwork
    base = cv2.edgePreservingFilter(paint_img, flags=cv2.RECURS_FILTER, sigma_s=12 * s + 4, sigma_r=0.2)
    tex = overlay_inverse(base, oil)
    for name, im in (("smooth.png", smooth), ("paint.png", paint_img), ("oil.png", oil), ("base.png", base),
                     ("texture.png", tex)):
        cv2.imwrite(os.path.join(out_dir, name), im)
    cv2.imwrite(os.path.join(out_dir, "detail.png"), (det * 255).astype(np.uint8))
    json.dump({"width": w, "height": h, "strokes": strokes}, open(os.path.join(out_dir, "strokes.json"), "w"))
    err = np.abs(overlay(base, tex).astype(np.int16) - oil.astype(np.int16)).mean()
    meta = {"strokes": len(strokes), "brushes": sorted({x["r"] for x in strokes}, reverse=True),
            "texture": texture, "brush_detail": brush_detail, "edge_recovery": edge_recovery, "seed": seed,
            "colours": colours, "overlay_roundtrip_err": round(float(err), 3), "seconds": round(time.time() - t0, 2)}
    json.dump(meta, open(os.path.join(out_dir, "oil.json"), "w"), indent=1)
    return meta
