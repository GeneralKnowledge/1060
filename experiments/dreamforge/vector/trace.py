"""D. Multiscale vectorisation of the colour base, per layer (CPU: VTracer; Potrace for silhouettes if installed).

Three scales:
  1 large forms   background layer, traced over the FULL frame with coarse settings: it is also the underlay, so
                  hiding any other layer never leaves a hole (it shows that area's large colour forms instead)
  2 object detail environment, main subject, foreground: traced inside their (slightly dilated) masks with fine
                  settings; small regions survive when they differ in colour, noise below the speckle size goes
  3 fine detail   small marks (stars, highlights, specks) as individual ellipses with their own colour
Plus one silhouette per layer (binary trace of its mask): used as the clip path of that layer's texture.

`detail` (the preset's vector detail, 0-1) sets speckle size, colour precision and layer difference per scale. It is
a detail-preservation target, calibrated on the frozen set (bench.py), not a pixel-accuracy promise. If the whole
artwork goes over the path budget, scale-2 layers are traced again with a coarser setting and that is recorded.
"""
import os
import re
import shutil
import subprocess
import tempfile

import cv2
import numpy as np
import vtracer

PATH_RE = re.compile(r"<path\b[^>]*/>")


def settings(scale, detail, coarser=0):
    d = max(0.0, min(1.0, detail - 0.12 * coarser))
    if scale == 1:
        return dict(filter_speckle=int(round(6 + (1 - d) * 40)), color_precision=6, layer_difference=int(round(10 + (1 - d) * 30)),
                    corner_threshold=60, length_threshold=4.0, splice_threshold=45, path_precision=2, mode="spline")
    return dict(filter_speckle=int(round(2 + (1 - d) * 14)), color_precision=7, layer_difference=int(round(5 + (1 - d) * 22)),
                corner_threshold=60, length_threshold=3.5, splice_threshold=45, path_precision=2, mode="spline")


def vt(rgba, cfg):
    h, w = rgba.shape[:2]
    c = vtracer.Config(clustering="color", hierarchical="stacked", **cfg)
    svg = vtracer.convert_pixels(np.ascontiguousarray(rgba).tobytes(), w, h, c)
    return PATH_RE.findall(svg)


def trace_region(base_bgr, mask, scale, detail, coarser=0):
    rgba = cv2.cvtColor(base_bgr, cv2.COLOR_BGR2RGBA)
    if mask is not None:
        rgba[..., 3] = np.where(mask, 255, 0).astype(np.uint8)
    return vt(rgba, settings(scale, detail, coarser))


def silhouette(mask):
    """Outline of a mask as SVG path elements (Potrace if the CLI exists, else VTracer's binary mode)."""
    h, w = mask.shape
    if shutil.which("potrace"):
        with tempfile.TemporaryDirectory() as td:
            pbm, out = os.path.join(td, "m.pbm"), os.path.join(td, "m.svg")
            with open(pbm, "wb") as f:   # potrace: 1 = black = inside
                f.write(f"P4\n{w} {h}\n".encode() + np.packbits(mask.astype(np.uint8), axis=1).tobytes())
            subprocess.run(["potrace", pbm, "-s", "-o", out, "--flat", "-t", "4"], check=True)
            svg = open(out).read()
            g = re.search(r'<g transform="([^"]+)"[^>]*>(.*?)</g>', svg, re.S)
            return [f'<g transform="{g.group(1)}">{g.group(2).strip()}</g>'] if g else [], "potrace"
    rgba = np.zeros((h, w, 4), np.uint8)
    rgba[mask] = (0, 0, 0, 255)
    c = vtracer.Config(clustering="binary", mode="spline", filter_speckle=4, corner_threshold=60, path_precision=2)
    return PATH_RE.findall(vtracer.convert_pixels(rgba.tobytes(), w, h, c)), "vtracer-binary"


def fine_marks(colour_bgr, mask):
    """Each small mark as an ellipse with its own mean colour."""
    n, ids, st, cen = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    out = []
    for i in range(1, n):
        x, y, bw, bh, area = st[i]
        pts = np.column_stack(np.nonzero(ids[y:y + bh, x:x + bw] == i))[:, ::-1] + [x, y]
        col = colour_bgr[ids == i].mean(0)
        fill = "#%02x%02x%02x" % (int(col[2]), int(col[1]), int(col[0]))
        if len(pts) >= 5:
            (cx, cy), (a, b), ang = cv2.fitEllipse(pts.astype(np.float32))
            a, b = max(a, 1.0), max(b, 1.0)
            out.append(f'<ellipse cx="{cx:.1f}" cy="{cy:.1f}" rx="{a / 2:.2f}" ry="{b / 2:.2f}" '
                       f'transform="rotate({ang:.1f} {cx:.1f} {cy:.1f})" fill="{fill}"/>')
        else:
            cx, cy = cen[i]
            out.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{max(0.8, (area / np.pi) ** 0.5):.2f}" fill="{fill}"/>')
    return out


def vectorise(base_path, paint_path, layers_dir, layer_list, detail=0.85, overlap_px=2, path_budget=20000):
    base = cv2.imread(base_path, cv2.IMREAD_COLOR)
    paint = cv2.imread(paint_path, cv2.IMREAD_COLOR)
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * overlap_px + 1, 2 * overlap_px + 1))
    masks = {L["id"]: cv2.imread(os.path.join(layers_dir, f"{L['id']}.png"), cv2.IMREAD_GRAYSCALE) > 127 for L in layer_list}
    out, coarser = {}, 0
    while True:
        out = {}
        for L in layer_list:
            t, m = L["id"], masks[L["id"]]
            if t == "background":
                paths, scale = trace_region(base, None, 1, detail), 1
            elif t == "fine-details":
                paths, scale = fine_marks(paint, m), 3
            else:
                paths, scale = trace_region(base, cv2.dilate(m.astype(np.uint8), kern).astype(bool), 2, detail, coarser), 2
            sil, how = silhouette(m) if t != "fine-details" else ([], "-")
            out[t] = {"paths": paths, "silhouette": sil, "silhouette_by": how, "scale": scale}
        total = sum(len(v["paths"]) for v in out.values())
        if total <= path_budget or coarser >= 4:
            break
        coarser += 1
    return out, {"paths": sum(len(v["paths"]) for v in out.values()), "coarser_steps": coarser, "detail": detail,
                 "per_layer": {k: len(v["paths"]) for k, v in out.items()}, "path_budget": path_budget}
