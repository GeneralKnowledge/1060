"""The painting process: an ordered list of painting operations is the renderer's real output.

plan() decides every operation (Hertzmann-style: broad brush first, smaller brushes only where the canvas still
differs from the reference; stroke directions from the structure tensor) and records it. replay() executes a list
of operations on a blank canvas. The final painting IS replay(all operations): the planner itself paints by
calling the same draw function on the same (integer, serialised) operations, and tests/test_process.py checks that
replaying the saved JSON gives the identical image. Playback, keyframes, SVG brushwork and lessons all read the
same list, so whatever the animation shows is exactly what made the picture.

Operation kinds:
  ground  tone the whole canvas with one colour
  stroke  a curved brush stroke: integer points, width, colour (palette index if a palette is used), tone
  mark    a small dab (star, highlight, speck): an ellipse
  finish  the final surface pass: relief from the paint bodies laid down so far, bristle streaks along the brushwork,
          canvas weave and pigment grain (texture amount + seed); it changes no colours, only light and shade

Phases (monotonic along the list): 0 tone the canvas, 1 block in large colour areas, 2 main shapes, 3 shadows and
highlights, 4 smaller shapes and details, 5 finishing details, 6 final brushwork texture. Within a brush pass,
strokes go background -> environment -> main subject -> foreground (depth order), then shadows, then highlights.
"""
import cv2
import numpy as np

from dreamforge.artistic import brush_strokes, canvas_texture

PHASES = ["Tone the canvas", "Block in the large colour areas", "Paint the main shapes", "Shadows and highlights",
          "Smaller shapes and details", "Finishing details", "Final brushwork texture"]
LAYER_ORDER = ["background", "environment", "main-subject", "foreground", "fine-details"]


def brush_class(width, base):
    return ("large flat brush" if width >= 3 * base else "medium flat brush" if width >= 1.5 * base
            else "small round brush" if width >= 0.6 * base else "fine liner brush")


def direction(pts):
    if len(pts) < 2:
        return "dab"
    p = np.array(pts, np.float32)
    seg = np.diff(p, axis=0)
    ang = np.degrees(np.arctan2(-seg[:, 1], seg[:, 0]))   # screen y down -> maths angle
    ang = (ang + 180) % 180
    total = np.linalg.norm(seg, axis=1).sum()
    chord = np.linalg.norm(p[-1] - p[0])
    if total > 0 and chord / total < 0.8:
        return "curved"
    a = float(np.degrees(np.arctan2(-(p[-1, 1] - p[0, 1]), p[-1, 0] - p[0, 0])) % 180)
    return "horizontal" if a < 22.5 or a >= 157.5 else "diagonal, rising to the right" if a < 67.5 else \
        "vertical" if a < 112.5 else "diagonal, falling to the right"


def hexrgb(bgr):
    return "#%02x%02x%02x" % (int(bgr[2]), int(bgr[1]), int(bgr[0]))


def bgr_of(hexs):
    return (int(hexs[5:7], 16), int(hexs[3:5], 16), int(hexs[1:3], 16))


def draw(op, canvas, height):
    """Execute one operation. The only place paint is put on the canvas (planner and replay both use it)."""
    k = op["kind"]
    if k == "ground":
        canvas[:] = bgr_of(op["hex"])
        return
    c = bgr_of(op["hex"])
    if k == "stroke":
        pts = np.array(op["pts"], np.int32).reshape(-1, 1, 2)
        if len(op["pts"]) > 1:
            cv2.polylines(canvas, [pts], False, c, op["w"], cv2.LINE_AA)
            cv2.polylines(height, [pts], False, float(op["h"]), op["w"], cv2.LINE_AA)
        else:
            x, y = op["pts"][0]
            cv2.circle(canvas, (x, y), max(1, op["w"] // 2), c, -1, cv2.LINE_AA)
            cv2.circle(height, (x, y), max(1, op["w"] // 2), float(op["h"]), -1, cv2.LINE_AA)
    elif k == "mark":
        e = ((op["cx"], op["cy"]), (op["rx"] * 2, op["ry"] * 2), op["ang"])
        cv2.ellipse(canvas, e, c, -1, cv2.LINE_AA)
        cv2.ellipse(height, e, float(op["h"]), -1, cv2.LINE_AA)


def finish(canvas, height, texture, seed):
    """Surface pass: light and shade from the paint itself (no colour changes). Deterministic."""
    surf = surface(canvas, height, texture, seed)
    return np.clip(canvas.astype(np.float32) * surf[..., None], 0, 255).astype(np.uint8)


def surface(canvas, height, texture, seed):
    """The finish op's per-pixel light multiplier (1 = unchanged). The browser player applies the same map."""
    h, w = canvas.shape[:2]
    s = max(h, w) / 768
    g = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    mag = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    det = np.clip(cv2.GaussianBlur(mag, (0, 0), max(2.0, max(h, w) / 160)) / (np.percentile(mag, 95) + 1e-6), 0, 1)
    amp = texture * (0.35 + 0.65 * (1 - det))   # broad surfaces carry more texture than fine detail
    hm = cv2.GaussianBlur(height, (0, 0), 1.5 + 1.5 * s)
    gx, gy = cv2.Sobel(hm, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(hm, cv2.CV_32F, 0, 1, ksize=3)
    tx, ty, _ = brush_strokes.flow_field(canvas, 2.0 + 2 * s)
    surf = 1 + amp * (0.10 * np.clip(-(gx + gy), -1, 1)
                      + 0.035 * brush_strokes.streaks(tx, ty, seed, length=int(9 + 8 * s))
                      + 0.022 * canvas_texture.weave(h, w, seed, period=3.5 * max(1.0, s))
                      + 0.018 * canvas_texture.grain(h, w, seed))
    return surf.astype(np.float32)


def replay(ops, width, height_px, until=None, on_op=None):
    """Execute ops[:until]. Returns (painted image, flat colour canvas, height map)."""
    canvas = np.full((height_px, width, 3), 255, np.uint8)
    hm = np.zeros((height_px, width), np.float32)
    out = None
    for i, op in enumerate(ops[:until]):
        if op["kind"] == "finish":
            out = finish(canvas, hm, op["texture"], op["seed"])
        else:
            draw(op, canvas, hm)
        if on_op:
            on_op(i, op, out if out is not None else canvas)
    return (out if out is not None else canvas.copy()), canvas, hm


def _snap(lab_px, pal):
    """Palette colour (index, BGR) for an OpenCV-Lab pixel; or (None, pixel) without a palette."""
    if pal is None:
        return None, cv2.cvtColor(np.clip(lab_px, 0, 255).astype(np.uint8).reshape(1, 1, 3), cv2.COLOR_LAB2BGR)[0, 0]
    q = lab_px.astype(np.float32).copy()
    q[0] *= 100 / 255
    q[1:] -= 128
    i = int(np.argmin(((pal["centres"] - q) ** 2).sum(1)))
    return i, pal["bgr"][i]


def plan(ref, layer_of, cparams, texture=0.7, seed=1, pal=None, edges=None, threshold=14.0, max_len=14):
    """ref: the (simplified) reference BGR image; layer_of: int map of layer index into LAYER_ORDER."""
    rng = np.random.default_rng(seed)
    h, w = ref.shape[:2]
    if pal is not None and "bgr" not in pal:
        pal["bgr"] = [bgr_of(c["rgb"]) for c in sorted(pal["colours"], key=lambda c: c["index"])]
    canvas = np.full((h, w, 3), 255, np.uint8)
    hm = np.zeros((h, w), np.float32)
    ops = []

    def emit(op):
        op["i"] = len(ops)
        draw(op, canvas, hm)
        ops.append(op)

    radii = brush_strokes.brush_sizes(h, w, 1.0)[: cparams["passes"]]
    base_r = max(h, w) / 64
    # 0. ground: a mid colour of the whole picture
    mean_lab = cv2.cvtColor(ref, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32).mean(0)
    gi, gbgr = _snap(mean_lab, pal)
    emit({"kind": "ground", "phase": 0, "hex": hexrgb(gbgr), "colour": gi, "layer": "background"})
    lab_full = cv2.cvtColor(ref, cv2.COLOR_BGR2LAB).astype(np.float32)
    for li, r in enumerate(radii):
        refl = cv2.GaussianBlur(ref, (0, 0), max(0.6, r * 0.5))
        lab = cv2.cvtColor(refl, cv2.COLOR_BGR2LAB).astype(np.float32)
        local_L = cv2.GaussianBlur(lab[..., 0], (0, 0), 4 * r)
        tx, ty, coh = brush_strokes.flow_field(refl, max(1.5, r * 0.75))
        diff = np.linalg.norm(cv2.cvtColor(canvas, cv2.COLOR_BGR2LAB).astype(np.float32) - lab, axis=2)
        if li == 0:
            diff[:] = 1e9   # the block-in covers everything
        g = max(1, int(round(r)))
        width = max(1, int(round(2 * r)))
        L_len = max(2, int(round(max_len * (0.8 ** li))))
        cand = []
        for y in range(g // 2, h, g):
            for x in range(g // 2, w, g):
                y0, y1, x0, x1 = max(0, y - g // 2), min(h, y + g // 2 + 1), max(0, x - g // 2), min(w, x + g // 2 + 1)
                d = diff[y0:y1, x0:x1]
                if d.mean() <= threshold:
                    continue
                k = int(np.argmax(d))
                sy, sx = y0 + k // d.shape[1], x0 + k % d.shape[1]
                col = lab[sy, sx]
                pts = [(float(sx), float(sy))]
                for sgn in (1.0, -1.0):
                    cx, cy, px, py = float(sx), float(sy), 0.0, 0.0
                    for _ in range(L_len // 2):
                        ix, iy = min(w - 1, max(0, int(cx))), min(h - 1, max(0, int(cy)))
                        dx, dy = tx[iy, ix] * sgn, ty[iy, ix] * sgn
                        if px * dx + py * dy < 0:
                            dx, dy = -dx, -dy
                        nx, ny = cx + dx * r, cy + dy * r
                        jx, jy = min(w - 1, max(0, int(nx))), min(h - 1, max(0, int(ny)))
                        if np.linalg.norm(lab[jy, jx] - col) > 22 or coh[jy, jx] < 0.01 or np.linalg.norm(lab_full[jy, jx] - col) > 40:
                            break
                        cx, cy, px, py = nx, ny, dx, dy
                        (pts.append if sgn > 0 else (lambda q: pts.insert(0, q)))((cx, cy))
                dl = float(col[0] - local_L[sy, sx]) * 100 / 255
                tone = "highlight" if dl > 9 and li > 0 else "shadow" if dl < -9 and li > 0 else "body"
                cand.append((int(layer_of[sy, sx]), tone, sx, sy, col, pts))
        tone_rank = {"body": 0, "shadow": 1, "highlight": 2}
        keys = rng.random(len(cand))
        order = sorted(range(len(cand)), key=lambda i: (tone_rank[cand[i][1]], cand[i][0], keys[i]))
        for i in order:
            lay, tone, sx, sy, col, pts = cand[i]
            if pal is None and texture:   # pigment variation only when the colours are free
                col = col + rng.normal(0, 1, 3) * np.array([1.5, 1.0, 1.0]) * (0.6 + 1.2 * texture)
            ci, bgr = _snap(col, pal)
            phase = 1 if li == 0 else (2 if tone == "body" else 3) if li == 1 else 4
            ipts = [[int(round(a)), int(round(b))] for a, b in pts]
            emit({"kind": "stroke", "phase": phase, "layer": LAYER_ORDER[lay], "tone": tone, "pts": ipts, "w": width,
                  "hex": hexrgb(bgr), "colour": ci, "h": round(float(0.5 + 0.5 * rng.random()), 3),
                  "brush": brush_class(width, base_r), "dir": direction(ipts)})
    # 5. finishing details: short fine strokes along strong edges, then small marks
    if cparams.get("detail_pass") and edges is not None:
        r = max(1.0, base_r / 4)
        width = max(1, int(round(2 * r)))
        tx, ty, coh = brush_strokes.flow_field(ref, 1.5)
        diff = np.linalg.norm(cv2.cvtColor(canvas, cv2.COLOR_BGR2LAB).astype(np.float32) - lab_full, axis=2)
        ys, xs = np.nonzero(edges[::3, ::3])
        idx = rng.permutation(len(ys))
        for j in idx:
            y, x = int(ys[j] * 3), int(xs[j] * 3)
            if diff[y, x] <= threshold * 1.5:
                continue
            col = lab_full[y, x]
            pts = [(x, y)]
            cx, cy = float(x), float(y)
            for _ in range(3):
                ix, iy = min(w - 1, max(0, int(cx))), min(h - 1, max(0, int(cy)))
                nx, ny = cx + tx[iy, ix] * r * 1.5, cy + ty[iy, ix] * r * 1.5
                jx, jy = min(w - 1, max(0, int(nx))), min(h - 1, max(0, int(ny)))
                if np.linalg.norm(lab_full[jy, jx] - col) > 18:
                    break
                cx, cy = nx, ny
                pts.append((cx, cy))
            ci, bgr = _snap(col, pal)
            ipts = [[int(round(a)), int(round(b))] for a, b in pts]
            emit({"kind": "stroke", "phase": 5, "layer": LAYER_ORDER[layer_of[y, x]], "tone": "detail", "pts": ipts, "w": width,
                  "hex": hexrgb(bgr), "colour": ci, "h": round(float(0.6 + 0.4 * rng.random()), 3),
                  "brush": brush_class(width, base_r), "dir": direction(ipts)})
            diff[max(0, y - width):y + width + 1, max(0, x - width):x + width + 1] = 0
    if cparams.get("fine_marks"):
        L = cv2.cvtColor(ref, cv2.COLOR_BGR2LAB)[..., 0]
        th = cv2.morphologyEx(L, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        m = (th > max(25, float(np.percentile(th, 99.3)))).astype(np.uint8)
        n, ids, st, _ = cv2.connectedComponentsWithStats(m, 8)
        for i in range(1, n):
            x, y, bw, bh, area = st[i]
            if area < 2 or area > max(4, 0.0004 * h * w):
                continue
            pts = np.column_stack(np.nonzero(ids[y:y + bh, x:x + bw] == i))[:, ::-1] + [x, y]
            col = lab_full[ids == i].mean(0)
            ci, bgr = _snap(col, pal)
            if len(pts) >= 5:
                (cx, cy), (a, b), ang = cv2.fitEllipse(pts.astype(np.float32))
                lim = float(max(bw, bh)) + 1   # near-collinear points can give a huge ellipse
                a, b = min(float(a), lim), min(float(b), lim)
            else:
                cx, cy, a, b, ang = float(pts[:, 0].mean()), float(pts[:, 1].mean()), 2.0, 2.0, 0.0
            emit({"kind": "mark", "phase": 5, "layer": "fine-details", "tone": "highlight",
                  "cx": round(float(cx), 1), "cy": round(float(cy), 1), "rx": round(max(0.6, float(a) / 2), 2),
                  "ry": round(max(0.6, float(b) / 2), 2), "ang": round(float(ang), 1), "hex": hexrgb(bgr), "colour": ci,
                  "h": 1.0, "brush": "fine liner brush", "dir": "dab"})
    tex = texture * cparams.get("texture_factor", 1.0)
    ops.append({"i": len(ops), "kind": "finish", "phase": 6, "texture": round(float(tex), 4), "seed": int(seed), "layer": "all"})
    final = finish(canvas, hm, tex, seed)
    return ops, final, canvas, hm
