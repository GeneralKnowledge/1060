"""Hertzmann-style painterly rendering with stroke directions from a structure tensor (CPU, deterministic).

Hertzmann (1998), "Painterly rendering with curved brush strokes of multiple sizes": paint the picture with the
largest brush, then with smaller brushes only where the canvas still differs from a blurred reference at that
brush's scale. Each stroke starts at a grid point, then walks perpendicular to the image gradient (along edges)
until the colour under the brush changes too much or the stroke is long enough. Here the direction comes from the
smoothed structure tensor instead of the raw gradient, which is stable in flat areas and follows curves (swirls of
cloud, branches, petal edges). All randomness comes from one seeded generator, so the same input and settings give
the same painting.
"""
import cv2
import numpy as np


def flow_field(img_bgr, sigma, bias=0.15, angle=0.5):
    """Per pixel: unit tangent (tx, ty) along the local structure, and coherence 0 (isotropic) .. 1 (a clear line).

    bias adds a weak constant tensor (a fraction of the image's median structure energy) whose tangent points at
    `angle` radians: where the picture has no structure (flat sky) strokes run in one calm painterly direction
    instead of following noise into swirls; where there is structure it dominates."""
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    jxx, jyy, jxy = (cv2.GaussianBlur(a, (0, 0), sigma) for a in (gx * gx, gy * gy, gx * gy))
    if bias:
        e = bias * float(np.median(jxx + jyy) + np.mean(jxx + jyy) * 0.1 + 1e-6)
        nx, ny = -np.sin(angle), np.cos(angle)      # gradient normal to the wanted tangent (cos a, sin a)
        jxx, jyy, jxy = jxx + e * nx * nx, jyy + e * ny * ny, jxy + e * nx * ny
    tr, det = jxx + jyy, jxx * jyy - jxy * jxy
    disc = np.sqrt(np.maximum(tr * tr / 4 - det, 0))
    l1, l2 = tr / 2 + disc, tr / 2 - disc
    tx, ty = jxy, l2 - jxx          # eigenvector of the smaller eigenvalue: the direction of least change
    alt = np.abs(tx) + np.abs(ty) < 1e-12
    tx, ty = np.where(alt, l2 - jyy, tx), np.where(alt, jxy, ty)
    flat = np.abs(tx) + np.abs(ty) < 1e-12
    tx, ty = np.where(flat, 1.0, tx), np.where(flat, 0.0, ty)
    n = np.sqrt(tx * tx + ty * ty)
    coh = ((l1 - l2) / (l1 + l2 + 1e-9)) ** 2
    return (tx / n).astype(np.float32), (ty / n).astype(np.float32), coh.astype(np.float32)


def brush_sizes(h, w, detail):
    """Broad, medium and fine brushes (radii in pixels) scaled to the image; detail adds a finest brush."""
    base = max(h, w) / 64
    radii = [base * 2, base, base / 2]
    if detail >= 0.7:
        radii.append(max(1.0, base / 4))
    return [max(1.0, r) for r in radii]


def render(ref_bgr, detail=0.8, seed=1, threshold=14.0, max_len=14, colour_jitter=0.0):
    """Paint ref_bgr with curved strokes. Returns (canvas_bgr uint8, height float32, strokes list)."""
    rng = np.random.default_rng(seed)
    h, w = ref_bgr.shape[:2]
    canvas = np.zeros_like(ref_bgr)
    painted = np.zeros((h, w), bool)
    height = np.zeros((h, w), np.float32)
    lab_ref_full = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    strokes = []
    for li, r in enumerate(brush_sizes(h, w, detail)):
        ref = cv2.GaussianBlur(ref_bgr, (0, 0), max(0.6, r * 0.5))
        lab = cv2.cvtColor(ref, cv2.COLOR_BGR2LAB).astype(np.float32)
        tx, ty, coh = flow_field(ref, max(1.5, r * 0.75))
        diff = np.linalg.norm(cv2.cvtColor(canvas, cv2.COLOR_BGR2LAB).astype(np.float32) - lab, axis=2)
        diff[~painted] = 1e9
        g = max(1, int(round(r)))
        ys, xs = np.mgrid[g // 2:h:g, g // 2:w:g]
        cells = []
        for y, x in zip(ys.ravel(), xs.ravel()):
            y0, y1, x0, x1 = max(0, y - g // 2), min(h, y + g // 2 + 1), max(0, x - g // 2), min(w, x + g // 2 + 1)
            d = diff[y0:y1, x0:x1]
            if d.mean() > threshold:   # start where the error is largest inside the cell (Hertzmann)
                k = int(np.argmax(d))
                cells.append((y0 + k // d.shape[1], x0 + k % d.shape[1]))
        order = rng.permutation(len(cells))
        width = max(1, int(round(2 * r)))
        layer_len = max(2, int(round(max_len * (1.0 if li == 0 else 0.8 ** li))))
        for i in order:
            y, x = cells[i]
            col = lab[y, x].copy()
            pts = [(float(x), float(y))]
            for sgn in (1.0, -1.0):   # grow both ways along the flow, never folding back
                cx, cy, px, py = float(x), float(y), 0.0, 0.0
                for _ in range(layer_len // 2):
                    ix, iy = min(w - 1, max(0, int(cx))), min(h - 1, max(0, int(cy)))
                    dx, dy = tx[iy, ix] * sgn, ty[iy, ix] * sgn
                    if px * dx + py * dy < 0:
                        dx, dy = -dx, -dy
                    nx, ny = cx + dx * r, cy + dy * r
                    jx, jy = min(w - 1, max(0, int(nx))), min(h - 1, max(0, int(ny)))
                    # stop at a colour boundary (petal edge, branch outline) or where nothing is directional
                    if np.linalg.norm(lab[jy, jx] - col) > 22 or coh[jy, jx] < 0.01:
                        break
                    if np.linalg.norm(lab_ref_full[jy, jx] - col) > 40:
                        break
                    cx, cy, px, py = nx, ny, dx, dy
                    if sgn > 0:
                        pts.append((cx, cy))
                    else:
                        pts.insert(0, (cx, cy))
            if colour_jitter:
                col = col + rng.normal(0, 1, 3) * np.array([3.0, 2.0, 2.0]) * colour_jitter
            bgr = cv2.cvtColor(np.clip(col, 0, 255).astype(np.uint8).reshape(1, 1, 3), cv2.COLOR_LAB2BGR)[0, 0]
            c = tuple(int(v) for v in bgr)
            poly = np.round(np.array(pts)).astype(np.int32).reshape(-1, 1, 2)
            if len(pts) > 1:
                cv2.polylines(canvas, [poly], False, c, width, cv2.LINE_AA)
            else:
                cv2.circle(canvas, (int(x), int(y)), max(1, width // 2), c, -1, cv2.LINE_AA)
            # paint body for the relief: each stroke a slightly different thickness, later strokes on top
            hgt = float(0.5 + 0.5 * rng.random())
            if len(pts) > 1:
                cv2.polylines(height, [poly], False, hgt, width, cv2.LINE_AA)
            else:
                cv2.circle(height, (int(x), int(y)), max(1, width // 2), hgt, -1, cv2.LINE_AA)
            y0, y1, x0, x1 = max(0, y - width), min(h, y + width + 1), max(0, x - width), min(w, x + width + 1)
            painted[y0:y1, x0:x1] = True
            strokes.append({"layer": li, "r": round(float(r), 2), "pts": [[round(float(a), 1), round(float(b), 1)] for a, b in pts],
                            "rgb": "#%02x%02x%02x" % (c[2], c[1], c[0])})
    hole = ~painted   # anything never touched (tiny images) takes the reference colour
    canvas[hole] = ref_bgr[hole]
    return canvas, height, strokes


def streaks(tx, ty, seed, length=8, strength=1.0):
    """Bristle streaks: white noise smeared along the flow (line integral convolution). Mean 0, std ~1."""
    h, w = tx.shape
    rng = np.random.default_rng(seed + 7)
    noise = rng.standard_normal((h, w)).astype(np.float32)
    acc = noise.copy()
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    for sgn in (1, -1):
        x, y = gx.copy(), gy.copy()
        for _ in range(length):
            ix, iy = np.clip(x, 0, w - 1).astype(np.int32), np.clip(y, 0, h - 1).astype(np.int32)
            x, y = x + sgn * tx[iy, ix], y + sgn * ty[iy, ix]
            acc += cv2.remap(noise, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    acc /= acc.std() + 1e-6
    return acc * strength
