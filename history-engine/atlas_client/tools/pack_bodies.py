"""Pack baked body sheets into one recolourable atlas for the living atlas client.

Input: a bake directory with bodies.json and raw/<deg>/<body>/{idle,id_idle}_<facing>_<ff>.png: a shaded render and a
flat material-id render of the same frame, every coloured part drawn in a key colour (one per slot: skin, hair, cloth...).
Output (into atlas_client/kit/bodies/, generated, not committed):
  atlas.png   R = shade (render brightness / key brightness, /2), G = slot (0 empty, 1..13 key slots, 14+ fixed
              colours), B unused; the client keeps R and G only (2 bytes a texel on the GPU)
  bodies.json layout (cell size, bodies per row, facings, frames, slot names, fixed colours, metres per pixel)
The shader multiplies a per-person palette colour for the slot by the shade, so one sheet per body shape serves every
person who wears it. Nothing about a person is baked in: colours come from the palette at draw time.

usage: python tools/pack_bodies.py <bake dir> <out dir>
"""
import json, os, sys
import numpy as np
from PIL import Image

FACINGS = ["s", "sw", "w", "nw", "n", "ne", "e", "se"]
FIXED_BASE = 14
MAX_SLOTS = 256          # a slot is stored in one byte of the atlas


def main(bake, out):
    meta = json.load(open(os.path.join(bake, "bodies.json")))
    slots, keys = meta["slots"], meta["keys"]
    K = np.array([[int(keys[s][i:i + 2], 16) for i in (1, 3, 5)] for s in slots], float)
    deg = "%02d" % int(meta["pitch_deg"])
    nfr = meta["frames"]["idle"]
    # every body baked at this pitch (several bake runs may share one directory), in a fixed order
    bodies = sorted(b for b in os.listdir(os.path.join(bake, "raw", deg))
                    if os.path.isfile(os.path.join(bake, "raw", deg, b, "id_idle_s_00.png")))
    fixed = {}                        # exact rgb -> slot index
    cells = {}
    x0, x1 = 10 ** 9, -1
    for b in bodies:
        for f in FACINGS:
            for k in range(nfr):
                d = os.path.join(bake, "raw", deg, b)
                ev = np.array(Image.open(os.path.join(d, "idle_%s_%02d.png" % (f, k))).convert("RGBA")).astype(float)
                idm = np.array(Image.open(os.path.join(d, "id_idle_%s_%02d.png" % (f, k))).convert("RGBA")).astype(float)
                a = idm[..., 3] > 127
                rgb = idm[..., :3]
                s = rgb.sum(-1, keepdims=True).clip(1)
                chrom = rgb / s
                kchrom = K / K.sum(-1, keepdims=True)
                dist = np.abs(chrom[:, :, None, :] - kchrom[None, None]).sum(-1)       # h w slots
                best = dist.argmin(-1)
                scale = rgb.sum(-1) / K[best].sum(-1)
                err = np.abs(rgb - K[best] * scale[..., None]).max(-1)
                slot = np.where(err < 3.0, best + 1, 0)
                base = np.where((slot > 0)[..., None], K[best] * 1.0, rgb)          # the flat colour this pixel was drawn in
                for y, x in zip(*np.where(a & (slot == 0))):
                    c = tuple(int(v) for v in rgb[y, x])
                    if c not in fixed:
                        if FIXED_BASE + len(fixed) >= MAX_SLOTS:
                            raise SystemExit("bake has more than %d fixed colours (%s, %s %s): a slot must fit in one byte"
                                             % (MAX_SLOTS - FIXED_BASE, b, f, k))
                        fixed[c] = int(FIXED_BASE + len(fixed))
                    slot[y, x] = fixed[c]
                shade = (ev[..., :3].sum(-1) / base.sum(-1).clip(1)).clip(0, 2)
                cells[(b, f, k)] = (shade, slot, a)
                cols = np.where(a.any(0))[0]
                if len(cols):
                    x0, x1 = min(x0, cols[0]), max(x1, cols[-1])
    H = next(iter(cells.values()))[0].shape[0]
    W0 = next(iter(cells.values()))[0].shape[1]
    half = max(W0 // 2 - x0, x1 + 1 - W0 // 2) + 1
    cx0, cw = int(W0 // 2 - half), int(2 * half)
    bpr = max(1, int(np.ceil(np.sqrt(len(bodies) * 8 * nfr * cw * H) / (8 * cw))))
    rows = int(np.ceil(len(bodies) / bpr))
    atlas = np.zeros((rows * nfr * H, bpr * 8 * cw, 3), np.uint8)
    for i, b in enumerate(bodies):
        bx, by = i % bpr, i // bpr
        for fi, f in enumerate(FACINGS):
            for k in range(nfr):
                shade, slot, a = cells[(b, f, k)]
                y, x = (by * nfr + k) * H, (bx * 8 + fi) * cw
                blk = atlas[y:y + H, x:x + cw]
                sl = slice(cx0, cx0 + cw)
                blk[..., 0] = np.round(shade[:, sl] / 2 * 255)
                blk[..., 1] = np.where(a[:, sl], slot[:, sl], 0)
    os.makedirs(out, exist_ok=True)
    Image.fromarray(atlas, "RGB").save(os.path.join(out, "atlas.png"))
    top = FIXED_BASE + len(fixed)          # one past the highest slot used
    pal_w = 16
    while pal_w < top:
        pal_w *= 2                         # palette texture width the client must allocate
    tpm = 52.0
    info = {"source": meta.get("source", "unknown bake: record its provenance in ASSET_PROVENANCE.md"),
            "packed_by": "tools/pack_bodies.py",
            "bodies": bodies, "bodies_per_row": bpr, "rows": rows, "cell_px": [cw, H], "facings": FACINGS,
            "frames": nfr, "slots": slots, "palette_width": pal_w, "fixed": {str(v): "#%02x%02x%02x" % k for k, v in sorted(fixed.items(), key=lambda t: t[1])},
            "texels_per_m": tpm, "foot_px": 12, "pitch_deg": meta["pitch_deg"], "atlas_px": [atlas.shape[1], atlas.shape[0]],
            "baked_height_m": {b: (1.2 if b.endswith("child") else 1.7) for b in bodies}}
    json.dump(info, open(os.path.join(out, "bodies.json"), "w"), indent=1)
    print(json.dumps({k: info[k] for k in ("bodies_per_row", "rows", "cell_px", "atlas_px")}), len(fixed), "fixed colours")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
