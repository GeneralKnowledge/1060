#!/usr/bin/env python3
"""Painting Studio: one image -> palette + complexity -> ordered painting operations -> painting, playback, guide.

    studio.py IMAGE OUT_DIR [--colours 8] [--complexity 0.5] [--texture 0.7] [--seed 1] [--paints beginner]

The ordered operation list (ops.json) is the core output. painting.png is replay(ops.json); the player
(player.html) draws the same operations in the browser, and keyframes/ are snapshots of the same replay at the end
of each phase. palette.json gives every colour a role and a name; mixing.json gives a starting mix for each from a
small set of tube paints. CPU only, deterministic for a given image and settings. The source image is never changed.
"""
import argparse
import base64
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from dreamforge.process import operations as opsmod  # noqa: E402
from dreamforge.segmentation import layers as seg  # noqa: E402
from dreamforge.simplify import complexity as cx, mixing, palette as palmod  # noqa: E402


def layer_map(ref_path, out_dir, k, seed):
    rec = seg.extract(ref_path, out_dir, k=k, seed=seed)
    img = cv2.imread(ref_path)
    lay = np.zeros(img.shape[:2], np.int32)
    for i, t in enumerate(opsmod.LAYER_ORDER):   # deeper types later so they win overlaps
        p = os.path.join(out_dir, f"{t}.png")
        if os.path.exists(p):
            lay[cv2.imread(p, cv2.IMREAD_GRAYSCALE) > 127] = i
    return lay, rec


def write_player(out, doc, flat, hm):
    """player.html: self-contained playback of ops.json. The finish op's light map travels as an 8-bit PNG."""
    fin = doc["ops"][-1]
    surf = opsmod.surface(flat, hm, fin["texture"], fin["seed"])
    enc = np.clip(np.round((surf - 1) * 400 + 128), 0, 255).astype(np.uint8)
    cv2.imwrite(os.path.join(out, "surface.png"), enc)
    url = "data:image/png;base64," + base64.b64encode(cv2.imencode(".png", enc)[1].tobytes()).decode()
    tpl = open(os.path.join(HERE, "process", "player.html")).read()
    js = json.dumps(doc, separators=(",", ":")).replace("</", "<\\/")
    open(os.path.join(out, "player.html"), "w").write(tpl.replace("__OPS__", js).replace("__SURFACE__", url))


def run(image, out, colours=8, complexity=0.5, texture=0.7, seed=1, max_side=1024):
    t0 = time.time()
    os.makedirs(out, exist_ok=True)
    src = cv2.imread(image, cv2.IMREAD_COLOR)
    if src is None:
        raise SystemExit(f"cannot read {image}")
    h0, w0 = src.shape[:2]
    s = min(1.0, max_side / max(h0, w0)) if max_side else 1.0
    img = cv2.resize(src, (round(w0 * s), round(h0 * s)), interpolation=cv2.INTER_AREA) if s < 1 else src.copy()
    ref, pal, cp = cx.simplify(img, complexity, colours, seed)
    cv2.imwrite(os.path.join(out, "reference.png"), ref)
    t1 = time.time()
    layer_of, lrec = layer_map(os.path.join(out, "reference.png"), os.path.join(out, "layers"), cp["segments"], seed)
    t2 = time.time()
    edges = cv2.Canny(cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY), 60, 140) if cp["detail_pass"] else None
    ops, final, flat, hm = opsmod.plan(ref, layer_of, cp, texture, seed, pal, edges)
    t3 = time.time()
    h, w = ref.shape[:2]
    doc = {"version": 1, "width": w, "height": h, "phases": opsmod.PHASES,
           "settings": {"colours": colours, "complexity": complexity, "texture": texture, "seed": seed,
                        "max_side": max_side, "source_size": [w0, h0], "scaled": s < 1},
           "complexity": cp, "ops": ops}
    json.dump(doc, open(os.path.join(out, "ops.json"), "w"), separators=(",", ":"))
    write_player(out, doc, flat, hm)
    cv2.imwrite(os.path.join(out, "painting.png"), final)
    cv2.imwrite(os.path.join(out, "flat.png"), flat)
    # keyframes: the replay state at the end of each phase (same draw function, so identical to the painting)
    ends = {}
    for o in ops:
        ends[o["phase"]] = o["i"]
    kf = os.path.join(out, "keyframes")
    os.makedirs(kf, exist_ok=True)
    want = {i + 1: ph for ph, i in ends.items()}
    def snap(i, op, img_):
        if i + 1 in want:
            cv2.imwrite(os.path.join(kf, f"phase{want[i + 1]}.png"), img_)
    replayed, _, _ = opsmod.replay(ops, w, h, on_op=snap)
    exact = bool(np.array_equal(replayed, final))
    pinfo = None
    if pal is not None:
        used = np.bincount([o["colour"] for o in ops if o.get("colour") is not None], minlength=len(pal["colours"]))
        for c in pal["colours"]:
            c["operations"] = int(used[c["index"]])
        pinfo = {"colours": pal["colours"]}
        json.dump(pinfo, open(os.path.join(out, "palette.json"), "w"), indent=1)
        json.dump(mixing.guide(pal["colours"]), open(os.path.join(out, "mixing.json"), "w"), indent=1, default=lambda v: v.item())
    counts = {}
    for o in ops:
        counts[opsmod.PHASES[o["phase"]]] = counts.get(opsmod.PHASES[o["phase"]], 0) + 1
    rep = {"operations": len(ops), "per_phase": counts, "replay_identical": exact, "skill": cp["skill"],
           "size": [w, h], "layers": [L["id"] for L in lrec["layers"]],
           "seconds": {"simplify": round(t1 - t0, 2), "layers": round(t2 - t1, 2), "plan": round(t3 - t2, 2),
                       "total": round(time.time() - t0, 2)}}
    json.dump(rep, open(os.path.join(out, "report.json"), "w"), indent=1)
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("out")
    ap.add_argument("--colours", type=int, default=8, help="5, 8, 12, 20; 0 = original colours")
    ap.add_argument("--complexity", type=float, default=0.5)
    ap.add_argument("--texture", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--max-side", type=int, default=1024, help="working size; 0 = full resolution")
    a = ap.parse_args()
    print(json.dumps(run(a.image, a.out, a.colours, a.complexity, a.texture, a.seed, a.max_side), indent=1))


if __name__ == "__main__":
    main()
