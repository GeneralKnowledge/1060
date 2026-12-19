#!/usr/bin/env python3
"""DreamForge conversion: one image -> oil painting -> visual layers -> vectors -> hybrid SVG (+ PNG preview).

    convert.py IMAGE OUT_DIR [--profile profiles/oil_painter.json] [--set vector_detail=0.7 ...]
               [--mask main-subject=fix.png] [--names names.json] [--texture-intensity 0.5]

CPU only, no model. Every stage is cached under OUT_DIR keyed by its inputs and settings, so changing the vector
detail re-runs only vectorisation + assembly, and changing texture intensity only re-assembles. The source is copied
untouched; settings.json stores the complete profile with the result so it can be reproduced.

Outputs: artwork.svg (self-contained), preview.png (rendered from the SVG at the source resolution),
oil.png (the raster painting), layers/*.png masks, report.json (timings, cache hits, validation, counts).
"""
import argparse
import hashlib
import json
import os
import resource
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import cv2  # noqa: E402

from dreamforge.artistic import oil_paint, prepare  # noqa: E402
from dreamforge.segmentation import layers as seg  # noqa: E402
from dreamforge.svg import assembler, validator  # noqa: E402
from dreamforge.vector import trace  # noqa: E402

GROUPS = {   # layer structure -> how layer types are grouped in the SVG
    "separate": None,
    "fsb": {"background": "background", "environment": "background", "main-subject": "main-subject",
            "foreground": "foreground", "fine-details": "foreground"},
    "unified": {t: "artwork" for t in seg.TYPES},
}


def key(*parts):
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:16]


def stage(out, name, k, fn, report):
    d = os.path.join(out, name, k)
    done = os.path.join(d, ".done")
    t = time.time()
    if os.path.exists(done):
        report["stages"][name] = {"cached": True, "key": k}
        return d, json.load(open(done))
    os.makedirs(d, exist_ok=True)
    meta = fn(d)
    json.dump(meta, open(done, "w"))
    report["stages"][name] = {"cached": False, "key": k, "seconds": round(time.time() - t, 2)}
    return d, meta


def regroup(layer_list, vectors, structure):
    g = GROUPS[structure]
    if not g:
        return layer_list, vectors
    out_l, out_v = {}, {}
    for L in sorted(layer_list, key=lambda x: x["depth"]):
        name = g[L["type"]]
        if name not in out_l:
            out_l[name] = {**L, "id": name, "name": name.replace("-", " "), "type": name, "merged": []}
            out_v[name] = {"paths": [], "silhouette": [], "scale": vectors[L["id"]]["scale"]}
        out_l[name]["merged"].append(L["id"])
        out_l[name]["depth"] = min(out_l[name]["depth"], L["depth"])
        out_v[name]["paths"] += vectors[L["id"]]["paths"]
        out_v[name]["silhouette"] += vectors[L["id"]]["silhouette"]
    return list(out_l.values()), out_v


def convert(image, out, profile, masks=None, names=None):
    t0 = time.time()
    os.makedirs(out, exist_ok=True)
    p = profile
    report = {"stages": {}, "profile": p}
    src_sha = prepare.sha(image)
    k_prep = key(src_sha, p["max_side"], p["denoise"])
    prep_d, prep = stage(out, "prep", k_prep, lambda d: prepare.prepare(image, d, p["max_side"], p["denoise"]), report)
    k_oil = key(k_prep, p["treatment"], p["paint_texture"], p["brush_detail"], p["edge_recovery"], p["colours"], p["seed"])
    oil_d, oil = stage(out, "oil", k_oil, lambda d: oil_paint.paint(os.path.join(prep_d, "prepared.png"), os.path.join(prep_d, "edges.png"), d,
                                                                    p["paint_texture"], p["brush_detail"], p["edge_recovery"], p["seed"], p["colours"]), report)
    ov = {k: os.path.abspath(v) for k, v in (masks or {}).items()}
    k_lay = key(k_oil, p["segments"], p["seed"], p["overlap_px"], {k: prepare.sha(v) for k, v in ov.items()})
    lay_d, lay = stage(out, "layers", k_lay, lambda d: seg.extract(os.path.join(oil_d, "base.png"), d, p["segments"], p["seed"],
                                                                   p["overlap_px"], override=ov), report)
    k_vec = key(k_lay, p["vector_detail"], p["path_budget"])

    def do_vec(d):
        v, meta = trace.vectorise(os.path.join(oil_d, "base.png"), os.path.join(oil_d, "paint.png"), lay_d, lay["layers"],
                                  p["vector_detail"], p["overlap_px"], p["path_budget"])
        json.dump(v, open(os.path.join(d, "vectors.json"), "w"))
        return meta
    vec_d, vec = stage(out, "vectors", k_vec, do_vec, report)
    vectors = json.load(open(os.path.join(vec_d, "vectors.json")))
    layer_list = [dict(L) for L in lay["layers"]]
    for L in layer_list:   # names: from Bonsai (fusion.py name-layers) or the user; ids stay the layer types
        if names and L["id"] in names:
            L["name"] = names[L["id"]]
    layer_list, vectors = regroup(layer_list, vectors, p["layer_structure"])
    w, h = prep["working_size"]
    mode = "pure" if p["output"] == "pure" else "hybrid"
    t = time.time()
    svg = assembler.assemble(os.path.join(out, "artwork.svg"), w, h, layer_list, vectors, os.path.join(oil_d, "texture.png"),
                             p["texture_intensity"], settings={k2: p[k2] for k2 in ("name", "treatment", "vector_detail", "paint_texture",
                                                                                    "layer_structure", "output", "texture_intensity")},
                             mode=mode, texture_quality=p["texture_jpeg_quality"])
    report["stages"]["assemble"] = {"seconds": round(time.time() - t, 2)}
    t = time.time()
    sw, sh = prep["source_size"]
    preview = assembler.render(svg, sw, sh)   # at the source resolution, never silently smaller
    cv2.imwrite(os.path.join(out, "preview.png"), preview)
    report["stages"]["render"] = {"seconds": round(time.time() - t, 2)}
    cv2.imwrite(os.path.join(out, "oil.png"), cv2.imread(os.path.join(oil_d, "oil.png")))
    val = validator.validate(svg)
    report.update({"validation": val, "paths": vec["paths"], "path_budget": p["path_budget"], "coarser_steps": vec["coarser_steps"],
                   "svg_mb": round(val.get("bytes", 0) / 1e6, 2), "size_budget_mb": p["size_budget_mb"],
                   "within_budgets": vec["paths"] <= p["path_budget"] and val.get("bytes", 0) <= p["size_budget_mb"] * 1e6,
                   "layers": [{k2: L[k2] for k2 in ("id", "name", "depth", "confidence") if k2 in L} for L in layer_list],
                   "source_size": prep["source_size"], "working_size": prep["working_size"], "reduced": prep["reduced"],
                   "strokes": oil.get("strokes"), "seconds": round(time.time() - t0, 2),
                   "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)})
    json.dump(p, open(os.path.join(out, "settings.json"), "w"), indent=1)
    json.dump(report, open(os.path.join(out, "report.json"), "w"), indent=1)
    return report


def load_profile(path, sets):
    p = json.load(open(path))
    for s in sets or []:
        k, v = s.split("=", 1)
        if k not in p:
            raise SystemExit(f"unknown setting {k}")
        p[k] = type(p[k])(v) if not isinstance(p[k], bool) else v.lower() in ("1", "true", "yes")
    return p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image")
    ap.add_argument("out")
    ap.add_argument("--profile", default=os.path.join(HERE, "profiles", "oil_painter.json"))
    ap.add_argument("--set", action="append", help="override a profile value, e.g. vector_detail=0.7")
    ap.add_argument("--mask", action="append", help="manual layer mask, e.g. main-subject=fix.png")
    ap.add_argument("--names", help="JSON {layer id: name}")
    ap.add_argument("--texture-intensity", type=float)
    a = ap.parse_args()
    p = load_profile(a.profile, a.set)
    if a.texture_intensity is not None:
        p["texture_intensity"] = a.texture_intensity
    masks = dict(m.split("=", 1) for m in a.mask or [])
    r = convert(a.image, a.out, p, masks, json.load(open(a.names)) if a.names else None)
    print(json.dumps({k: r[k] for k in ("paths", "svg_mb", "within_budgets", "seconds", "peak_rss_mb", "layers")}
                     | {"valid": r["validation"]["ok"], "stages": {k: ("cached" if v.get("cached") else v.get("seconds")) for k, v in r["stages"].items()}}))


if __name__ == "__main__":
    main()
