"""Gate A check for the living-atlas replay client (spec: "Regional visual prototype", acceptance Gate A).

Runs three realm seeds through the exporter and the Godot client, and writes a report saying, item by item,
what passed and what was seen. Needs a Godot 4.4 binary (GODOT env or --godot) and xvfb-run for the frames.

    python atlas_client/gate_a.py --out build/gate_a            (from history-engine/)
"""
import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENGINE = HERE.parent
NOTICEABLE = ["robbed_on_road", "raid", "raid_repelled", "livestock_stolen", "grain_raided", "protection_offered",
              "protection_ended", "order_outcome", "household_ended"]


def sh(cmd, **kw):
    return subprocess.run(cmd, check=True, capture_output=True, text=True, **kw)


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def export(seed, out):
    sh([sys.executable, "-m", "history_engine.atlas", "--seed", str(seed), "--out", str(out)], cwd=ENGINE)
    return json.loads((out / "world.json").read_text()), json.loads((out / "months.json").read_text())["months"]


def godot(godot_bin, *args):
    cmd = ["xvfb-run", "-a", "-s", "-screen 0 1600x1000x24", godot_bin, "--rendering-driver", "opengl3",
           "--path", str(HERE), "--"] + list(args)
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    errs = [l for l in (r.stdout + r.stderr).splitlines() if "SCRIPT ERROR" in l or "Parse Error" in l]
    if errs:
        raise RuntimeError("\n".join(errs))


def first_notable(months):
    for u in sorted(months, key=int):
        for r in months[u]["records"]:
            if r["kind"] in ("robbed_on_road", "raid", "livestock_stolen"):
                return int(u), r
    return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="build/gate_a")
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--godot", default=os.environ.get("GODOT", "godot"))
    a = ap.parse_args()
    out = (ENGINE / a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    data = HERE / "data"
    keep = out / "_keep"
    keep.mkdir(exist_ok=True)
    for f in ("world.json", "months.json"):
        if (data / f).exists():
            shutil.copy(data / f, keep / f)
    seeds = [int(s) for s in a.seeds.split(",")]
    rep = {"seeds": {}, "items": {}}
    worlds = {}
    try:
        for s in seeds:
            d = out / f"seed{s}"
            w, m = export(s, d)
            worlds[s] = w
            again = out / f"seed{s}_again"
            export(s, again)
            same_data = md5(d / "world.json") == md5(again / "world.json") and md5(d / "months.json") == md5(again / "months.json")
            shutil.rmtree(again)
            for f in ("world.json", "months.json"):
                shutil.copy(d / f, data / f)
            u, rec = first_notable(m)
            unit = u if u is not None else 40
            godot(a.godot, f"--audit={d / 'audit.json'}", f"--unit={unit}")
            audit = json.loads((d / "audit.json").read_text())
            godot(a.godot, f"--shot={out / f'seed{s}-region.png'}", "--view=region", f"--unit={unit}")
            godot(a.godot, f"--shot={out / f'seed{s}-region-again.png'}", "--view=region", f"--unit={unit}")
            same_frame = md5(out / f"seed{s}-region.png") == md5(out / f"seed{s}-region-again.png")
            os.remove(out / f"seed{s}-region-again.png")
            godot(a.godot, f"--shot={out / f'seed{s}-ashby.png'}", "--view=ashby", f"--unit={unit}")
            if rec:
                godot(a.godot, f"--shot={out / f'seed{s}-story.png'}", "--view=cheaping", f"--unit={unit}",
                      f"--story={rec['id']}")
            counts = {}
            for mm in m.values():
                for r in mm["records"]:
                    if r["kind"] in NOTICEABLE:
                        counts[r["kind"]] = counts.get(r["kind"], 0) + 1
            views = list(audit.values())
            rep["seeds"][s] = {
                "same_data_twice": same_data, "same_frame_twice": same_frame,
                "untagged_drawn": max(v["untagged_count"] for v in views),
                "unknown_ids": sorted({i for v in views for i in v["unknown_ids"]}),
                "drawn_with_id": views[0]["tagged"], "drawn_renderer_only": views[0]["renderer_only"],
                "views_agree": all(v["state"] == views[0]["state"] and v["markers"] == views[0]["markers"] for v in views),
                "noticeable": counts, "story_record": rec["id"] if rec else None, "story_unit": unit,
                "objects": len(w["objects"]), "castles": sum(1 for o in w["objects"] if o["kind"] == "castle"),
                "seat_sites": sum(1 for o in w["objects"] if o["kind"] == "seat_site"),
                "missing_listed": [g["what"] for g in w["meta"]["missing"]],
                "unlabelled_objects": [o["id"] for o in w["objects"]
                                       if o.get("provenance") not in w["labels"]["provenance"]
                                       or o.get("coverage") not in w["labels"]["coverage"]],
            }
    finally:
        for f in ("world.json", "months.json"):
            if (keep / f).exists():
                shutil.copy(keep / f, data / f)
        shutil.rmtree(keep, ignore_errors=True)

    # different layouts: places and houses that share an id move between seeds
    diffs = {}
    for i, s in enumerate(seeds):
        for t in seeds[i + 1:]:
            pa = {o["id"]: o["pos"] for o in worlds[s]["objects"] if "pos" in o}
            pb = {o["id"]: o["pos"] for o in worlds[t]["objects"] if "pos" in o}
            common = set(pa) & set(pb)
            moved = [math.dist(pa[k], pb[k]) for k in common]
            diffs[f"{s}-{t}"] = {"shared_ids": len(common), "median_move_m": round(sorted(moved)[len(moved) // 2], 1) if moved else None,
                                 "region_frame_differs": md5(out / f"seed{s}-region.png") != md5(out / f"seed{t}-region.png")}
    rep["layout_differences"] = diffs

    src = (HERE / "main.gd").read_text() + (HERE / "figures.gd").read_text()
    writes = [l.strip() for l in src.splitlines() if "FileAccess.WRITE" in l or "save_png" in l]
    presets = (HERE / "export_presets.cfg").read_text()
    S = rep["seeds"].values()
    rep["items"] = {
        "1 every drawn thing has an id or a renderer-only label, plus coverage":
            all(x["untagged_drawn"] == 0 and not x["unknown_ids"] and not x["unlabelled_objects"] for x in S),
        "2 deterministic: same seed, same data and same frame": all(x["same_data_twice"] and x["same_frame_twice"] for x in S),
        "3 three seeds give different layouts": all(d["median_move_m"] and d["median_move_m"] > 50 and d["region_frame_differs"] for d in diffs.values()),
        "4 events replay and a noticeable event happens unattended": all(x["noticeable"] and x["story_record"] for x in S),
        "5 story cards keep reality, observation, belief and consequence apart": "see seed*-story.png (sections are fixed in code: story())",
        "6 region and settlement views agree": all(x["views_agree"] for x in S),
        "7 desktop and web read the same exports; the client writes no world state":
            'include_filter="data/*.json"' in presets and all("audit" in w_ or "shot" in w_ or "save_png" in w_ for w_ in writes),
        "8 gaps are marked, not faked": all(x["castles"] == 0 and x["missing_listed"] for x in S),
    }
    rep["client_writes"] = writes
    (out / "gate_a.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep["items"], indent=1))
    print(json.dumps(rep["layout_differences"]))


if __name__ == "__main__":
    main()
