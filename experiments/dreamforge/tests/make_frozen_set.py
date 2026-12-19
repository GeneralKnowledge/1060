#!/usr/bin/env python3
"""Jobs for the frozen test set (frozen_set.json) -> ../i2t2i/make_dgl.py -> sd-cli. Only images still missing.

    make_frozen_set.py OUT_DIR JOBS.jsonl [--ids land-01,nat-01] [--size 512] [--steps-file STEPS.txt]
Prints the step count to use (from frozen_set.json). Images are written as OUT_DIR/<id>.png.
"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("jobs")
ap.add_argument("--ids", default="")
ap.add_argument("--size", type=int, default=0, help="override the set's size (dev runs only; the frozen set is 512)")
a = ap.parse_args()
s = json.load(open(os.path.join(HERE, "frozen_set.json")))
os.makedirs(a.out, exist_ok=True)
want = set(filter(None, a.ids.split(",")))
n = 0
with open(a.jobs, "w") as f:
    for im in s["images"]:
        out = os.path.join(os.path.abspath(a.out), im["id"] + ".png")
        if (want and im["id"] not in want) or os.path.exists(out):
            continue
        f.write(json.dumps({"out": out, "prompt": im["prompt"], "width": a.size or s["width"], "height": a.size or s["height"],
                            "seed": im["seed"], "init": "", "strength": 1.0}) + "\n")
        n += 1
print(f"{n} jobs, steps {s['steps']}")
