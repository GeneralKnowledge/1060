"""python -m history_engine.atlas --seed 1 [--layout-seed 7] --out build/atlas"""
import argparse
import json

from .export import write

ap = argparse.ArgumentParser(description="Export a realm region run as living-atlas world and month files")
ap.add_argument("--seed", type=int, default=1, help="realm (simulation) seed")
ap.add_argument("--layout-seed", type=int, default=None, help="layout seed (default: the realm seed)")
ap.add_argument("--out", default="build/atlas")
a = ap.parse_args()
print(json.dumps(write(a.out, a.seed, a.layout_seed)))
