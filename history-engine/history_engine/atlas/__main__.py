"""python -m history_engine.atlas --seed 1 [--layout-seed 7] --out build/atlas          (the realm region)
python -m history_engine.atlas --village --seed 1 --year 1075 --out build/atlas       (one village, from the village simulation)"""
import argparse
import json

ap = argparse.ArgumentParser(description="Export a run as living-atlas world, month and week files")
ap.add_argument("--village", action="store_true", help="one village from the village simulation (the visual slice)")
ap.add_argument("--seed", type=int, default=1, help="simulation seed")
ap.add_argument("--layout-seed", type=int, default=None, help="layout seed (realm region; default: the seed)")
ap.add_argument("--year", type=int, default=1075, help="village: the year to export (twelve months)")
ap.add_argument("--households", type=int, default=30, help="village: founding households (30 = the completeness gate village)")
ap.add_argument("--day-start", type=int, default=1, help="village: first month (1-12) with day plans")
ap.add_argument("--day-months", type=int, default=1, help="village: months carrying hour-by-hour day plans (~2 MB each)")
ap.add_argument("--out", default="build/atlas")
a = ap.parse_args()
if a.village:
    from .village import write
    print(json.dumps(write(a.out, a.seed, a.year, households=a.households, day_months=a.day_months, day_start=a.day_start)))
else:
    from .export import write
    print(json.dumps(write(a.out, a.seed, a.layout_seed)))
