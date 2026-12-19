"""Exploratory paired screens: SHARINGAN (local, blueprint only) vs E1-A in the same seat, same decks.
Dev seeds; NOT a gate and not a promotion test."""
import json
import sys
import time

sys.path.insert(0, ".")
from tournaments.runner import paired_diff, run_match  # noqa: E402

port = int(sys.argv[1]) if len(sys.argv) > 1 else 8090
decks = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
TABLES = {
    "E1 (soft fixtures)": (24, ["random", "station", "tight", "aggressive", "balanced"]),
    "POP (genome styles)": (25, ["style:tight", "style:aggressive", "style:bluffer", "style:positional", "style:adaptive"]),
    "5 x E1-A": (26, ["mathematical"] * 5),
    "5 x SHARINGAN": (27, [f"sharingan:{port}"] * 5),
}
out = {}
for name, (seed, opps) in TABLES.items():
    t = time.time()
    s = run_match([f"sharingan:{port}"] + opps, decks, seed, workers=4, chunk=50)
    e = run_match(["mathematical"] + opps, decks, seed, workers=4, chunk=50)
    out[name] = {**paired_diff(s, e), "seed": seed, "hands_per_lineup": decks * 6, "seconds": round(time.time() - t)}
    print(name, out[name], flush=True)
json.dump(out, open(f"results/sharingan_screen_{port}.json", "w"), indent=1)
