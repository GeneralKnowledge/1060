"""Recording overhead, interleaved A/B (3 rounds) so CPU-speed drift affects both sides equally."""
import json
import shutil
import statistics
import sys
import time

sys.path.insert(0, ".")
from experience.db import ExperienceDB  # noqa: E402
from sim import manifest  # noqa: E402
from sim.play import Job  # noqa: E402
from sim.worker import drain  # noqa: E402
from tournaments.runner import run_match  # noqa: E402

L = ["mathematical", "random", "station", "tight", "aggressive", "balanced"]
DECKS, CHUNK = 960, 30
rec, plain = [], []
for r in range(3):
    seed = 10400 + r
    t = time.time()
    run_match(L, DECKS, seed, workers=4, chunk=CHUNK)
    plain.append(time.time() - t)
    shutil.rmtree("/tmp/m3o", ignore_errors=True)
    db = ExperienceDB("/tmp/m3o/exp.sqlite")
    for s in L:
        db.register_agent(s, fingerprint="x")
    rid = db.add_run("train", manifest.build({"gate": "overhead"}, {}))
    for s in range(0, DECKS, CHUNK):
        db.add_job(rid, Job(L, seed, s, s + CHUNK, record=[0]))
    t = time.time()
    drain("/tmp/m3o/exp.sqlite", workers=4)
    rec.append(time.time() - t)
out = {"plain_s": [round(x, 1) for x in plain], "recorded_s": [round(x, 1) for x in rec],
       "overhead_median": round(statistics.median(rec) / statistics.median(plain) - 1, 3)}
print(json.dumps(out))
json.dump(out, open("results/m3b_overhead.json", "w"))
