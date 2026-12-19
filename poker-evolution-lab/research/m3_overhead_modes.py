"""M3 recording overhead by mode, interleaved over rounds so CPU drift hits every mode equally.

  off       : tournament runner, nothing recorded (reference)
  compute   : sim.play jobs with recording (features, exact state) but results discarded (no persistence)
  store_sync: full coordinator: compute + SQLite + shard writes
"""
import json
import multiprocessing as mp
import shutil
import statistics
import sys
import time

sys.path.insert(0, ".")
from experience.db import ExperienceDB  # noqa: E402
from sim import manifest  # noqa: E402
from sim.play import Job, run  # noqa: E402
from sim.worker import drain  # noqa: E402
from tournaments.runner import run_match  # noqa: E402

L = ["mathematical", "random", "station", "tight", "aggressive", "balanced"]
DECKS, CHUNK, ROUNDS = 960, 30, int(sys.argv[1]) if len(sys.argv) > 1 else 3


def _discard(job):
    r = run(job)
    return len(r["hands"])


t = {"off": [], "compute": [], "store_sync": []}
for r in range(ROUNDS):
    seed = 10500 + r
    s = time.time(); run_match(L, DECKS, seed, workers=4, chunk=CHUNK); t["off"].append(time.time() - s)
    s = time.time()
    with mp.get_context("fork").Pool(4) as pool:
        list(pool.imap_unordered(_discard, [Job(L, seed, a, a + CHUNK, record=[0]) for a in range(0, DECKS, CHUNK)]))
    t["compute"].append(time.time() - s)
    shutil.rmtree("/tmp/m3o", ignore_errors=True)
    db = ExperienceDB("/tmp/m3o/exp.sqlite")
    for a in L:
        db.register_agent(a, fingerprint="x")
    rid = db.add_run("train", manifest.build({"gate": "overhead"}, {}))
    for a in range(0, DECKS, CHUNK):
        db.add_job(rid, Job(L, seed, a, a + CHUNK, record=[0]))
    s = time.time(); drain("/tmp/m3o/exp.sqlite", workers=4); t["store_sync"].append(time.time() - s)
med = {k: statistics.median(v) for k, v in t.items()}
per_round = {k: [round(t[k][i] / t["off"][i] - 1, 3) for i in range(ROUNDS)] for k in ("compute", "store_sync")}
out = {"seconds": {k: [round(x, 2) for x in v] for k, v in t.items()},
       "overhead_vs_off": {k: round(med[k] / med["off"] - 1, 3) for k in ("compute", "store_sync")},
       "per_round_overhead": per_round,
       "per_round_median": {k: statistics.median(v) for k, v in per_round.items()},
       "per_round_max": {k: max(v) for k, v in per_round.items()},
       "per_round_stdev": {k: round(statistics.stdev(v), 3) for k, v in per_round.items()},
       "feature_samples": __import__("poker.representation.features", fromlist=["x"]).DEFAULT_SAMPLES,
       "decks": DECKS, "rounds": ROUNDS}
print(json.dumps(out))
json.dump(out, open("results/m3_overhead_modes.json", "w"), indent=1)
