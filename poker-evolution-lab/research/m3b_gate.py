"""M3b gate: same content hash with 1 and 4 workers; a run killed part-way and resumed gives the same
hash; recording overhead vs the plain tournament runner."""
import json
import os
import shutil
import sys
import time

sys.path.insert(0, ".")
from experience.db import ExperienceDB  # noqa: E402
from sim import manifest  # noqa: E402
from sim.play import Job  # noqa: E402
from sim.worker import drain  # noqa: E402
from tournaments.runner import run_match  # noqa: E402

L = ["mathematical", "random", "station", "tight", "aggressive", "balanced"]
FP = {"mathematical": "5cabe30562e51f0f"}
DECKS, CHUNK, SEED = int(os.environ.get("DECKS", 240)), 30, 10300


def build(path):
    if os.path.exists(os.path.dirname(path)):
        shutil.rmtree(os.path.dirname(path))
    os.makedirs(os.path.dirname(path))
    db = ExperienceDB(path)
    for s in L:
        db.register_agent(s, fingerprint=FP.get(s, "fixture"))
    rid = db.add_run("train", manifest.build({"gate": "m3b"}, {}))
    for s in range(0, DECKS, CHUNK):
        db.add_job(rid, Job(L, SEED, s, s + CHUNK, record=[0]))
    return db


out = {}
build("/tmp/m3b/w1/exp.sqlite")
r1 = drain("/tmp/m3b/w1/exp.sqlite", workers=1)
build("/tmp/m3b/w4/exp.sqlite")
r4 = drain("/tmp/m3b/w4/exp.sqlite", workers=4)
build("/tmp/m3b/kill/exp.sqlite")
drain("/tmp/m3b/kill/exp.sqlite", workers=4, max_jobs=3)  # "crash" after 3 jobs
db = ExperienceDB("/tmp/m3b/kill/exp.sqlite")
db.con.execute("UPDATE jobs SET status='running', lease_until=0 WHERE job_id IN "
               "(SELECT job_id FROM jobs WHERE status='pending' LIMIT 2)")  # leases left by a dead coordinator
db.con.commit()
rk = drain("/tmp/m3b/kill/exp.sqlite", workers=4)
hashes = {k: ExperienceDB(f"/tmp/m3b/{k}/exp.sqlite").content_hash() for k in ("w1", "w4", "kill")}
t = time.time()
run_match(L, DECKS, SEED, workers=4, chunk=CHUNK)
plain_s = time.time() - t
out = {"hashes": hashes, "identical": len(set(hashes.values())) == 1, "w1_s": r1["seconds"],
       "w4_s": r4["seconds"], "plain_runner_w4_s": round(plain_s, 1),
       "recording_overhead": round(r4["seconds"] / plain_s - 1, 3), "hands": r4["hands"],
       "decisions": r4["decisions"]}
print(json.dumps(out, indent=1))
json.dump(out, open("results/m3b_gate.json", "w"), indent=1)
