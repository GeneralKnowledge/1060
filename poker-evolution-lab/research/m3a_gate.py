"""M3a gate: build a small store (dev seeds, E1 lineup, E1-A recorded with teacher K=4) and replay
1,000 randomly drawn stored hands exactly."""
import json
import multiprocessing as mp
import sys
import time

sys.path.insert(0, ".")
from experience.db import ExperienceDB  # noqa: E402
from experience.replay import replay_sample  # noqa: E402
from sim import manifest  # noqa: E402
from sim.play import Job, run  # noqa: E402

L = ["mathematical", "random", "station", "tight", "aggressive", "balanced"]
path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/m3gate/exp.sqlite"
db = ExperienceDB(path)
fp = {s: db.register_agent(s) for s in L}
assert fp["mathematical"].endswith("#5cabe30562e51f0f"), fp
rid = db.add_run("train", manifest.build({"gate": "m3a", "lineup": L}, fp))
jobs = [db.add_job(rid, Job(L, 10200, s, s + 50, record=[0], teacher_k=4)) for s in range(0, 200, 50)]
t = time.time()
with mp.get_context("fork").Pool(4) as pool:
    for jid, res in zip(jobs, pool.map(run, [db.job(j) for j in jobs])):
        db.store(jid, res)
build_s = time.time() - t
t = time.time()
rep = replay_sample(db, 1000, seed=1)
out = {"stats": db.stats(), "content_hash": db.content_hash(), "build_s": round(build_s, 1),
       "replay": rep, "replay_s": round(time.time() - t, 1)}
print(json.dumps(out, indent=1))
json.dump(out, open("results/m3a_gate.json", "w"), indent=1)
