"""Coordinator + worker pool. Workers run sim.play.run on leased jobs; the coordinator stores results.

    python -m sim.worker --db experience/data/exp.sqlite [--run-id N] [--workers 4] [--max-jobs K]
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import time
import traceback

from experience.db import ExperienceDB
from sim import jobs as q
from sim.play import run


def _do(args):
    job_id, job = args
    try:
        return job_id, run(job), None
    except Exception:  # reported and retried by the coordinator
        return job_id, None, traceback.format_exc()


def drain(db_path: str, run_id: int | None = None, workers: int = 4, max_jobs: int | None = None,
          lease_s: float = 3600, progress: bool = False) -> dict:
    db = ExperienceDB(db_path)
    q.recover(db, now=float("inf"))  # we are the only coordinator: anything 'running' is stale
    done = failed = 0
    t0 = time.time()
    with mp.get_context("fork").Pool(workers) as pool:
        while max_jobs is None or done + failed < max_jobs:
            want = 100_000 if max_jobs is None else max_jobs - done - failed  # lease everything: no batch barrier
            ids = q.lease(db, run_id, want, lease_s)
            if not ids:
                break
            for job_id, res, err in pool.imap_unordered(_do, [(i, db.job(i)) for i in ids]):
                if err:
                    q.fail(db, job_id)
                    failed += 1
                    print(f"job {job_id} failed:\n{err}")
                else:
                    try:
                        db.store(job_id, res)
                        done += 1
                    except Exception:
                        q.fail(db, job_id)
                        failed += 1
                        print(f"job {job_id} store failed:\n{traceback.format_exc()}")
                if progress:
                    print(f"{done} done, {failed} failed, {time.time() - t0:.0f}s", flush=True)
    return {"done": done, "failed": failed, "seconds": round(time.time() - t0, 1), **db.stats()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="experience/data/exp.sqlite")
    ap.add_argument("--run-id", type=int)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--max-jobs", type=int)
    a = ap.parse_args()
    print(drain(a.db, a.run_id, a.workers, a.max_jobs, progress=True))


if __name__ == "__main__":
    main()
