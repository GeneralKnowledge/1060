"""Exact replay: re-run stored jobs and compare every hand digest and the decision content."""
from __future__ import annotations

import random

from sim.play import run


def replay_jobs(db, job_ids) -> dict:
    ok, bad = 0, []
    for jid in job_ids:
        stored = {(d, r): g for d, r, g in db.con.execute(
            "SELECT deck, rotation, digest FROM hands WHERE job_id=?", (jid,))}
        h = db.con.execute("SELECT result_hash FROM jobs WHERE job_id=?", (jid,)).fetchone()[0]
        res = run(db.job(jid))
        again = {(x["deck"], x["rotation"]): x["digest"] for x in res["hands"]}
        n_ok = sum(1 for k, v in stored.items() if again.get(k) == v)
        ok += n_ok
        if n_ok != len(stored) or res["result_hash"] != h:
            bad.append(jid)
    return {"hands_matched": ok, "jobs_mismatched": bad}


def replay_sample(db, n_hands: int, seed: int = 0) -> dict:
    """Replay the jobs containing n randomly drawn stored hands (a hand needs its whole session,
    because opponent models learn within a session)."""
    rows = db.con.execute("SELECT job_id, deck, rotation FROM hands").fetchall()
    pick = random.Random(seed).sample(rows, min(n_hands, len(rows)))
    jobs = sorted({r[0] for r in pick})
    out = replay_jobs(db, jobs)
    out["sampled_hands"] = len(pick)
    out["jobs_replayed"] = len(jobs)
    return out
