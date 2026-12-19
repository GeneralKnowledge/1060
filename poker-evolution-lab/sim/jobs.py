"""SQLite job queue: lease, complete, retry, resume after a crash. One writer (the coordinator process);
workers only compute, so there is no write contention and results are stored atomically."""
from __future__ import annotations

import time


def recover(db, now: float | None = None) -> int:
    """Return running jobs whose lease expired (or all running jobs at start-up) to pending."""
    now = time.time() if now is None else now
    cur = db.con.execute("UPDATE jobs SET status='pending', lease_until=NULL "
                         "WHERE status='running' AND (lease_until IS NULL OR lease_until < ?)", (now,))
    db.con.commit()
    return cur.rowcount


def lease(db, run_id: int | None, n: int, seconds: float = 3600) -> list[int]:
    q = "SELECT job_id FROM jobs WHERE status='pending'" + (" AND run_id=?" if run_id else "") + \
        " ORDER BY job_id LIMIT ?"
    ids = [r[0] for r in db.con.execute(q, ((run_id, n) if run_id else (n,)))]
    until = time.time() + seconds
    db.con.executemany("UPDATE jobs SET status='running', lease_until=?, attempts=attempts+1 WHERE job_id=?",
                       [(until, i) for i in ids])
    db.con.commit()
    return ids


def fail(db, job_id: int, max_attempts: int = 3) -> None:
    att = db.con.execute("SELECT attempts FROM jobs WHERE job_id=?", (job_id,)).fetchone()[0]
    db.con.execute("UPDATE jobs SET status=?, lease_until=NULL WHERE job_id=?",
                   ("failed" if att >= max_attempts else "pending", job_id))
    db.con.commit()
