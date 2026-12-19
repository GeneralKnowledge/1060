"""ExperienceDB: SQLite index + npz shards. Guards provenance and the evaluation seed ranges.

Seed ranges: dev 1-449, confirm 450-499 (reserved for PC2 confirmation), heldout 500-999, train >= 1000.
"""
from __future__ import annotations

import json
import os
import sqlite3
import time
from dataclasses import asdict

import numpy as np

from . import shards
from .provenance import fingerprint as probe_fingerprint
from .provenance import provenance_of

SEED_RANGES = {"dev": (1, 449), "confirm": (450, 499), "heldout": (500, 999), "train": (1000, 2**31 - 1)}
SCHEMA = os.path.join(os.path.dirname(__file__), "schema.sql")


class GuardError(Exception):
    """A request that would leak evaluation data into training or mix teachers silently."""


def purpose_of_seed(seed: int) -> str:
    for p, (lo, hi) in SEED_RANGES.items():
        if lo <= seed <= hi:
            return p
    raise ValueError(f"seed {seed} is outside every range")


class ExperienceDB:
    def __init__(self, path: str):
        self.path = path
        self.dir = os.path.dirname(os.path.abspath(path))
        os.makedirs(os.path.join(self.dir, "shards"), exist_ok=True)
        self.con = sqlite3.connect(path, timeout=60)
        self.con.execute("PRAGMA journal_mode=WAL")
        self.con.executescript(open(SCHEMA).read())

    # ---- registration -------------------------------------------------------------------------
    def register_agent(self, spec: str, provenance: str | None = None, fingerprint: str | None = None) -> str:
        row = self.con.execute("SELECT fingerprint, provenance FROM agents WHERE spec=?", (spec,)).fetchone()
        if row and provenance is None:
            return row[0]
        prov = provenance or provenance_of(spec)
        if row:
            if row[1] != prov:
                raise GuardError(f"{spec} already registered as {row[1]}, not {prov}")
            return row[0]
        fp = fingerprint or probe_fingerprint(spec)
        self.con.execute("INSERT INTO agents VALUES (?,?,?)", (spec, fp, prov))
        self.con.commit()
        return fp

    def add_run(self, purpose: str, manifest: dict) -> int:
        cur = self.con.execute("INSERT INTO runs (created, purpose, manifest_json) VALUES (?,?,?)",
                               (time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), purpose,
                                json.dumps(manifest, sort_keys=True)))
        self.con.commit()
        return cur.lastrowid

    def add_job(self, run_id: int, job) -> int:
        purpose = self.con.execute("SELECT purpose FROM runs WHERE run_id=?", (run_id,)).fetchone()[0]
        if purpose_of_seed(job.seed) != purpose:
            raise GuardError(f"seed {job.seed} belongs to {purpose_of_seed(job.seed)}, run is {purpose}")
        has_heldout = any(s.startswith("heldout:") for s in job.lineup)
        if has_heldout and purpose not in ("heldout", "confirm"):
            raise GuardError("held-out opponents only in heldout/confirm runs")
        if any(job.lineup[i].startswith("heldout:") for i in job.record):
            raise GuardError("held-out agents' decisions are never recorded")
        for i in job.record:
            self.register_agent(job.lineup[i])
        rec = json.dumps({"record": job.record, "teacher_k": job.teacher_k, "cfg": asdict(job.cfg),
                          "allow_heldout": job.allow_heldout})
        cur = self.con.execute(
            "INSERT OR IGNORE INTO jobs (run_id, lineup_json, record_json, seed, deck_start, deck_stop) "
            "VALUES (?,?,?,?,?,?)", (run_id, json.dumps(job.lineup), rec, job.seed, job.start, job.stop))
        self.con.commit()
        if cur.rowcount == 0:
            return self.con.execute("SELECT job_id FROM jobs WHERE run_id=? AND lineup_json=? AND record_json=? "
                                    "AND seed=? AND deck_start=?", (run_id, json.dumps(job.lineup), rec,
                                                                    job.seed, job.start)).fetchone()[0]
        return cur.lastrowid

    def job(self, job_id: int):
        from sim.play import Job
        from tournaments.runner import TableConfig
        lineup, rec, seed, a, b = self.con.execute(
            "SELECT lineup_json, record_json, seed, deck_start, deck_stop FROM jobs WHERE job_id=?",
            (job_id,)).fetchone()
        r = json.loads(rec)
        return Job(json.loads(lineup), seed, a, b, r["record"], r["teacher_k"], r["allow_heldout"],
                   TableConfig(**r["cfg"]))

    # ---- results ------------------------------------------------------------------------------
    def store(self, job_id: int, result: dict) -> None:
        """Write a finished job atomically (hands, shards, status). Idempotent for an equal result."""
        row = self.con.execute("SELECT status, result_hash FROM jobs WHERE job_id=?", (job_id,)).fetchone()
        if row[0] == "done":
            if row[1] != result["result_hash"]:
                raise GuardError(f"job {job_id} replay differs: {row[1]} vs {result['result_hash']}")
            return
        job = self.job(job_id)
        paths = []
        with self.con:
            self.con.execute("DELETE FROM hands WHERE job_id=?", (job_id,))
            self.con.execute("DELETE FROM shards WHERE job_id=?", (job_id,))
            self.con.executemany(
                "INSERT INTO hands VALUES (?,?,?,?,?,?)",
                [(job_id, h["deck"], h["rotation"], json.dumps(h["payoffs"]), json.dumps(h["adjusted"]),
                  h["digest"]) for h in result["hands"]])
            for i, cols in result["decisions"].items():
                if not cols:
                    continue
                path = os.path.join("shards", f"job{job_id:07d}_a{i}.npz")
                sha = shards.write(os.path.join(self.dir, path), cols)
                paths.append(path)
                kind = "action_distribution" if "teacher_probs" in cols else "sampled_action"
                self.con.execute("INSERT INTO shards (job_id, lineup_index, agent_spec, target_kind, path, "
                                 "n_rows, sha256) VALUES (?,?,?,?,?,?,?)",
                                 (job_id, i, job.lineup[i], kind, path, len(cols["action"]), sha))
            self.con.execute("UPDATE jobs SET status='done', result_hash=?, lease_until=NULL WHERE job_id=?",
                             (result["result_hash"], job_id))

    # ---- loading for training -----------------------------------------------------------------
    def load(self, teacher: str, target_kind: str = "action_distribution", purposes=("train",),
             allow_mix: list[str] | None = None, confirmation: bool = False) -> dict:
        """Decisions of one teacher (or an explicit allow_mix list), training purposes only by default."""
        specs = [teacher] + list(allow_mix or [])
        if any(p in ("heldout", "confirm") for p in purposes) and not confirmation:
            raise GuardError("held-out/confirmation data is only readable by the confirmation path")
        q = ("SELECT s.path, s.sha256, s.agent_spec, a.fingerprint, a.provenance, r.purpose FROM shards s "
             "JOIN jobs j ON j.job_id=s.job_id JOIN runs r ON r.run_id=j.run_id "
             "JOIN agents a ON a.spec=s.agent_spec WHERE s.target_kind=? ORDER BY s.shard_id")
        rows = [r for r in self.con.execute(q, (target_kind,)) if r[2] in specs and r[5] in purposes]
        provs = {(r[2], r[3], r[4]) for r in rows}
        if len({p[2] for p in provs}) > 1 and not allow_mix:
            raise GuardError(f"mixed provenance {sorted(provs)}")
        if len({p[1] for p in provs if p[0] == teacher}) > 1:
            raise GuardError(f"teacher {teacher} has more than one fingerprint")
        parts = [shards.read(os.path.join(self.dir, r[0]), r[1]) for r in rows]
        if not parts:
            return {}
        out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        out["row_source"] = np.concatenate([np.full(len(p["action"]), r[2]) for p, r in zip(parts, rows)])
        out["provenance"] = sorted(provs)
        return out

    def stats(self) -> dict:
        c = self.con
        return {"runs": c.execute("SELECT COUNT(*) FROM runs").fetchone()[0],
                "jobs": dict(c.execute("SELECT status, COUNT(*) FROM jobs GROUP BY status").fetchall()),
                "hands": c.execute("SELECT COUNT(*) FROM hands").fetchone()[0],
                "decisions": c.execute("SELECT COALESCE(SUM(n_rows),0) FROM shards").fetchone()[0]}

    def content_hash(self) -> str:
        """Hash of all job results in a canonical order: independent of worker count and timing."""
        import hashlib
        h = hashlib.sha256()
        for row in self.con.execute("SELECT lineup_json, seed, deck_start, result_hash FROM jobs "
                                    "ORDER BY lineup_json, seed, deck_start"):
            h.update(json.dumps(row).encode())
        return h.hexdigest()[:24]
