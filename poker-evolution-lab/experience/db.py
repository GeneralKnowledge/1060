"""ExperienceDB: SQLite index + npz shards. Guards provenance and the evaluation seed ranges.

Seed ranges (experience/seeds.py): dev 1-449, confirm 450-499, heldout 500-999, legacy 1000-2999 (used
for tuning and ad-hoc evaluation before M3: refused for new runs), monitor 3000-9999 (in-training
progress evaluation only), train >= 10000.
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
from .provenance import artifact_hash, provenance_of

from .seeds import SEED_RANGES, purpose_of_seed  # noqa: E402,F401
SCHEMA = os.path.join(os.path.dirname(__file__), "schema.sql")


class GuardError(Exception):
    """A request that would leak evaluation data into training or mix teachers silently."""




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
        """Identity = spec + artifact hash (checkpoint file / served blueprint) + behaviour probe, so a
        retrained checkpoint at the same path is a different teacher. Returns the agent key."""
        art = artifact_hash(spec)
        row = self.con.execute("SELECT agent_key, provenance FROM agents WHERE spec=? AND artifact=?",
                               (spec, art)).fetchone()
        if row:
            if provenance is not None and row[1] != provenance:
                raise GuardError(f"{spec} already registered as {row[1]}, not {provenance}")
            return row[0]
        prov = provenance or provenance_of(spec)
        fp = fingerprint or probe_fingerprint(spec)
        key = f"{spec}@{art}#{fp}"
        self.con.execute("INSERT INTO agents (agent_key, spec, artifact, fingerprint, provenance) VALUES (?,?,?,?,?)",
                         (key, spec, art, fp, prov))
        self.con.commit()
        return key

    def add_run(self, purpose: str, manifest: dict) -> int:
        missing = {"code_hash", "git_sha", "git_dirty", "packages"} - set(manifest)
        if missing:
            raise GuardError(f"manifest lacks {sorted(missing)}: build it with sim.manifest.build")
        cur = self.con.execute("INSERT INTO runs (created, purpose, manifest_json) VALUES (?,?,?)",
                               (time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), purpose,
                                json.dumps(manifest, sort_keys=True)))
        self.con.commit()
        return cur.lastrowid

    def add_job(self, run_id: int, job) -> int:
        purpose = self.con.execute("SELECT purpose FROM runs WHERE run_id=?", (run_id,)).fetchone()[0]
        if purpose_of_seed(job.seed) == "legacy":
            raise GuardError(f"seed {job.seed} is in the legacy range 1000-2999 (used before M3); refused")
        if purpose_of_seed(job.seed) != purpose:
            raise GuardError(f"seed {job.seed} belongs to {purpose_of_seed(job.seed)}, run is {purpose}")
        has_heldout = any(s.startswith("heldout:") for s in job.lineup)
        if has_heldout and purpose not in ("heldout", "confirm"):
            raise GuardError("held-out opponents only in heldout/confirm runs")
        if any(job.lineup[i].startswith("heldout:") for i in job.record):
            raise GuardError("held-out agents' decisions are never recorded")
        keys = {i: self.register_agent(job.lineup[i]) for i in job.record}
        rec = json.dumps({"record": job.record, "agent_keys": {str(i): k for i, k in keys.items()}, "teacher_k": job.teacher_k, "cfg": asdict(job.cfg),
                          "allow_heldout": job.allow_heldout, "feature_samples": job.feature_samples})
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
        # jobs stored before the field existed were recorded at 100 equity samples
        return Job(json.loads(lineup), seed, a, b, r["record"], r["teacher_k"], r["allow_heldout"],
                   TableConfig(**r["cfg"]), r.get("feature_samples", 100))

    def job_agent_keys(self, job_id: int) -> dict:
        r = json.loads(self.con.execute("SELECT record_json FROM jobs WHERE job_id=?", (job_id,)).fetchone()[0])
        return {int(i): k for i, k in r["agent_keys"].items()}

    # ---- results ------------------------------------------------------------------------------
    def store(self, job_id: int, result: dict) -> None:
        """Write a finished job atomically (hands, shards, status). Idempotent for an equal result."""
        row = self.con.execute("SELECT status, result_hash FROM jobs WHERE job_id=?", (job_id,)).fetchone()
        if row[0] == "done":
            if row[1] != result["result_hash"]:
                raise GuardError(f"job {job_id} replay differs: {row[1]} vs {result['result_hash']}")
            return
        keys = self.job_agent_keys(job_id)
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
                self.con.execute("INSERT INTO shards (job_id, lineup_index, agent_key, target_kind, path, "
                                 "n_rows, sha256) VALUES (?,?,?,?,?,?,?)",
                                 (job_id, i, keys[i], kind, path, len(cols["action"]), sha))
            self.con.execute("UPDATE jobs SET status='done', result_hash=?, lease_until=NULL WHERE job_id=?",
                             (result["result_hash"], job_id))

    # ---- loading for training -----------------------------------------------------------------
    REPLAY_COLUMNS = ("seed", "deck", "rotation")  # with deck_for they rebuild every player's hole cards

    def load(self, teacher: str, target_kind: str = "action_distribution", purposes=("train",),
             allow_mix: list[str] | None = None, evaluation_only: bool = False,
             replay_ids: bool = False) -> dict:
        """Decisions of one teacher identity (current artifact of `teacher`), from training runs only.
        Other purposes need evaluation_only=True and come back marked not_for_training. Seed/deck/rotation
        columns are dropped unless replay_ids=True, because they would reveal opponents' hole cards."""
        if any(p != "train" for p in purposes) and not evaluation_only:
            raise GuardError(f"purposes {purposes}: only 'train' data is loadable for training")
        keys = {self.register_agent(s) if self._known(s) else None for s in [teacher] + list(allow_mix or [])}
        keys.discard(None)
        q = ("SELECT s.path, s.sha256, s.agent_key, a.provenance, r.purpose, s.job_id, j.record_json FROM shards s "
             "JOIN jobs j ON j.job_id=s.job_id JOIN runs r ON r.run_id=j.run_id "
             "JOIN agents a ON a.agent_key=s.agent_key WHERE s.target_kind=? ORDER BY s.shard_id")
        rows = [r for r in self.con.execute(q, (target_kind,)) if r[2] in keys and r[4] in purposes]
        provs = sorted({(r[2], r[3]) for r in rows})
        if len({p[1] for p in provs}) > 1 and not allow_mix:
            raise GuardError(f"mixed provenance {provs}")
        fs = sorted({json.loads(r[6]).get("feature_samples", 100) for r in rows})
        if len(fs) > 1:
            raise GuardError(f"features recorded with different equity sample counts {fs}; load them separately")
        parts = [shards.read(os.path.join(self.dir, r[0]), r[1]) for r in rows]
        if not parts:
            return {}
        out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]
               if replay_ids or k not in self.REPLAY_COLUMNS}
        out["row_source"] = np.concatenate([np.full(len(p["action"]), r[2]) for p, r in zip(parts, rows)])
        out["row_job"] = np.concatenate([np.full(len(p["action"]), r[5]) for p, r in zip(parts, rows)])
        out["provenance"] = provs
        out["feature_samples"] = fs[0]
        if evaluation_only:
            out["not_for_training"] = True
        return out

    def _known(self, spec: str) -> bool:
        return self.con.execute("SELECT 1 FROM agents WHERE spec=?", (spec,)).fetchone() is not None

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
        for row in self.con.execute("SELECT lineup_json, record_json, seed, deck_start, result_hash FROM jobs "
                                    "ORDER BY lineup_json, record_json, seed, deck_start"):
            h.update(json.dumps(row).encode())
        return h.hexdigest()[:24]
