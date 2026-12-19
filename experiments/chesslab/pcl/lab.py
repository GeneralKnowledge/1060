"""Parallel Compression Lab: candidates, a resource-aware job queue, a successive-elimination
funnel, a leaderboard and a Hall of Fame with lineage. Nothing here knows about chess.

A *pipeline* module (e.g. e1/pcl_e1.py) supplies:
  STAGES   list of {"name", "kind", "metric", "higher": bool, "keep": int per budget,
           "need": {"cpu": n, "ram_mb": m, "gpu": 0|1}, "params": {...}, "seeds": [...],
           "heldout": bool, "gate": callable(metrics) -> (ok, reason) (optional)}
  HANDLERS {kind: callable(lab, candidate, stage, seed, workdir) -> metrics dict}
  BUDGETS  sorted byte budgets; a candidate belongs to the smallest one it fits.
  pool(lab, stage, cand, results) -> metrics   (optional: pool several seeds' results)

Rules the lab enforces, so exploration cannot leak into confirmation:
  * datasets are registered with a SHA-256 and a role ("search" or "heldout"); a job
    refuses to run if a dataset changed since registration;
  * seeds of held-out stages are reserved: an exploration stage that asks for one fails;
  * every candidate in a held-out stage gets the same seeds (matched conditions);
  * the search only proposes candidates; only the last stage's gate puts one in the
    Hall of Fame, with its full evidence and lineage.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import time
import traceback

SCHEMA = """
create table if not exists datasets(name text primary key, path text, sha256 text, role text, added real);
create table if not exists candidates(id integer primary key, population text, parents text, genome text unique,
    bytes integer, budget integer, stage text, status text, note text, created real);
create table if not exists jobs(id integer primary key, cand integer, stage text, kind text, seed integer,
    need text, status text, worker text, started real, finished real, error text, metrics text);
create table if not exists results(cand integer, stage text, metrics text, time real, primary key(cand, stage));
create table if not exists hof(cand integer primary key, budget integer, evidence text, time real);
create table if not exists events(time real, cand integer, what text);
"""


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


class Lab:
    def __init__(self, path, pipeline):
        self.path, self.p = path, pipeline
        self.db = sqlite3.connect(path, check_same_thread=False, isolation_level=None, timeout=60)
        self.db.execute("pragma journal_mode=wal")
        self.db.executescript(SCHEMA)
        self.lock = threading.Lock()
        self.stages = {s["name"]: i for i, s in enumerate(pipeline.STAGES)}
        self.reserved = {sd for s in pipeline.STAGES if s.get("heldout") for sd in s.get("seeds", [])}
        self.reserved |= set(getattr(pipeline, "FINAL_SEEDS", []))
        self.root = os.path.dirname(os.path.abspath(path))

    # --- datasets -------------------------------------------------------------------
    def register_dataset(self, name, path, role):
        assert role in ("search", "heldout")
        old = self.q1("select sha256 from datasets where name=?", name)
        h = sha256(path)
        if old and old[0] != h:
            raise RuntimeError(f"dataset {name} changed since it was registered")
        self.x("insert or ignore into datasets values(?,?,?,?,?)", name, os.path.abspath(path), h, role, time.time())
        return h

    def dataset(self, name, need_role=None):
        row = self.q1("select path, sha256, role from datasets where name=?", name)
        if not row:
            raise RuntimeError(f"dataset {name} is not registered")
        path, h, role = row
        if need_role and role != need_role:
            raise RuntimeError(f"dataset {name} has role {role}, stage needs {need_role}")
        if sha256(path) != h:
            raise RuntimeError(f"dataset {name} changed since it was registered (immutable)")
        return path

    # --- db helpers -----------------------------------------------------------------
    def x(self, sql, *a):
        with self.lock:
            return self.db.execute(sql, a)

    def q(self, sql, *a):
        with self.lock:
            return self.db.execute(sql, a).fetchall()

    def q1(self, sql, *a):
        r = self.q(sql, *a)
        return r[0] if r else None

    def event(self, cand, what):
        self.x("insert into events values(?,?,?)", time.time(), cand, what)

    # --- candidates -----------------------------------------------------------------
    def add_candidate(self, population, genome, parents=(), note=""):
        g = json.dumps(genome, sort_keys=True)
        row = self.q1("select id from candidates where genome=?", g)
        if row:
            return row[0]
        cur = self.x("insert into candidates(population, parents, genome, stage, status, note, created) "
                     "values(?,?,?,?,?,?,?)", population, json.dumps(list(parents)), g,
                     self.p.STAGES[0]["name"], "queued", note, time.time())
        cid = cur.lastrowid
        self.event(cid, f"proposed by population {population}")
        self.submit_stage(cid, self.p.STAGES[0])
        return cid

    def cand(self, cid):
        r = self.q1("select id, population, parents, genome, bytes, budget, stage, status, note from candidates where id=?", cid)
        k = ["id", "population", "parents", "genome", "bytes", "budget", "stage", "status", "note"]
        d = dict(zip(k, r))
        d["genome"], d["parents"] = json.loads(d["genome"]), json.loads(d["parents"])
        return d

    def workdir(self, cid):
        d = os.path.join(self.root, "cand", str(cid))
        os.makedirs(d, exist_ok=True)
        return d

    def lineage(self, cid):
        c = self.cand(cid)
        res = {s: json.loads(m) for s, m in self.q("select stage, metrics from results where cand=?", cid)}
        ev = self.q("select time, what from events where cand=? order by time", cid)
        return {**c, "results": res, "events": [{"t": t, "what": w} for t, w in ev],
                "ancestors": [self.lineage(p) for p in c["parents"] if isinstance(p, int)]}

    # --- jobs -----------------------------------------------------------------------
    def submit_stage(self, cid, st):
        seeds = st.get("seeds") or [None]
        if not st.get("heldout"):
            bad = [s for s in seeds if s in self.reserved]
            if bad:
                raise RuntimeError(f"stage {st['name']} asked for held-out seeds {bad}")
        for sd in seeds:
            self.x("insert into jobs(cand, stage, kind, seed, need, status) values(?,?,?,?,?,?)",
                   cid, st["name"], st["kind"], sd, json.dumps(st.get("need", {"cpu": 1})), "queued")
        self.x("update candidates set stage=?, status='running' where id=?", st["name"], cid)

    def claim(self, worker, free):
        """Take the queued job that fits the free resources; later stages first (finish what is close to done)."""
        with self.lock:
            self.db.execute("begin immediate")
            try:
                rows = self.db.execute("select id, cand, stage, kind, seed, need from jobs where status='queued' order by id").fetchall()
                rows.sort(key=lambda r: -self.stages[r[2]])
                for jid, cid, stage, kind, seed, need in rows:
                    n = json.loads(need)
                    if all(n.get(k, 0) <= free.get(k, 0) for k in ("cpu", "ram_mb", "gpu")):
                        self.db.execute("update jobs set status='running', worker=?, started=? where id=?", (worker, time.time(), jid))
                        self.db.execute("commit")
                        return {"id": jid, "cand": cid, "stage": stage, "kind": kind, "seed": seed, "need": n}
                self.db.execute("commit")
                return None
            except Exception:
                self.db.execute("rollback")
                raise

    def run_job(self, job):
        st = self.p.STAGES[self.stages[job["stage"]]]
        c = self.cand(job["cand"])
        try:
            m = self.p.HANDLERS[job["kind"]](self, c, st, job["seed"], self.workdir(c["id"]))
            self.x("update jobs set status='done', finished=?, metrics=? where id=?", time.time(), json.dumps(m), job["id"])
            if "bytes" in m and c["bytes"] is None:
                b = int(m["bytes"])
                budget = next((x for x in self.p.BUDGETS if b <= x), None)
                self.x("update candidates set bytes=?, budget=? where id=?", b, budget, c["id"])
        except Exception as e:
            self.x("update jobs set status='failed', finished=?, error=? where id=?", time.time(),
                   (repr(e) + "\n" + traceback.format_exc())[-2000:], job["id"])
        self.after_job(c["id"], job["stage"])

    def after_job(self, cid, stage):
        rows = self.q("select status, metrics, seed from jobs where cand=? and stage=?", cid, stage)
        if any(s in ("queued", "running") for s, _, _ in rows):
            return
        if any(s == "failed" for s, _, _ in rows):
            self.x("update candidates set status='failed' where id=?", cid)
            self.event(cid, f"{stage}: a job failed")
            return
        parts = [json.loads(m) for _, m, _ in rows]
        st = self.p.STAGES[self.stages[stage]]
        pool = getattr(self.p, "pool", None)
        m = pool(self, st, self.cand(cid), parts) if (pool and len(parts) > 1) else parts[0]
        self.x("insert or replace into results values(?,?,?,?)", cid, stage, json.dumps(m), time.time())
        self.x("update candidates set status='scored' where id=?", cid)
        self.event(cid, f"{stage}: {st['metric']} = {m.get(st['metric'])}")

    # --- successive elimination ---------------------------------------------------
    def promote(self):
        """For each stage whose cohort is fully scored, keep the best `keep` per budget and send them on."""
        moved = 0
        for i, st in enumerate(self.p.STAGES):
            name = st["name"]
            busy = self.q1("select count(*) from candidates where stage=? and status in ('queued','running')", name)[0]
            if busy:
                continue
            scored = self.q("select c.id, c.budget, c.population, r.metrics from candidates c join results r "
                            "on r.cand=c.id and r.stage=c.stage where c.stage=? and c.status='scored'", name)
            if not scored:
                continue
            # cohorts: per budget, or per (budget, population) so every population's best is compared
            by_budget = {}
            for cid, budget, pop, m in scored:
                key = (budget, pop) if st.get("per_population") else (budget, None)
                by_budget.setdefault(key, []).append((cid, json.loads(m)))
            last = i == len(self.p.STAGES) - 1
            for (budget, _pop), items in by_budget.items():
                key = lambda t: t[1].get(st["metric"], float("-inf") if st.get("higher") else float("inf"))
                items.sort(key=key, reverse=bool(st.get("higher")))
                for rank, (cid, m) in enumerate(items):
                    ok, why = (st["gate"](m) if st.get("gate") else (True, ""))
                    if budget is None:
                        ok, why = False, "larger than every budget"
                    if rank >= st.get("keep", 10 ** 9):
                        ok, why = False, f"rank {rank + 1} in its budget at {name}"
                    if not ok:
                        self.x("update candidates set status='eliminated', note=? where id=?", f"{name}: {why}", cid)
                        self.event(cid, f"eliminated at {name}: {why}")
                    elif last:
                        self.x("update candidates set status='champion' where id=?", cid)
                        self.event(cid, "entered the Hall of Fame")
                        self.x("insert or replace into hof values(?,?,?,?)", cid, budget, json.dumps(self.lineage(cid)), time.time())
                    else:
                        self.submit_stage(cid, self.p.STAGES[i + 1])
                        self.event(cid, f"promoted from {name} (rank {rank + 1} in budget {budget})")
                    moved += 1
        return moved

    # --- views ------------------------------------------------------------------------
    def leaderboard(self):
        out = []
        for cid, pop, budget, b, stage, status, note in self.q(
                "select id, population, budget, bytes, stage, status, note from candidates order by budget, id"):
            res = {s: json.loads(m) for s, m in self.q("select stage, metrics from results where cand=?", cid)}
            out.append({"id": cid, "population": pop, "budget": budget, "bytes": b, "stage": stage,
                        "status": status, "note": note, "results": res})
        return out

    def hall_of_fame(self):
        return [{"cand": c, "budget": b, "evidence": json.loads(e)} for c, b, e in self.q("select cand, budget, evidence from hof")]


def run(lab, slots, poll=1.0, stop_when_idle=True):
    """Worker pool: each free slot claims a fitting job; the funnel advances after every job."""
    # resume: jobs left 'running' by a stopped run go back to the queue
    lab.x("update jobs set status='queued', worker=null, started=null where status='running'")
    free = dict(slots)
    flock = threading.Lock()
    threads = []

    def go(job):
        try:
            lab.run_job(job)
        finally:
            with flock:
                for k, v in job["need"].items():
                    free[k] = free.get(k, 0) + v

    while True:
        lab.promote()
        while True:
            with flock:
                job = lab.claim(f"w{len(threads)}", free)
                if job:
                    for k, v in job["need"].items():
                        free[k] = free.get(k, 0) - v
            if not job:
                break
            t = threading.Thread(target=go, args=(job,), daemon=True)
            t.start()
            threads.append(t)
        threads = [t for t in threads if t.is_alive()]
        if stop_when_idle and not threads:
            lab.promote()
            if not lab.q1("select count(*) from jobs where status in ('queued','running')")[0]:
                return
        time.sleep(poll)
