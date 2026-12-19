"""Workbench: the task tree of a recursive problem solver, kept as a persistent, hash-chained event journal.

The principle (Reuben, 2026-12-15): any request too difficult to solve directly is transformed into smaller requests
until each part can be solved AND verified; verified parts are then assembled and the whole is verified against the
original request. The tree is the computation itself, not a picture drawn afterwards.

What this file guarantees (the rules live in the reducer, apply_event, so even a replayed journal obeys them):

  1. Every task has a definition of done (acceptance: criteria + checks + the verification level it needs) before an
     attempt can start.
  2. A task is done only when its latest attempt passed an evaluation. A failed or abandoned attempt needs a
     diagnosis, and the next attempt needs the problem to have changed shape since then: it was decomposed, a child
     was reopened, a person answered a question, or (wrong_approach) the new approach differs from every approach
     that already failed. An identical retry is refused. "boundary" diagnoses (missing information that nobody can
     give, physical resources, external permissions, unavailable capabilities, impossible) end the task instead of
     subdividing it forever.
  3. Solved tasks stop: nothing can attach to a done task except a reopen from its parent's failed verification.
  4. A parent that was decomposed waits for its children, then makes an "integrate" attempt that is evaluated against
     the parent's own acceptance. The run is done only when the root task is.
  5. Attempts, approaches, evaluations, diagnoses and failed approaches are kept per task (context_for() gives a worker
     what it needs; library() keeps verified solutions for reuse across runs; scale_stats() is the data for adaptive
     task sizes).

Verification levels: verified (an objective check ran and passed: tests, a command, a source check), reviewed (an
independent evaluator judged it against the criteria), unverified (accepted without either; allowed only when the
task's acceptance says so). Results carry their level so the final report can say which parts are which.

Tasks are activities (contracts activity/1.0): act_ ids, the activity states (proposed, queued, running, paused,
done, cancelled, failed), to_activity() and request_metadata() for serve.py. "Waiting" is a queued task with a
non-empty blocked_on list (dependencies or its own children).

Every change is one event appended to the run's chain and applied to the current-state tables in one SQLite
transaction (BEGIN IMMEDIATE, so threads and processes share one file safely; readers use WAL). Derived events
(unblocking, cascading cancels, budget overruns) are written as ordinary entries by the same call; replay() only
applies, never derives, and must reproduce the live tables exactly. Standard library only; Python 3.10+.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

SCHEMA_VERSION = "workbench/0.1"
GENESIS = "0" * 64

TASK_STATES = ("proposed", "queued", "running", "paused", "done", "cancelled", "failed")   # activity/1.0
TERMINAL = ("done", "cancelled", "failed")
OPEN = ("proposed", "queued", "running", "paused")
ACTOR_KINDS = ("model", "person", "runtime", "scheduler")   # common/1.0 actor.kind
SIZES = ("xs", "s", "m", "l", "xl")
LEVELS = ("unverified", "reviewed", "verified")           # ordered: a stronger level satisfies a weaker requirement
CHECK_KINDS = ("test", "command", "source_check", "editorial", "feasibility", "review", "assert", "person")
OBJECTIVE_CHECKS = ("test", "command", "assert")      # what the runtime itself can run (checks.py)
TRUSTED_RUNNERS = ("runtime_assert", "sandbox")         # evidence that can make a result 'verified'
BUDGET_LIMITS = ("max_tokens", "max_runtime_s")         # once hit, no new attempts in the run
ATTEMPT_KINDS = ("solve", "integrate")
CLAIMS = ("solved", "unsolved")
# Diagnosis kinds and what has to happen next (enforced): the user's failure kinds plus wrong_approach.
DIAGNOSES = {
    "too_large":                 "decompose",     # too much work: split into smaller tasks
    "missing_knowledge":         "decompose",     # add a research child, then try again with what it found
    "missing_information":       "ask",           # ask the person (or inspect the project: a child task)
    "implementation_difficulty": "decompose",     # isolate the failing operation in its own child
    "failed_verification":       "reopen",        # integration failed: send the specific failing child back
    "wrong_approach":            "new_approach",  # same task, a different approach than every failed one
    "boundary":                  "stop",          # cannot be done with available resources: explain, don't subdivide
}
BOUNDARIES = ("information", "physical", "permission", "capability", "impossible")
FINDING_KINDS = ("fact", "claim", "error", "question", "decision")

DEFAULT_LIMITS = {
    "max_depth": 5,             # root = depth 0
    "max_tasks": 64,
    "max_children": 8,          # direct children of one task
    "max_agents": 4,
    "max_attempts": 4,          # attempts on one task (each must follow a shape change)
    "max_tokens": 600_000,      # prompt + generated tokens, whole run
    "max_task_tokens": 60_000,
    "max_runtime_s": 4 * 3600,
}

# event type -> data keys that must be present (the envelope is in schemas/workbench.schema.json)
EVENTS = {
    "run_created":         ("goal", "limits", "root_task_id"),
    "run_finished":        ("outcome",),
    "task_created":        ("title", "role", "depth"),
    "subtask_requested":   ("title", "role", "depth"),
    "task_accepted":       (),
    "task_rejected":       ("reason",),
    "acceptance_set":      ("acceptance",),
    "agent_registered":    ("agent_id", "role"),
    "agent_assigned":      ("agent_id",),
    "agent_released":      ("agent_id",),
    "task_started":        (),
    "attempt_started":     ("attempt", "kind", "approach"),
    "progress":            ("summary",),
    "finding_published":   ("finding_id", "kind", "text"),
    "artifact_created":    ("artifact_id", "path", "sha256", "bytes"),
    "model_call":          ("request_id", "tokens_in", "tokens_out"),
    "tool_call":           ("call_id", "tool", "status"),
    "attempt_finished":    ("attempt", "claim", "summary"),
    "evaluation":          ("attempt", "passed", "level", "checks"),
    "diagnosis":           ("attempt", "kind", "explanation"),
    "decomposed":          ("children", "reason"),
    "question_asked":      ("question",),
    "question_answered":   ("answer",),
    "task_reopened":       ("reason", "by_task"),
    "task_requeued":       ("reason", "waiting_on"),
    "dependency_blocked":  ("waiting_on",),
    "dependency_resolved": ("resolved",),
    "dependency_failed":   ("failed",),
    "dependency_dropped":  ("dropped", "reason"),
    "task_paused":         (),
    "task_resumed":        (),
    "task_completed":      ("summary", "level"),
    "task_failed":         ("error", "reason_kind"),
    "task_retried":        ("reason",),
    "task_cancelled":      ("reason",),
    "stall_detected":      ("idle_s",),
    "limit_reached":       ("limit", "value", "max"),
    "intervention":        ("text",),
}

# task events: states the task must be in, and the state after (None = unchanged)
TRANSITIONS = {
    "task_accepted":      (("proposed",), "queued"),
    "task_rejected":      (("proposed",), "cancelled"),
    "acceptance_set":     (OPEN, None),
    "agent_assigned":     (("queued",), None),
    "agent_released":     (("queued", "paused"), None),
    "task_started":       (("queued",), "running"),
    "attempt_started":    (("running",), None),
    "progress":           (("running",), None),
    "finding_published":  (("running", "paused"), None),
    "artifact_created":   (OPEN, None),       # queued: e.g. a person seeding the root's workspace
    "model_call":         (OPEN, None),       # e.g. a brain deciding about a failed dependency of a queued task
    "tool_call":          (("running", "paused"), None),
    "attempt_finished":   (("running",), None),
    "evaluation":         (("running",), None),
    "diagnosis":          (("running",), None),
    "decomposed":         (("running",), "queued"),
    "question_asked":     (("running",), "paused"),
    "question_answered":  (("paused",), "queued"),
    "task_reopened":      (("done",), "queued"),
    "task_requeued":      (("running",), "queued"),
    "dependency_blocked": (("proposed", "queued"), None),
    "dependency_resolved": (("proposed", "queued"), None),
    "dependency_failed":  (("proposed", "queued"), None),
    "dependency_dropped": (("proposed", "queued"), None),
    "task_paused":        (("running",), "paused"),
    "task_resumed":       (("paused",), "running"),
    "task_completed":     (("running",), "done"),
    "task_failed":        (("queued", "running", "paused"), "failed"),
    "task_retried":       (("failed",), "queued"),
    "task_cancelled":     (OPEN, "cancelled"),
    "stall_detected":     (("running", "paused"), None),
}

TEXT_MAX = {"summary": 2000, "text": 4000, "reason": 500, "error": 1000, "goal": 4000, "title": 200,
            "brief": 4000, "approach": 1000, "explanation": 2000, "question": 1000, "answer": 2000}
ARTIFACT_MAX_BYTES = 4 * 1024 * 1024

DDL = """
CREATE TABLE IF NOT EXISTS events(
    run_id TEXT NOT NULL, seq INTEGER NOT NULL, at_ms INTEGER NOT NULL, type TEXT NOT NULL,
    actor_kind TEXT NOT NULL, actor_id TEXT NOT NULL, task_id TEXT, data TEXT NOT NULL,
    prev_hash TEXT NOT NULL, hash TEXT NOT NULL, PRIMARY KEY(run_id, seq));
CREATE INDEX IF NOT EXISTS events_task ON events(run_id, task_id, seq);
CREATE TABLE IF NOT EXISTS runs(
    run_id TEXT PRIMARY KEY, goal TEXT NOT NULL, state TEXT NOT NULL, root_task_id TEXT NOT NULL,
    created_at_ms INTEGER NOT NULL, updated_at_ms INTEGER NOT NULL, ended_at_ms INTEGER,
    limits TEXT NOT NULL, tokens INTEGER NOT NULL DEFAULT 0, limits_hit TEXT NOT NULL DEFAULT '[]',
    outcome_summary TEXT, result_artifact TEXT, last_seq INTEGER NOT NULL, last_hash TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS tasks(
    task_id TEXT PRIMARY KEY, run_id TEXT NOT NULL, parent_id TEXT, depth INTEGER NOT NULL, ordinal INTEGER NOT NULL,
    title TEXT NOT NULL, brief TEXT NOT NULL, role TEXT NOT NULL, size TEXT, state TEXT NOT NULL,
    class TEXT NOT NULL, priority TEXT NOT NULL, rank INTEGER NOT NULL, acceptance TEXT,
    deps TEXT NOT NULL, blocked_on TEXT NOT NULL, failed_deps TEXT NOT NULL DEFAULT '[]',
    children TEXT NOT NULL DEFAULT '[]', dropped TEXT NOT NULL DEFAULT '[]', agent_id TEXT, progress TEXT, summary TEXT, level TEXT,
    error TEXT, reason_kind TEXT, cancel_reason TEXT, question TEXT,
    attempts INTEGER NOT NULL DEFAULT 0, open_attempt INTEGER NOT NULL DEFAULT 0, last_passed INTEGER,
    last_diagnosis TEXT, shape_changed INTEGER NOT NULL DEFAULT 0, failed_approaches TEXT NOT NULL DEFAULT '[]',
    retries INTEGER NOT NULL DEFAULT 0, tokens INTEGER NOT NULL DEFAULT 0,
    requests TEXT NOT NULL DEFAULT '[]', tool_calls TEXT NOT NULL DEFAULT '[]',
    created_at_ms INTEGER NOT NULL, started_at_ms INTEGER, ended_at_ms INTEGER,
    last_event_ms INTEGER NOT NULL, stalled INTEGER NOT NULL DEFAULT 0);
CREATE INDEX IF NOT EXISTS tasks_run ON tasks(run_id, ordinal);
CREATE TABLE IF NOT EXISTS attempts(
    run_id TEXT NOT NULL, task_id TEXT NOT NULL, n INTEGER NOT NULL, kind TEXT NOT NULL, approach TEXT NOT NULL,
    agent_id TEXT, role TEXT NOT NULL, size TEXT, depth INTEGER NOT NULL,
    started_at_ms INTEGER NOT NULL, ended_at_ms INTEGER, claim TEXT, summary TEXT, tokens INTEGER NOT NULL DEFAULT 0,
    passed INTEGER, level TEXT, checks TEXT, evaluator TEXT, diagnosis TEXT, boundary TEXT, explanation TEXT,
    aborted INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY(task_id, n));
CREATE TABLE IF NOT EXISTS agents(
    agent_id TEXT PRIMARY KEY, run_id TEXT NOT NULL, role TEXT NOT NULL, state TEXT NOT NULL, task_id TEXT,
    tasks_done INTEGER NOT NULL DEFAULT 0, registered_at_ms INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS findings(
    finding_id TEXT PRIMARY KEY, run_id TEXT NOT NULL, task_id TEXT NOT NULL, attempt INTEGER NOT NULL,
    kind TEXT NOT NULL, text TEXT NOT NULL, text_sha256 TEXT NOT NULL, refs TEXT NOT NULL, confidence REAL,
    at_ms INTEGER NOT NULL);
CREATE INDEX IF NOT EXISTS findings_run ON findings(run_id, at_ms);
CREATE TABLE IF NOT EXISTS artifacts(
    artifact_id TEXT PRIMARY KEY, run_id TEXT NOT NULL, task_id TEXT NOT NULL, attempt INTEGER NOT NULL,
    path TEXT NOT NULL, kind TEXT NOT NULL, sha256 TEXT NOT NULL, bytes INTEGER NOT NULL, version INTEGER NOT NULL,
    summary TEXT, at_ms INTEGER NOT NULL);
CREATE INDEX IF NOT EXISTS artifacts_run ON artifacts(run_id, path, version);
"""
PROJECTION = ("runs", "tasks", "attempts", "agents", "findings", "artifacts")


class WorkbenchError(Exception):
    pass


class IllegalTransition(WorkbenchError):
    pass


class LimitReached(WorkbenchError):
    def __init__(self, limit, value, maximum):
        super().__init__(f"limit {limit}: {value} > {maximum}")
        self.limit, self.value, self.max = limit, value, maximum


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_hex(b):
    return hashlib.sha256(b if isinstance(b, bytes) else b.encode()).hexdigest()


def new_id(prefix):
    return f"{prefix}_{uuid.uuid4().hex[:16]}"


def now_ms():
    return time.time_ns() // 1_000_000


def actor(kind, ident):
    assert kind in ACTOR_KINDS, kind
    return (kind, str(ident)[:128])


PERSON = actor("person", "user")
RUNTIME = actor("runtime", "workbench")


def norm_approach(text):
    """Two approaches are 'the same' if they match after lowercasing and collapsing punctuation and spaces."""
    return " ".join(re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).split())


def check_acceptance(acc):
    """{"criteria": str, "checks": [{"kind", "spec"}], "level": unverified|reviewed|verified}"""
    if not isinstance(acc, dict) or not isinstance(acc.get("criteria"), str) or not acc["criteria"].strip():
        raise WorkbenchError("acceptance needs non-empty 'criteria' (the task's definition of done)")
    bad = set(acc) - {"criteria", "checks", "level"}
    if bad:
        raise WorkbenchError(f"acceptance: unknown keys {sorted(bad)}")
    checks = acc.get("checks", [])
    if not isinstance(checks, list) or any(not isinstance(c, dict) or c.get("kind") not in CHECK_KINDS
                                           or not str(c.get("spec", "")).strip() for c in checks):
        raise WorkbenchError(f"acceptance checks: each needs kind in {CHECK_KINDS} and a spec")
    level = acc.get("level", "reviewed")
    if level not in LEVELS:
        raise WorkbenchError(f"acceptance level must be one of {LEVELS}")
    if level == "verified" and not any(c["kind"] in OBJECTIVE_CHECKS for c in checks):
        raise WorkbenchError(f"level 'verified' needs a check the runtime can run: {OBJECTIVE_CHECKS}")
    return {"criteria": acc["criteria"][:2000], "checks": [{"kind": c["kind"], "spec": str(c["spec"])[:1000]}
                                                            for c in checks][:12], "level": level}


def _clip(data):
    out = {}
    for k, v in data.items():
        if isinstance(v, str) and k in TEXT_MAX and len(v) > TEXT_MAX[k]:
            v = v[:TEXT_MAX[k] - 1] + "…"
        out[k] = v
    return out


def event_hash(ev):
    """ev: the wire record without 'hash'."""
    return sha256_hex(canonical(ev))


def safe_relpath(p):
    """A path inside the run workspace: relative, normalised, no '..', no hidden parts."""
    if not isinstance(p, str) or not p or len(p) > 200 or "\x00" in p or "\\" in p:
        raise WorkbenchError(f"bad artifact path {p!r}")
    if p.startswith("/") or re.match(r"^[A-Za-z]:", p):
        raise WorkbenchError(f"artifact path must be relative: {p!r}")
    parts = [x for x in p.split("/") if x not in ("", ".")]
    if not parts or any(x == ".." for x in parts) or any(x.startswith(".") for x in parts):
        raise WorkbenchError(f"artifact path not allowed: {p!r}")
    return "/".join(parts)


class Workbench:
    """root/: workbench.sqlite plus runs/<run_id>/workspace/ (the shared workspace results are published to)."""

    def __init__(self, root, clock=now_ms):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.db_path = self.root / "workbench.sqlite"
        self.clock = clock
        self._local = threading.local()
        con = self._con()
        con.execute("PRAGMA journal_mode=WAL")
        con.executescript(DDL)

    # ------------------------------------------------------------------ plumbing
    def _con(self):
        con = getattr(self._local, "con", None)
        if con is None:
            con = sqlite3.connect(str(self.db_path), timeout=60, isolation_level=None, check_same_thread=False)
            con.row_factory = sqlite3.Row
            con.execute("PRAGMA synchronous=NORMAL")
            con.execute("PRAGMA busy_timeout=60000")
            self._local.con = con
        return con

    @contextmanager
    def _tx(self):
        con = self._con()
        con.execute("BEGIN IMMEDIATE")
        try:
            yield con
            con.execute("COMMIT")
        except BaseException:
            con.execute("ROLLBACK")
            raise

    def workspace(self, run_id):
        return self.root / "runs" / run_id / "workspace"

    def _emit(self, con, run_id, etype, act, task_id=None, **data):
        """Append one event to the run's chain and apply it (inside the caller's transaction)."""
        assert etype in EVENTS, etype
        missing = [k for k in EVENTS[etype] if k not in data]
        if missing:
            raise WorkbenchError(f"{etype}: missing {missing}")
        data = _clip({k: v for k, v in data.items() if v is not None})
        if etype == "run_created":
            seq, prev = 1, GENESIS
        else:
            r = con.execute("SELECT last_seq, last_hash FROM runs WHERE run_id=?", (run_id,)).fetchone()
            if r is None:
                raise WorkbenchError(f"unknown run {run_id}")
            seq, prev = r["last_seq"] + 1, r["last_hash"]
        ev = {"schema": SCHEMA_VERSION, "run_id": run_id, "seq": seq, "at_ms": int(self.clock()), "type": etype,
              "actor": {"kind": act[0], "id": act[1]}, "data": data, "prev_hash": prev}
        if task_id:
            ev["task_id"] = task_id
        ev["hash"] = event_hash(ev)
        apply_event(con, ev)
        con.execute("INSERT INTO events VALUES(?,?,?,?,?,?,?,?,?,?)",
                    (run_id, seq, ev["at_ms"], etype, act[0], act[1], task_id, canonical(data), prev, ev["hash"]))
        return ev

    def _do(self, run_id, fn):
        """Run fn(con) in a write transaction on an open run. LimitReached raised inside fn is journaled first:
        fn returns ('refuse', limit, value, max, task_id, extra) to have the refusal committed, then raised."""
        with self._tx() as con:
            self._open_run(con, run_id)
            out = fn(con)
            if isinstance(out, tuple) and out and out[0] == "refuse":
                _, lim, val, mx, tid, extra = out
                self._emit(con, run_id, "limit_reached", RUNTIME, tid, limit=lim, value=val, max=mx, **extra)
                refused = (lim, val, mx)
            else:
                refused = None
        if refused:
            raise LimitReached(*refused)
        return out

    def _task(self, con, task_id):
        r = con.execute("SELECT * FROM tasks WHERE task_id=?", (task_id,)).fetchone()
        if r is None:
            raise WorkbenchError(f"unknown task {task_id}")
        return r

    def _run(self, con, run_id):
        r = con.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
        if r is None:
            raise WorkbenchError(f"unknown run {run_id}")
        return r

    def _open_run(self, con, run_id):
        r = self._run(con, run_id)
        if r["state"] != "running":
            raise IllegalTransition(f"run {run_id} is {r['state']}")
        return r

    def _limits(self, con, run_id):
        return json.loads(self._run(con, run_id)["limits"])

    # ------------------------------------------------------------------ runs
    def create_run(self, goal, acceptance=None, limits=None, act=PERSON):
        """A run and its root task (depth 0, role coordinator). acceptance: what result the person actually needs;
        if not given here, the coordinator must set it (set_acceptance) before the root's first attempt."""
        lim = dict(DEFAULT_LIMITS)
        for k, v in (limits or {}).items():
            if k not in DEFAULT_LIMITS:
                raise WorkbenchError(f"unknown limit {k}")
            lim[k] = int(v)
        acc = check_acceptance(acceptance) if acceptance is not None else None
        run_id, root = new_id("run"), new_id("act_wb")
        with self._tx() as con:
            self._emit(con, run_id, "run_created", act, goal=goal, limits=lim, root_task_id=root)
            self._emit(con, run_id, "task_created", act, root, title=goal[:200], brief=goal, role="coordinator",
                       depth=0, parent_id=None, deps=[], cls="initiative", priority="background", rank=0,
                       acceptance=acc)
        self.workspace(run_id).mkdir(parents=True, exist_ok=True)
        return run_id, root

    def finish_run(self, run_id, outcome, summary="", result_artifact=None, act=RUNTIME):
        """done: only when the root task is done (its final verification passed). failed / cancelled: everything
        still open is cancelled first."""
        if outcome not in ("done", "failed", "cancelled"):
            raise WorkbenchError(f"bad outcome {outcome}")

        def fn(con):
            run = self._run(con, run_id)
            live = con.execute("SELECT task_id FROM tasks WHERE run_id=? AND state IN "
                               "('proposed','queued','running','paused') ORDER BY depth DESC, ordinal",
                               (run_id,)).fetchall()
            if outcome == "done":
                if self._task(con, run["root_task_id"])["state"] != "done":
                    raise IllegalTransition("the root task is not done: the original request is not verified")
                if live:
                    raise IllegalTransition(f"{len(live)} task(s) still open")
            for r in live:
                self._emit(con, run_id, "task_cancelled", RUNTIME, r["task_id"], reason=f"run {outcome}")
            self._emit(con, run_id, "run_finished", act, outcome=outcome, summary=summary,
                       result_artifact=result_artifact)
        self._do(run_id, fn)

    # ------------------------------------------------------------------ building the tree
    def _child_spec(self, con, run_id, parent, spec, ids_by_key):
        """Validate one child spec of add_tasks/decompose; returns (task_id, data, deps) or a refusal tuple."""
        title = spec.get("title", "").strip()
        if not title:
            raise WorkbenchError("a task needs a title")
        acc = check_acceptance(spec.get("acceptance"))
        size = spec.get("size")
        if size is not None and size not in SIZES:
            raise WorkbenchError(f"size must be one of {SIZES}")
        deps = []
        for d in spec.get("deps", []):
            d = ids_by_key.get(d, d)
            t = self._task(con, d)
            if t["run_id"] != run_id:
                raise WorkbenchError(f"dependency {d} belongs to another run")
            deps.append(d)
        data = dict(title=title, brief=spec.get("brief", ""), role=spec.get("role", "worker"), depth=parent["depth"] + 1,
                    parent_id=parent["task_id"], deps=list(dict.fromkeys(deps)), cls=spec.get("cls", "research"),
                    priority=spec.get("priority", "background"), rank=int(spec.get("rank", 0)), acceptance=acc,
                    size=size)
        return data

    def _create_children(self, con, run_id, parent_id, specs, act, proposed=False):
        lim = self._limits(con, run_id)
        parent = self._task(con, parent_id)
        if parent["run_id"] != run_id:
            raise WorkbenchError("parent belongs to another run")
        n = con.execute("SELECT COUNT(*) FROM tasks WHERE run_id=?", (run_id,)).fetchone()[0]
        kids = len(json.loads(parent["children"]))
        for name, value in (("max_depth", parent["depth"] + 1), ("max_tasks", n + len(specs)),
                            ("max_children", kids + len(specs))):
            if value > lim[name]:
                return ("refuse", name, value, lim[name], parent_id, {"refused": [s.get("title", "") for s in specs]})
        ids, ids_by_key = [], {}
        datas = []
        for s in specs:
            tid = new_id("act_wb")
            if s.get("key"):
                ids_by_key[s["key"]] = tid
            datas.append((tid, s))
        for tid, s in datas:
            data = self._child_spec(con, run_id, parent, s, ids_by_key)
            self._emit(con, run_id, "subtask_requested" if proposed else "task_created", act, tid, **data)
            self._block_on(con, run_id, tid, data["deps"])
            ids.append(tid)
        return ids

    def add_tasks(self, run_id, parent_id, specs, act=RUNTIME, proposed=False):
        """Add children to a task without changing its state (e.g. a planner laying out work up front, or an agent
        asking for help: proposed=True, which waits for accept_task/reject_task). Each spec: title, acceptance,
        optional brief, role, size, deps (task ids or 'key's of siblings in the same call), cls, priority, rank, key.
        Returns the new task ids. Over a limit: limit_reached is journaled and LimitReached raised; nothing added."""
        return self._do(run_id, lambda con: self._create_children(con, run_id, parent_id, specs, act, proposed))

    def decompose(self, run_id, task_id, specs, reason, act=RUNTIME):
        """The task is replaced, for now, by children: they are created, the task goes back to queued, waiting on
        them, and its agent is freed. When they are done it becomes ready for an 'integrate' attempt."""
        def fn(con):
            t = self._task(con, task_id)
            if t["open_attempt"]:
                raise IllegalTransition(f"attempt {t['attempts']} on {task_id} is still open")
            ids = self._create_children(con, run_id, task_id, specs, act)
            if isinstance(ids, tuple):
                return ids
            self._emit(con, run_id, "decomposed", act, task_id, children=ids, reason=reason)
            return ids
        return self._do(run_id, fn)

    def _block_on(self, con, run_id, tid, deps):
        if not deps:
            return
        q = f"SELECT task_id, state FROM tasks WHERE task_id IN ({','.join('?' * len(deps))})"
        states = {r["task_id"]: r["state"] for r in con.execute(q, deps)}
        waiting = [d for d in deps if states[d] != "done"]
        if waiting:
            self._emit(con, run_id, "dependency_blocked", RUNTIME, tid, waiting_on=waiting)
        failed = [d for d in deps if states[d] in ("failed", "cancelled")]
        if failed:
            self._emit(con, run_id, "dependency_failed", RUNTIME, tid, failed=failed)

    def set_acceptance(self, run_id, task_id, acceptance, act=RUNTIME):
        acc = check_acceptance(acceptance)
        self._do(run_id, lambda con: self._emit(con, run_id, "acceptance_set", act, task_id, acceptance=acc))

    def accept_task(self, run_id, task_id, act=RUNTIME):
        self._do(run_id, lambda con: self._emit(con, run_id, "task_accepted", act, task_id))

    def reject_task(self, run_id, task_id, reason, act=RUNTIME):
        self._do(run_id, lambda con: self._emit(con, run_id, "task_rejected", act, task_id, reason=reason))

    # ------------------------------------------------------------------ agents
    def register_agent(self, run_id, role, act=RUNTIME):
        """A logical agent (one conversation slot on the shared engine), not a model copy."""
        aid = new_id("agt")

        def fn(con):
            lim = self._limits(con, run_id)["max_agents"]
            n = con.execute("SELECT COUNT(*) FROM agents WHERE run_id=?", (run_id,)).fetchone()[0]
            if n + 1 > lim:
                return ("refuse", "max_agents", n + 1, lim, None, {"refused": role})
            self._emit(con, run_id, "agent_registered", act, None, agent_id=aid, role=role)
        self._do(run_id, fn)
        return aid

    def assign(self, run_id, task_id, agent_id, act=RUNTIME):
        self._do(run_id, lambda con: self._emit(con, run_id, "agent_assigned", act, task_id, agent_id=agent_id))

    def release_agent(self, run_id, task_id, act=RUNTIME):
        def fn(con):
            t = self._task(con, task_id)
            if not t["agent_id"]:
                raise IllegalTransition(f"task {task_id} has no agent")
            self._emit(con, run_id, "agent_released", act, task_id, agent_id=t["agent_id"])
        self._do(run_id, fn)

    def start(self, run_id, task_id, act=RUNTIME):
        self._do(run_id, lambda con: self._emit(con, run_id, "task_started", act, task_id))

    # ------------------------------------------------------------------ attempts
    def begin_attempt(self, run_id, task_id, approach, kind=None, act=RUNTIME):
        """Start attempt n+1. kind defaults to 'integrate' when the task has children (all done), else 'solve'.
        Refused unless the task has acceptance criteria and, after a failure, the problem has changed shape."""
        def fn(con):
            t = self._task(con, task_id)
            run = self._run(con, run_id)
            lims, hit = json.loads(run["limits"]), json.loads(run["limits_hit"])
            for h in hit:
                if h in BUDGET_LIMITS or h == f"max_task_tokens:{task_id}":
                    name = h.split(":")[0]
                    return ("refuse", name, "exhausted", lims[name], task_id, {"refused": "new attempt"})
            lim = lims["max_attempts"]
            if t["attempts"] + 1 > lim:
                return ("refuse", "max_attempts", t["attempts"] + 1, lim, task_id, {})
            k = kind or ("integrate" if json.loads(t["children"]) and t["last_diagnosis"] in
                         (None, "too_large", "implementation_difficulty", "failed_verification") else "solve")
            self._emit(con, run_id, "attempt_started", act, task_id, attempt=t["attempts"] + 1, kind=k,
                       approach=approach, agent_id=t["agent_id"])
            return t["attempts"] + 1
        return self._do(run_id, fn)

    def progress(self, run_id, task_id, summary, pct=None, act=RUNTIME):
        self._do(run_id, lambda con: self._emit(con, run_id, "progress", act, task_id, summary=summary,
                                                pct=None if pct is None else max(0, min(100, int(pct)))))

    def publish_finding(self, run_id, task_id, text, kind="fact", refs=(), confidence=None, act=RUNTIME):
        """Something other tasks can build on. refs: finding/artifact ids, file paths or URLs it rests on."""
        if kind not in FINDING_KINDS:
            raise WorkbenchError(f"bad finding kind {kind}")
        fid = new_id("fnd")
        self._do(run_id, lambda con: self._emit(
            con, run_id, "finding_published", act, task_id, finding_id=fid, kind=kind, text=text,
            refs=[str(r)[:300] for r in refs][:20], confidence=None if confidence is None else round(float(confidence), 3)))
        return fid

    def write_artifact(self, run_id, task_id, path, content, kind="file", summary="", act=RUNTIME):
        """Write a file into the run's shared workspace and journal it (agents get this, not raw filesystem
        access). Rewriting a path makes a new version; the journal keeps every version's hash."""
        rel = safe_relpath(path)
        body = content.encode() if isinstance(content, str) else bytes(content)
        if len(body) > ARTIFACT_MAX_BYTES:
            raise WorkbenchError(f"artifact too large: {len(body)} bytes")
        aid = new_id("art")

        def fn(con):   # the write lock also serialises file writes to one path
            t = self._task(con, task_id)
            if t["state"] not in ("running", "paused") and act[0] != "person":
                raise IllegalTransition(f"task {task_id} is {t['state']}")
            dest = self.workspace(run_id) / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(f".{dest.name}.{aid}.tmp")
            tmp.write_bytes(body)
            os.replace(tmp, dest)
            self._emit(con, run_id, "artifact_created", act, task_id, artifact_id=aid, path=rel,
                       sha256=sha256_hex(body), bytes=len(body), kind=kind, summary=summary or None)
        self._do(run_id, fn)
        return aid

    def read_artifact(self, run_id, path):
        return (self.workspace(run_id) / safe_relpath(path)).read_bytes()

    def record_model_call(self, run_id, task_id, request_id, tokens_in, tokens_out, finish_reason=None, ms=None,
                          act=RUNTIME, prompt_sha256=None, role=None, workload=None):
        """One model request made for this task (activity/1.0 request_id). Charges the run, task and attempt.
        prompt_sha256 (of the exact messages sent), role and workload feed diagnostics (repeated calls, tok/s per
        workload); they are optional so older journals replay unchanged."""
        def fn(con):
            self._emit(con, run_id, "model_call", act, task_id, request_id=request_id, tokens_in=int(tokens_in),
                       tokens_out=int(tokens_out), finish_reason=finish_reason, ms=ms, prompt_sha256=prompt_sha256,
                       role=role, workload=workload)
            run, t = self._run(con, run_id), self._task(con, task_id)
            lim, hit = json.loads(run["limits"]), json.loads(run["limits_hit"])
            if run["tokens"] > lim["max_tokens"] and "max_tokens" not in hit:
                self._emit(con, run_id, "limit_reached", RUNTIME, None, limit="max_tokens", value=run["tokens"],
                           max=lim["max_tokens"])
            if t["tokens"] > lim["max_task_tokens"] and f"max_task_tokens:{task_id}" not in hit:
                self._emit(con, run_id, "limit_reached", RUNTIME, task_id, limit="max_task_tokens",
                           value=t["tokens"], max=lim["max_task_tokens"])
        self._do(run_id, fn)

    def record_tool_call(self, run_id, task_id, call_id, tool, status, effect_status=None, audit_id=None,
                         act=RUNTIME, args_sha256=None, ms=None, error_code=None):
        """Link to a tool runtime execution (tool/1.0 call_id, audit_id); the tool runtime keeps the details.
        args_sha256 / ms / error_code feed diagnostics (repeated operations, tool latency, tool failures)."""
        self._do(run_id, lambda con: self._emit(con, run_id, "tool_call", act, task_id, call_id=call_id, tool=tool,
                                                status=status, effect_status=effect_status, audit_id=audit_id,
                                                args_sha256=args_sha256, ms=ms, error_code=error_code))

    def finish_attempt(self, run_id, task_id, claim, summary, outputs=(), act=RUNTIME):
        """The worker's own claim: solved (now needs an evaluation) or unsolved (now needs a diagnosis)."""
        if claim not in CLAIMS:
            raise WorkbenchError(f"claim must be one of {CLAIMS}")

        def fn(con):
            t = self._task(con, task_id)
            self._emit(con, run_id, "attempt_finished", act, task_id, attempt=t["attempts"], claim=claim,
                       summary=summary, outputs=list(outputs))
        self._do(run_id, fn)

    def evaluate(self, run_id, task_id, passed, level, checks, evaluator, act=RUNTIME):
        """Independent check of the latest attempt against the task's acceptance. checks: [{name, passed, detail,
        kind, evidence?}]. level: what this evaluation establishes. 'verified' is accepted only from the runtime
        (act kind 'runtime') with trusted-runner evidence for every objective check (checks.py). Returns whether
        it counts as a pass: a pass below the level the task's acceptance asks for does not."""
        if level not in LEVELS:
            raise WorkbenchError(f"level must be one of {LEVELS}")
        checks = [{"name": str(c.get("name", ""))[:1000], "passed": bool(c.get("passed")),
                   "detail": str(c.get("detail", ""))[:600], "kind": c.get("kind", "review"),
                   **({"evidence": c["evidence"]} if c.get("evidence") else {})} for c in checks][:20]

        def fn(con):
            t = self._task(con, task_id)
            self._emit(con, run_id, "evaluation", act, task_id, attempt=t["attempts"], passed=bool(passed),
                       level=level, checks=checks, evaluator=evaluator)
            return self._task(con, task_id)["last_passed"] == 1
        return self._do(run_id, fn)

    def diagnose(self, run_id, task_id, kind, explanation, boundary=None, failed_approach=None, child=None,
                 act=RUNTIME):
        """Why the latest attempt failed. kind in DIAGNOSES; boundary (for kind 'boundary') in BOUNDARIES; child
        (for failed_verification) = the child that has to be redone. The approach goes on the task's failed list."""
        if kind not in DIAGNOSES:
            raise WorkbenchError(f"diagnosis kind must be one of {sorted(DIAGNOSES)}")
        if kind == "boundary" and boundary not in BOUNDARIES:
            raise WorkbenchError(f"a boundary diagnosis needs boundary in {BOUNDARIES}")

        def fn(con):
            t = self._task(con, task_id)
            self._emit(con, run_id, "diagnosis", act, task_id, attempt=t["attempts"], kind=kind,
                       explanation=explanation, boundary=boundary, failed_approach=failed_approach, child=child)
        self._do(run_id, fn)

    def ask(self, run_id, task_id, question, act=RUNTIME):
        """missing_information: the task pauses until a person answers (answer())."""
        self._do(run_id, lambda con: self._emit(con, run_id, "question_asked", act, task_id, question=question))

    def answer(self, run_id, task_id, text, act=PERSON):
        self._do(run_id, lambda con: self._emit(con, run_id, "question_answered", act, task_id, answer=text))

    def reopen_child(self, run_id, parent_id, child_id, reason, act=RUNTIME):
        """failed_verification: the parent's integration failed because of one child. The child goes back to queued
        (its failed integration noted in its own history) and the parent waits for it again."""
        def fn(con):
            c = self._task(con, child_id)
            if c["parent_id"] != parent_id:
                raise WorkbenchError(f"{child_id} is not a child of {parent_id}")
            self._emit(con, run_id, "task_reopened", act, child_id, reason=reason, by_task=parent_id)
            self._emit(con, run_id, "task_requeued", act, parent_id, reason=reason, waiting_on=[child_id])
            # siblings that depended on the reopened child wait for it again too
            for r in con.execute("SELECT task_id, state, deps FROM tasks WHERE run_id=? AND state IN "
                                 "('proposed','queued')", (run_id,)).fetchall():
                if child_id in json.loads(r["deps"]) and r["task_id"] != parent_id:
                    self._emit(con, run_id, "dependency_blocked", RUNTIME, r["task_id"], waiting_on=[child_id])
        self._do(run_id, fn)

    def complete(self, run_id, task_id, summary, outputs=(), act=RUNTIME):
        """Allowed only after an evaluation of the latest attempt passed at the level the acceptance asks for."""
        def fn(con):
            t = self._task(con, task_id)
            lvl = self._last_level(con, task_id, t["attempts"])
            self._emit(con, run_id, "task_completed", act, task_id, summary=summary, level=lvl or "unverified",
                       outputs=list(outputs))
            self._resolve_dependants(con, run_id, task_id)
        self._do(run_id, fn)

    def _last_level(self, con, task_id, n):
        r = con.execute("SELECT level FROM attempts WHERE task_id=? AND n=?", (task_id, n)).fetchone()
        return r["level"] if r else None

    def fail(self, run_id, task_id, error, reason_kind="boundary", act=RUNTIME):
        """End a task unsolved. reason_kind 'boundary' (needs a boundary diagnosis first), 'dependency' (a child or
        dependency it cannot do without failed), 'limit' (a limit was reached), or 'infrastructure' (agent or engine
        crash: retry() may requeue it). Tasks waiting on it are told (dependency_failed) and must decide in turn:
        replace() the failed piece or fail themselves, so a boundary travels up only as far as it really reaches."""
        if reason_kind not in ("boundary", "dependency", "limit", "infrastructure"):
            raise WorkbenchError("reason_kind must be boundary, dependency, limit or infrastructure")

        def fn(con):
            self._emit(con, run_id, "task_failed", act, task_id, error=error, reason_kind=reason_kind)
            if reason_kind != "infrastructure":
                self._fail_dependants(con, run_id, task_id)
        self._do(run_id, fn)

    def replace(self, run_id, task_id, failed_id, specs=(), reason="", parent_id=None, act=RUNTIME):
        """task_id was waiting on failed_id (a dependency or its own child) which failed or was cancelled: drop it
        and, if specs are given, wait on new tasks instead (created under parent_id, default task_id). Returns the
        new task ids."""
        def fn(con):
            ids = []
            if specs:
                ids = self._create_children(con, run_id, parent_id or task_id, list(specs), act)
                if isinstance(ids, tuple):
                    return ids
            self._emit(con, run_id, "dependency_dropped", act, task_id, dropped=failed_id,
                       reason=reason or "replaced", replacement=ids or None)
            if ids:
                self._emit(con, run_id, "dependency_blocked", RUNTIME, task_id, waiting_on=ids)
            return ids
        return self._do(run_id, fn)

    def retry(self, run_id, task_id, reason, act=RUNTIME):
        """Requeue after an infrastructure failure only (a model's failure needs a diagnosis, not a retry)."""
        def fn(con):
            t = self._task(con, task_id)
            lim = self._limits(con, run_id)["max_attempts"]
            if t["retries"] + 1 > lim:
                # giving up: whoever waits on this task has to decide what to do without it
                self._fail_dependants(con, run_id, task_id)
                return ("refuse", "max_attempts", t["retries"] + 1, lim, task_id, {"what": "infrastructure retries"})
            self._emit(con, run_id, "task_retried", act, task_id, reason=reason)
        self._do(run_id, fn)

    def budget(self, run_id, task_id=None):
        """What is left before a hard limit: tokens (run and, with task_id, task), seconds, and whether the run is
        exhausted. A brain sizes its next request (max_tokens) from this; begin_attempt refuses once it is gone."""
        r = self.run(run_id)
        lim = r["limits"]
        left = lim["max_tokens"] - r["tokens"]
        if task_id:
            left = min(left, lim["max_task_tokens"] - self.task(task_id)["tokens"])
        secs = lim["max_runtime_s"] - (int(self.clock()) - r["created_at_ms"]) / 1000
        hit = [h for h in r["limits_hit"] if h in BUDGET_LIMITS or (task_id and h == f"max_task_tokens:{task_id}")]
        return {"tokens_left": max(0, left), "seconds_left": max(0, int(secs)), "exhausted": hit}

    def pause(self, run_id, task_id, reason="", act=RUNTIME):
        self._do(run_id, lambda con: self._emit(con, run_id, "task_paused", act, task_id, reason=reason or None))

    def resume(self, run_id, task_id, act=RUNTIME):
        self._do(run_id, lambda con: self._emit(con, run_id, "task_resumed", act, task_id))

    def cancel(self, run_id, task_id, reason, act=PERSON):
        """Cancel a task and every open task under it. Tasks waiting on a cancelled task are told."""
        def fn(con):
            t = self._task(con, task_id)
            if t["depth"] == 0:
                raise WorkbenchError("cancel the whole run with finish_run(outcome='cancelled')")
            todo = [t] + self._descendants(con, task_id)
            for d in sorted(todo, key=lambda r: -r["depth"]):
                if d["state"] in TERMINAL:
                    continue
                why = reason if d["task_id"] == task_id else f"parent {task_id} cancelled: {reason}"
                self._emit(con, run_id, "task_cancelled", act, d["task_id"], reason=why)
                self._fail_dependants(con, run_id, d["task_id"])
        self._do(run_id, fn)

    def _descendants(self, con, task_id):
        out, frontier = [], [task_id]
        while frontier:
            q = f"SELECT * FROM tasks WHERE parent_id IN ({','.join('?' * len(frontier))})"
            kids = con.execute(q, frontier).fetchall()
            out += kids
            frontier = [k["task_id"] for k in kids]
        return out

    def _waiting_on(self, con, run_id, task_id):
        rows = con.execute("SELECT task_id, blocked_on FROM tasks WHERE run_id=? AND state IN ('proposed','queued')",
                           (run_id,)).fetchall()
        return [r["task_id"] for r in rows if task_id in json.loads(r["blocked_on"])]

    def _resolve_dependants(self, con, run_id, task_id):
        for t in self._waiting_on(con, run_id, task_id):
            self._emit(con, run_id, "dependency_resolved", RUNTIME, t, resolved=task_id)

    def _fail_dependants(self, con, run_id, task_id):
        for t in self._waiting_on(con, run_id, task_id):
            self._emit(con, run_id, "dependency_failed", RUNTIME, t, failed=[task_id])

    def intervene(self, run_id, text, task_id=None, act=PERSON):
        """A person's message to the run (or one task); the coordinator reads it from the journal."""
        def fn(con):
            if task_id:
                self._task(con, task_id)
            return self._emit(con, run_id, "intervention", act, task_id, text=text)["seq"]
        return self._do(run_id, fn)

    def check(self, run_id, stall_s=300):
        """Supervisor sweep: running tasks with no event for stall_s (once per idle spell); the runtime limit."""
        out = []

        def fn(con):
            run = self._run(con, run_id)
            now = int(self.clock())
            lim, hit = json.loads(run["limits"]), json.loads(run["limits_hit"])
            el = (now - run["created_at_ms"]) / 1000
            if el > lim["max_runtime_s"] and "max_runtime_s" not in hit:
                out.append(self._emit(con, run_id, "limit_reached", RUNTIME, None, limit="max_runtime_s",
                                      value=int(el), max=lim["max_runtime_s"]))
            for t in con.execute("SELECT * FROM tasks WHERE run_id=? AND state='running' AND stalled=0",
                                 (run_id,)).fetchall():
                idle = (now - t["last_event_ms"]) / 1000
                if idle >= stall_s:
                    out.append(self._emit(con, run_id, "stall_detected", RUNTIME, t["task_id"],
                                          idle_s=round(idle, 1), agent_id=t["agent_id"]))
        self._do(run_id, fn)
        return out

    # ------------------------------------------------------------------ reads
    TASK_JSON = ("deps", "blocked_on", "failed_deps", "children", "dropped", "requests", "tool_calls", "failed_approaches",
                 "acceptance")

    @staticmethod
    def _row(r, json_cols):
        d = dict(r)
        for c in json_cols:
            if c in d and d[c] is not None:
                d[c] = json.loads(d[c])
        return d

    def runs(self):
        return [self._row(r, ("limits", "limits_hit")) for r in
                self._con().execute("SELECT * FROM runs ORDER BY created_at_ms DESC, run_id")]

    def run(self, run_id):
        return self._row(self._run(self._con(), run_id), ("limits", "limits_hit"))

    def task(self, task_id):
        return self._row(self._task(self._con(), task_id), self.TASK_JSON)

    def tasks(self, run_id):
        return [self._row(r, self.TASK_JSON) for r in
                self._con().execute("SELECT * FROM tasks WHERE run_id=? ORDER BY ordinal", (run_id,))]

    def attempts(self, task_id):
        return [self._row(r, ("checks",)) for r in
                self._con().execute("SELECT * FROM attempts WHERE task_id=? ORDER BY n", (task_id,))]

    def agents(self, run_id):
        return [dict(r) for r in self._con().execute(
            "SELECT * FROM agents WHERE run_id=? ORDER BY registered_at_ms, agent_id", (run_id,))]

    def findings(self, run_id, task_id=None):
        q, a = "SELECT * FROM findings WHERE run_id=?", [run_id]
        if task_id:
            q, a = q + " AND task_id=?", a + [task_id]
        return [self._row(r, ("refs",)) for r in self._con().execute(q + " ORDER BY at_ms, finding_id", a)]

    def artifacts(self, run_id, latest=True, task_id=None):
        q, a = "SELECT * FROM artifacts WHERE run_id=?", [run_id]
        if task_id:
            q, a = q + " AND task_id=?", a + [task_id]
        rows = [dict(r) for r in self._con().execute(q + " ORDER BY path, version", a)]
        if latest:
            rows = list({r["path"]: r for r in rows}.values())
        return rows

    def ready_tasks(self, run_id):
        """What a scheduler may start next: queued, nothing to wait for, no failed dependency (creation order).
        Done tasks never appear: solved branches stop consuming inference."""
        return [t for t in self.tasks(run_id) if t["state"] == "queued" and not t["blocked_on"]
                and not t["failed_deps"]]

    def needs_attention(self, run_id):
        """Tasks the coordinator must decide about: a dependency or child failed, a question waits for a person, a
        finished attempt waits for an evaluation or diagnosis, a stall."""
        out = []
        for t in self.tasks(run_id):
            if t["state"] in TERMINAL:
                continue
            if t["failed_deps"]:
                out.append((t["task_id"], "dependency_failed"))
            if t["state"] == "paused" and t["question"]:
                out.append((t["task_id"], "waiting_for_person"))
            if t["stalled"]:
                out.append((t["task_id"], "stalled"))
        return out

    def events(self, run_id, after=0, limit=500, types=None, task_id=None):
        q, a = "SELECT * FROM events WHERE run_id=? AND seq>?", [run_id, after]
        if types:
            q += f" AND type IN ({','.join('?' * len(types))})"
            a += list(types)
        if task_id:
            q, a = q + " AND task_id=?", a + [task_id]
        rows = self._con().execute(q + " ORDER BY seq LIMIT ?", a + [limit]).fetchall()
        return [row_to_event(r) for r in rows]

    def tree(self, run_id):
        """Nested view for a dashboard: run, agents, then tasks with children, attempts, findings, artifacts."""
        run = self.run(run_id)
        ts = {t["task_id"]: {**t, "children_tasks": [], "attempt_log": [], "findings": [], "artifacts": []}
              for t in self.tasks(run_id)}
        for r in self._con().execute("SELECT * FROM attempts WHERE run_id=? ORDER BY task_id, n", (run_id,)):
            ts[r["task_id"]]["attempt_log"].append(self._row(r, ("checks",)))
        for f in self.findings(run_id):
            ts[f["task_id"]]["findings"].append(f)
        for a in self.artifacts(run_id):
            ts[a["task_id"]]["artifacts"].append(a)
        for t in ts.values():
            if t["parent_id"]:
                ts[t["parent_id"]]["children_tasks"].append(t)
        return {"run": run, "agents": self.agents(run_id), "root": ts[run["root_task_id"]]}

    def context_for(self, task_id):
        """What a worker attempting this task should see (rule 5: remember what failed): the run's goal, the chain
        of parent goals with their acceptance, this task's brief and definition of done, what its dependencies and
        children produced, every earlier attempt with its evaluation and diagnosis, approaches that failed, and
        answers a person gave. Not other tasks' conversations."""
        t = self.task(task_id)
        run = self.run(t["run_id"])
        chain, p = [], t["parent_id"]
        while p:
            pt = self.task(p)
            chain.append({"title": pt["title"], "acceptance": pt["acceptance"]})
            p = pt["parent_id"]

        def produced(ids):
            out = []
            for i in ids:
                d = self.task(i)
                out.append({"task_id": i, "title": d["title"], "state": d["state"], "summary": d["summary"],
                            "level": d["level"],
                            "findings": [f["text"] for f in self.findings(t["run_id"], i)][-8:],
                            "artifacts": [a["path"] for a in self.artifacts(t["run_id"], task_id=i)]})
            return out
        answers = [e["data"]["answer"] for e in self.events(t["run_id"], types=("question_answered",), task_id=task_id,
                                                             limit=50)]
        notes = [e["data"]["text"] for e in self.events(t["run_id"], types=("intervention",), task_id=task_id,
                                                         limit=50)]
        query = " ".join([t["title"], (t["acceptance"] or {}).get("criteria", "")])
        prior = [x for x in self.library(query, limit=12) if x["run_id"] != t["run_id"] and x["score"] >= 0.5][:3]
        return {"task_id": task_id, "run_id": t["run_id"], "depth": t["depth"], "role": t["role"],
                "size": t["size"], "max_depth": run["limits"]["max_depth"],
                "attempts_left": run["limits"]["max_attempts"] - t["attempts"],
                "goal": run["goal"], "lineage": list(reversed(chain)), "title": t["title"], "brief": t["brief"],
                "prior_solutions": prior, "working_scale": self.working_scale(),
                "budget": self.budget(t["run_id"], task_id),
                "acceptance": t["acceptance"], "dependencies": produced(t["deps"]),
                "children": produced(t["children"]),
                "attempts": [{k: a[k] for k in ("n", "kind", "approach", "claim", "summary", "passed", "level",
                                                "checks", "diagnosis", "boundary", "explanation")}
                             for a in self.attempts(task_id)],
                "failed_approaches": t["failed_approaches"], "answers": answers, "notes": notes,
                "own_findings": [f["text"] for f in self.findings(t["run_id"], task_id)]}

    def library(self, query=None, limit=20):
        """Verified or reviewed solutions from every run: what was asked, how it was decomposed, what failed, what
        worked and how it was checked. query: words to match in title/brief/criteria (simple overlap score)."""
        rows = self._con().execute("SELECT * FROM tasks WHERE state='done' AND level IN ('verified','reviewed') "
                                   "ORDER BY ended_at_ms DESC").fetchall()
        words = set(norm_approach(query).split()) if query else None
        out = []
        for r in rows:
            t = self._row(r, self.TASK_JSON)
            if words:
                hay = set(norm_approach(" ".join([t["title"], t["brief"], (t["acceptance"] or {}).get("criteria", "")]))
                          .split())
                score = len(words & hay) / len(words)
                if score == 0:
                    continue
            else:
                score = 1.0
            atts = self.attempts(t["task_id"])
            win = atts[-1] if atts else {}
            out.append({"task_id": t["task_id"], "run_id": t["run_id"], "title": t["title"], "role": t["role"],
                        "size": t["size"], "acceptance": t["acceptance"], "level": t["level"],
                        "summary": t["summary"], "decomposed_into": [self.task(c)["title"] for c in t["children"]],
                        "failed_approaches": t["failed_approaches"], "worked": win.get("approach"),
                        "verified_by": win.get("checks"), "attempts": len(atts), "score": round(score, 3)})
        out.sort(key=lambda x: -x["score"])
        return out[:limit]

    def working_scale(self, min_attempts=3, min_rate=0.7):
        """Per role: the largest task size whose first-try 'solve' attempts pass at least min_rate (over at least
        min_attempts). The decomposer should not hand that role anything bigger. None = not enough evidence yet."""
        out = {}
        for s in self.scale_stats():
            if s["kind"] != "solve" or s["size"] not in SIZES or s["attempts"] < min_attempts:
                continue
            if s["pass_rate"] >= min_rate:
                cur = out.get(s["role"])
                if cur is None or SIZES.index(s["size"]) > SIZES.index(cur):
                    out[s["role"]] = s["size"]
        return out

    def scale_stats(self):
        """Adaptive difficulty data: per (role, size, kind), how often an attempt passed its evaluation, and why the
        others failed. The decomposer can use this to choose task sizes the model has demonstrated it can handle."""
        stats = {}
        for r in self._con().execute("SELECT role, size, kind, passed, diagnosis FROM attempts WHERE aborted=0 AND "
                                     "(ended_at_ms IS NOT NULL OR passed IS NOT NULL OR diagnosis IS NOT NULL)"):
            k = (r["role"], r["size"] or "?", r["kind"])
            s = stats.setdefault(k, {"attempts": 0, "passed": 0, "diagnoses": {}})
            s["attempts"] += 1
            s["passed"] += 1 if r["passed"] == 1 else 0
            if r["diagnosis"]:
                s["diagnoses"][r["diagnosis"]] = s["diagnoses"].get(r["diagnosis"], 0) + 1
        return [{"role": k[0], "size": k[1], "kind": k[2], **v,
                 "pass_rate": round(v["passed"] / v["attempts"], 3) if v["attempts"] else None}
                for k, v in sorted(stats.items())]

    # ------------------------------------------------------------------ integrity
    def verify(self, run_id):
        """(ok, detail): the run's chain links, hashes and seq numbers are intact and match the run record."""
        prev, n = GENESIS, 0
        for r in self._con().execute("SELECT * FROM events WHERE run_id=? ORDER BY seq", (run_id,)):
            n += 1
            ev = row_to_event(r)
            if ev["seq"] != n:
                return False, f"seq {ev['seq']} where {n} expected"
            if ev["prev_hash"] != prev:
                return False, f"seq {n}: prev_hash does not link"
            if event_hash({k: v for k, v in ev.items() if k != "hash"}) != ev["hash"]:
                return False, f"seq {n}: hash mismatch (edited)"
            prev = ev["hash"]
        last = self._con().execute("SELECT last_seq, last_hash FROM runs WHERE run_id=?", (run_id,)).fetchone()
        if last is None or last["last_seq"] != n or last["last_hash"] != prev:
            return False, "journal tail does not match the run record (events dropped at the end?)"
        return True, f"{n} events"

    def replay(self, run_id):
        """Rebuild one run's state from its journal alone, in a fresh in-memory database; return its rows."""
        mem = sqlite3.connect(":memory:")
        mem.row_factory = sqlite3.Row
        mem.executescript(DDL)
        for r in self._con().execute("SELECT * FROM events WHERE run_id=? ORDER BY seq", (run_id,)):
            apply_event(mem, row_to_event(r))
        try:
            return snapshot(mem, run_id)
        finally:
            mem.close()

    def replay_matches(self, run_id):
        return self.replay(run_id) == snapshot(self._con(), run_id)

    # ------------------------------------------------------------------ contract views
    def to_activity(self, task_id, device="laptop"):
        """activity/1.0 #/$defs/activity record of a task."""
        t = self.task(task_id)
        rec = {"activity_id": t["task_id"], "class": t["class"], "priority": t["priority"], "rank": t["rank"],
               "deadline_ms": None, "pausable": True, "state": t["state"],
               "producer": {"app": "workbench", "device": device}, "created_at_ms": t["created_at_ms"],
               "requests": t["requests"], "tool_calls": t["tool_calls"]}
        if t["state"] == "cancelled":
            rec["cancel_reason"] = (t["cancel_reason"] or "cancelled")[:500]
        return rec

    def request_metadata(self, task_id, request_id=None):
        """activity/1.0 request fields for one model request made for this task (serve.py --agent-policy). The
        conversation id is the task id, so a task's turns go to the agent slot holding its state."""
        t = self.task(task_id)
        return {"request_id": request_id or new_id("req_wb"), "activity_id": t["task_id"], "priority": t["priority"],
                "class": t["class"], "rank": t["rank"], "pausable": True, "conversation": t["task_id"]}


def row_to_event(r):
    ev = {"schema": SCHEMA_VERSION, "run_id": r["run_id"], "seq": r["seq"], "at_ms": r["at_ms"], "type": r["type"],
          "actor": {"kind": r["actor_kind"], "id": r["actor_id"]}, "data": json.loads(r["data"]),
          "prev_hash": r["prev_hash"], "hash": r["hash"]}
    if r["task_id"]:
        ev["task_id"] = r["task_id"]
    return ev


def snapshot(con, run_id):
    return {t: [tuple(r) for r in con.execute(f"SELECT * FROM {t} WHERE run_id=? ORDER BY 1, 2", (run_id,))]
            for t in PROJECTION}


# ---------------------------------------------------------------------- the reducer
def _level_ok(have, need):
    return LEVELS.index(have) >= LEVELS.index(need)


def apply_event(con, ev):
    """Apply one event to the current-state tables. A pure function of (rows, event), so replay uses it unchanged.
    Every rule of the solver is checked here; IllegalTransition rolls the caller's transaction back."""
    et, d, run_id, at = ev["type"], ev["data"], ev["run_id"], ev["at_ms"]
    tid = ev.get("task_id")
    q = con.execute

    if et == "run_created":
        if q("SELECT 1 FROM runs WHERE run_id=?", (run_id,)).fetchone():
            raise IllegalTransition(f"run {run_id} exists")
        q("INSERT INTO runs(run_id, goal, state, root_task_id, created_at_ms, updated_at_ms, limits, last_seq, "
          "last_hash) VALUES(?,?,?,?,?,?,?,?,?)",
          (run_id, d["goal"], "running", d["root_task_id"], at, at, canonical(d["limits"]), 0, GENESIS))
    else:
        run = q("SELECT state FROM runs WHERE run_id=?", (run_id,)).fetchone()
        if run is None:
            raise IllegalTransition(f"unknown run {run_id}")
        if run[0] != "running":
            raise IllegalTransition(f"run {run_id} is {run[0]}")

    def task_row(i):
        cur = q("SELECT * FROM tasks WHERE task_id=? AND run_id=?", (i, run_id))
        r = cur.fetchone()
        if r is None:
            raise IllegalTransition(f"unknown task {i}")
        return dict(zip([c[0] for c in cur.description], r))

    def attempt_row(n):
        cur = q("SELECT * FROM attempts WHERE task_id=? AND n=?", (tid, n))
        r = cur.fetchone()
        return dict(zip([c[0] for c in cur.description], r)) if r else None

    task = None
    if tid and et not in ("task_created", "subtask_requested"):
        task = task_row(tid)
    new_state = None
    if et in TRANSITIONS:
        allowed, new_state = TRANSITIONS[et]
        if task["state"] not in allowed:
            raise IllegalTransition(f"{et} on {tid}: task is {task['state']} (needs {'/'.join(allowed)})")

    def upd(**cols):
        q(f"UPDATE tasks SET {', '.join(k + '=?' for k in cols)} WHERE task_id=?", (*cols.values(), tid))

    def upd_attempt(**cols):
        q(f"UPDATE attempts SET {', '.join(k + '=?' for k in cols)} WHERE task_id=? AND n=?",
          (*cols.values(), tid, task["attempts"]))

    def free_agent(done=False):
        if task and task["agent_id"]:
            q("UPDATE agents SET state='idle', task_id=NULL, tasks_done=tasks_done+? WHERE agent_id=?",
              (1 if done else 0, task["agent_id"]))
            upd(agent_id=None)

    def need_open_attempt():
        if not task["open_attempt"]:
            raise IllegalTransition(f"{et} on {tid}: no attempt is open")

    if et in ("task_created", "subtask_requested"):
        if q("SELECT 1 FROM tasks WHERE task_id=?", (tid,)).fetchone():
            raise IllegalTransition(f"task {tid} exists")
        if d.get("priority", "background") not in ("interactive", "background"):
            raise IllegalTransition("bad priority")
        parent = d.get("parent_id")
        if parent:
            p = task_row(parent)
            if p["state"] in TERMINAL:
                raise IllegalTransition(f"parent {parent} is {p['state']}: solved branches take no new work")
            q("UPDATE tasks SET children=? WHERE task_id=?", (canonical(json.loads(p["children"]) + [tid]), parent))
        elif d["depth"] != 0:
            raise IllegalTransition("only the root task has no parent")
        n = q("SELECT COUNT(*) FROM tasks WHERE run_id=?", (run_id,)).fetchone()[0]
        q("INSERT INTO tasks(task_id, run_id, parent_id, depth, ordinal, title, brief, role, size, state, class, "
          "priority, rank, acceptance, deps, blocked_on, created_at_ms, last_event_ms) "
          "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
          (tid, run_id, parent, d["depth"], n, d["title"], d.get("brief", ""), d["role"], d.get("size"),
           "proposed" if et == "subtask_requested" else "queued", d.get("cls", "research"),
           d.get("priority", "background"), int(d.get("rank", 0)),
           canonical(d["acceptance"]) if d.get("acceptance") else None, canonical(d.get("deps", [])), "[]", at, at))
    elif et == "acceptance_set":
        upd(acceptance=canonical(d["acceptance"]))
    elif et == "agent_registered":
        q("INSERT INTO agents(agent_id, run_id, role, state, registered_at_ms) VALUES(?,?,?,?,?)",
          (d["agent_id"], run_id, d["role"], "idle", at))
    elif et == "agent_assigned":
        a = q("SELECT state FROM agents WHERE agent_id=? AND run_id=?", (d["agent_id"], run_id)).fetchone()
        if a is None or a[0] != "idle" or task["agent_id"]:
            raise IllegalTransition(f"cannot assign {d['agent_id']} to {tid}")
        q("UPDATE agents SET state='working', task_id=? WHERE agent_id=?", (tid, d["agent_id"]))
        upd(agent_id=d["agent_id"])
    elif et == "agent_released":
        free_agent()
    elif et == "task_started":
        if json.loads(task["blocked_on"]) or json.loads(task["failed_deps"]):
            raise IllegalTransition(f"{tid} is waiting or has a failed dependency")
        if not task["agent_id"] and task["depth"] > 0:
            raise IllegalTransition(f"{tid} has no agent")
        upd(started_at_ms=task["started_at_ms"] or at)
    elif et == "attempt_started":
        if task["open_attempt"]:
            raise IllegalTransition(f"attempt {task['attempts']} on {tid} is still open")
        if not task["acceptance"]:
            raise IllegalTransition(f"{tid} has no definition of done (acceptance)")
        if d["attempt"] != task["attempts"] + 1 or d["kind"] not in ATTEMPT_KINDS:
            raise IllegalTransition("bad attempt number or kind")
        kids = json.loads(task["children"])
        if d["kind"] == "integrate":
            dropped = json.loads(task["dropped"])
            states = [task_row(c)["state"] for c in kids if c not in dropped]
            if not states or any(s != "done" for s in states):
                raise IllegalTransition(f"integrate on {tid} needs children, all done (or dropped)")
        hit = json.loads(q("SELECT limits_hit FROM runs WHERE run_id=?", (run_id,)).fetchone()[0])
        over = [h for h in hit if h in BUDGET_LIMITS or h == f"max_task_tokens:{tid}"]
        if over:
            raise IllegalTransition(f"{tid}: budget exhausted ({', '.join(over)}); no new attempts")
        prev = attempt_row(task["attempts"]) if task["attempts"] else None
        if prev and prev["aborted"]:
            pass   # the last attempt was cut off by a crash or a cancel, not judged: nothing to diagnose
        elif prev:
            if prev["passed"] == 1:
                if not task["shape_changed"]:
                    raise IllegalTransition(f"{tid}: the last attempt passed; complete the task instead")
            elif not prev["diagnosis"]:
                raise IllegalTransition(f"{tid}: attempt {prev['n']} failed without a diagnosis")
            elif prev["diagnosis"] == "boundary":
                raise IllegalTransition(f"{tid}: diagnosed as beyond a boundary; it must end, not be retried")
            if prev["diagnosis"] == "wrong_approach":
                if norm_approach(d["approach"]) in [norm_approach(x) for x in json.loads(task["failed_approaches"])]:
                    raise IllegalTransition(f"{tid}: this approach already failed; choose a different one")
            elif not task["shape_changed"]:
                raise IllegalTransition(f"{tid}: diagnosed {prev['diagnosis']}, which requires "
                                        f"{DIAGNOSES[prev['diagnosis']]} before another attempt")
            if prev["diagnosis"] in ("too_large", "implementation_difficulty") and d["kind"] == "solve" and kids:
                raise IllegalTransition(f"{tid}: decomposed for size; the next attempt integrates its children")
        q("INSERT INTO attempts(run_id, task_id, n, kind, approach, agent_id, role, size, depth, started_at_ms) "
          "VALUES(?,?,?,?,?,?,?,?,?,?)", (run_id, tid, d["attempt"], d["kind"], d["approach"], task["agent_id"],
                                          task["role"], task["size"], task["depth"], at))
        upd(attempts=d["attempt"], open_attempt=1, last_passed=None, shape_changed=0)
    elif et == "progress":
        upd(progress=d["summary"])
    elif et == "finding_published":
        q("INSERT INTO findings VALUES(?,?,?,?,?,?,?,?,?,?)",
          (d["finding_id"], run_id, tid, task["attempts"], d["kind"], d["text"], sha256_hex(d["text"]),
           canonical(d.get("refs", [])), d.get("confidence"), at))
    elif et == "artifact_created":
        v = q("SELECT COUNT(*) FROM artifacts WHERE run_id=? AND path=?", (run_id, d["path"])).fetchone()[0]
        q("INSERT INTO artifacts VALUES(?,?,?,?,?,?,?,?,?,?,?)",
          (d["artifact_id"], run_id, tid, task["attempts"], d["path"], d.get("kind", "file"), d["sha256"], d["bytes"],
           v + 1, d.get("summary"), at))
    elif et == "model_call":
        n = d["tokens_in"] + d["tokens_out"]
        upd(tokens=task["tokens"] + n, requests=canonical(json.loads(task["requests"]) + [d["request_id"]]))
        if task["open_attempt"]:
            q("UPDATE attempts SET tokens=tokens+? WHERE task_id=? AND n=?", (n, tid, task["attempts"]))
        q("UPDATE runs SET tokens=tokens+? WHERE run_id=?", (n, run_id))
    elif et == "tool_call":
        upd(tool_calls=canonical(json.loads(task["tool_calls"]) + [d["call_id"]]))
    elif et == "attempt_finished":
        need_open_attempt()
        if d["attempt"] != task["attempts"] or d["claim"] not in CLAIMS:
            raise IllegalTransition("bad attempt number or claim")
        upd_attempt(ended_at_ms=at, claim=d["claim"], summary=d["summary"])
        upd(open_attempt=0, progress=None)
    elif et == "evaluation":
        a = attempt_row(task["attempts"]) if task["attempts"] else None
        if a is None or a["ended_at_ms"] is None or d["attempt"] != a["n"]:
            raise IllegalTransition(f"evaluation on {tid}: the latest attempt has not finished")
        if a["claim"] != "solved":
            raise IllegalTransition(f"evaluation on {tid}: the worker did not claim a solution; diagnose instead")
        if a["passed"] is not None:
            raise IllegalTransition(f"attempt {a['n']} on {tid} is already evaluated")
        if d["level"] not in LEVELS:
            raise IllegalTransition("bad level")
        if d["level"] == "verified":
            # only the runtime's own objective checks, with evidence from a trusted runner, establish 'verified'
            if ev["actor"]["kind"] != "runtime":
                raise IllegalTransition(f"{tid}: only the runtime can record a verified evaluation")
            need = [c for c in json.loads(task["acceptance"])["checks"] if c["kind"] in OBJECTIVE_CHECKS]
            got = {(c.get("kind"), c["name"]): c for c in d["checks"]
                   if (c.get("evidence") or {}).get("runner") in TRUSTED_RUNNERS}
            if not need:
                raise IllegalTransition(f"{tid}: its definition of done has no check the runtime can run")
            missing = [c["spec"] for c in need if (c["kind"], c["spec"]) not in got]
            if missing:
                raise IllegalTransition(f"{tid}: verified needs runtime evidence for {missing[:3]}")
        passed = bool(d["passed"]) and all(c["passed"] for c in d["checks"])
        if d["passed"] and not passed:
            raise IllegalTransition("evaluation says passed but a check failed")
        # a pass below the level the definition of done asks for is not a pass
        passed = passed and _level_ok(d["level"], json.loads(task["acceptance"])["level"])
        upd_attempt(passed=1 if passed else 0, level=d["level"], checks=canonical(d["checks"]),
                    evaluator=d.get("evaluator"))
        upd(last_passed=1 if passed else 0)
    elif et == "diagnosis":
        a = attempt_row(task["attempts"]) if task["attempts"] else None
        if a is None or a["ended_at_ms"] is None or d["attempt"] != a["n"]:
            raise IllegalTransition(f"diagnosis on {tid}: the latest attempt has not finished")
        if a["passed"] == 1:
            raise IllegalTransition(f"diagnosis on {tid}: the attempt passed")
        if a["claim"] == "solved" and a["passed"] is None:
            raise IllegalTransition(f"diagnosis on {tid}: evaluate the claimed solution first")
        if a["diagnosis"]:
            raise IllegalTransition(f"attempt {a['n']} on {tid} is already diagnosed")
        if d["kind"] not in DIAGNOSES:
            raise IllegalTransition("bad diagnosis kind")
        if d["kind"] == "boundary" and d.get("boundary") not in BOUNDARIES:
            raise IllegalTransition("a boundary diagnosis needs its boundary")
        if d["kind"] == "failed_verification":
            if a["kind"] != "integrate" or d.get("child") not in json.loads(task["children"]):
                raise IllegalTransition("failed_verification is for an integrate attempt and names a child")
        upd_attempt(diagnosis=d["kind"], boundary=d.get("boundary"), explanation=d["explanation"])
        fa = json.loads(task["failed_approaches"]) + [d.get("failed_approach") or a["approach"]]
        upd(last_diagnosis=d["kind"], failed_approaches=canonical(fa))
    elif et == "decomposed":
        if task["open_attempt"]:
            raise IllegalTransition(f"decomposed on {tid}: an attempt is open")
        if task["attempts"] and attempt_row(task["attempts"])["diagnosis"] is None:
            raise IllegalTransition(f"decomposed on {tid}: diagnose the failed attempt first")
        kids = json.loads(task["children"])
        if not d["children"] or any(c not in kids for c in d["children"]):
            raise IllegalTransition("decomposed: children must be this task's new children")
        b = json.loads(task["blocked_on"])
        free_agent()
        upd(blocked_on=canonical(b + [c for c in d["children"] if c not in b]), shape_changed=1, last_passed=None)
    elif et == "question_asked":
        if task["open_attempt"] or task["last_diagnosis"] != "missing_information":
            raise IllegalTransition(f"question on {tid}: diagnose missing_information on a finished attempt first")
        upd(question=d["question"])
    elif et == "question_answered":
        if not task["question"]:
            raise IllegalTransition(f"{tid} has no open question")
        upd(question=None, shape_changed=1)
    elif et == "task_reopened":
        par = task_row(d["by_task"])
        if tid not in json.loads(par["children"]):
            raise IllegalTransition("only the parent can reopen a child")
        upd(summary=None, level=None, ended_at_ms=None, last_passed=None, shape_changed=1,
            failed_approaches=canonical(json.loads(task["failed_approaches"])
                                        + [f"(rejected by parent integration) {d['reason']}"]))
    elif et == "task_requeued":
        if task["open_attempt"] or task["last_diagnosis"] != "failed_verification":
            raise IllegalTransition(f"requeue on {tid}: needs a failed_verification diagnosis")
        b = json.loads(task["blocked_on"])
        free_agent()
        upd(blocked_on=canonical(b + [x for x in d["waiting_on"] if x not in b]), shape_changed=1)
    elif et == "dependency_blocked":
        b = json.loads(task["blocked_on"])
        upd(blocked_on=canonical(b + [x for x in d["waiting_on"] if x not in b]))
    elif et == "dependency_resolved":
        upd(blocked_on=canonical([x for x in json.loads(task["blocked_on"]) if x != d["resolved"]]))
    elif et == "dependency_failed":
        f = json.loads(task["failed_deps"])
        upd(failed_deps=canonical(f + [x for x in d["failed"] if x not in f]))
    elif et == "dependency_dropped":
        x = d["dropped"]
        if task_row(x)["state"] not in ("failed", "cancelled"):
            raise IllegalTransition(f"only a failed or cancelled dependency can be dropped ({x})")
        upd(blocked_on=canonical([y for y in json.loads(task["blocked_on"]) if y != x]),
            failed_deps=canonical([y for y in json.loads(task["failed_deps"]) if y != x]),
            deps=canonical([y for y in json.loads(task["deps"]) if y != x]),
            dropped=canonical(json.loads(task["dropped"]) + [x]))
    elif et == "task_completed":
        if task["open_attempt"] or task["last_passed"] != 1:
            raise IllegalTransition(f"{tid} cannot be done: its latest attempt has not passed an evaluation")
        a = attempt_row(task["attempts"])
        need = json.loads(task["acceptance"])["level"]
        if not _level_ok(a["level"], need) or d["level"] != a["level"]:
            raise IllegalTransition(f"{tid} needs level {need}; the evaluation established {a['level']}")
        kids = json.loads(task["children"])
        if kids and a["kind"] != "integrate":
            open_kids = [c for c in kids if task_row(c)["state"] not in ("done", "cancelled")]
            if open_kids:
                raise IllegalTransition(f"{tid} has open children; integrate them first")
        free_agent(done=True)
        upd(summary=d["summary"], level=d["level"], ended_at_ms=at, failed_deps="[]")
    elif et == "task_failed":
        if d["reason_kind"] == "boundary" and task["last_diagnosis"] != "boundary":
            raise IllegalTransition(f"{tid}: a boundary failure needs a boundary diagnosis first")
        if d["reason_kind"] == "dependency" and not json.loads(task["failed_deps"]):
            raise IllegalTransition(f"{tid}: no failed dependency or child")
        if task["open_attempt"]:
            upd_attempt(ended_at_ms=at, claim="unsolved", summary=d["error"],
                        aborted=1 if d["reason_kind"] in ("infrastructure", "limit") else 0)
        free_agent()
        upd(error=d["error"], reason_kind=d["reason_kind"], ended_at_ms=at, open_attempt=0)
    elif et == "task_retried":
        if task["reason_kind"] != "infrastructure":
            raise IllegalTransition(f"{tid}: only infrastructure failures are retried; diagnose model failures")
        upd(retries=task["retries"] + 1, error=None, reason_kind=None, ended_at_ms=None, progress=None,
            shape_changed=1)
    elif et in ("task_cancelled", "task_rejected"):
        if task["open_attempt"]:
            upd_attempt(ended_at_ms=at, claim="unsolved", summary="cancelled", aborted=1)
        free_agent()
        upd(cancel_reason=d["reason"], ended_at_ms=at, open_attempt=0)
    elif et == "stall_detected":
        upd(stalled=1)
    elif et == "limit_reached":
        key = d["limit"] + (f":{tid}" if d["limit"] in ("max_task_tokens",) and tid else "")
        if d["limit"] in ("max_tokens", "max_task_tokens", "max_runtime_s"):
            hit = json.loads(q("SELECT limits_hit FROM runs WHERE run_id=?", (run_id,)).fetchone()[0])
            if key not in hit:
                q("UPDATE runs SET limits_hit=? WHERE run_id=?", (canonical(hit + [key]), run_id))
    elif et == "run_finished":
        q("UPDATE runs SET state=?, ended_at_ms=?, outcome_summary=?, result_artifact=? WHERE run_id=?",
          (d["outcome"], at, d.get("summary"), d.get("result_artifact"), run_id))

    if new_state:
        upd(state=new_state)
    if tid and task is not None:
        upd(last_event_ms=at, **({} if et == "stall_detected" else {"stalled": 0}))
    q("UPDATE runs SET last_seq=?, last_hash=?, updated_at_ms=? WHERE run_id=?", (ev["seq"], ev["hash"], at, run_id))
