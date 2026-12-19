"""Research Workbench projects, the task inbox and project memory (RW1).

A project is a folder that outlives its runs:

    <rw root>/rw.sqlite                   projects, inbox (every client's requests), rw-level log
    <rw root>/projects/<project_id>/
        project.json                      name, created, settings
        corpus.sqlite, docs/              the project's documents (corpus.py)
        wb/                               a Workbench root: the task journal of every run in this project
        memory.sqlite                     project memory (experiments/memory/memstore.py, one conversation per project)
        tools/                            the tool runtime's audit log and journal for this project
        exports/                          reports

Each project has its own Workbench, corpus and memory, so nothing one project reads or remembers can reach another
(stress test 10 plants canary facts to check that). The inbox is shared: one dispatcher (rw.py) starts runs from it
when the engine has room, in priority order, and resumes runs a restart left open.
"""
from __future__ import annotations

import json
import re
import sqlite3
import sys
import threading
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "memory"))
import memstore  # noqa: E402

from corpus import Corpus  # noqa: E402
from journal import Workbench  # noqa: E402

INBOX_STATES = ("queued", "running", "waiting", "done", "failed", "cancelled")
PRIORITIES = ("interactive", "background")
MEMORY_TYPES = ("fact", "decision", "open_question", "result", "reference", "constraint", "progress")

DDL = """
CREATE TABLE IF NOT EXISTS projects(
  project_id TEXT PRIMARY KEY, name TEXT NOT NULL UNIQUE, created_ms INTEGER NOT NULL, folder TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS inbox(
  item_id TEXT PRIMARY KEY, project_id TEXT NOT NULL, objective TEXT NOT NULL, priority TEXT NOT NULL,
  due_ms INTEGER, state TEXT NOT NULL, run_id TEXT, created_ms INTEGER NOT NULL, updated_ms INTEGER NOT NULL,
  client TEXT NOT NULL, note TEXT, settings TEXT NOT NULL DEFAULT '{}', resumes INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS rwlog(
  id INTEGER PRIMARY KEY, at_ms INTEGER NOT NULL, kind TEXT NOT NULL, project_id TEXT, item_id TEXT, data TEXT);
"""


def now_ms():
    return int(time.time() * 1000)


def slug(name):
    s = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:40]
    return s or "project"


class ProjectMemory:
    """Typed project memory on the Memory Steward store. Every item keeps its provenance (memory/1.0 asks for
    sources, time, app, device, method, confidence): the provenance is the archived message the item refers to."""

    CONV = "project"

    def __init__(self, path):
        self.path = str(path)
        self._lock = threading.Lock()

    def _store(self):
        return memstore.Store(self.path)

    def note(self, type_, text, source, method="explicit", confidence=None, subject="", conditions=""):
        """source: {"app": "rw", "run_id", "task_id", "by", ...}. Returns the item id."""
        if type_ not in MEMORY_TYPES:
            raise ValueError(f"memory type must be one of {MEMORY_TYPES}")
        prov = {"sources": [source], "time_ms": now_ms(), "app": "research-workbench", "device": "laptop",
                "method": method, "confidence": confidence}
        with self._lock:
            st = self._store()
            try:
                seq = st.append(self.CONV, "provenance", json.dumps({"text": text, "provenance": prov}))
                _, ids = st.publish(self.CONV, seq, [{"type": type_, "text": text[:1500], "conditions": conditions[:300],
                                                      "subject": subject[:120], "refs": [seq],
                                                      "flags": method}], [], [], note=f"{type_} via {method}")
            finally:
                st.db.close()
        return ids[0]

    def items(self, type_=None, status="active"):
        with self._lock:
            st = self._store()
            try:
                out = st.items(self.CONV, status=status)
                for it in out:
                    m = st.message(self.CONV, it["refs"][0]) if it["refs"] else None
                    it["provenance"] = json.loads(m["content"]).get("provenance") if m else None
            finally:
                st.db.close()
        return [i for i in out if type_ is None or i["type"] == type_]

    def recall(self, query, k=6):
        with self._lock:
            st = self._store()
            try:
                ids = st.search_items(self.CONV, query, k=k)
                if ids:
                    st.hit(ids)
                by = {i["id"]: i for i in st.items(self.CONV)}
            finally:
                st.db.close()
        return [by[i] for i in ids if i in by]

    def resolve(self, item_id, by_text, source):
        """An open question answered (or a fact superseded): the new item supersedes the old one."""
        with self._lock:
            st = self._store()
            try:
                old = [i for i in st.items(self.CONV) if i["id"] == item_id]
                if not old:
                    raise ValueError(f"no active memory item {item_id}")
                typ = "decision" if old[0]["type"] == "open_question" else old[0]["type"]
                prov = {"sources": [source], "time_ms": now_ms(), "app": "research-workbench", "device": "laptop",
                        "method": "explicit", "confidence": None}
                seq = st.append(self.CONV, "provenance", json.dumps({"text": by_text, "provenance": prov}))
                _, ids = st.publish(self.CONV, seq, [{"type": typ, "text": by_text[:1500], "refs": [seq],
                                                      "subject": old[0]["subject"]}], [], [(item_id, 0)],
                                    note="resolved")
            finally:
                st.db.close()
        return ids[0]


class Project:
    def __init__(self, folder, project_id, name):
        self.folder, self.project_id, self.name = Path(folder), project_id, name
        self.corpus = Corpus(self.folder)
        self.wb = Workbench(self.folder / "wb")
        self.memory = ProjectMemory(self.folder / "memory.sqlite")
        (self.folder / "exports").mkdir(exist_ok=True)
        (self.folder / "tools").mkdir(exist_ok=True)

    def info(self):
        return {"project_id": self.project_id, "name": self.name, "folder": str(self.folder),
                "docs": len(self.corpus.docs()), "runs": len(self.wb.runs())}


def project_of_path(path):
    """The project folder that contains a path (a run workspace, a staged copy's origin), or None."""
    p = Path(path).resolve()
    for q in [p] + list(p.parents):
        if (q / "project.json").exists():
            return q
    return None


class RW:
    """The Research Workbench store: projects and the inbox."""

    def __init__(self, root):
        self.root = Path(root)
        (self.root / "projects").mkdir(parents=True, exist_ok=True)
        self.db_path = self.root / "rw.sqlite"
        self._local = threading.local()
        con = self._con()
        con.execute("PRAGMA journal_mode=WAL")
        con.executescript(DDL)
        self._projects = {}
        self._plock = threading.Lock()

    def _con(self):
        con = getattr(self._local, "con", None)
        if con is None:
            con = sqlite3.connect(str(self.db_path), timeout=60, isolation_level=None, check_same_thread=False)
            con.row_factory = sqlite3.Row
            con.execute("PRAGMA busy_timeout=60000")
            self._local.con = con
        return con

    def log(self, kind, project_id=None, item_id=None, **data):
        self._con().execute("INSERT INTO rwlog(at_ms,kind,project_id,item_id,data) VALUES(?,?,?,?,?)",
                            (now_ms(), kind, project_id, item_id, json.dumps(data, default=str)[:4000]))

    # ------------------------------------------------------------------ projects
    def create_project(self, name):
        name = name.strip()
        if not name:
            raise ValueError("a project needs a name")
        if self._con().execute("SELECT 1 FROM projects WHERE name=?", (name,)).fetchone():
            raise ValueError(f"project {name!r} exists")
        pid = f"prj_{slug(name)}_{uuid.uuid4().hex[:6]}"
        folder = self.root / "projects" / pid
        folder.mkdir(parents=True)
        (folder / "project.json").write_text(json.dumps({"project_id": pid, "name": name, "created_ms": now_ms()},
                                                        indent=1))
        self._con().execute("INSERT INTO projects VALUES(?,?,?,?)", (pid, name, now_ms(), str(folder)))
        self.log("project_created", pid, name=name)
        return self.project(pid)

    def projects(self):
        return [dict(r) for r in self._con().execute("SELECT * FROM projects ORDER BY created_ms")]

    def project(self, key):
        """By id or name."""
        r = self._con().execute("SELECT * FROM projects WHERE project_id=? OR name=?", (key, key)).fetchone()
        if not r:
            raise KeyError(f"no project {key!r}")
        with self._plock:
            if r["project_id"] not in self._projects:
                self._projects[r["project_id"]] = Project(r["folder"], r["project_id"], r["name"])
            return self._projects[r["project_id"]]

    # ------------------------------------------------------------------ inbox
    def submit(self, project, objective, priority="interactive", due_ms=None, client="cli", settings=None):
        if priority not in PRIORITIES:
            raise ValueError(f"priority must be one of {PRIORITIES}")
        if not objective.strip():
            raise ValueError("empty objective")
        p = self.project(project)
        iid = f"inb_{uuid.uuid4().hex[:12]}"
        t = now_ms()
        self._con().execute("INSERT INTO inbox(item_id,project_id,objective,priority,due_ms,state,created_ms,updated_ms,"
                            "client,settings) VALUES(?,?,?,?,?,?,?,?,?,?)",
                            (iid, p.project_id, objective.strip()[:4000], priority, due_ms, "queued", t, t, client,
                             json.dumps(settings or {})))
        self.log("submitted", p.project_id, iid, client=client, priority=priority)
        return iid

    def inbox(self, state=None, project=None):
        q, a = "SELECT * FROM inbox WHERE 1=1", []
        if state:
            states = state if isinstance(state, (list, tuple)) else [state]
            q += f" AND state IN ({','.join('?' * len(states))})"
            a += list(states)
        if project:
            q += " AND project_id=?"
            a.append(self.project(project).project_id)
        rows = [dict(r) for r in self._con().execute(q, a)]
        for r in rows:
            r["settings"] = json.loads(r["settings"] or "{}")
        # interactive first, then due date (earliest first, none last), then arrival
        rows.sort(key=lambda r: (r["priority"] != "interactive", r["due_ms"] or 1 << 62, r["created_ms"]))
        return rows

    def item(self, item_id):
        r = self._con().execute("SELECT * FROM inbox WHERE item_id=?", (item_id,)).fetchone()
        if not r:
            raise KeyError(f"no inbox item {item_id}")
        d = dict(r)
        d["settings"] = json.loads(d["settings"] or "{}")
        return d

    def set_item(self, item_id, **cols):
        cols["updated_ms"] = now_ms()
        sets = ", ".join(f"{k}=?" for k in cols)
        self._con().execute(f"UPDATE inbox SET {sets} WHERE item_id=?", (*cols.values(), item_id))

    def claim(self, item_id, run_id):
        """queued -> running, atomically (two dispatchers never start the same item)."""
        cur = self._con().execute("UPDATE inbox SET state='running', run_id=?, updated_ms=? WHERE item_id=? AND "
                                  "state='queued'", (run_id, now_ms(), item_id))
        return cur.rowcount == 1

    def cancel(self, item_id, why="cancelled by a person"):
        it = self.item(item_id)
        if it["state"] in ("done", "failed", "cancelled"):
            return it["state"]
        if it["run_id"] and it["state"] in ("running", "waiting"):
            p = self.project(it["project_id"])
            run = p.wb.run(it["run_id"])
            if run["state"] == "running":
                p.wb.finish_run(it["run_id"], "cancelled", why)
        self.set_item(item_id, state="cancelled", note=why[:500])
        self.log("cancelled", it["project_id"], item_id, why=why)
        return "cancelled"
