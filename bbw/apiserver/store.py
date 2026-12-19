"""Community records: accounts, saved stories, follows, disputes, reports, evidence, decisions.

Kept apart from the newsroom's database, behind this one class, so the store can move to
PostgreSQL later without touching the routes. Editorial history is append-only: a status change
is a new row in `decisions` with a reason; the current status on a submission is a cache of the
last decision.
"""
from __future__ import annotations

import hashlib
import json
import secrets
import sqlite3
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS users(
  id TEXT PRIMARY KEY, apple_sub TEXT UNIQUE, dev_name TEXT UNIQUE, display_name TEXT,
  role TEXT NOT NULL DEFAULT 'reader', created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS sessions(
  token_hash TEXT PRIMARY KEY, user_id TEXT NOT NULL, created_at TEXT NOT NULL, expires_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS saved(
  user_id TEXT NOT NULL, story_id TEXT NOT NULL, saved_at TEXT NOT NULL, PRIMARY KEY(user_id, story_id));
CREATE TABLE IF NOT EXISTS follows(
  user_id TEXT NOT NULL, kind TEXT NOT NULL, target TEXT NOT NULL, created_at TEXT NOT NULL,
  PRIMARY KEY(user_id, kind, target));
CREATE TABLE IF NOT EXISTS submissions(
  id TEXT PRIMARY KEY, kind TEXT NOT NULL, user_id TEXT NOT NULL, status TEXT NOT NULL, outcome TEXT,
  story_id TEXT, rev INTEGER, claim_id TEXT, claim_text TEXT,
  credit TEXT NOT NULL, pseudonym TEXT, confidentiality TEXT NOT NULL,
  payload TEXT NOT NULL, public_explanation TEXT, appeals INTEGER NOT NULL DEFAULT 0,
  created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS evidence(
  id TEXT PRIMARY KEY, submission_id TEXT NOT NULL, user_id TEXT NOT NULL, kind TEXT NOT NULL,
  url TEXT, quote TEXT, note TEXT, confidentiality TEXT NOT NULL,
  filename TEXT, content_type TEXT, size INTEGER, sha256 TEXT, stored_name TEXT,
  scan_status TEXT, upload_expires TEXT, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS decisions(
  id INTEGER PRIMARY KEY AUTOINCREMENT, submission_id TEXT NOT NULL, actor_id TEXT NOT NULL,
  actor_role TEXT NOT NULL, from_status TEXT, to_status TEXT NOT NULL, outcome TEXT,
  reason TEXT NOT NULL, public_explanation TEXT, internal_note TEXT, t TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS moderation(
  id INTEGER PRIMARY KEY AUTOINCREMENT, submission_id TEXT, check_name TEXT NOT NULL,
  result TEXT NOT NULL, detail TEXT, t TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS clarifications(
  id INTEGER PRIMARY KEY AUTOINCREMENT, submission_id TEXT NOT NULL, author_id TEXT NOT NULL,
  author_role TEXT NOT NULL, kind TEXT NOT NULL, text TEXT NOT NULL, t TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS notifications(
  id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT NOT NULL, submission_id TEXT, text TEXT NOT NULL,
  t TEXT NOT NULL, read INTEGER NOT NULL DEFAULT 0);
"""

# The editorial route a submission takes (docs/COMMUNITY.md). Owners move draft -> submitted and
# ask for an appeal; everything else is an editor's decision with a recorded reason.
STATUSES = ["draft", "submitted", "initial_checks", "editorial_review", "evidence_assessment",
            "decided", "published", "closed", "appealed"]
OUTCOMES = ["supported", "partly_supported", "insufficient", "contradicted", "interpretative", "rejected"]
EDITOR_MOVES = {
    "initial_checks": {"editorial_review", "closed"},
    "editorial_review": {"evidence_assessment", "closed"},
    "evidence_assessment": {"decided", "editorial_review"},
    "decided": {"published", "closed", "evidence_assessment"},
    "appealed": {"editorial_review", "closed"},
}
OPEN = ("submitted", "initial_checks", "editorial_review", "evidence_assessment", "appealed")
STATUS_TEXT = {
    "draft": "Draft, not sent", "submitted": "Received", "initial_checks": "Initial checks",
    "editorial_review": "Editorial review", "evidence_assessment": "Evidence assessment",
    "decided": "Decision made", "published": "Published", "closed": "Closed", "appealed": "Appeal requested",
}


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def new_id(prefix: str) -> str:
    return f"{prefix}_{secrets.token_hex(6)}"


class Store:
    def __init__(self, path: Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.c = sqlite3.connect(str(path), check_same_thread=False)
        self.c.row_factory = sqlite3.Row
        self.c.execute("PRAGMA journal_mode=WAL")
        self.c.execute("PRAGMA foreign_keys=ON")
        self.c.executescript(SCHEMA)
        self.lock = threading.RLock()

    def q(self, sql, *args):
        with self.lock:
            return [dict(r) for r in self.c.execute(sql, args).fetchall()]

    def one(self, sql, *args):
        r = self.q(sql, *args)
        return r[0] if r else None

    def x(self, sql, *args):
        with self.lock:
            cur = self.c.execute(sql, args)
            self.c.commit()
            return cur

    # --- accounts --------------------------------------------------------------------------
    def user_for(self, *, apple_sub=None, dev_name=None, display_name=None) -> dict:
        col, val = ("apple_sub", apple_sub) if apple_sub else ("dev_name", dev_name)
        u = self.one(f"SELECT * FROM users WHERE {col}=?", val)
        if u:
            return u
        uid = new_id("u")
        self.x(f"INSERT INTO users(id,{col},display_name,created_at) VALUES(?,?,?,?)", uid, val, display_name, now())
        return self.one("SELECT * FROM users WHERE id=?", uid)

    def set_role(self, uid: str, role: str):
        assert role in ("reader", "editor")
        self.x("UPDATE users SET role=? WHERE id=?", role, uid)

    def set_display_name(self, uid: str, name: str | None):
        self.x("UPDATE users SET display_name=? WHERE id=?", name, uid)

    def new_session(self, uid: str, days: int = 30) -> tuple[str, str]:
        token = secrets.token_urlsafe(32)
        exp = (datetime.now(timezone.utc) + timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")
        self.x("INSERT INTO sessions VALUES(?,?,?,?)", hashlib.sha256(token.encode()).hexdigest(), uid, now(), exp)
        return token, exp

    def session_user(self, token: str) -> dict | None:
        s = self.one("SELECT * FROM sessions WHERE token_hash=?", hashlib.sha256(token.encode()).hexdigest())
        if not s or s["expires_at"] < now():
            return None
        return self.one("SELECT * FROM users WHERE id=?", s["user_id"])

    def end_session(self, token: str):
        self.x("DELETE FROM sessions WHERE token_hash=?", hashlib.sha256(token.encode()).hexdigest())

    # --- saved and following ---------------------------------------------------------------
    def saved(self, uid):
        return self.q("SELECT story_id, saved_at FROM saved WHERE user_id=? ORDER BY saved_at DESC", uid)

    def save(self, uid, sid):
        self.x("INSERT OR IGNORE INTO saved VALUES(?,?,?)", uid, sid, now())

    def unsave(self, uid, sid):
        self.x("DELETE FROM saved WHERE user_id=? AND story_id=?", uid, sid)

    def follows(self, uid):
        return self.q("SELECT kind, target, created_at FROM follows WHERE user_id=? ORDER BY created_at DESC", uid)

    def follow(self, uid, kind, target):
        self.x("INSERT OR IGNORE INTO follows VALUES(?,?,?,?)", uid, kind, target, now())

    def unfollow(self, uid, kind, target):
        self.x("DELETE FROM follows WHERE user_id=? AND kind=? AND target=?", uid, kind, target)

    def followers(self, kind, target):
        return [r["user_id"] for r in self.q("SELECT user_id FROM follows WHERE kind=? AND target=?", kind, target)]

    # --- submissions -----------------------------------------------------------------------
    def create_submission(self, *, kind, uid, payload, credit, pseudonym, confidentiality,
                          story_id=None, rev=None, claim_id=None, claim_text=None) -> dict:
        sid = new_id("d" if kind == "dispute" else "r")
        t = now()
        self.x("INSERT INTO submissions(id,kind,user_id,status,story_id,rev,claim_id,claim_text,credit,pseudonym,"
               "confidentiality,payload,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
               sid, kind, uid, "draft", story_id, rev, claim_id, claim_text, credit, pseudonym, confidentiality,
               json.dumps(payload), t, t)
        return self.submission(sid)

    def submission(self, sid) -> dict | None:
        s = self.one("SELECT * FROM submissions WHERE id=?", sid)
        if s:
            s["payload"] = json.loads(s["payload"])
        return s

    def update_draft(self, sid, payload, credit, pseudonym, confidentiality):
        self.x("UPDATE submissions SET payload=?, credit=?, pseudonym=?, confidentiality=?, updated_at=? WHERE id=? AND status='draft'",
               json.dumps(payload), credit, pseudonym, confidentiality, now(), sid)

    def user_submissions(self, uid):
        rows = self.q("SELECT * FROM submissions WHERE user_id=? ORDER BY updated_at DESC", uid)
        for r in rows:
            r["payload"] = json.loads(r["payload"])
        return rows

    def queue(self, statuses=OPEN):
        marks = ",".join("?" * len(statuses))
        rows = self.q(f"SELECT * FROM submissions WHERE status IN ({marks}) ORDER BY updated_at", *statuses)
        for r in rows:
            r["payload"] = json.loads(r["payload"])
        return rows

    def open_duplicate(self, uid, story_id, claim_id, exclude):
        marks = ",".join("?" * len(OPEN))
        return self.one(f"SELECT id FROM submissions WHERE user_id=? AND story_id=? AND claim_id=? AND id<>? AND status IN ({marks})",
                        uid, story_id, claim_id, exclude, *OPEN)

    def submitted_since(self, uid, seconds):
        cut = datetime.fromtimestamp(time.time() - seconds, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        return self.one("SELECT COUNT(*) n FROM decisions WHERE actor_id=? AND to_status='submitted' AND t>=?", uid, cut)["n"]

    def move(self, sid, *, actor, role, to, reason, outcome=None, public_explanation=None, internal_note=None):
        """The only way a submission's status changes: one appended decision with a reason."""
        if not reason or not reason.strip():
            raise ValueError("every change needs a recorded reason")
        with self.lock:
            s = self.submission(sid)
            self.c.execute("INSERT INTO decisions(submission_id,actor_id,actor_role,from_status,to_status,outcome,reason,"
                           "public_explanation,internal_note,t) VALUES(?,?,?,?,?,?,?,?,?,?)",
                           (sid, actor, role, s["status"], to, outcome, reason.strip(), public_explanation, internal_note, now()))
            sets = ["status=?", "updated_at=?"]
            vals = [to, now()]
            if outcome is not None:
                sets.append("outcome=?"); vals.append(outcome)
            if public_explanation is not None:
                sets.append("public_explanation=?"); vals.append(public_explanation)
            if to == "appealed":
                sets.append("appeals=appeals+1")
            self.c.execute(f"UPDATE submissions SET {', '.join(sets)} WHERE id=?", (*vals, sid))
            self.c.commit()
        if s["user_id"] != actor:
            self.notify(s["user_id"], sid, f"Your {s['kind']} {sid}: {STATUS_TEXT[to]}")

    def decisions(self, sid):
        return self.q("SELECT * FROM decisions WHERE submission_id=? ORDER BY id", sid)

    def moderate(self, sid, check, result, detail=""):
        self.x("INSERT INTO moderation(submission_id,check_name,result,detail,t) VALUES(?,?,?,?,?)", sid, check, result, detail, now())

    def moderation(self, sid):
        return self.q("SELECT check_name, result, detail, t FROM moderation WHERE submission_id=? ORDER BY id", sid)

    def published_disputes(self, story_id):
        rows = self.q("SELECT * FROM submissions WHERE kind='dispute' AND story_id=? AND status='published' ORDER BY updated_at DESC", story_id)
        for r in rows:
            r["payload"] = json.loads(r["payload"])
        return rows

    # --- evidence --------------------------------------------------------------------------
    def add_evidence(self, sid, uid, **f) -> dict:
        eid = new_id("ev")
        cols = ["id", "submission_id", "user_id", "created_at"] + list(f)
        self.x(f"INSERT INTO evidence({','.join(cols)}) VALUES({','.join('?' * len(cols))})", eid, sid, uid, now(), *f.values())
        return self.evidence_item(eid)

    def evidence_item(self, eid):
        return self.one("SELECT * FROM evidence WHERE id=?", eid)

    def evidence(self, sid):
        return self.q("SELECT * FROM evidence WHERE submission_id=? ORDER BY created_at", sid)

    def finish_upload(self, eid, size, sha256, stored_name, scan_status):
        self.x("UPDATE evidence SET size=?, sha256=?, stored_name=?, scan_status=?, upload_expires=NULL WHERE id=?",
               size, sha256, stored_name, scan_status, eid)

    # --- clarifications and notifications --------------------------------------------------------
    def clarify(self, sid, author, role, kind, text):
        self.x("INSERT INTO clarifications(submission_id,author_id,author_role,kind,text,t) VALUES(?,?,?,?,?,?)",
               sid, author, role, kind, text, now())

    def clarifications(self, sid):
        return self.q("SELECT kind, author_role, text, t FROM clarifications WHERE submission_id=? ORDER BY id", sid)

    def notify(self, uid, sid, text):
        self.x("INSERT INTO notifications(user_id,submission_id,text,t) VALUES(?,?,?,?)", uid, sid, text, now())

    def notifications(self, uid):
        return self.q("SELECT id, submission_id, text, t, read FROM notifications WHERE user_id=? ORDER BY id DESC LIMIT 100", uid)
