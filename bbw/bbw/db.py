"""Newsroom state in SQLite (PostgreSQL later; the schema is plain SQL)."""
import json, sqlite3

from .util import RUNS, now

SCHEMA = """
CREATE TABLE IF NOT EXISTS stories(
  id TEXT PRIMARY KEY, url TEXT UNIQUE, title TEXT, first_seen TEXT, state TEXT,
  bbc_version INTEGER DEFAULT 0, analysed_version INTEGER DEFAULT 0,
  attempts INTEGER DEFAULT 0, next_check TEXT, checks_done INTEGER DEFAULT 0, note TEXT);
CREATE TABLE IF NOT EXISTS events(
  t TEXT, story TEXT, kind TEXT, detail TEXT);
CREATE TABLE IF NOT EXISTS publications(
  story TEXT, rev INTEGER, t TEXT, bbc_version INTEGER, status TEXT, path TEXT, reason TEXT,
  PRIMARY KEY(story, rev));
"""


def connect():
    RUNS.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(RUNS / "newsroom.sqlite")
    c.row_factory = sqlite3.Row
    c.executescript(SCHEMA)
    return c


def event(c, story, kind, detail=""):
    c.execute("INSERT INTO events VALUES(?,?,?,?)",
              (now(), story, kind, detail if isinstance(detail, str) else json.dumps(detail)))
    c.commit()
