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


# Classification is story metadata: one primary category, secondary categories and areas
# (UK-wide, nations, regions) kept separately. JSON lists; 'provisional' until the Reader ran.
COLUMNS = {"source": "TEXT", "primary_category": "TEXT", "categories": "TEXT DEFAULT '[]'",
           "areas": "TEXT DEFAULT '[]'", "places": "TEXT DEFAULT '[]'", "classified_by": "TEXT"}


def connect():
    RUNS.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(RUNS / "newsroom.sqlite")
    c.row_factory = sqlite3.Row
    c.executescript(SCHEMA)
    have = {r[1] for r in c.execute("PRAGMA table_info(stories)")}
    for col, typ in COLUMNS.items():
        if col not in have:
            c.execute(f"ALTER TABLE stories ADD COLUMN {col} {typ}")
    c.commit()
    return c


def provisional(source, title):
    """Before analysis: the feed's own category and areas, else headline keywords. Marked provisional."""
    from . import taxonomy
    cats = (source or {}).get("categories") or [taxonomy.keyword_guess(title)]
    areas = (source or {}).get("areas") or ["uk"]
    return {"primary_category": cats[0], "categories": json.dumps(cats[1:]), "areas": json.dumps(areas),
            "classified_by": "feed" if (source or {}).get("categories") else "headline keywords"}


def classify(c, sid, cls):
    c.execute("UPDATE stories SET primary_category=?, categories=?, areas=?, places=?, classified_by='reader' WHERE id=?",
              (cls["primary_category"], json.dumps(cls["secondary_categories"]), json.dumps(cls["areas"]),
               json.dumps(cls["places"]), sid))


def event(c, story, kind, detail=""):
    c.execute("INSERT INTO events VALUES(?,?,?,?)",
              (now(), story, kind, detail if isinstance(detail, str) else json.dumps(detail)))
    c.commit()
