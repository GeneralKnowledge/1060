"""memstore.py - the Memory Steward's archive (Phase 1, standalone, stdlib only).

Everything a conversation ever said is kept verbatim (lossless archive); compressed memory is a second, derived
layer whose every item points back at the messages it came from. Nothing here ever edits a live prompt: the
context builder (steward.py) reads a published memory version and renders a *new* prompt from it.

Tables
  messages   raw turns, append-only, (conv, seq) unique; FTS5 index for recall
  items      typed memory items (see TYPES), each with source refs, status and the version that created it
  refs       item -> message seq (every retained claim has at least one)
  segments   hierarchical narrative summaries (level 0 = one segment of raw turns, level 1+ = summaries of
             summaries, LCM-style), with the seq range they cover
  versions   published memory versions: watermark (last seq the steward has digested), counts, outcome
"""
import json
import sqlite3
import time

# Knowledge triage (Compaction Cliff, arXiv 2608.22752, adapted to our work): how much distortion each type tolerates.
#   keep  = verbatim, never merged, always rendered (losing one is a failure the verifier reports)
#   exact = text may be shortened but every number / id must survive, conditions are mandatory (results)
#   merge = may be merged or superseded by a newer item on the same subject
#   drop  = episodic: becomes a segment summary + archive pointer, recalled on demand
TYPES = {
    "constraint":    {"policy": "keep",  "prio": 0, "pin": True},   # instructions, rules ("never X", "default paths stay identical")
    "decision":      {"policy": "keep",  "prio": 1, "pin": True},   # what was decided, by whom, when
    "result":        {"policy": "exact", "prio": 2, "pin": False},  # measured numbers + the conditions they hold under
    "open_question": {"policy": "keep",  "prio": 3, "pin": False},  # until a later item resolves it
    "reference":     {"policy": "keep",  "prio": 4, "pin": False},  # PRs, commits, branches, files
    "fact":          {"policy": "merge", "prio": 5, "pin": False},  # stable facts (GTX 1060, 6 GB, Pascal)
    "progress":      {"policy": "merge", "prio": 6, "pin": False},  # state of work; newer supersedes older
    "preference":    {"policy": "merge", "prio": 7, "pin": False},
    "episodic":      {"policy": "drop",  "prio": 9, "pin": False},
}

SCHEMA = """
CREATE TABLE IF NOT EXISTS messages(
  conv TEXT NOT NULL, seq INTEGER NOT NULL, role TEXT NOT NULL, content TEXT NOT NULL,
  tokens INTEGER NOT NULL, ts REAL NOT NULL, PRIMARY KEY(conv, seq));
CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(content, conv UNINDEXED, seq UNINDEXED);
CREATE TABLE IF NOT EXISTS items(
  id INTEGER PRIMARY KEY, conv TEXT NOT NULL, type TEXT NOT NULL, text TEXT NOT NULL,
  conditions TEXT NOT NULL DEFAULT '', subject TEXT NOT NULL DEFAULT '', pinned INTEGER NOT NULL DEFAULT 0,
  status TEXT NOT NULL DEFAULT 'active', superseded_by INTEGER, superseded_in INTEGER, level INTEGER NOT NULL DEFAULT 2,
  version INTEGER NOT NULL, hits INTEGER NOT NULL DEFAULT 0, tokens INTEGER NOT NULL DEFAULT 0, flags TEXT NOT NULL DEFAULT '');
CREATE VIRTUAL TABLE IF NOT EXISTS items_fts USING fts5(text, conditions, conv UNINDEXED, id UNINDEXED);
CREATE TABLE IF NOT EXISTS refs(item INTEGER NOT NULL, conv TEXT NOT NULL, seq INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS segments(
  id INTEGER PRIMARY KEY, conv TEXT NOT NULL, level INTEGER NOT NULL, first INTEGER NOT NULL, last INTEGER NOT NULL,
  text TEXT NOT NULL, tokens INTEGER NOT NULL, version INTEGER NOT NULL, folded INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS versions(
  conv TEXT NOT NULL, version INTEGER NOT NULL, watermark INTEGER NOT NULL, ts REAL NOT NULL,
  ok INTEGER NOT NULL, note TEXT NOT NULL DEFAULT '', PRIMARY KEY(conv, version));
"""


def approx_tokens(text):
    """Cheap token estimate (~3.6 chars per Qwen token on English + code). The context builder takes a real
    counter (serve.py /tokenize) when one is available; this is only the default."""
    return max(1, (len(text) + 3) * 10 // 36)


def fts_query(text):
    """A safe FTS5 OR-query from free text (FTS syntax characters dropped)."""
    words = []
    for w in "".join(c if c.isalnum() else " " for c in text.lower()).split():
        if len(w) > 2 and w not in STOP and w not in words:
            words.append(w)
    return " OR ".join(f'"{w}"' for w in words[:24])


STOP = set("the and for are but not you your with this that from have has was were what when which who why how "
           "can will would should could does did into about than then them they their there here also just only "
           "our out over its it's all any each more most some such very".split())


class Store:
    def __init__(self, path=":memory:", count=approx_tokens):
        self.db = sqlite3.connect(path)
        self.db.executescript(SCHEMA)
        self.count = count

    # ---- raw archive (append-only) -------------------------------------------------------------------------
    def append(self, conv, role, content):
        seq = self.last_seq(conv) + 1
        with self.db:
            self.db.execute("INSERT INTO messages VALUES(?,?,?,?,?,?)",
                            (conv, seq, role, content, self.count(content), time.time()))
            self.db.execute("INSERT INTO messages_fts(content, conv, seq) VALUES(?,?,?)", (content, conv, seq))
        return seq

    def last_seq(self, conv):
        r = self.db.execute("SELECT MAX(seq) FROM messages WHERE conv=?", (conv,)).fetchone()[0]
        return r or 0

    def messages(self, conv, first=1, last=None):
        last = self.last_seq(conv) if last is None else last
        return [dict(seq=s, role=r, content=c, tokens=t) for s, r, c, t in self.db.execute(
            "SELECT seq, role, content, tokens FROM messages WHERE conv=? AND seq BETWEEN ? AND ? ORDER BY seq",
            (conv, first, last))]

    def message(self, conv, seq):
        m = self.messages(conv, seq, seq)
        return m[0] if m else None

    # ---- versions ------------------------------------------------------------------------------------------
    def version(self, conv):
        """Latest published (ok) version and its watermark; (0, 0) before the first."""
        r = self.db.execute("SELECT version, watermark FROM versions WHERE conv=? AND ok=1 ORDER BY version DESC LIMIT 1",
                            (conv,)).fetchone()
        return r if r else (0, 0)

    def record_failure(self, conv, note):
        v = (self.db.execute("SELECT MAX(version) FROM versions WHERE conv=?", (conv,)).fetchone()[0] or 0) + 1
        with self.db:
            self.db.execute("INSERT INTO versions VALUES(?,?,?,?,0,?)", (conv, v, self.version(conv)[1], time.time(), note[:500]))

    def publish(self, conv, watermark, items, segments, supersede, note=""):
        """One transaction: new items + segments + superseded ids become version v+1, or nothing changes.
        items: dicts {type, text, conditions, subject, refs[seq], flags}; supersede: [(old_id, new_index)]."""
        v = (self.db.execute("SELECT MAX(version) FROM versions WHERE conv=?", (conv,)).fetchone()[0] or 0) + 1
        with self.db:   # rolls back on any exception
            ids = []
            for it in items:
                t = TYPES[it["type"]]
                cur = self.db.execute(
                    "INSERT INTO items(conv,type,text,conditions,subject,pinned,level,version,tokens,flags) VALUES(?,?,?,?,?,?,?,?,?,?)",
                    (conv, it["type"], it["text"], it.get("conditions", ""), it.get("subject", ""), int(t["pin"]),
                     2 if t["policy"] == "drop" else 1, v, self.count(render_item_text(it)), it.get("flags", "")))
                iid = cur.lastrowid
                ids.append(iid)
                self.db.execute("INSERT INTO items_fts(text, conditions, conv, id) VALUES(?,?,?,?)",
                                (it["text"], it.get("conditions", ""), conv, iid))
                for s in sorted(set(it["refs"])):
                    self.db.execute("INSERT INTO refs VALUES(?,?,?)", (iid, conv, s))
            for old, new_index in supersede:
                self.db.execute("UPDATE items SET status='superseded', superseded_by=?, superseded_in=?, level=2 WHERE id=? AND conv=?",
                                (ids[new_index] if new_index is not None else None, v, old, conv))
            for sg in segments:
                self.db.execute("INSERT INTO segments(conv,level,first,last,text,tokens,version) VALUES(?,?,?,?,?,?,?)",
                                (conv, sg["level"], sg["first"], sg["last"], sg["text"], self.count(sg["text"]), v))
                for fid in sg.get("folds", []):
                    self.db.execute("UPDATE segments SET folded=1 WHERE id=?", (fid,))
            self.db.execute("INSERT INTO versions VALUES(?,?,?,?,1,?)", (conv, v, watermark, time.time(), note[:500]))
        return v, ids

    # ---- reading memory --------------------------------------------------------------------------------------
    def items(self, conv, status="active", version=None):
        """Items of a conversation. version=v: the memory exactly as version v published it (created at or before v,
        not yet superseded at v), so an agent can keep the version it started on while the steward publishes newer."""
        q = "SELECT id,type,text,conditions,subject,pinned,status,level,version,hits,tokens,flags FROM items WHERE conv=?"
        a = [conv]
        if version is not None:
            q += " AND version<=? AND (superseded_in IS NULL OR superseded_in>?)"
            a += [version, version]
        elif status:
            q += " AND status=?"
            a.append(status)
        keys = "id type text conditions subject pinned status level version hits tokens flags".split()
        out = [dict(zip(keys, r)) for r in self.db.execute(q + " ORDER BY id", a)]
        for it in out:
            it["refs"] = [s for (s,) in self.db.execute("SELECT seq FROM refs WHERE item=? ORDER BY seq", (it["id"],))]
        return out

    def segments(self, conv, live_only=True):
        q = "SELECT id, level, first, last, text, tokens FROM segments WHERE conv=?" + (" AND folded=0" if live_only else "")
        return [dict(id=i, level=l, first=f, last=la, text=t, tokens=n)
                for i, l, f, la, t, n in self.db.execute(q + " ORDER BY first, level", (conv,))]

    def hit(self, ids):
        with self.db:
            self.db.executemany("UPDATE items SET hits=hits+1 WHERE id=?", [(i,) for i in ids])

    # ---- recall (lossless: the originals are always there) ---------------------------------------------------
    def search_messages(self, conv, query, before=None, k=5):
        fq = fts_query(query)
        if not fq:
            return []
        rows = self.db.execute("SELECT seq, bm25(messages_fts) FROM messages_fts WHERE messages_fts MATCH ? AND conv=? "
                               "ORDER BY bm25(messages_fts) LIMIT ?", (fq, conv, k * 4)).fetchall()
        out = [int(s) for s, _ in rows if before is None or int(s) < before]
        return out[:k]

    def search_items(self, conv, query, k=8):
        fq = fts_query(query)
        if not fq:
            return []
        rows = self.db.execute("SELECT id FROM items_fts WHERE items_fts MATCH ? AND conv=? ORDER BY bm25(items_fts) LIMIT ?",
                               (fq, conv, k)).fetchall()
        return [int(i) for (i,) in rows]


def render_item_text(it):
    s = it["text"]
    if it.get("conditions") and it["conditions"].strip() != it["text"].strip():
        s += f" [conditions: {it['conditions']}]"
    return s


def dump(store, conv):
    return json.dumps({"version": store.version(conv), "items": store.items(conv, status=None),
                       "segments": store.segments(conv, live_only=False)}, indent=1)
