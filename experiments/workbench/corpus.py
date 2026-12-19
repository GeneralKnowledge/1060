"""A project's documents: ingestion into chunks, BM25 retrieval, and the runtime's citation check (RW1).

Ingestion keeps the original file and its extracted text; every chunk records the character offsets it covers, so a
citation (chunk id + exact quote) can be checked by code against what the document really says. Retrieval is SQLite
FTS5 with BM25 ranking (porter stemming): keyword search first, measured by stress test 1, before any embedding model.

  Markdown, text, source code, JSON/TOML/YAML   split on blank lines, Markdown headings carried as a heading path
  CSV / TSV                                     blocks of rows, each block repeats the header line
  PDF                                           text from `pdftotext -layout` when it is installed; otherwise the file
                                                is recorded as skipped (never silently dropped)

Every search and read is logged (retrievals, reads) with the run and task that asked, so diagnostics can measure how
much retrieved material was actually used and how often the same search was repeated. Standard library only.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import sqlite3
import subprocess
import threading
import time
from pathlib import Path

CHUNK_CHARS = 1200          # target chunk size; a paragraph longer than this is split on sentence or line ends
CSV_ROWS = 25
TEXT_EXT = {".md", ".markdown", ".txt", ".rst", ".py", ".rs", ".swift", ".c", ".h", ".cu", ".cuh", ".sh", ".js",
            ".ts", ".json", ".toml", ".yaml", ".yml", ".ini", ".cfg", ".html", ".tex", ".log"}
TABLE_EXT = {".csv": ",", ".tsv": "\t"}
MAX_FILE_BYTES = 8 * 1024 * 1024
MIN_QUOTE = 12              # normalised characters; shorter quotes prove nothing ...
MIN_QUOTE_NUM = 8           # ... except a number with its unit ("183.4 tok/s"), the commonest research fact

DDL = """
CREATE TABLE IF NOT EXISTS docs(
  doc_id TEXT PRIMARY KEY, name TEXT NOT NULL, path TEXT NOT NULL, kind TEXT NOT NULL, sha256 TEXT NOT NULL,
  bytes INTEGER NOT NULL, chars INTEGER NOT NULL, chunks INTEGER NOT NULL, status TEXT NOT NULL, note TEXT,
  added_ms INTEGER NOT NULL, source TEXT, mtime REAL);
CREATE TABLE IF NOT EXISTS chunks(
  chunk_id TEXT PRIMARY KEY, doc_id TEXT NOT NULL, n INTEGER NOT NULL, heading TEXT NOT NULL,
  start INTEGER NOT NULL, end INTEGER NOT NULL, text TEXT NOT NULL);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(text, heading, name, chunk_id UNINDEXED,
  tokenize='porter unicode61');
CREATE TABLE IF NOT EXISTS doctext(doc_id TEXT PRIMARY KEY, text TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS retrievals(
  id INTEGER PRIMARY KEY, at_ms INTEGER NOT NULL, run_id TEXT, task_id TEXT, query TEXT NOT NULL,
  norm TEXT NOT NULL, k INTEGER NOT NULL, results TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS reads(
  id INTEGER PRIMARY KEY, at_ms INTEGER NOT NULL, run_id TEXT, task_id TEXT, chunk_id TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS ingest_log(
  id INTEGER PRIMARY KEY, at_ms INTEGER NOT NULL, name TEXT NOT NULL, sha256 TEXT NOT NULL, outcome TEXT NOT NULL);
"""

STOP = frozenset("""a an the and or but if of to in on at for with is are was were be been it this that these those
i you me my your we our he she they them his her their what which who whom how when where why do does did can could
would should will shall may might have has had not no yes so as by from about into than then there here also just
please tell give find show list compare does any all each more most other""".split())


def now_ms():
    return int(time.time() * 1000)


def norm_text(s):
    """What a quote is compared on: case, whitespace and Markdown/table punctuation do not count."""
    s = s.lower()
    s = re.sub(r"[`*_|>#\u2018\u2019\u201c\u201d\"']", "", s)
    s = s.replace("\u2013", "-").replace("\u2014", "-").replace("\u00a0", " ")
    return re.sub(r"\s+", " ", s).strip()


def query_terms(text):
    toks = re.findall(r"[A-Za-z0-9]+(?:[.\-][A-Za-z0-9]+)*", text or "")
    out = []
    for t in toks:
        for part in re.split(r"[.\-]", t) if re.search(r"[A-Za-z]", t) else [t]:
            p = part.lower()
            if (len(p) >= 2 or p.isdigit()) and p not in STOP and p not in out:
                out.append(p)
    return out


def fts_query(text):
    terms = query_terms(text)
    # "8.3" -> phrase "8 3" (the tokenizer splits on the dot); words OR'ed: BM25 ranks by how many match and how rare
    phrases = []
    for t in re.findall(r"\d+(?:\.\d+)+", text or ""):
        phrases.append('"' + " ".join(t.split(".")) + '"')
    return " OR ".join(phrases + [f'"{t}"' for t in terms])


# ---------------------------------------------------------------------------------------------- extraction
def extract(path):
    """(kind, text, note). kind: text | table | pdf | skipped."""
    p = Path(path)
    ext = p.suffix.lower()
    if p.stat().st_size > MAX_FILE_BYTES:
        return "skipped", "", f"larger than {MAX_FILE_BYTES} bytes"
    if ext == ".pdf":
        if not shutil.which("pdftotext"):
            return "skipped", "", "pdftotext is not installed (apt install poppler-utils)"
        try:
            r = subprocess.run(["pdftotext", "-layout", "-enc", "UTF-8", str(p), "-"], capture_output=True,
                               timeout=120)
        except subprocess.TimeoutExpired:
            return "skipped", "", "pdftotext timed out"
        if r.returncode != 0:
            return "skipped", "", "pdftotext failed: " + r.stderr.decode("utf-8", "replace")[:200]
        return "pdf", r.stdout.decode("utf-8", "replace").replace("\f", "\n\n"), ""
    if ext in TABLE_EXT:
        return "table", p.read_text("utf-8", "replace"), ""
    if ext in TEXT_EXT or ext == "":
        raw = p.read_bytes()
        if b"\x00" in raw[:4096]:
            return "skipped", "", "binary file"
        return "text", raw.decode("utf-8", "replace"), ""
    return "skipped", "", f"unsupported file type {ext}"


def _split_long(text, start, limit):
    """Pieces of one long paragraph at sentence or line ends: [(start, end)]."""
    out, i = [], 0
    while len(text) - i > limit:
        cut = -1
        for m in re.finditer(r"(?<=[.!?])\s+|\n", text[i:i + limit]):
            cut = m.end()
        if cut <= limit // 3:
            cut = limit
        out.append((start + i, start + i + cut))
        i += cut
    out.append((start + i, start + len(text)))
    return out


def chunk_text(text, limit=CHUNK_CHARS):
    """[(heading, start, end)] over the text; paragraphs (blank-line separated) are packed up to the limit, and a
    Markdown heading always starts a new chunk."""
    paras, heads = [], []
    for m in re.finditer(r"(?:[^\n]|\n(?!\s*\n))+", text):
        s, e = m.start(), m.end()
        body = text[s:e]
        hm = re.match(r"\s*(#{1,6})\s+(.+)", body)
        if hm:
            lvl = len(hm.group(1))
            heads = heads[:lvl - 1] + [hm.group(2).strip()[:80]]
        paras.append((s, e, " > ".join(heads), bool(hm)))
    chunks, cur = [], None
    for s, e, head, is_head in paras:
        if e - s > limit:
            if cur:
                chunks.append(cur)
                cur = None
            for a, b in _split_long(text[s:e], s, limit):
                chunks.append([head, a, b])
            continue
        if cur and (is_head or e - cur[1] > limit):
            chunks.append(cur)
            cur = None
        if cur is None:
            cur = [head, s, e]
        else:
            cur[2] = e
    if cur:
        chunks.append(cur)
    return [tuple(c) for c in chunks if text[c[1]:c[2]].strip()]


def chunk_table(text, sep, rows=CSV_ROWS):
    lines = text.splitlines(keepends=True)
    if not lines:
        return []
    header = lines[0]
    out, pos = [], len(header)
    body = lines[1:]
    for i in range(0, len(body), rows):
        blk = body[i:i + rows]
        n = sum(len(x) for x in blk)
        out.append((header.strip()[:120], pos, pos + n))
        pos += n
    return out or [("", 0, len(header))]


# ---------------------------------------------------------------------------------------------- the corpus
class Corpus:
    def __init__(self, root):
        """root: the project folder; documents are copied to root/docs, the index is root/corpus.sqlite."""
        self.root = Path(root)
        (self.root / "docs").mkdir(parents=True, exist_ok=True)
        self.path = self.root / "corpus.sqlite"
        self._local = threading.local()
        con = self._con()
        con.execute("PRAGMA journal_mode=WAL")
        con.executescript(DDL)

    def _con(self):
        con = getattr(self._local, "con", None)
        if con is None:
            con = sqlite3.connect(str(self.path), timeout=60, isolation_level=None, check_same_thread=False)
            con.row_factory = sqlite3.Row
            con.execute("PRAGMA busy_timeout=60000")
            self._local.con = con
        return con

    # ------------------------------------------------------------------ ingestion
    def add_file(self, path, name=None, source=None):
        """Ingest one file. Returns {doc_id, name, status, chunks, note}. The same content again is a no-op
        (status 'unchanged'), and is logged so diagnostics can count repeated ingestion."""
        p = Path(path)
        raw = p.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        # names keep their folders (two RESULTS.md files in different folders are two documents)
        name = "/".join(x for x in (name or p.name).replace("\\", "/").split("/") if x not in ("", ".", ".."))[-160:]
        con = self._con()
        same = con.execute("SELECT doc_id, name, chunks FROM docs WHERE sha256=?", (sha,)).fetchone()
        if same:
            con.execute("INSERT INTO ingest_log(at_ms,name,sha256,outcome) VALUES(?,?,?,?)",
                        (now_ms(), name, sha, "unchanged"))
            return {"doc_id": same["doc_id"], "name": same["name"], "status": "unchanged", "chunks": same["chunks"],
                    "note": "identical content already ingested"}
        kind, text, note = extract(p)
        con.execute("BEGIN IMMEDIATE")
        try:
            prev = con.execute("SELECT doc_id FROM docs WHERE name=?", (name,)).fetchone()
            if prev:   # a changed version of a known document replaces it (same id, so earlier citations stay readable)
                doc_id = prev["doc_id"]
                self._drop(con, doc_id)
            else:
                n = con.execute("SELECT COUNT(*) FROM docs").fetchone()[0] + 1
                doc_id = f"D{n}"
                while con.execute("SELECT 1 FROM docs WHERE doc_id=?", (doc_id,)).fetchone():
                    n += 1
                    doc_id = f"D{n}"
            dest = self.root / "docs" / f"{doc_id}_{name.replace('/', '_')}"
            dest.write_bytes(raw)
            spans = []
            if kind == "table":
                spans = chunk_table(text, TABLE_EXT[p.suffix.lower()])
            elif kind in ("text", "pdf"):
                spans = chunk_text(text)
            for i, (head, s, e) in enumerate(spans):
                cid = f"{doc_id}:{i + 1}"
                body = text[s:e]
                con.execute("INSERT INTO chunks VALUES(?,?,?,?,?,?,?)", (cid, doc_id, i + 1, head, s, e, body))
                con.execute("INSERT INTO chunks_fts(text, heading, name, chunk_id) VALUES(?,?,?,?)",
                            (body, head, name, cid))
            con.execute("INSERT INTO doctext VALUES(?,?)", (doc_id, text))
            status = "skipped" if kind == "skipped" else "ingested"
            con.execute("INSERT INTO docs VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        (doc_id, name, str(dest.relative_to(self.root)), kind, sha, len(raw), len(text), len(spans),
                         status, note or None, now_ms(), source, p.stat().st_mtime))
            con.execute("INSERT INTO ingest_log(at_ms,name,sha256,outcome) VALUES(?,?,?,?)",
                        (now_ms(), name, sha, "replaced" if prev else status))
            con.execute("COMMIT")
        except BaseException:
            con.execute("ROLLBACK")
            raise
        return {"doc_id": doc_id, "name": name, "status": status, "chunks": len(spans), "note": note}

    def add_path(self, path, source=None, base=None):
        """A file, or every file under a folder (sorted). Returns the per-file results. Names are paths relative to
        base (default: the current folder) when the file is under it, else relative to the folder given (or the
        bare file name), so same-named files in different folders stay separate documents."""
        p = Path(path)
        files = [p] if p.is_file() else sorted(x for x in p.rglob("*") if x.is_file() and not x.name.startswith("."))
        b = Path(base or Path.cwd()).resolve()

        def nm(f):
            fr = f.resolve()
            if fr.is_relative_to(b):
                return str(fr.relative_to(b))
            return f.name if p.is_file() else str(f.relative_to(p))
        return [self.add_file(f, name=nm(f), source=source) for f in files]

    @staticmethod
    def _drop(con, doc_id):
        ids = [r[0] for r in con.execute("SELECT chunk_id FROM chunks WHERE doc_id=?", (doc_id,))]
        for cid in ids:
            con.execute("DELETE FROM chunks_fts WHERE chunk_id=?", (cid,))
        con.execute("DELETE FROM chunks WHERE doc_id=?", (doc_id,))
        con.execute("DELETE FROM doctext WHERE doc_id=?", (doc_id,))
        con.execute("DELETE FROM docs WHERE doc_id=?", (doc_id,))

    def docs(self):
        return [dict(r) for r in self._con().execute("SELECT * FROM docs ORDER BY added_ms, doc_id")]

    # ------------------------------------------------------------------ retrieval
    def search(self, query, k=5, run_id=None, task_id=None, log=True):
        """BM25 top-k chunks: [{chunk_id, doc, heading, score, snippet}]. Logged with the asking run and task."""
        fq = fts_query(query)
        out = []
        if fq:
            rows = self._con().execute(
                "SELECT chunk_id, name, heading, bm25(chunks_fts, 1.0, 0.5, 0.5) AS score, "
                "snippet(chunks_fts, 0, '', '', ' … ', 24) AS snip FROM chunks_fts WHERE chunks_fts MATCH ? "
                "ORDER BY score LIMIT ?", (fq, int(k))).fetchall()
            out = [{"chunk_id": r["chunk_id"], "doc": r["name"], "heading": r["heading"],
                    "score": round(-r["score"], 3), "snippet": r["snip"]} for r in rows]
        if log:
            self._con().execute("INSERT INTO retrievals(at_ms,run_id,task_id,query,norm,k,results) VALUES(?,?,?,?,?,?,?)",
                                (now_ms(), run_id, task_id, query[:500], " ".join(sorted(query_terms(query)))[:500],
                                 int(k), json.dumps([o["chunk_id"] for o in out])))
        return out

    def chunk(self, chunk_id):
        r = self._con().execute("SELECT c.*, d.name FROM chunks c JOIN docs d USING(doc_id) WHERE chunk_id=?",
                                (str(chunk_id).strip(),)).fetchone()
        return dict(r) if r else None

    def read(self, chunk_id, run_id=None, task_id=None, log=True):
        c = self.chunk(chunk_id)
        if c and log:
            self._con().execute("INSERT INTO reads(at_ms,run_id,task_id,chunk_id) VALUES(?,?,?,?)",
                                (now_ms(), run_id, task_id, c["chunk_id"]))
        return c

    def neighbours(self, chunk_id):
        c = self.chunk(chunk_id)
        if not c:
            return None, None
        prev = self.chunk(f"{c['doc_id']}:{c['n'] - 1}") if c["n"] > 1 else None
        nxt = self.chunk(f"{c['doc_id']}:{c['n'] + 1}")
        return prev, nxt

    # ------------------------------------------------------------------ the citation check (runtime, not model)
    def check_quote(self, chunk_id, quote):
        """(ok, detail). The quote must appear, after normalising case, whitespace and Markdown punctuation, in the
        cited chunk (or run across its boundary into the next chunk). At least MIN_QUOTE characters."""
        q = norm_text(quote or "")
        need = MIN_QUOTE_NUM if re.search(r"\d", q) and re.search(r"[^\d\s.,]", q) else MIN_QUOTE
        if len(q) < need:
            return False, f"quote too short ({len(q)} chars, need {need})"
        c = self.chunk(chunk_id)
        if not c:
            return False, f"no chunk {chunk_id!r}"
        _, nxt = self.neighbours(chunk_id)
        hay = norm_text(c["text"] + (" " + nxt["text"][:400] if nxt else ""))
        if q in hay:
            return True, f"quote found in {c['chunk_id']} ({c['name']})"
        # a common small-model slip: the right words from the right document but another chunk of it
        doc = self._con().execute("SELECT text FROM doctext WHERE doc_id=?", (c["doc_id"],)).fetchone()
        if doc and q in norm_text(doc["text"]):
            return False, f"quote is in {c['name']} but not in chunk {c['chunk_id']}"
        return False, f"quote not found in {c['chunk_id']} ({c['name']})"

    MEASURE_RX = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)(?=\s*(?:tok/s|tokens?/s|ms|s\b|sec|GB|GiB|MB|MiB|%|x\b|W\b|Wh|°C))"
                            r"|(?<![\w.])(\d+\.\d+)(?![\w.])")
    INT_RX = re.compile(r"(?<![\w.])(\d{2,})(?![\w.])")

    def numbers_missing(self, chunk_id, claim_text):
        """Numbers a claim states that its cited evidence does not contain: measurements (decimals, numbers with a
        unit) must be in the cited passage, other numbers (a device like '4090', a count) in the same document.
        A real quote next to a claim about something else is the case this catches."""
        c = self.chunk(chunk_id)
        if not c:
            return []
        _, nxt = self.neighbours(chunk_id)
        passage = c["text"] + " " + (nxt["text"][:400] if nxt else "")
        pnums = {float(x) for x in re.findall(r"\d+(?:\.\d+)?", passage.replace(",", ""))}
        doc = self._con().execute("SELECT text FROM doctext WHERE doc_id=?", (c["doc_id"],)).fetchone()
        dnums = {x for x in re.findall(r"\d+", (doc["text"] if doc else "") + " " + c["name"])}
        out = []
        t = (claim_text or "").replace(",", "")
        for m in self.MEASURE_RX.finditer(t):
            v = m.group(1) or m.group(2)
            if float(v) not in pnums:
                out.append(v)
        for m in self.INT_RX.finditer(t):
            if m.group(1) not in dnums and m.group(1) not in out:
                out.append(m.group(1))
        return out

    def doc_of(self, chunk_id):
        c = self.chunk(chunk_id)
        return c["name"] if c else None

    # ------------------------------------------------------------------ diagnostics
    def retrievals(self, run_id=None):
        q, a = "SELECT * FROM retrievals", []
        if run_id:
            q, a = q + " WHERE run_id=?", [run_id]
        return [dict(r) for r in self._con().execute(q + " ORDER BY id", a)]

    def reads(self, run_id=None):
        q, a = "SELECT * FROM reads", []
        if run_id:
            q, a = q + " WHERE run_id=?", [run_id]
        return [dict(r) for r in self._con().execute(q + " ORDER BY id", a)]

    def ingest_log(self):
        return [dict(r) for r in self._con().execute("SELECT * FROM ingest_log ORDER BY id")]
