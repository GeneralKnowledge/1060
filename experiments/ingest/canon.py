"""The canonical document (ingest/0.1): what every reader produces, whatever the original format was.

    {"schema": "ingest/0.1",
     "source": {"name", "format", "sha256", "bytes"},          # the original is kept byte for byte by the caller
     "adapter": "docx", "adapter_version": 1, "path_taken": "direct" | "converted" | "ocr",
     "metadata": {"title", "author", ...},
     "blocks": [ {"id": "b12", "type": TYPE, "text": "...", ...}, ... ],
     "losses": [ {"what": "image", "count": 3, "detail": "kept as references, not described"} ],
     "confidence": 1.0}                                            # below 1 when text came from OCR or a guess

Block types: heading (level 1-6), paragraph, list_item (level), quote, code, table (rows: [[cell]]), image (src,
alt), footnote (ref), comment (ref, author, anchor), page_break. Optional on any block: marks [[start, end, kind]]
(italic, bold, underline, strike, link), loc {page, line, time, sheet, slide, para}, attrs.

Losses are the rule, not an afterthought: a reader that drops or approximates anything (an image it cannot read, a
tracked deletion, a running header removed from a PDF, an equation kept as text) says so here, and the ingest report
shows it. Nothing is lost silently.

Book structure (structure_book) is format independent: a paragraph "Chapter N" just before a heading, or a heading
"Chapter N[: title]", names that chapter; headings before the first numbered chapter that start the story are the
prologue. Each block then gets loc.chapter / loc.para (its number among the chapter's non-heading blocks) and the
front and back matter is marked apparatus.
"""
from __future__ import annotations

import re

SCHEMA = "ingest/0.1"
TYPES = ("heading", "paragraph", "list_item", "quote", "code", "table", "image", "footnote", "comment", "page_break")
CHAPTER_LINE = re.compile(r"^\s*chapter\s+(\d+|[ivxlcdm]+|one|two|three|four|five|six|seven|eight|nine|ten)\s*[.:]?\s*$",
                          re.I)
CHAPTER_HEAD = re.compile(r"^\s*chapter\s+(\d+)\b\s*[.:\-–—]?\s*(.*)$", re.I)


class Doc:
    def __init__(self, source, adapter, adapter_version=1, path_taken="direct"):
        self.d = {"schema": SCHEMA, "source": source, "adapter": adapter, "adapter_version": adapter_version,
                  "path_taken": path_taken, "metadata": {}, "blocks": [], "losses": [], "confidence": 1.0}
        self._lost = {}

    def add(self, type_, text="", **kw):
        if type_ not in TYPES:
            raise ValueError(f"unknown block type {type_}")
        text = re.sub(r"[ \t\u00a0]+", " ", text or "").strip() if type_ not in ("code", "table") else (text or "")
        if type_ in ("paragraph", "heading", "list_item", "quote") and not text:
            return None
        b = {"id": f"b{len(self.d['blocks']) + 1}", "type": type_, "text": text}
        b.update({k: v for k, v in kw.items() if v not in (None, [], {}, "")})
        self.d["blocks"].append(b)
        return b

    def lose(self, what, detail, n=1):
        """Record something the reader could not keep as it was."""
        k = (what, detail)
        self._lost[k] = self._lost.get(k, 0) + n

    def done(self):
        self.d["losses"] = [{"what": w, "count": n, "detail": det} for (w, det), n in sorted(self._lost.items())]
        return self.d


def roman(s):
    vals = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100, "d": 500, "m": 1000}
    words = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
             "ten": 10}
    s = s.lower()
    if s.isdigit():
        return int(s)
    if s in words:
        return words[s]
    tot = 0
    for i, ch in enumerate(s):
        v = vals[ch]
        tot += -v if i + 1 < len(s) and vals[s[i + 1]] > v else v
    return tot


def structure_book(doc):
    """Find chapters in a canonical document (in place). Returns the number of numbered chapters found (0 = not a
    book, nothing changed)."""
    bl = doc["blocks"]
    # 1. "Chapter N" paragraph right before a heading -> the heading becomes "Chapter N: title"
    keep = []
    for i, b in enumerate(bl):
        if b["type"] == "paragraph" and re.fullmatch(r"\s*prologue\s*", b["text"], re.I):
            nxt = next((x for x in bl[i + 1:] if x["type"] != "page_break"), None)
            if nxt and nxt["type"] in ("paragraph", "heading") and len(nxt["text"]) < 80:
                nxt["type"], nxt["level"] = "heading", nxt.get("level") or 2
                nxt["text"] = f"Prologue: {nxt['text']}"
                continue
        if b["type"] == "paragraph" and CHAPTER_LINE.match(b["text"]):
            nxt = next((x for x in bl[i + 1:] if x["type"] != "page_break"), None)
            if nxt and nxt["type"] == "heading":
                nxt["text"] = f"Chapter {roman(CHAPTER_LINE.match(b['text']).group(1))}: {nxt['text']}"
                nxt.setdefault("attrs", {})["merged_chapter_line"] = b["text"]
                continue
            # a bare "Chapter N" line with a plain title line after it (PDF, plain text): both become a heading
            if nxt and nxt["type"] == "paragraph" and len(nxt["text"]) < 80:
                nxt["type"], nxt["level"] = "heading", 2
                nxt["text"] = f"Chapter {roman(CHAPTER_LINE.match(b['text']).group(1))}: {nxt['text']}"
                nxt.setdefault("attrs", {})["merged_chapter_line"] = b["text"]
                continue
        keep.append(b)
    bl[:] = keep
    heads = [b for b in bl if b["type"] == "heading" and CHAPTER_HEAD.match(b["text"])]
    if not heads:
        return 0
    lvl = min(h.get("level", 2) for h in heads)
    for h in heads:   # all chapter headings at one level, so the hierarchy reads Act > Chapter
        h["level"] = lvl
    first = bl.index(heads[0])
    # 2. a same-level heading before chapter 1 that is followed by prose (not a list of names) is the prologue
    prologue = None
    for b in bl[:first]:
        if b["type"] == "heading" and b.get("level") == lvl:
            prologue = b
    if prologue is not None and not prologue["text"].lower().startswith("prologue: "):
        prologue["text"] = "Prologue: " + re.sub(r"^prologue\s*[:.\-–—]?\s*", "", prologue["text"], flags=re.I)
    # 3. locations: chapter, para; apparatus = outside chapters
    ch, para, last_ch = None, 0, None
    for b in bl:
        if b["type"] == "heading":
            hl = b.get("level", 1)
            m = CHAPTER_HEAD.match(b["text"])
            if b is prologue:
                ch, para = 0, 0
            elif m and hl == lvl:
                ch, para = int(m.group(1)), 0
                last_ch = ch
            elif hl < lvl:
                ch = None   # an act or part heading, or back matter
            b.setdefault("loc", {})["chapter"] = ch
            if ch is None:
                b["loc"]["apparatus"] = True
            continue
        if b["type"] in ("footnote", "comment", "page_break"):
            continue
        loc = b.setdefault("loc", {})
        if ch is None:
            loc["apparatus"] = True
        else:
            para += 1
            loc["chapter"], loc["para"] = ch, para
    doc["metadata"]["chapters"] = sorted({b["loc"]["chapter"] for b in bl if b["type"] == "heading"
                                          and b.get("loc", {}).get("chapter") is not None})
    return len(heads)


def _md_inline(b):
    t = b["text"]
    for s, e, kind in sorted(b.get("marks") or [], key=lambda m: -m[0]):
        if kind == "italic":
            t = t[:s] + "*" + t[s:e] + "*" + t[e:]
        elif kind == "bold":
            t = t[:s] + "**" + t[s:e] + "**" + t[e:]
    return t


def to_markdown(doc):
    """The text the corpus indexes: one block per paragraph (blank-line separated), headings as #, tables as pipe
    rows, footnotes and comments collected at the end. Paragraph numbers in book locations count these blocks."""
    out, notes, comments = [], [], []
    for b in doc["blocks"]:
        t = b["type"]
        if t == "heading":
            out.append("#" * max(1, min(6, b.get("level", 1))) + " " + b["text"])
        elif t == "paragraph":
            out.append(_md_inline(b))
        elif t == "list_item":
            out.append("  " * max(0, b.get("level", 1) - 1) + "- " + _md_inline(b))
        elif t == "quote":
            out.append("> " + _md_inline(b))
        elif t == "code":
            out.append("```\n" + b["text"] + "\n```")
        elif t == "table":
            rows = b.get("rows") or []
            if rows:
                w = max(len(r) for r in rows)
                lines = ["| " + " | ".join((c or "").replace("|", "/").replace("\n", " ") for c in r + [""] * (w - len(r)))
                         + " |" for r in rows]
                lines.insert(1, "|" + "---|" * w)
                out.append("\n".join(lines))
        elif t == "image":
            out.append(f"[image: {b.get('alt') or b.get('src') or 'unnamed'}]")
        elif t == "footnote":
            notes.append(f"[^{b.get('ref', '?')}]: {b['text']}")
        elif t == "comment":
            comments.append(f"- {b.get('author') or 'comment'} on \"{(b.get('anchor') or '')[:80]}\": {b['text']}")
    if notes:
        out += ["# Notes"] + notes
    if comments:
        out += ["# Comments"] + ["\n".join(comments)]
    return "\n\n".join(x for x in out if x.strip()) + "\n"


def summary(doc):
    by = {}
    for b in doc["blocks"]:
        by[b["type"]] = by.get(b["type"], 0) + 1
    words = sum(len(b["text"].split()) for b in doc["blocks"] if b["type"] != "table")
    return {"format": doc["source"].get("format"), "adapter": doc["adapter"], "path_taken": doc["path_taken"],
            "blocks": by, "words": words, "chapters": len(doc["metadata"].get("chapters") or []),
            "losses": doc["losses"], "confidence": doc["confidence"]}
