"""Readers (phase 1): DOCX, ODT, EPUB, HTML, RTF, legacy DOC, PDF, Markdown/plain text.

Every reader returns a canonical document (canon.Doc). Standard library only, except where an outside program is the
honest way to get the content, and then the reader says which path it took:

    direct     the format is read as it is (DOCX, ODT, EPUB, HTML, Markdown, text, PDF with a text layer)
    converted  another tool turns it into a format read directly first (RTF via pandoc; DOC via LibreOffice)
    ocr        page images were read by OCR (ocrmypdf); confidence drops below 1

If the tool a path needs is not installed, the reader fails with a message naming it (never a silent empty file).
"""
from __future__ import annotations

import html as htmlmod
import os
import re
import resource
import shutil
import signal
import subprocess
import tempfile
import zipfile
from html.parser import HTMLParser
from pathlib import Path
from xml.etree import ElementTree as ET

from canon import Doc


class Unsupported(Exception):
    """The format is known but this reader cannot take it here (missing tool, later phase)."""


# ================================================================================================== resource limits
# Checked BEFORE the bytes are read or a member is decompressed (a ZIP of a few KB can expand to gigabytes).
MAX_FILE_BYTES = 64 * 1024 * 1024
ZIP_MAX_MEMBERS = 5000
ZIP_MAX_MEMBER_BYTES = 64 * 1024 * 1024      # one decompressed member
ZIP_MAX_TOTAL_BYTES = 256 * 1024 * 1024      # all members together
ZIP_MAX_RATIO = 100                          # decompressed / compressed, for members over 1 MiB
TOOL_MEM_BYTES = 4 * 1024 * 1024 * 1024      # address space of a converter (LibreOffice, pdftotext, pandoc, OCR)
TOOL_FILE_BYTES = 1024 * 1024 * 1024         # largest file a converter may write


def check_size(path):
    """Raise Unsupported if the file is over MAX_FILE_BYTES (by its size on disk, nothing is read)."""
    n = Path(path).stat().st_size
    if n > MAX_FILE_BYTES:
        raise Unsupported(f"file is {n} bytes, over the {MAX_FILE_BYTES}-byte limit; not read")
    return n


def zip_problem(z):
    """Why this archive must not be opened further, or None. Uses only the central directory (no decompression).
    A member's declared size also bounds what zipfile will decompress for it."""
    infos = z.infolist()
    if len(infos) > ZIP_MAX_MEMBERS:
        return f"archive has {len(infos)} members (limit {ZIP_MAX_MEMBERS})"
    total = 0
    for i in infos:
        if i.file_size > ZIP_MAX_MEMBER_BYTES:
            return f"archive member {i.filename[:80]!r} expands to {i.file_size} bytes (limit {ZIP_MAX_MEMBER_BYTES})"
        if i.file_size > 1024 * 1024 and i.file_size > ZIP_MAX_RATIO * max(i.compress_size, 1):
            return (f"archive member {i.filename[:80]!r} expands {i.file_size // max(i.compress_size, 1)}x "
                    f"(limit {ZIP_MAX_RATIO}x): a compression bomb")
        total += i.file_size
    if total > ZIP_MAX_TOTAL_BYTES:
        return f"archive expands to {total} bytes in all (limit {ZIP_MAX_TOTAL_BYTES})"
    return None


def open_zip(path):
    """zipfile.ZipFile after the limits above; Unsupported (with the reason) instead of a bomb."""
    try:
        z = zipfile.ZipFile(path)
    except zipfile.BadZipFile as e:
        raise Unsupported(f"broken ZIP container: {e}")
    why = zip_problem(z)
    if why:
        z.close()
        raise Unsupported(why)
    return z


# ================================================================================================== DOCX
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
WP = "{http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing}"
R_ID = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"


def _docx_styles(z):
    """style id -> (heading level or 0, style name)."""
    out = {}
    try:
        root = ET.fromstring(z.read("word/styles.xml"))
    except KeyError:
        return out
    for st in root.iter(W + "style"):
        sid = st.get(W + "styleId")
        nm = st.find(W + "name")
        name = (nm.get(W + "val") if nm is not None else sid) or ""
        lvl = 0
        m = re.match(r"^(?:heading|überschrift|titre|titolo|kop)\s*(\d)$", name.strip(), re.I)
        if m:
            lvl = int(m.group(1))
        elif name.strip().lower() == "title":
            lvl = 1
        ol = st.find(f"{W}pPr/{W}outlineLvl")
        if not lvl and ol is not None and ol.get(W + "val", "9").isdigit() and int(ol.get(W + "val")) < 9:
            lvl = int(ol.get(W + "val")) + 1
        out[sid] = (lvl, name)
    return out


def _docx_notes(z, part, tag):
    out = {}
    try:
        root = ET.fromstring(z.read(part))
    except KeyError:
        return out
    for n in root.iter(W + tag):
        if n.get(W + "type") in ("separator", "continuationSeparator", "continuationNotice"):
            continue
        txt = " ".join("".join(t.text or "" for t in p.iter(W + "t")) for p in n.iter(W + "p")).strip()
        out[n.get(W + "id")] = txt
    return out


def _flag(rpr, name):
    if rpr is None:
        return False
    e = rpr.find(W + name)
    return e is not None and e.get(W + "val", "true") not in ("0", "false", "none")


def read_docx(path, source):
    doc = Doc(source, "docx")
    with open_zip(path) as z:
        names = set(z.namelist())
        if "word/document.xml" not in names:
            raise Unsupported("not a Word document (no word/document.xml)")
        styles = _docx_styles(z)
        footnotes = _docx_notes(z, "word/footnotes.xml", "footnote")
        endnotes = _docx_notes(z, "word/endnotes.xml", "endnote")
        comments = {}
        if "word/comments.xml" in names:
            for c in ET.fromstring(z.read("word/comments.xml")).iter(W + "comment"):
                comments[c.get(W + "id")] = (c.get(W + "author") or "", " ".join(
                    "".join(t.text or "" for t in p.iter(W + "t")) for p in c.iter(W + "p")).strip())
        if "docProps/core.xml" in names:
            core = ET.fromstring(z.read("docProps/core.xml"))
            for el in core:
                tag = el.tag.split("}")[-1]
                if tag in ("title", "creator", "subject", "description", "created", "modified") and (el.text or "").strip():
                    doc.d["metadata"][tag] = el.text.strip()
        body = ET.fromstring(z.read("word/document.xml")).find(W + "body")
    used_notes, anchors, open_comments = [], {}, set()

    def para(p):
        ppr = p.find(W + "pPr")
        sid = ppr.find(W + "pStyle").get(W + "val") if ppr is not None and ppr.find(W + "pStyle") is not None else ""
        lvl, sname = styles.get(sid, (0, sid))
        if not lvl and ppr is not None and ppr.find(W + "outlineLvl") is not None:
            v = ppr.find(W + "outlineLvl").get(W + "val", "9")
            lvl = int(v) + 1 if v.isdigit() and int(v) < 9 else 0
        numpr = ppr.find(W + "numPr") if ppr is not None else None
        text, marks, refs = [], [], []
        starts = {cid: 0 for cid in open_comments}   # comments still open from an earlier paragraph

        def walk(el, deleted=False):
            for ch in el:
                tag = ch.tag
                if tag == W + "r":
                    rpr = ch.find(W + "rPr")
                    for rc in ch:
                        if rc.tag == W + "t":
                            s = rc.text or ""
                            start = sum(len(x) for x in text)
                            text.append(s)
                            for flag, kind in (("i", "italic"), ("b", "bold"), ("strike", "strike")):
                                if _flag(rpr, flag) and s.strip():
                                    marks.append([start, start + len(s), kind])
                        elif rc.tag == W + "delText":
                            doc.lose("tracked deletion", "deleted text left out of the current text; kept in the block's attrs")
                            refs.append(("deleted", rc.text or ""))
                        elif rc.tag == W + "tab":
                            text.append("\t")
                        elif rc.tag in (W + "br", W + "cr"):
                            text.append("\n")
                        elif rc.tag == W + "noBreakHyphen":
                            text.append("-")
                        elif rc.tag == W + "footnoteReference":
                            fid = rc.get(W + "id")
                            text.append(f"[^{fid}]")
                            used_notes.append(("fn", fid))
                        elif rc.tag == W + "endnoteReference":
                            eid = rc.get(W + "id")
                            text.append(f"[^e{eid}]")
                            used_notes.append(("en", eid))
                        elif rc.tag in (W + "drawing", W + "pict") or rc.tag.endswith("}object"):
                            dp = next(rc.iter(WP + "docPr"), None)
                            alt = (dp.get("descr") or dp.get("title") or dp.get("name")) if dp is not None else None
                            refs.append(("image", alt or "image"))
                elif tag == W + "ins":
                    doc.lose("tracked insertion", "accepted into the current text")
                    walk(ch)
                elif tag == W + "del":
                    walk(ch, deleted=True)
                elif tag == W + "commentRangeStart":
                    cid = ch.get(W + "id")
                    open_comments.add(cid)
                    anchors.setdefault(cid, [])
                    starts[cid] = sum(len(x) for x in text)
                elif tag == W + "commentRangeEnd":
                    cid = ch.get(W + "id")
                    if cid in starts:
                        anchors.setdefault(cid, []).append("".join(text)[starts.pop(cid):])
                    open_comments.discard(cid)
                elif tag in (W + "hyperlink", W + "smartTag", W + "sdt", W + "sdtContent", W + "fldSimple",
                             W + "customXml"):
                    walk(ch)
        walk(p)
        t = "".join(text)
        for cid, st in starts.items():   # still open at the paragraph's end
            anchors.setdefault(cid, []).append(t[st:])
        return lvl, sname, numpr, t, marks, refs

    def emit_para(p):
        lvl, sname, numpr, t, marks, refs = para(p)
        attrs = {}
        dels = [r[1] for r in refs if r[0] == "deleted"]
        if dels:
            attrs["deleted"] = dels
        for kind, alt in refs:
            if kind == "image":
                doc.add("image", "", alt=alt)
                doc.lose("image", "kept as a reference with its alt text; the picture itself is not described")
        if lvl:
            doc.add("heading", t, level=lvl, attrs=attrs or None)
        elif numpr is not None:
            il = numpr.find(W + "ilvl")
            doc.add("list_item", t, level=(int(il.get(W + "val", "0")) + 1) if il is not None else 1, marks=marks,
                    attrs=attrs or None)
        elif re.search(r"quote", sname or "", re.I):
            doc.add("quote", t, marks=marks, attrs=attrs or None)
        else:
            if sname and sname.lower() not in ("normal", "body text", "bodytext", "default", "") and t:
                attrs["style"] = sname
            doc.add("paragraph", t, marks=marks, attrs=attrs or None)

    def table(tbl):
        rows = []
        for tr in tbl.iter(W + "tr"):
            cells = []
            for tc in tr.findall(W + "tc"):
                cells.append("\n".join(para(p)[3] for p in tc.iter(W + "p")).strip())
            rows.append(cells)
        if any(len(r) > 1 for r in rows) or len(rows) > 1:
            doc.add("table", "", rows=rows)
        elif rows and rows[0]:
            doc.add("paragraph", rows[0][0])

    def block(el):
        for ch in el:
            if ch.tag == W + "p":
                emit_para(ch)
            elif ch.tag == W + "tbl":
                table(ch)
            elif ch.tag in (W + "sdt", W + "sdtContent", W + "customXml"):
                block(ch)
            elif ch.tag == W + "sectPr":
                continue
    block(body)
    for kind, nid in used_notes:
        txt = (footnotes if kind == "fn" else endnotes).get(nid)
        if txt is not None:
            doc.add("footnote", txt, ref=nid if kind == "fn" else f"e{nid}")
    for cid, (author, txt) in comments.items():
        doc.add("comment", txt, ref=cid, author=author, anchor=" ".join(anchors.get(cid, []))[:300])
    return doc.done()


# ================================================================================================== HTML / EPUB
BLOCK_TAGS = {"p", "div", "section", "article", "li", "blockquote", "pre", "h1", "h2", "h3", "h4", "h5", "h6",
              "td", "th", "tr", "table", "figcaption", "dd", "dt", "aside", "header", "footer", "main", "body",
              "hr", "ul", "ol", "dl", "figure", "nav"}
SKIP_TAGS = {"script", "style", "head", "title", "noscript", "template", "svg", "math"}


class _HTML(HTMLParser):
    def __init__(self, doc):
        super().__init__(convert_charrefs=True)
        self.doc = doc
        self.buf, self.marks, self.kind, self.level = [], [], "paragraph", None
        self.stack, self.skip, self.lists, self.inline = [], 0, [], []
        self.table, self.row, self.cell = None, None, None
        self.note = None   # an EPUB footnote/endnote: (ref, buffer)

    def _flush(self):
        t = "".join(self.buf)
        if self.note is not None:
            self.note[1].append(t)
        elif self.cell is not None:
            self.cell.append(t)
        elif t.strip():
            kw = {"marks": self._trim_marks(t)}
            if self.kind == "heading":
                kw["level"] = self.level
            if self.kind == "list_item":
                kw["level"] = max(1, len(self.lists))
            self.doc.add(self.kind, t, **kw)
        self.buf, self.marks = [], []
        self.kind, self.level = ("list_item" if self.lists else "paragraph"), None

    def _trim_marks(self, t):
        lead = len(t) - len(t.lstrip())
        out = []
        for s, e, k in self.marks:
            s2, e2 = max(0, s - lead), max(0, e - lead)
            if e2 > s2:
                out.append([s2, e2, k])
        return out

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag in SKIP_TAGS:
            self.skip += 1
            return
        if self.skip:
            return
        etype = (a.get("epub:type") or "") + " " + (a.get("role") or "")
        if re.search(r"footnote|endnote|rearnote|doc-footnote|doc-endnote", etype) and tag in ("aside", "div", "section", "li", "p"):
            self._flush()
            self.note = (a.get("id") or str(len(self.doc.d["blocks"]) + 1), [], tag)
            return
        if tag == "br":
            self.buf.append("\n")
            return
        if tag in ("ul", "ol"):
            self._flush()
            self.lists.append(tag)
        elif tag == "table":
            self._flush()
            self.table = []
        elif tag == "tr" and self.table is not None:
            self.row = []
        elif tag in ("td", "th") and self.row is not None:
            self._flush()
            self.cell = []
        elif tag in BLOCK_TAGS:
            self._flush()
            if re.fullmatch(r"h[1-6]", tag):
                self.kind, self.level = "heading", int(tag[1])
            elif tag == "li":
                self.kind = "list_item"
            elif tag == "blockquote":
                self.kind = "quote"
            elif tag == "pre":
                self.kind = "code"
        elif tag in ("em", "i", "cite"):
            self.inline.append(("italic", sum(len(x) for x in self.buf)))
        elif tag in ("strong", "b"):
            self.inline.append(("bold", sum(len(x) for x in self.buf)))
        elif tag == "img":
            self._flush()
            self.doc.add("image", "", src=a.get("src"), alt=a.get("alt"))
            self.doc.lose("image", "kept as a reference with its alt text; the picture itself is not described")
        self.stack.append(tag)

    def handle_endtag(self, tag):
        if tag in SKIP_TAGS:
            self.skip = max(0, self.skip - 1)
            return
        if self.skip:
            return
        if self.note is not None and tag == self.note[2]:
            self._flush_note()
            return
        if tag in ("em", "i", "cite", "strong", "b"):
            kind = "italic" if tag in ("em", "i", "cite") else "bold"
            for j in range(len(self.inline) - 1, -1, -1):
                if self.inline[j][0] == kind:
                    s = self.inline.pop(j)[1]
                    e = sum(len(x) for x in self.buf)
                    if e > s:
                        self.marks.append([s, e, kind])
                    break
            return
        if tag in ("ul", "ol"):
            self._flush()
            if self.lists:
                self.lists.pop()
        elif tag in ("td", "th") and self.cell is not None:
            self._flush()
            self.row.append(" ".join(x.strip() for x in self.cell if x.strip()))
            self.cell = None
        elif tag == "tr" and self.row is not None:
            self.table.append(self.row)
            self.row = None
        elif tag == "table" and self.table is not None:
            if self.table:
                self.doc.add("table", "", rows=self.table)
            self.table = None
        elif tag in BLOCK_TAGS:
            self._flush()

    def _flush_note(self):
        self._flush()
        ref, parts, _ = self.note
        self.note = None
        t = " ".join(x.strip() for x in parts if x.strip())
        if t:
            self.doc.add("footnote", re.sub(r"^\W*\d+\W*\s*", "", t) or t, ref=ref)

    def handle_data(self, data):
        if self.skip:
            return
        self.buf.append(re.sub(r"\s+", " ", data))

    def close(self):
        super().close()
        self._flush()


def _html_into(doc, text):
    p = _HTML(doc)
    p.feed(text)
    p.close()


def read_html(path, source):
    doc = Doc(source, "html")
    raw = Path(path).read_bytes()
    m = re.search(rb'charset=["\']?([\w-]+)', raw[:2048])
    text = raw.decode((m.group(1).decode() if m else "utf-8"), "replace")
    t = re.search(r"<title[^>]*>(.*?)</title>", text, re.S | re.I)
    if t:
        doc.d["metadata"]["title"] = htmlmod.unescape(t.group(1)).strip()
    _html_into(doc, text)
    return doc.done()


def read_epub(path, source):
    doc = Doc(source, "epub")
    with open_zip(path) as z:
        try:
            cont = ET.fromstring(z.read("META-INF/container.xml"))
        except KeyError:
            raise Unsupported("not an EPUB (no META-INF/container.xml)")
        rf = next(e for e in cont.iter() if e.tag.endswith("rootfile")).get("full-path")
        opf = ET.fromstring(z.read(rf))
        base = str(Path(rf).parent)
        base = "" if base == "." else base + "/"
        man = {}
        for it in opf.iter():
            if it.tag.endswith("}item"):
                man[it.get("id")] = (it.get("href"), it.get("media-type") or "", it.get("properties") or "")
            elif it.tag.split("}")[-1] in ("title", "creator", "language", "date", "publisher") \
                    and "purl.org/dc" in it.tag and (it.text or "").strip():
                doc.d["metadata"].setdefault(it.tag.split("}")[-1], it.text.strip())
        spine = [ir.get("idref") for ir in opf.iter() if ir.tag.endswith("}itemref") and ir.get("linear") != "no"]
        nimg = sum(1 for h, mt, _ in man.values() if mt.startswith("image/"))
        for sid in spine:
            if sid not in man:
                continue
            href = man[sid][0]
            if "nav" in man[sid][2]:
                continue   # the table of contents: the spine order already carries it
            try:
                _html_into(doc, z.read(base + href).decode("utf-8", "replace"))
            except KeyError:
                doc.lose("spine item", f"{href} listed but missing from the archive")
    if nimg:
        doc.d["metadata"]["images_in_package"] = nimg
    return doc.done()


# ================================================================================================== ODT
ODT_NS = {"text": "urn:oasis:names:tc:opendocument:xmlns:text:1.0",
          "table": "urn:oasis:names:tc:opendocument:xmlns:table:1.0",
          "draw": "urn:oasis:names:tc:opendocument:xmlns:drawing:1.0",
          "office": "urn:oasis:names:tc:opendocument:xmlns:office:1.0",
          "dc": "http://purl.org/dc/elements/1.1/", "svg": "urn:oasis:names:tc:opendocument:xmlns:svg-compatible:1.0"}
T = "{%s}" % ODT_NS["text"]
TB = "{%s}" % ODT_NS["table"]
DR = "{%s}" % ODT_NS["draw"]
OF = "{%s}" % ODT_NS["office"]


def read_odt(path, source):
    doc = Doc(source, "odt")
    with open_zip(path) as z:
        if "content.xml" not in z.namelist():
            raise Unsupported("not an OpenDocument text (no content.xml)")
        root = ET.fromstring(z.read("content.xml"))
        if "meta.xml" in z.namelist():
            meta = ET.fromstring(z.read("meta.xml"))
            for tag in ("title", "creator"):
                e = next(meta.iter("{%s}%s" % (ODT_NS["dc"], tag)), None)
                if e is not None and (e.text or "").strip():
                    doc.d["metadata"][tag] = e.text.strip()
    notes, comments = [], []

    def text_of(el):
        out = [el.text or ""]
        for ch in el:
            if ch.tag == T + "note":
                cit = ch.find(T + "note-citation")
                ref = (cit.text if cit is not None else "") or str(len(notes) + 1)
                body = ch.find(T + "note-body")
                notes.append((ref, " ".join(text_of(p) for p in body) if body is not None else ""))
                out.append(f"[^{ref}]")
            elif ch.tag == OF + "annotation":
                cr = next(ch.iter("{%s}creator" % ODT_NS["dc"]), None)
                comments.append((cr.text if cr is not None else "", " ".join(text_of(p) for p in ch.iter(T + "p")),
                                 "".join(out)[-120:]))
            elif ch.tag == T + "s":
                out.append(" " * int(ch.get(T + "c", "1")))
            elif ch.tag == T + "tab":
                out.append("\t")
            elif ch.tag == T + "line-break":
                out.append("\n")
            elif ch.tag == DR + "frame":
                img = ch.find(DR + "image")
                if img is not None:
                    t = ch.find("{%s}title" % ODT_NS["svg"])
                    doc.add("image", "", src=img.get("{http://www.w3.org/1999/xlink}href"),
                            alt=(t.text if t is not None else ch.get(DR + "name")))
                    doc.lose("image", "kept as a reference with its alt text; the picture itself is not described")
            else:
                out.append(text_of(ch))
            out.append(ch.tail or "")
        return "".join(out)

    def walk(el, list_level=0):
        for ch in el:
            if ch.tag == T + "h":
                doc.add("heading", text_of(ch), level=int(ch.get(T + "outline-level", "1")))
            elif ch.tag == T + "p":
                if list_level:
                    doc.add("list_item", text_of(ch), level=list_level)
                else:
                    doc.add("paragraph", text_of(ch))
            elif ch.tag == T + "list":
                walk(ch, list_level + 1)
            elif ch.tag in (T + "list-item", T + "section", T + "list-header"):
                walk(ch, list_level)
            elif ch.tag == TB + "table":
                rows = [[" ".join(text_of(p) for p in c.iter(T + "p")) for c in r.findall(TB + "table-cell")]
                        for r in ch.iter(TB + "table-row")]
                doc.add("table", "", rows=rows)
    body = root.find(f"{OF}body/{OF}text")
    walk(body if body is not None else root)
    for ref, t in notes:
        doc.add("footnote", t, ref=ref)
    for i, (author, t, anchor) in enumerate(comments):
        doc.add("comment", t, ref=str(i + 1), author=author, anchor=anchor)
    doc.lose("inline formatting", "italic and bold in ODT are kept only as plain text (style lookup not implemented)")
    return doc.done()


# ================================================================================================== converted paths
def _limits(cpu_s):
    def apply():   # in the child, before exec: CPU time, memory, size of files it writes; no core dumps
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s + 5))
        resource.setrlimit(resource.RLIMIT_AS, (TOOL_MEM_BYTES, TOOL_MEM_BYTES))
        resource.setrlimit(resource.RLIMIT_FSIZE, (TOOL_FILE_BYTES, TOOL_FILE_BYTES))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    return apply


def _run(cmd, timeout=300):
    """A converter in its own process group under CPU/memory/file-size limits; on timeout the whole group is killed
    (LibreOffice starts helper processes). Fails with Unsupported, never hangs or leaves processes behind.
    Not network-isolated: that needs a sandbox (bubblewrap) where one is installed."""
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL,
                         start_new_session=True, preexec_fn=_limits(int(timeout)))
    try:
        out, err = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        p.communicate()
        raise Unsupported(f"{Path(cmd[0]).name} took longer than {timeout} s and was stopped")
    finally:
        try:
            os.killpg(p.pid, signal.SIGKILL)   # helpers it left behind
        except (ProcessLookupError, PermissionError):
            pass
    if p.returncode != 0:
        why = "killed by a resource limit" if p.returncode < 0 else err.decode("utf-8", "replace")[:200]
        raise Unsupported(f"{Path(cmd[0]).name} failed: {why}")
    return out


def read_rtf(path, source):
    """LibreOffice first: pandoc's RTF reader drops the letter after a \\u escape with a fallback character
    (hand\\u8217's -> "hand' breadth"), measured on the Ides manuscript (70% of sampled sentences found vs 100%)."""
    if shutil.which("soffice") or shutil.which("libreoffice"):
        return _via_office(path, source, "rtf")
    if shutil.which("pandoc"):
        html = _run(["pandoc", "-f", "rtf", "-t", "html", str(path)]).decode("utf-8", "replace")
        doc = Doc(source, "rtf", path_taken="converted")
        doc.d["metadata"]["converted_by"] = "pandoc"
        doc.lose("conversion", "pandoc's RTF reader can drop a letter after Unicode escapes (curly apostrophes)")
        _html_into(doc, html)
        return doc.done()
    raise Unsupported("RTF needs LibreOffice or pandoc to convert it (apt install libreoffice-writer)")


def _via_office(path, source, fmt):
    office = shutil.which("soffice") or shutil.which("libreoffice")
    if not office:
        raise Unsupported(f"{fmt.upper()} needs pandoc or LibreOffice to convert it (apt install pandoc libreoffice-writer)")
    with tempfile.TemporaryDirectory() as d:
        prof = Path(d) / "profile"   # a private LibreOffice profile: no shared state, no lock clashes between runs
        _run([office, f"-env:UserInstallation={prof.as_uri()}", "--headless", "--norestore", "--convert-to", "docx",
              "--outdir", d, str(path)], timeout=600)
        out = next(Path(d).glob("*.docx"), None)
        if not out:
            raise Unsupported(f"LibreOffice produced no DOCX from the {fmt.upper()}")
        res = read_docx(out, source)
    res["adapter"], res["path_taken"] = fmt, "converted"
    res["metadata"]["converted_by"] = "libreoffice"
    return res


def read_doc(path, source):
    return _via_office(path, source, "doc")


# ================================================================================================== PDF
def _pdf_pages(path):
    """[[paragraph lines, ...] per page] from poppler's layout analysis (pdftotext -bbox-layout). Words closer than
    half a point are one word (drop caps and small caps print 'T HEY'); inside a block, an indented line starts a new
    paragraph (book typesetting indents paragraphs instead of spacing them)."""
    out = _run(["pdftotext", "-bbox-layout", "-enc", "UTF-8", str(path), "-"], timeout=600).decode("utf-8", "replace")
    num = r'="([\d.]+)"'
    pages = []
    for pg in re.findall(r"<page\b.*?</page>", out, re.S):
        paras = []
        for blk in re.findall(r"<block\b.*?</block>", pg, re.S):
            lines = []
            for ln in re.findall(r"<line\b.*?</line>", blk, re.S):
                words = re.findall(r'<word xMin' + num + r' yMin="[\d.]+" xMax' + num + r'[^>]*>(.*?)</word>', ln, re.S)
                if not words:
                    continue
                text, prev_x = "", None
                for x0, x1, w in words:
                    w = htmlmod.unescape(w)
                    if prev_x is not None and float(x0) - prev_x < 0.5:
                        text += w
                    else:
                        text += (" " if text else "") + w
                    prev_x = float(x1)
                lines.append((float(words[0][0]), text))
            if not lines:
                continue
            left = min(x for x, _ in lines)
            cur = []
            for x, t in lines:
                if cur and x > left + 8:
                    paras.append(cur)
                    cur = []
                cur.append(t)
            paras.append(cur)
        pages.append(paras)
    return pages


def _join_lines(lines):
    t = ""
    for ln in lines:
        if t.endswith("-") and ln[:1].islower() and len(t) > 1 and t[-2].isalpha():
            t = t[:-1] + ln          # a word hyphenated across lines
        else:
            t = (t + " " + ln) if t else ln
    return t


def read_pdf(path, source):
    if not shutil.which("pdftotext"):
        raise Unsupported("PDF needs pdftotext (apt install poppler-utils)")
    pages = _pdf_pages(path)
    path_taken, conf = "direct", 1.0
    empty = [i for i, p in enumerate(pages) if sum(len(" ".join(b)) for b in p) < 20]
    doc = Doc(source, "pdf")
    if pages and len(empty) >= max(1, -(-len(pages) // 5)):   # a fifth of the pages (rounded up) or more: a scan
        if shutil.which("ocrmypdf"):
            with tempfile.TemporaryDirectory() as d:
                o = Path(d) / "ocr.pdf"
                _run(["ocrmypdf", "--skip-text", "--quiet", str(path), str(o)], timeout=3600)
                pages = _pdf_pages(o)
            path_taken, conf = "ocr", 0.9
            doc = Doc(source, "pdf", path_taken="ocr")
            doc.lose("OCR", f"{len(empty)} page(s) had no text layer and were read by OCR; words may be wrong")
        else:
            doc.lose("scanned pages", f"{len(empty)} of {len(pages)} pages have no text layer and OCR is not "
                     "installed (apt install ocrmypdf tesseract-ocr); their text is missing", len(empty))
    # running heads and page numbers: a short line that starts or ends many pages
    edge = {}
    for p in pages:
        for b in (p[:1] + p[-1:]) if p else []:
            for ln in b[:1] + b[-1:]:
                k = re.sub(r"\d+", "#", ln.strip().lower())
                if len(k) < 60:
                    edge[k] = edge.get(k, 0) + 1
    running = {k for k, n in edge.items() if n >= max(3, len(pages) // 4)}
    removed = 0
    last = None
    for i, p in enumerate(pages):
        if i:
            doc.add("page_break", "", loc={"page": i + 1})
        for j, b in enumerate(p):
            lines = [ln for ln in b if re.sub(r"\d+", "#", ln.strip().lower()) not in running]
            removed += len(b) - len(lines)
            if not lines:
                continue
            t = _join_lines(lines)
            # a paragraph that runs over a page break: the page's first block continues the last one
            if j == 0 and last is not None and not re.search(r"[.!?:”\"’')\]]$", last["text"]) and t[:1].islower():
                last["text"] = _join_lines([last["text"], t])
                last["loc"]["pages"] = [last["loc"]["page"], i + 1]
                continue
            last = doc.add("paragraph", t, loc={"page": i + 1})
    if removed:
        doc.lose("running heads", f"{removed} running header/footer or page-number lines removed")
    doc.lose("structure", "PDF has no heading styles: headings and chapters are inferred from the text, and "
             "paragraph numbers can differ from the source document's")
    doc.d["confidence"] = conf
    doc.d["metadata"]["pages"] = len(pages)
    return doc.done()


# ================================================================================================== text
def read_text(path, source, markdown=True):
    doc = Doc(source, "markdown" if markdown else "text")
    raw = Path(path).read_bytes()
    for enc in ("utf-8", "utf-16", "cp1252"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    else:
        text = raw.decode("utf-8", "replace")
        doc.lose("encoding", "undecodable bytes replaced")
    in_code, code = False, []
    for blk in re.split(r"\n\s*\n", text):
        if not blk.strip():
            continue
        if in_code or blk.lstrip().startswith("```"):
            code.append(blk)
            if blk.count("```") % 2 == 1:
                in_code = not in_code
            if not in_code:
                doc.add("code", "\n\n".join(code).strip().strip("`"))
                code = []
            continue
        m = re.match(r"\s*(#{1,6})\s+(.+)", blk) if markdown else None
        if m and "\n" not in blk.strip():
            doc.add("heading", m.group(2).strip(), level=len(m.group(1)))
        elif markdown and re.match(r"\s*[-*+]\s", blk):
            for ln in re.split(r"\n(?=\s*[-*+]\s)", blk):
                doc.add("list_item", re.sub(r"^\s*[-*+]\s+", "", ln), level=1)
        else:
            doc.add("paragraph", blk)
    return doc.done()


# ================================================================================================== detection
LATER = {".pptx": "PowerPoint (phase 2)", ".ppt": "PowerPoint (phase 2)", ".xlsx": "Excel (phase 2)",
         ".xls": "Excel (phase 2)", ".ods": "OpenDocument spreadsheet (phase 2)",
         ".odp": "OpenDocument presentation (phase 2)", ".bib": "BibTeX (phase 2)", ".ris": "RIS (phase 2)",
         ".eml": "email (phase 2)", ".mbox": "email archive (phase 2)", ".zip": "ZIP collection (phase 2)",
         ".jpg": "image OCR (phase 3)", ".jpeg": "image OCR (phase 3)", ".png": "image OCR (phase 3)",
         ".tif": "image OCR (phase 3)", ".tiff": "image OCR (phase 3)", ".webp": "image OCR (phase 3)",
         ".svg": "diagram (phase 3)", ".wav": "audio transcription (phase 3)", ".mp3": "audio transcription (phase 3)",
         ".m4a": "audio transcription (phase 3)", ".flac": "audio transcription (phase 3)",
         ".ogg": "audio transcription (phase 3)", ".mp4": "video (phase 3)", ".mov": "video (phase 3)",
         ".mkv": "video (phase 3)", ".webm": "video (phase 3)", ".srt": "subtitles (phase 3)",
         ".vtt": "subtitles (phase 3)", ".ass": "subtitles (phase 3)", ".ipynb": "notebook (phase 4)"}
READERS = {"docx": read_docx, "odt": read_odt, "epub": read_epub, "html": read_html, "rtf": read_rtf, "doc": read_doc,
           "pdf": read_pdf, "markdown": read_text, "text": lambda p, s: read_text(p, s, markdown=False)}


def detect(path):
    """The format by content first (a renamed file is still read right), then by extension."""
    p = Path(path)
    ext = p.suffix.lower()
    with open(p, "rb") as f:
        head = f.read(4096)
    if head.startswith(b"%PDF"):
        return "pdf"
    if head.startswith(b"{\\rtf"):
        return "rtf"
    if head.startswith(b"PK\x03\x04"):
        try:
            with zipfile.ZipFile(p) as z:
                names = set(z.namelist())
                small = "mimetype" in names and z.getinfo("mimetype").file_size <= 200
                mt = z.read("mimetype").decode("ascii", "replace").strip() if small else ""
        except zipfile.BadZipFile:
            return "unknown"
        if "word/document.xml" in names:
            return "docx"
        if mt == "application/epub+zip" or "META-INF/container.xml" in names and ext == ".epub":
            return "epub"
        if mt == "application/vnd.oasis.opendocument.text":
            return "odt"
        if "ppt/presentation.xml" in names:
            return "pptx"
        if "xl/workbook.xml" in names:
            return "xlsx"
        return {".ods": "ods", ".odp": "odp"}.get(ext, "zip")
    if head.startswith(b"\xd0\xcf\x11\xe0"):
        return {".doc": "doc", ".xls": "xls", ".ppt": "ppt"}.get(ext, "ole")
    low = head.lower()
    if ext in (".html", ".htm", ".xhtml") or low.lstrip().startswith((b"<!doctype html", b"<html")):
        return "html"
    if ext in (".md", ".markdown", ".mdx"):
        return "markdown"
    if ext in (".txt", ".text", ".rst", "") and b"\x00" not in head:
        return "text"
    return ext.lstrip(".") or "unknown"


def later_phase(fmt, ext):
    return LATER.get("." + fmt) or LATER.get(ext)
