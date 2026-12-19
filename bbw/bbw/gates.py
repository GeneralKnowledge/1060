"""Mechanical quality gates. They reject; they never repair silently.
Every rejection is recorded in the story's gate log and shown on the page."""
import re

from .decompose import ATTRIBUTION, numbers
from .research import load_doc, snippet_ok
from .util import norm

ASSESSMENTS = {"headline", "evidence", "attribution", "context", "language", "framing"}
TEXT_ONLY = {"headline", "attribution", "language", "framing"}   # may rest on the excerpt alone
MAX_QUOTE_WORDS = 30
MAX_SHARE = 0.10
COPY_NGRAM = 9          # G9: no run of 9+ words copied from the original outside quotation marks
SCORE_KEYS = re.compile(r"(?i)\b(bias|overall|total)[_ ]?(score|rating|index)\b|/100\b")


def target_text(doc, target):
    if target == "h":
        return doc["headline"]["text"]
    if target == "sf":
        return (doc.get("standfirst") or {}).get("text", "")
    for s in doc["sentences"]:
        if s["id"] == target:
            return s["text"]
    return ""


def g1_excerpt(doc, f):
    ex = norm(f.get("excerpt") or "")
    return bool(ex) and ex in norm(target_text(doc, f.get("target", "")))


def g2_evidence(items):
    good, bad = [], []
    for e in items or []:
        (good if snippet_ok(e.get("doc", ""), e.get("snippet", "")) else bad).append(e)
    return good, bad


def _names(text):
    # capitalised words not at sentence start, outside quotes
    out = set()
    for sent in re.split(r"(?<=[.?!])\s+", norm(text)):
        toks = re.findall(r"[A-Za-z][A-Za-z'-]*", sent)
        for t in toks[1:]:
            if t[0].isupper() and t.lower() not in {"i", "the", "a"} and len(t) > 1:
                out.add(t.strip("'"))
    return out


def _ngrams(text, n):
    w = re.findall(r"[a-z0-9£%']+", norm(text).lower())
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def _unquoted(text):
    return re.sub(r'"[^"]*"', " ", norm(text))


def check_rewrite(rw, doc, claims, evidence_ids, original_text):
    """Returns (kept_sentences, rejected[(sentence, reasons)])."""
    claim_ids = {c["id"] for c in claims}
    by_id = {c["id"]: c for c in claims}
    src_text = {"orig": norm(original_text + " " + doc["headline"]["text"] + " " +
                             ((doc.get("standfirst") or {}).get("text", "")))}
    ev_text = {}
    for eid in evidence_ids:
        try:
            ev_text[eid] = norm(load_doc(eid)[1])
        except Exception:
            pass
    allowed_numbers = numbers(src_text["orig"])
    allowed_names = _names(src_text["orig"]) | set(re.findall(r"\b[A-Z][a-zA-Z'-]+", src_text["orig"]))
    orig_grams = _ngrams(_unquoted(original_text), COPY_NGRAM)
    kept, rejected = [], []
    for s in rw.get("sentences", []):
        text, src = s.get("text", ""), s.get("from", []) or []
        reasons = []
        # G7 provenance
        if not src or any(x not in claim_ids and x not in ev_text for x in src):
            reasons.append("G7 provenance: missing or unknown source id")
        cited_ev = " ".join(ev_text.get(x, "") for x in src)
        # G3 numbers
        extra = numbers(text) - allowed_numbers - numbers(cited_ev)
        if extra:
            reasons.append(f"G3 new numbers: {sorted(extra)}")
        # G5 names
        cited_names = set(re.findall(r"\b[A-Z][a-zA-Z'-]+", cited_ev))
        new = {n for n in _names(text) if n not in allowed_names and n not in cited_names}
        if new:
            reasons.append(f"G5 new names: {sorted(new)}")
        # G4 attribution kept
        for cid in src:
            c = by_id.get(cid)
            if c and c.get("type") in ("attributed", "allegation", "opinion", "prediction"):
                has_marker = any(re.search(r"(?<![a-z])" + re.escape(m) + r"(?![a-z])", text.lower())
                                 for m in ATTRIBUTION + ["accused", "alleges", "say", "according"])
                has_ev = any(x in ev_text for x in src)
                if not has_marker and not has_ev:
                    reasons.append(f"G4 attribution dropped for {cid}")
        # quotations must be exact and short
        for q in re.findall(r'"([^"]+)"', norm(text)):
            if norm(q) not in src_text["orig"] and not any(norm(q) in t for t in ev_text.values()):
                reasons.append("G1 quotation not found in original or evidence")
            if len(q.split()) > MAX_QUOTE_WORDS:
                reasons.append("G8 quotation too long")
        # G9 own words
        if _ngrams(_unquoted(text), COPY_NGRAM) & orig_grams:
            reasons.append(f"G9 copies {COPY_NGRAM}+ consecutive words from the original")
        (rejected.append((s, reasons)) if reasons else kept.append(s))
    return kept, rejected


def g6_no_score(obj):
    import json
    return not SCORE_KEYS.search(json.dumps(obj))


def public_excerpt_budget(findings, changes, original_text):
    """G8: total quoted original words on the public page."""
    total = len(original_text.split()) or 1
    used = sum(len((f.get("excerpt") or "").split()) for f in findings)
    used += sum(len((c.get("original") or "").split()) for c in changes)
    too_long = [f for f in findings if len((f.get("excerpt") or "").split()) > MAX_QUOTE_WORDS]
    return used, total, used / total <= MAX_SHARE and not too_long
