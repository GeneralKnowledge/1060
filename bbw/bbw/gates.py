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


def sentence_ref(r):
    """A model's sentence reference in the article's own form: 3, "3", "S3", "s 3", "[s3]" -> "s3";
    "h"/"headline" -> "h", "sf"/"standfirst" -> "sf". Anything else is returned unchanged."""
    t = re.sub(r"[\s\[\]()#]", "", str(r)).lower()
    if t in ("h", "headline"):
        return "h"
    if t in ("sf", "standfirst"):
        return "sf"
    m = re.fullmatch(r"(?:s|sentence)?(\d+)", t)
    return f"s{int(m.group(1))}" if m else r


def resolve_ref(doc, r):
    """Map one cited reference to sentence ids. Ids (any form sentence_ref accepts) pass through;
    a leading "[s3]" wins; otherwise a model that pasted the sentence TEXT instead of its id gets
    the id(s) of the sentence(s) whose normalised text matches: exact, the cited text inside one
    sentence (5+ words), or whole sentences inside the cited text. Returns a list (empty if nothing
    matches, so G10 then reports the claim as citing no sentence)."""
    ids = {"h", "sf"} | {x["id"] for x in doc["sentences"]}
    ref = sentence_ref(r)
    if ref in ids:
        return [ref]
    t = str(r)
    m = re.match(r"\s*\[(\w+)\]", t)
    if m and sentence_ref(m.group(1)) in ids:
        return [sentence_ref(m.group(1))]
    t = re.sub(r"^\s*\[\w+\]\s*", "", norm(t)).strip(" \"'").lower()
    if len(t.split()) < 3:
        return []
    parts = [("h", doc["headline"]["text"])] + ([("sf", doc["standfirst"]["text"])] if doc.get("standfirst") else []) + \
        [(x["id"], x["text"]) for x in doc["sentences"]]
    parts = [(i, norm(x).lower().strip(" \"'")) for i, x in parts]
    exact = [i for i, x in parts if x == t or x.rstrip(".!?") == t.rstrip(".!?")]
    if exact:
        return exact[:1]
    inside = [i for i, x in parts if len(t.split()) >= 5 and t.rstrip(".!?") in x]
    if inside:
        return inside[:1]
    return [i for i, x in parts if len(x.split()) >= 3 and x.rstrip(".!?") in t]


def source_ids(v):
    """A sentence's "from" list in canonical form: "C1" -> "c1", "c1, e2" -> ["c1", "e2"], a bare string -> list."""
    items = v if isinstance(v, list) else [v] if v else []
    out = []
    for x in items:
        for t in re.split(r"[,;\s]+", str(x)):
            t = t.strip("[]()\"'")
            if re.fullmatch(r"[cC]\d+", t):
                t = t.lower()
            if t:
                out.append(t)
    return list(dict.fromkeys(out))


def assessment_kind(v):
    """'Attribution', ' headline ' -> the assessment kind. Several kinds ('headline|evidence', an
    echoed schema) or none -> the input unchanged, so the schema gate rejects it."""
    found = {t for t in re.split(r"[|/,\s]+", str(v or "").lower()) if t in ASSESSMENTS}
    return found.pop() if len(found) == 1 else v


def as_int(v):
    m = re.search(r"\d+", str(v)) if v is not None else None
    return int(m.group()) if m else None


def as_bool(v):
    if isinstance(v, bool):
        return v
    t = str(v).strip().lower()
    return True if t in ("true", "yes", "supported") else False if t in ("false", "no", "not supported", "unsupported") else None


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


def check_rewrite(rw, doc, claims, evidence_ids, original_text, supported=None):
    """supported: {claim_id: {doc ids whose verified snippet SUPPORTS it}}"""
    supported = supported or {}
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
    allowed_names = _names(src_text["orig"]) | set(re.findall(r"\b[A-Z][a-zA-Z'-]+", src_text["orig"])) | {"BBW", "BBC"}   # BBW names the BBC as the source of what it could not verify
    orig_grams = _ngrams(_unquoted(original_text), COPY_NGRAM)
    kept, rejected = [], []
    for s in rw.get("sentences", []):
        text, src = s.get("text", ""), source_ids(s.get("from"))
        reasons = []
        # G7 provenance: only grounded claims and verified evidence count as sources
        if not src or any(x not in claim_ids and x not in ev_text for x in src):
            reasons.append("G7 provenance: missing, unknown or ungrounded source id")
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
        # G4 attribution kept (and the original report is credited for facts we could not verify)
        for cid in src:
            c = by_id.get(cid)
            unverified_fact = c and c.get("type") in ("fact", "framing") and cid not in supported
            if c and (c.get("type") in ("attributed", "allegation", "opinion", "prediction") or unverified_fact):
                has_marker = any(re.search(r"(?<![a-z])" + re.escape(m) + r"(?![a-z])", text.lower())
                                 for m in ATTRIBUTION + ["accused", "alleges", "say", "according", "reports",
                                                                "report", "reportedly"])
                has_ev = any(x in supported.get(cid, ()) for x in src)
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


# ---- G10 claim grounding: a claim is usable only if the original text says it ----
STOP = set("""a an the and or but if of to in on at by for with from as is are was were be been being has have had
do does did will would could should may might can this that these those it its they them their he she his her
we our you your i not no so than then there here which who whom whose what when where why how also into over
after before about more most some any all each other such only own same too very just said says say""".split())
GROUND_MIN = 0.5


def content_words(text):
    out = set()
    for w in re.findall(r"[a-z0-9£%'.]+", norm(text).lower().replace("'s", "")):
        w = w.strip(".'")
        if len(w) > 2 and w not in STOP:
            out.add(w[:-1] if len(w) > 4 and w.endswith("s") and not w.endswith("ss") else w)   # crude plural fold
    return out


def claim_grounded(doc, claim, article_text):
    """Mechanical check that a Reader claim is supported by the sentences it cites.
    Returns (ok, reason)."""
    refs = claim.get("sentences") or []
    if not refs:
        return False, "G10 claim cites no original sentence"
    src = " ".join(target_text(doc, r) for r in refs)
    if not src.strip():
        return False, "G10 claim cites a sentence that does not exist"
    cw = content_words(claim.get("text", ""))
    sw = content_words(src)
    if cw and len(cw & sw) / len(cw) < GROUND_MIN:
        return False, f"G10 claim wording not in its sentences ({len(cw & sw)}/{len(cw)} words)"
    extra = numbers(claim.get("text", "")) - numbers(src)
    if extra:
        return False, f"G10 claim has numbers its sentences lack: {sorted(extra)}"
    full = norm(article_text + " " + doc["headline"]["text"])
    names = {n for n in _names(claim.get("text", "")) if n not in full}
    if names:
        return False, f"G10 claim has names not in the article: {sorted(names)}"
    who = claim.get("attributed_to")
    if who:
        toks = [t for t in re.findall(r"[A-Za-z]+", who) if t.lower() not in STOP and len(t) > 2]
        if toks and not any(t.lower() in full.lower() for t in toks):
            return False, f"G10 attributed to '{who}', who is not in the article"
    return True, None


def linked_evidence(finding, verified):
    """G2b: a finding may cite only verified evidence items attached to one of its own claims
    (or, for context findings, to context). Returns (kept, dropped)."""
    allowed = {(e["doc"], norm(e["snippet"])) for e in verified
               if e.get("claim") in set(finding.get("claims") or [])
               or (finding.get("assessment") == "context" and e.get("claim") == "context")}
    kept, dropped = [], []
    for e in finding.get("evidence") or []:
        (kept if (e.get("doc"), norm(e.get("snippet", ""))) in allowed else dropped).append(e)
    return kept, dropped


def shares_content(a, b):  # b should include the claim, its question and its original sentences
    """Cheap relevance pre-filter: the snippet and the claim share a content word or number."""
    return bool(content_words(a) & content_words(b)) or bool(numbers(a) & numbers(b))
