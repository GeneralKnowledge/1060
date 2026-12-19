"""Claims and the runtime's evidence check for research results (RW1).

A research result is a list of claims, each labelled by the model as a fact, an estimate or a guess:

    {"text": "...", "kind": "fact" | "estimate" | "guess",
     "chunk": "D3:7", "quote": "words copied from that chunk",      # a citation (facts need one)
     "calc": "(20.3 - 8.3) / 8.3 * 100", "value": "144.6"}           # a calculation (estimates need one or a citation)

The runtime, not the model, decides what each claim really is:

    quote_ok     the quote is in the cited chunk (corpus.check_quote)           -> evidence: source
    calc_ok      the calculation re-runs (rtools.safe_eval) to the stated value -> evidence: calculation
    quote_bad / calc_bad / uncited                                              -> no evidence
    guess        the model said it is a guess                                   -> labelled, never evidence

`artifact:<path> cites-sources` is the runtime assert a research task's definition of done carries: it passes when
the claims file parses, has at least one claim, every fact has a valid quote, every estimate has a valid quote or
calculation, and not every claim is a guess. Whether a quote actually supports the sentence stays a judgement (the
reviewer), so a claim's label in the report says which of the two it has.
"""
from __future__ import annotations

import json
import re

from rtools import safe_eval

KINDS = ("fact", "estimate", "guess", "stated", "inferred", "interpretation", "unknown")
# book kinds: stated (the text says it: one checked quote), inferred (follows from the text: two checked quotes from
# different passages), interpretation (a reading of the text: one checked quote, always labelled), unknown (the text
# does not say: needs no source, and is an honest answer, not a failure). fact = stated for the older research path.
NEEDS_SOURCES = {"fact": 1, "stated": 1, "interpretation": 1, "inferred": 2}
SPEC_RX = r"artifact:(\S+) cites-sources((?: (?:upto=\d+|narrative))*)"
NAME_RX = re.compile(r"(?<![.!?]\s)(?<!^)\b([A-Z][a-z]{2,})\b")


def parse_number(s):
    if s is None:
        return None
    m = re.search(r"-?\d[\d,]*(?:\.\d+)?(?:[eE]-?\d+)?", str(s))
    if not m:
        return None
    try:
        return float(m.group(0).replace(",", ""))
    except ValueError:
        return None


def calc_matches(calc, value):
    """(ok, detail). The expression re-runs; if a value is stated it must agree (0.5% or the stated rounding)."""
    try:
        got = float(safe_eval(calc))
    except Exception as e:   # noqa: BLE001
        return False, f"calculation does not run: {e}"[:200]
    want = parse_number(value)
    if want is None:
        return True, f"calculation runs: {got:.6g} (no value stated)"
    fm = re.search(r"\d\.(\d+)", str(value))
    dec = len(fm.group(1)) if fm else 0
    if abs(got - want) <= max(0.005 * abs(want), 0.5 * 10 ** -dec, 1e-9):
        return True, f"calculation gives {got:.6g} = {value}"
    return False, f"calculation gives {got:.6g}, not {value}"


# numbers a calculation may use without a source: unit and percentage conversions, small counts
CALC_CONSTANTS = frozenset([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 12.0, 24.0, 60.0, 100.0, 1000.0,
                            1024.0, 3600.0, 1e6, 1e9])
NUM_RX = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?:e[+-]?\d+)?")


def calc_tied(corpus, r, scope=None):
    """None, or why a calculation that runs does not support its claim: every input number must come from a
    checked cited passage (or be a unit constant), and every number the claim states must be in those passages or
    be the calculation's result. Without this a valid but unrelated sum could carry a claim."""
    if not r["chunks_ok"]:
        return "calc: a calculation needs its input numbers from a cited passage (none checked)"
    pnums = set()
    for ch in r["chunks_ok"]:
        pnums |= corpus.passage_numbers(ch, scope)
    ins = [float(x) for x in NUM_RX.findall(r["calc"].replace(",", ""))]
    stray = sorted({x for x in ins if x not in pnums and x not in CALC_CONSTANTS})
    if stray:
        return "calc: inputs not in the cited passages: " + ", ".join(f"{x:g}" for x in stray[:4])
    try:
        got = float(safe_eval(r["calc"]))
    except Exception:   # noqa: BLE001 - calc_matches already reported it
        return None
    vals = [got] + ([parse_number(r["value"])] if parse_number(r["value"]) is not None else [])
    for m in NUM_RX.finditer(r["text"].replace(",", "")):
        x = float(m.group(0))
        if x in pnums or x in CALC_CONSTANTS:
            continue
        dec = len(m.group(0).split(".")[1]) if "." in m.group(0) else 0
        if not any(abs(x - v) <= max(0.005 * abs(v), 0.5 * 10 ** -dec, 1e-9) for v in vals):
            return f"calc: the claim's number {m.group(0)} is neither in the cited passages nor the calculation's result"
    return None


def _sources(c):
    """The (chunk, quote) pairs a claim cites: 'sources' [{chunk, quote}] plus the older single chunk/quote."""
    out = []
    for x in (c.get("sources") or []) if isinstance(c.get("sources"), list) else []:
        if isinstance(x, dict) and (x.get("chunk") or x.get("quote")):
            out.append((str(x.get("chunk") or "")[:20], str(x.get("quote") or "")[:400]))
    if c.get("chunk") or c.get("quote"):
        pair = (str(c.get("chunk") or "")[:20], str(c.get("quote") or "")[:400])
        if pair not in out:
            out.insert(0, pair)
    return out[:4]


def check(corpus, claims, scope=None):
    """Per-claim runtime labels. Returns (results, summary). scope: a reading position (corpus.parse_scope); a quote
    from beyond it does not count."""
    out = []
    for i, c in enumerate(claims if isinstance(claims, list) else []):
        if not isinstance(c, dict):
            continue
        kind = c.get("kind") if c.get("kind") in KINDS else "guess"
        srcs = _sources(c)
        r = {"i": i, "text": str(c.get("text", ""))[:600], "kind": kind,
             "chunk": srcs[0][0] if srcs else "", "quote": srcs[0][1] if srcs else "",
             "calc": str(c.get("calc") or "")[:200], "value": str(c.get("value") or "")[:40],
             "evidence": [], "problems": [], "warnings": [], "chunks_ok": []}
        texts = []
        for chunk, quote in srcs:
            ok, d = corpus.check_quote(chunk, quote, scope=scope) if corpus else (False, "no corpus")
            if ok:
                r["evidence"].append("source: " + d)
                r["chunks_ok"].append(chunk)
                texts.append(chunk)
            else:
                r["problems"].append("quote: " + d)
        if r["chunks_ok"]:
            r["doc"] = corpus.doc_of(r["chunks_ok"][0])
            if not r["calc"]:
                # a real quote does not carry a claim about something else: the claim's numbers must be in a source
                miss = None
                for ch in r["chunks_ok"]:
                    m = set(corpus.numbers_missing(ch, r["text"], scope=scope))
                    miss = m if miss is None else miss & m
                if miss:
                    r["evidence"] = [e for e in r["evidence"] if not e.startswith("source")]
                    r["chunks_ok"] = []
                    r["problems"].append(f"numbers not in the cited source: {', '.join(sorted(miss)[:4])}")
                else:
                    names = _names_missing(corpus, r["chunks_ok"], r["text"])
                    if names:
                        r["warnings"].append(f"names not in the cited passages: {', '.join(names[:4])}")
        if r["calc"]:
            ok, d = calc_matches(r["calc"], r["value"] or None)
            (r["evidence"] if ok else r["problems"]).append(("calculation: " if ok else "calc: ") + d)
            if ok:   # the calculation must be about the cited evidence and must be what the claim states
                tie = calc_tied(corpus, r, scope)
                if tie:
                    r["evidence"] = [e for e in r["evidence"] if not e.startswith("calculation")]
                    r["problems"].append(tie)
        distinct = len({ch for ch in r["chunks_ok"]})
        if kind == "guess":
            r["status"] = "guess"
        elif kind == "unknown":
            r["status"] = "unknown"
        elif kind in NEEDS_SOURCES:
            need = NEEDS_SOURCES[kind]
            r["status"] = "supported" if distinct >= need else "unsupported"
            if r["status"] == "unsupported" and distinct and distinct < need:
                r["problems"].append(f"an inference needs {need} checked passages, it has {distinct}")
        else:   # estimate
            r["status"] = "supported" if r["evidence"] else "unsupported"
        if r["calc"] and r["status"] == "supported" and any(x.startswith("calc:") for x in r["problems"]):
            r["status"] = "unsupported"   # a claim that leans on a calculation is only as good as that calculation
        if r["status"] == "unsupported" and not r["problems"]:
            r["problems"].append("no citation" + ("" if kind in NEEDS_SOURCES else " or calculation"))
        out.append(r)
    n = len(out)
    summary = {"claims": n, "supported": sum(r["status"] == "supported" for r in out),
               "unsupported": sum(r["status"] == "unsupported" for r in out),
               "guesses": sum(r["status"] == "guess" for r in out),
               "unknown": sum(r["status"] == "unknown" for r in out)}
    summary["passed"] = n > 0 and summary["unsupported"] == 0 and (summary["supported"] + summary["unknown"]) > 0
    return out, summary


NAME_STOP = frozenset("""The This That These Those There Then When Where What Which Who Why How His Her Their They
She He It Its But And Yet For Not One Two Chapter Act Prologue Book Part Some Each Every After Before During Later
Earlier First Second Third Last Both Neither Either Rome Roman Romans Senate""".split())


def _names_missing(corpus, chunks, text):
    """Capitalised names in a claim that none of its checked passages contain (a warning: a passage may say 'he')."""
    hay = " ".join((corpus.chunk(ch) or {}).get("text", "") for ch in chunks)
    out = []
    for m in NAME_RX.finditer(text or ""):
        w = m.group(1)
        if w not in NAME_STOP and w not in hay and w not in out:
            out.append(w)
    return out


def load(path_or_text):
    try:
        data = json.loads(path_or_text)
    except (TypeError, ValueError):
        return None
    if isinstance(data, dict):
        data = data.get("claims")
    return data if isinstance(data, list) else None


def assert_handler(ws, m):
    """checks.register_assert(SPEC_RX, assert_handler): the corpus is the project's that owns the workspace."""
    from project import project_of_path   # late import: project.py pulls in the memory store
    rel = m.group(1)
    p = ws / rel
    if not p.exists():
        return False, f"{rel} not found", {}
    data = load(p.read_text("utf-8", "replace"))
    if data is None:
        return False, f"{rel} is not a JSON list of claims", {}
    folder = project_of_path(ws)
    if folder is None:
        return False, "no project owns this workspace, so its sources cannot be checked", {}
    corpus = _corpus_for(folder)
    from corpus import parse_scope
    scope = parse_scope((m.group(2) or "").strip()) if m.lastindex and m.lastindex >= 2 else None
    res, s = check(corpus, data, scope=scope)
    bad = [f"#{r['i']} {r['status']}: {'; '.join(r['problems'])[:120]}" for r in res if r["status"] == "unsupported"]
    detail = (f"{s['supported']}/{s['claims']} claims supported, {s['guesses']} guesses, {s['unknown']} unknown"
              + (f"; {' | '.join(bad[:3])}" if bad else "") + ("" if s["claims"] else "; no claims"))
    return s["passed"], detail[:600], {"claims": s}


_CORPORA = {}


def _corpus_for(folder):
    from corpus import Corpus
    key = str(folder)
    if key not in _CORPORA:
        _CORPORA[key] = Corpus(folder)
    return _CORPORA[key]


def install():
    import checks
    checks.register_assert(SPEC_RX, assert_handler)
