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

KINDS = ("fact", "estimate", "guess")
SPEC_RX = r"artifact:(\S+) cites-sources"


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


def check(corpus, claims):
    """Per-claim runtime labels. Returns (results, summary)."""
    out = []
    for i, c in enumerate(claims if isinstance(claims, list) else []):
        if not isinstance(c, dict):
            continue
        kind = c.get("kind") if c.get("kind") in KINDS else "guess"
        r = {"i": i, "text": str(c.get("text", ""))[:600], "kind": kind, "chunk": str(c.get("chunk") or "")[:20],
             "quote": str(c.get("quote") or "")[:400], "calc": str(c.get("calc") or "")[:200],
             "value": str(c.get("value") or "")[:40], "evidence": [], "problems": []}
        if r["chunk"] or r["quote"]:
            ok, d = corpus.check_quote(r["chunk"], r["quote"]) if corpus else (False, "no corpus")
            (r["evidence"] if ok else r["problems"]).append(("source: " if ok else "quote: ") + d)
            if ok:
                r["doc"] = corpus.doc_of(r["chunk"])
                miss = corpus.numbers_missing(r["chunk"], r["text"]) if not r["calc"] else []
                if miss:   # the quote is real, but the claim states numbers its source does not have
                    r["evidence"] = [e for e in r["evidence"] if not e.startswith("source")]
                    r["problems"].append(f"numbers not in the cited source: {', '.join(miss[:4])}")
        if r["calc"]:
            ok, d = calc_matches(r["calc"], r["value"] or None)
            (r["evidence"] if ok else r["problems"]).append(("calculation: " if ok else "calc: ") + d)
        has = bool(r["evidence"])
        if kind == "guess":
            r["status"] = "guess"
        elif kind == "fact":
            r["status"] = "supported" if any(e.startswith("source") for e in r["evidence"]) else "unsupported"
        else:
            r["status"] = "supported" if has else "unsupported"
        if r["status"] == "unsupported" and not r["problems"]:
            r["problems"].append("no citation" + ("" if kind == "fact" else " or calculation"))
        out.append(r)
    n = len(out)
    summary = {"claims": n, "supported": sum(r["status"] == "supported" for r in out),
               "unsupported": sum(r["status"] == "unsupported" for r in out),
               "guesses": sum(r["status"] == "guess" for r in out)}
    summary["passed"] = n > 0 and summary["unsupported"] == 0 and summary["guesses"] < n
    return out, summary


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
    res, s = check(corpus, data)
    bad = [f"#{r['i']} {r['status']}: {'; '.join(r['problems'])[:120]}" for r in res if r["status"] == "unsupported"]
    detail = (f"{s['supported']}/{s['claims']} claims supported, {s['guesses']} guesses"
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
