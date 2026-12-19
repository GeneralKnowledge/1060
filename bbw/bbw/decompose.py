"""Deterministic article decomposition: no model involved.

Produces sentence ids (s1, s2, ...), quotations, attributions, numbers and
lexicon hits that the model stages and the verifier both refer to.
"""
import re
from .util import norm

ATTRIBUTION = [
    "said", "says", "told", "according to", "claimed", "claims", "alleged", "allegedly",
    "insisted", "admitted", "argued", "warned", "added", "stated", "suggested",
    "accused", "denied", "described", "branded", "wrote", "reported", "believes",
    "understands", "is understood", "it is thought", "sources", "spokesperson", "spokesman",
    "spokeswoman", "a statement", "in a statement",
]
# Verbs that carry a judgement where "said" would do (AP/Reuters style guidance).
LOADED_SAY = ["claimed", "admitted", "insisted", "branded", "slammed", "blasted",
              "hit out", "lashed out", "conceded", "boasted"]
LOADED = [
    "row", "chaos", "crisis", "fury", "furious", "outrage", "backlash", "storm", "sparked",
    "slammed", "blasted", "savage", "brutal", "shocking", "devastating", "plunged", "soared",
    "spiralling", "axe", "axed", "scrapped", "u-turn", "climbdown", "war on", "crackdown",
    "so-called", "controversial", "embattled", "beleaguered", "under fire", "humiliating",
    "landmark", "historic", "flagship", "radical", "extreme", "far-right", "far-left",
    "hardline", "migrant crisis", "swarm", "flood", "surge", "slashed", "bombshell",
]
SPECULATIVE = ["could", "may", "might", "likely", "expected to", "set to", "poised to",
               "is understood", "it is thought", "is believed", "appears to", "seems to",
               "is likely", "would"]
NUM = re.compile(r"(?:£|\$|€)?\d[\d,]*(?:\.\d+)?(?:\s?(?:%|per cent|percent|bn|billion|m\b|million|k\b|thousand))?",
                 re.I)
QUOTE = re.compile(r'"([^"]{3,})"')
NUMWORDS = {"one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
            "dozen", "hundred", "hundreds", "thousand", "thousands", "million", "millions",
            "half", "third", "quarter", "double", "doubled", "tripled", "twice"}


def split_sentences(text: str):
    out = []
    for para in [p for p in text.split("\n") if p.strip()]:
        p = norm(para)
        # split after . ? ! (optionally closing quote) followed by space + capital/quote
        parts = re.split(r'(?:(?<=[.?!])|(?<=[.?!]"))\s+(?=["A-Z0-9£])', p)
        buf = ""
        for s in parts:
            buf = (buf + " " + s).strip() if buf else s
            if buf.count('"') % 2 == 0:   # do not break inside a quotation
                out.append(buf)
                buf = ""
        if buf:
            out.append(buf)
    return out


def _hits(s, vocab):
    low = s.lower()
    return [w for w in vocab if re.search(r"(?<![a-z])" + re.escape(w) + r"(?![a-z])", low)]


def numbers(text: str):
    vals = set()
    for m in NUM.finditer(norm(text)):
        v = re.sub(r"[£$€,]", "", m.group(0).lower())
        v = re.sub(r"\s*(per ?cent|percent)", "%", v).replace(" ", "").rstrip(".")
        if v:
            vals.add(v)
    low = norm(text).lower()
    vals |= {w for w in NUMWORDS if re.search(r"(?<![a-z])" + w + r"(?![a-z])", low)}
    return vals


def decompose(headline: str, text: str, standfirst: str = ""):
    sents = split_sentences(text)
    items = []
    for i, s in enumerate(sents, 1):
        items.append({
            "id": f"s{i}",
            "text": s,
            "quotes": QUOTE.findall(s),
            "attribution": _hits(s, ATTRIBUTION),
            "loaded": _hits(s, LOADED),
            "loaded_say": _hits(s, LOADED_SAY),
            "speculative": _hits(s, SPECULATIVE),
            "numbers": sorted(numbers(s)),
        })
    return {
        "headline": {"id": "h", "text": norm(headline), "loaded": _hits(headline, LOADED),
                     "speculative": _hits(headline, SPECULATIVE), "numbers": sorted(numbers(headline))},
        "standfirst": {"id": "sf", "text": norm(standfirst)} if standfirst else None,
        "sentences": items,
        "counts": {
            "sentences": len(items),
            "with_quotes": sum(1 for x in items if x["quotes"]),
            "attributed": sum(1 for x in items if x["attribution"]),
            "unattributed_with_numbers": sum(1 for x in items if x["numbers"] and not x["attribution"]),
            "loaded_hits": sum(len(x["loaded"]) + len(x["loaded_say"]) for x in items),
            "speculative": sum(1 for x in items if x["speculative"]),
        },
    }
