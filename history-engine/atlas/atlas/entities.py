"""Reconcile Atlas participants (p:/c:/d:/g:/i:/r: slugs) to Wikidata items.

Method, in order:
1. Guess an English Wikipedia title from the slug and look up the Wikidata
   item with that exact sitelink (WDQS).
2. For slugs still unmatched, search Wikidata labels through WDQS's MWAPI
   EntitySearch and take the top hit.
Candidates are tried in that order and the first that fits is kept: a `c:`
must be a human alive during their events (Wikidata birth and death years),
anything else must not be a human, and nothing may be a disambiguation page.

Output: ../entities.json (committed: slug -> QID, label, method, checks; ids and
labels only) and a list of problems for review. A match is a guess until a
person checks it: `method` says how it was made.
"""

from __future__ import annotations

import json
import re
import time
import urllib.parse
import urllib.request

from .catalogue import ROOT, load_events
from .wikidata import _post, _sentence, _variants, _year

ENTITIES = ROOT / "entities.json"
SMALL = {"of", "the", "and", "de", "von", "van", "da", "di", "du", "al", "ibn", "bin", "el", "la", "le",
         "y", "in", "on", "at", "to", "der", "den", "des", "del", "ud", "no", "a"}
ROMAN = re.compile(r"^(?=[ivxlc]+$)c{0,3}(xc|xl|l?x{0,3})(ix|iv|v?i{0,3})$")
HUMAN, DISAMBIG = "Q5", "Q4167410"
# "John Talbot 1st Earl of Shrewsbury" -> "John Talbot, 1st Earl of Shrewsbury"
TITLE_SUFFIX = re.compile(r" (?=(\d+(st|nd|rd|th) )?(Duke|Earl|Count|Prince|Baron|Viscount|Queen|King|"
                          r"Marquess|Holy Roman Emperor)\b)")


def guess_titles(slug: str) -> list[str]:
    words = slug.split("_")
    smart = []
    for i, w in enumerate(words):
        if ROMAN.match(w) and w:
            smart.append(w.upper())
        elif i and w in SMALL:
            smart.append(w)
        else:
            smart.append(w[:1].upper() + w[1:])
    sentence = [words[0][:1].upper() + words[0][1:]] + words[1:]
    out = []
    titled = " ".join(smart)
    m = TITLE_SUFFIX.search(titled)
    cands = [titled, " ".join(sentence)]
    if m:
        cands.insert(0, titled[:m.start()] + "," + titled[m.start():])
    for t in cands:
        if t not in out:
            out.append(t)
    return out


def _wiki(titles: list[str]) -> dict:
    """title -> (QID, title) for exact English Wikipedia titles, via WDQS sitelinks.
    (The Wikipedia API would follow redirects but rate-limits this environment.)"""
    out = {}
    for i in range(0, len(titles), 80):
        chunk = titles[i:i + 80]
        iris = {}
        for t in chunk:
            for v in _variants(t.replace(" ", "_")):
                iris["<https://en.wikipedia.org/wiki/%s>" % v] = t
        q = """SELECT ?article ?item ?dis WHERE {
          VALUES ?article { %s }
          ?article schema:about ?item ; schema:isPartOf <https://en.wikipedia.org/> .
          OPTIONAL { ?item wdt:P31 ?dis FILTER(?dis = wd:Q4167410) } }""" % " ".join(iris)
        for b in _post(q):
            if "dis" in b:
                continue
            found = urllib.parse.unquote(b["article"]["value"].rsplit("/wiki/", 1)[1]).replace("_", " ")
            src = next((t for t in chunk if t == found or _sentence(t.replace(" ", "_")).replace("_", " ") == found), found)
            out[src] = (b["item"]["value"].rsplit("/", 1)[1], found)
        time.sleep(1)
    return out


def _search(labels: dict[str, str], top: int = 8) -> dict:
    """slug -> [(rank, QID)] by Wikidata label search, through WDQS MWAPI."""
    out = {}
    items = list(labels.items())
    for i in range(0, len(items), 40):
        chunk = items[i:i + 40]
        values = " ".join('("%s" "%s")' % (s, l.replace('"', "")) for s, l in chunk)
        q = """SELECT ?slug ?item ?ord WHERE {
          VALUES (?slug ?label) { %s }
          SERVICE wikibase:mwapi { bd:serviceParam wikibase:endpoint "www.wikidata.org";
            wikibase:api "EntitySearch"; mwapi:search ?label; mwapi:language "en".
            ?item wikibase:apiOutputItem mwapi:item. ?ord wikibase:apiOrdinal true. }
          FILTER(?ord < %d) }""" % (values, top)
        for b in _post(q):
            out.setdefault(b["slug"]["value"], []).append(
                (int(b["ord"]["value"]), b["item"]["value"].rsplit("/", 1)[1]))
        time.sleep(1)
    return out


def _facts(qids: list[str]) -> dict:
    out = {}
    for i in range(0, len(qids), 150):
        chunk = qids[i:i + 150]
        q = """SELECT ?item ?itemLabel ?inst ?birth ?death WHERE {
          VALUES ?item { %s }
          OPTIONAL { ?item wdt:P31 ?inst }
          OPTIONAL { ?item wdt:P569 ?birth }
          OPTIONAL { ?item wdt:P570 ?death }
          SERVICE wikibase:label { bd:serviceParam wikibase:language "en". } }""" % " ".join(
            "wd:" + x for x in chunk)
        for b in _post(q):
            qid = b["item"]["value"].rsplit("/", 1)[1]
            f = out.setdefault(qid, {"label": b.get("itemLabel", {}).get("value", ""), "inst": set(),
                                     "birth": set(), "death": set()})
            if "inst" in b:
                f["inst"].add(b["inst"]["value"].rsplit("/", 1)[1])
            for k in ("birth", "death"):
                if k in b and b[k]["type"] == "literal":
                    try:
                        f[k].add(_year(b[k]["value"]))
                    except ValueError:
                        pass
        time.sleep(1)
    return out


def _fits(slug: str, f: dict, spans: list) -> bool:
    """Does a candidate item fit this slug: right kind, and (for people) alive at the events?"""
    if DISAMBIG in f["inst"]:
        return False
    human = HUMAN in f["inst"]
    if slug.startswith("c:") != human:
        return False
    if human:
        b = min(f["birth"]) if f["birth"] else None
        d = max(f["death"]) if f["death"] else None
        for a, z, _ in spans:
            if (b is not None and z < b) or (d is not None and a > d + 1):
                return False
    return True


def reconcile() -> tuple[dict, list]:
    events = load_events()
    slugs = sorted({p for e in events for p in e.participants})
    spans: dict[str, list] = {}
    for e in events:
        for p in e.participants:
            spans.setdefault(p, []).append((e.start.year, e.end.year, e.id))
    guesses = {s: guess_titles(s.split(":", 1)[1]) for s in slugs}
    found = _wiki(sorted({t for ts in guesses.values() for t in ts}))
    cands: dict[str, list] = {s: [] for s in slugs}
    for s in slugs:
        for t in guesses[s]:
            if t in found and found[t][0] not in [c[0] for c in cands[s]]:
                cands[s].append((found[t][0], "wikipedia_title", found[t][1]))
    searched = _search({s: guesses[s][-1] if s.startswith(("g:", "i:")) else guesses[s][0] for s in slugs})
    for s, hits in searched.items():
        for _, qid in sorted(hits):
            if qid not in [c[0] for c in cands[s]]:
                cands[s].append((qid, "label_search", None))
    facts = _facts(sorted({c[0] for cs in cands.values() for c in cs}))
    empty = {"label": "", "inst": set(), "birth": set(), "death": set()}
    ents: dict[str, dict] = {}
    problems = []
    for s in slugs:
        pick = next((c for c in cands[s] if _fits(s, facts.get(c[0], empty), spans[s])), None)
        if pick is None:
            ents[s] = {"qid": None, "method": "unmatched", "candidates": [c[0] for c in cands[s]][:3]}
            problems.append(f"{s}: no fitting Wikidata item (tried {len(cands[s])})")
            continue
        f = facts.get(pick[0], empty)
        en = {"qid": pick[0], "label": f["label"], "method": pick[1]}
        if pick[2]:
            en["wiki_title"] = pick[2]
        if pick is not cands[s][0]:
            en["note"] = f"first candidate {cands[s][0][0]} did not fit"
        if s.startswith("c:"):
            en["born"] = min(f["birth"]) if f["birth"] else None
            en["died"] = max(f["death"]) if f["death"] else None
        ents[s] = en
    return ents, problems


def run() -> tuple[dict, list]:
    ents, problems = reconcile()
    ENTITIES.write_text(json.dumps(ents, indent=1, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    return ents, problems
