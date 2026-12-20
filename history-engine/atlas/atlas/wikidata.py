"""Match Atlas events to Wikidata items through their English Wikipedia title.

Writes two things:
- ../wikidata_links.json (committed): event id -> QID, the label, and whether
  Wikidata's date agrees with ours. Identifiers and our own checks only.
- ../build/wikidata_events.json (not committed): the raw values fetched
  (dates, coordinates, participants, winners) for enrichment.

Needs network access to query.wikidata.org (SPARQL over POST).
"""

from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request

from .catalogue import ROOT, WIKIDATA_LINKS, load_events

ENDPOINT = "https://query.wikidata.org/sparql"
AGENT = "history-engine-atlas/0.1 (research prototype)"

QUERY = """
SELECT ?article ?item ?itemLabel ?inst ?pit ?start ?end ?coord ?part ?winner ?sitelinks WHERE {
  VALUES ?article { %s }
  ?article schema:about ?item ; schema:isPartOf <https://en.wikipedia.org/> .
  OPTIONAL { ?item wdt:P31 ?inst }
  OPTIONAL { ?item wdt:P585 ?pit }
  OPTIONAL { ?item wdt:P580 ?start }
  OPTIONAL { ?item wdt:P582 ?end }
  OPTIONAL { ?item wdt:P625 ?coord }
  OPTIONAL { ?item wdt:P710 ?part }
  OPTIONAL { ?item wdt:P1346 ?winner }
  OPTIONAL { ?item wikibase:sitelinks ?sitelinks }
  SERVICE wikibase:label { bd:serviceParam wikibase:language "en". }
}"""


def _post(query: str) -> list:
    body = urllib.parse.urlencode({"query": query, "format": "json"}).encode()
    req = urllib.request.Request(ENDPOINT, data=body, headers={
        "User-Agent": AGENT, "Accept": "application/sparql-results+json",
        "Content-Type": "application/x-www-form-urlencoded"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.load(r)["results"]["bindings"]
        except Exception:  # noqa: BLE001 - retry network errors with backoff
            if attempt == 3:
                raise
            time.sleep(2 ** attempt * 3)
    return []


def _year(xsd: str) -> int:
    """WDQS returns astronomical years (0 = 1 BCE); convert to historical."""
    y = int(xsd.split("-", 1)[0]) if not xsd.startswith("-") else -int(xsd[1:].split("-", 1)[0])
    return y if y > 0 else y - 1


def _sentence(title: str) -> str:
    """Wikipedia's sentence-case form of a title ("Abbasid_Revolution" -> "Abbasid_revolution")."""
    w = title.split("_")
    return "_".join([w[0]] + [x.lower() for x in w[1:]])


def _variants(title: str) -> set:
    """IRIs WDQS might use for a title: percent-encoded (apostrophes, dashes and
    accents encoded), with and without encoded commas, and in sentence case."""
    out = set()
    for t in (title, _sentence(title)):
        for safe in ("()_-:.,!", "()_-:.!"):
            out.add(urllib.parse.quote(t, safe=safe))
    return out


def fetch(batch: int = 60) -> dict:
    events = load_events()
    title_to_ids: dict[str, list] = {}
    for e in events:
        title_to_ids.setdefault(e.enwiki, []).append(e.id)
    titles = sorted(title_to_ids)
    raw: dict[str, dict] = {}
    for i in range(0, len(titles), batch):
        chunk = titles[i:i + batch]
        values = " ".join(sorted({"<https://en.wikipedia.org/wiki/%s>" % v
                                  for t in chunk for v in _variants(t)}))
        for b in _post(QUERY % values):
            found = urllib.parse.unquote(b["article"]["value"].rsplit("/wiki/", 1)[1])
            title = next((t for t in chunk if t == found or _sentence(t) == found), found)
            rec = raw.setdefault(title, {"qid": b["item"]["value"].rsplit("/", 1)[1],
                                         "label": b.get("itemLabel", {}).get("value", ""),
                                         "inst": set(), "pit": set(), "start": set(), "end": set(),
                                         "coord": set(), "participants": set(), "winners": set(),
                                         "sitelinks": 0})
            for k, field in (("inst", "inst"), ("pit", "pit"), ("start", "start"), ("end", "end"),
                             ("coord", "coord"), ("part", "participants"), ("winner", "winners")):
                if k in b:
                    v = b[k]["value"]
                    rec[field].add(v.rsplit("/", 1)[1] if v.startswith("http") else v)
            if "sitelinks" in b:
                rec["sitelinks"] = int(b["sitelinks"]["value"])
        time.sleep(1)
    return {"events": events, "title_to_ids": title_to_ids, "raw": raw}


def compare(events, raw: dict) -> dict:
    """Event id -> link record with a date check against Wikidata."""
    out = {}
    for e in events:
        r = raw.get(e.enwiki)
        if not r:
            out[e.id] = {"qid": None, "match": "no_item"}
            continue
        years = sorted({_year(v) for v in r["pit"] | r["start"]})
        tol = max(1, int(e.raw.get("span", 0)) + (2 if e.raw.get("circa") else 0))
        if not years:
            date = "no_date"
        elif any(abs(y - e.start.year) <= tol for y in years):
            date = "agrees"
        elif any(e.start.year - tol <= y <= e.end.year + tol for y in years):
            date = "within_span"   # Wikidata dates a part of what we treat as one event
        else:
            date = "differs"       # a competing date: keep both, review by hand
        # A title pointing at a person or a place, not the event, is a weak link.
        event_like = bool(r["pit"] or r["start"] or r["end"])
        out[e.id] = {"qid": r["qid"], "label": r["label"], "date": date,
                     "wikidata_years": years[:4], "event_item": event_like,
                     "participants": len(r["participants"]), "winner": len(r["winners"]) > 0,
                     "coordinates": len(r["coord"]) > 0}
    return out


def run() -> dict:
    got = fetch()
    links = compare(got["events"], got["raw"])
    WIKIDATA_LINKS.write_text(json.dumps(links, indent=1, sort_keys=True, ensure_ascii=False) + "\n",
                              encoding="utf-8")
    build = ROOT / "build"
    build.mkdir(exist_ok=True)
    serial = {t: {k: sorted(v) if isinstance(v, set) else v for k, v in r.items()}
              for t, r in got["raw"].items()}
    (build / "wikidata_events.json").write_text(json.dumps(serial, indent=1, ensure_ascii=False),
                                                encoding="utf-8")
    return links
