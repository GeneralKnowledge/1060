"""Compare a dataset with Wikidata: `python -m history_engine.people check-wikidata alexander`.

Finds each person and place through its English Wikipedia title, then
compares birth and death years and place coordinates with the curated
values. Agreement is a check, not corroboration: Wikidata and our curator
both rest on the same modern scholarship. The answers are cached in
data_cache/people_wikidata_<dataset>.json (ignored by git); only the
identifiers would ever be committed.
"""

from __future__ import annotations

import json
import os

from ..fetch import sparql
from .data import load
from .timeline import km


def _values(titles):
    return " ".join(f'<https://en.wikipedia.org/wiki/{t}>' for t in titles)


def fetch(ds, cache="data_cache"):
    path = os.path.join(cache, f"people_wikidata_{ds.id}.json")
    if os.path.exists(path):
        return json.load(open(path))
    people = {p["enwiki"]: pid for pid, p in ds.people.items() if p.get("enwiki")}
    places = {p["enwiki"]: pid for pid, p in ds.places.items() if p.get("enwiki")}
    q = """SELECT ?article ?item ?birth ?death ?coord WHERE {
      VALUES ?article { %s }
      ?article schema:about ?item ; schema:isPartOf <https://en.wikipedia.org/> .
      OPTIONAL { ?item wdt:P569 ?birth } OPTIONAL { ?item wdt:P570 ?death } OPTIONAL { ?item wdt:P625 ?coord }
    }"""
    rows = sparql(q % _values(list(people) + list(places)))
    out = {"people": {}, "places": {}}
    for r in rows:
        title = r["article"]["value"].rsplit("/", 1)[1]
        import urllib.parse
        title = urllib.parse.unquote(title)
        rec = {"qid": r["item"]["value"].rsplit("/", 1)[1]}
        for k in ("birth", "death", "coord"):
            if k in r:
                rec.setdefault(k, []).append(r[k]["value"])
        target = out["people"] if title in people else out["places"]
        key = people.get(title) or places.get(title)
        if key:
            old = target.setdefault(key, {"qid": rec["qid"]})
            for k in ("birth", "death", "coord"):
                for v in rec.get(k, []):
                    if v not in old.setdefault(k, []):
                        old[k].append(v)
    os.makedirs(cache, exist_ok=True)
    json.dump(out, open(path, "w"), indent=1)
    return out


def _year(v):
    # "-0355-01-01T00:00:00Z": Wikidata uses astronomical-style negative years for BCE in
    # its JSON output in some cases and historical in others; report both readings.
    neg = v.startswith("-")
    y = int(v.lstrip("-").split("-")[0])
    return -y if neg else y


def check(name):
    ds = load(name)
    wd = fetch(ds)
    print(f"{ds.title}: Wikidata comparison (a check, not corroboration)")
    agree = differ = missing = 0
    for pid, p in ds.people.items():
        w = wd["people"].get(pid)
        if not w:
            missing += 1
            print(f"  {pid}: no Wikidata item found")
            continue
        for k in ("born", "died"):
            if k not in p:
                continue
            ours = p[k]["date"]
            theirs = sorted({_year(v) for v in w.get("birth" if k == "born" else "death", [])})
            if not theirs:
                continue
            tol = max(1, ours.span) + (1 if ours.circa else 0)
            if any(abs(t - ours.year) <= tol or abs(t - 1 - ours.year) <= tol for t in theirs):
                agree += 1
            else:
                differ += 1
                print(f"  {pid} {k}: ours {ours}, Wikidata {theirs} ({w['qid']})")
    pa = pd = 0
    for plid, pl in ds.places.items():
        w = wd["places"].get(plid)
        if not w or not w.get("coord"):
            continue
        lon, lat = map(float, w["coord"][0].replace("Point(", "").rstrip(")").split())
        d = km(pl, {"lon": lon, "lat": lat})
        if d <= max(pl.get("km", 5) * 2, 15):
            pa += 1
        else:
            pd += 1
            print(f"  place {plid}: ours {pl['lat']},{pl['lon']} ±{pl.get('km')} km; Wikidata {lat:.2f},{lon:.2f} "
                  f"({d:.0f} km apart, {w['qid']})")
    print(f"  people dates: {agree} agree, {differ} differ, {missing} people without an item")
    print(f"  places: {pa} within tolerance, {pd} further apart")
    return {"dates_agree": agree, "dates_differ": differ, "places_agree": pa, "places_differ": pd}
