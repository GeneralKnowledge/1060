"""Download the source data into a cache directory. Nothing here is committed.

Sources: Cliopatria (borders, CC BY 4.0), Wikidata (rulers, CC0), InvaderGIS
(relationships between polities, CC BY-NC 4.0). Licences are recorded in the
README; this project is for personal use for now.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
import urllib.parse
import urllib.request
import zipfile

CLIOPATRIA_TAG = "v0.2.2"
CLIOPATRIA_URL = ("https://raw.githubusercontent.com/Seshat-Global-History-Databank/"
                  f"cliopatria/{CLIOPATRIA_TAG}/cliopatria.geojson.zip")
INVADERGIS_URL = "https://github.com/g-lanza/InvaderGIS.git"
SPARQL = "https://query.wikidata.org/sparql"
UA = {"User-Agent": "history-engine/0.1 (research)",
      "Accept": "application/sparql-results+json"}

# Offices that count as ruling a polity: monarch, head of state, head of
# government, noble title.
RULER_CLASSES = "wd:Q116 wd:Q48352 wd:Q355567 wd:Q2304859"


def fetch_cliopatria(cache: str) -> str:
    out = os.path.join(cache, "cliopatria.geojson")
    if os.path.exists(out):
        return out
    os.makedirs(cache, exist_ok=True)
    z = os.path.join(cache, "cliopatria.geojson.zip")
    urllib.request.urlretrieve(CLIOPATRIA_URL, z)
    with zipfile.ZipFile(z) as f:
        f.extract("cliopatria.geojson", cache)
    return out


def fetch_invadergis(cache: str) -> str:
    out = os.path.join(cache, "InvaderGIS")
    if not os.path.isdir(out):
        os.makedirs(cache, exist_ok=True)
        subprocess.run(["git", "clone", "-q", "--depth", "1", INVADERGIS_URL, out], check=True)
    return os.path.join(out, "data")


def sparql(query: str, tries: int = 4) -> list[dict]:
    for i in range(tries):
        try:
            req = urllib.request.Request(
                SPARQL, data=urllib.parse.urlencode({"query": query}).encode(), headers=UA)
            with urllib.request.urlopen(req, timeout=180) as r:
                return json.load(r)["results"]["bindings"]
        except Exception:  # noqa: BLE001  (network errors of any kind: retry)
            if i == tries - 1:
                raise
            time.sleep(5 * (i + 1))
    return []


def _year(b: dict, key: str) -> int | None:
    if key not in b:
        return None
    m = re.match(r"^(-?\d+)-", b[key]["value"])
    return int(m.group(1)) if m else None


def fetch_rulers(qids: list[str], cache: str, batch: int = 20) -> str:
    """Dated rulers of each polity, by three routes: head of state (P35), the
    polity's own office (P1906), and offices or noble titles whose jurisdiction
    (P1001) is the polity."""
    out = os.path.join(cache, "wikidata_rulers.json")
    if os.path.exists(out):
        return out
    rows: dict[str, list] = {}
    cls = ("FILTER EXISTS{ ?off (wdt:P31|wdt:P279)/wdt:P279* ?cls. "
           f"VALUES ?cls {{{RULER_CLASSES}}} }}")
    for i in range(0, len(qids), batch):
        vals = " ".join("wd:" + q for q in qids[i:i + batch])
        q = f"""SELECT ?pol ?who ?whoLabel ?s ?e WHERE {{ VALUES ?pol {{{vals}}}
          {{ ?pol p:P35 ?st. ?st ps:P35 ?who. OPTIONAL{{?st pq:P580 ?s}} OPTIONAL{{?st pq:P582 ?e}} }}
          UNION {{ ?pol wdt:P1906 ?off. ?who p:P39 ?st. ?st ps:P39 ?off.
                   OPTIONAL{{?st pq:P580 ?s}} OPTIONAL{{?st pq:P582 ?e}} }}
          UNION {{ ?off wdt:P1001 ?pol. {cls} ?who p:P39 ?st. ?st ps:P39 ?off.
                   OPTIONAL{{?st pq:P580 ?s}} OPTIONAL{{?st pq:P582 ?e}} }}
          UNION {{ ?off wdt:P1001 ?pol. {cls} ?who p:P97 ?st. ?st ps:P97 ?off.
                   OPTIONAL{{?st pq:P580 ?s}} OPTIONAL{{?st pq:P582 ?e}} }}
          OPTIONAL {{ ?who rdfs:label ?whoLabel. FILTER(lang(?whoLabel)="en") }} }}"""
        for b in sparql(q):
            pol = b["pol"]["value"].rsplit("/", 1)[1]
            who = b["who"]["value"].rsplit("/", 1)[1]
            rows.setdefault(pol, []).append(
                [who, b.get("whoLabel", {}).get("value", who), _year(b, "s"), _year(b, "e")])
        time.sleep(1)
    os.makedirs(cache, exist_ok=True)
    with open(out, "w") as f:
        json.dump(rows, f)
    return out


# People with an entry in a biographical reference work (Oxford DNB, Dictionary
# of Welsh Biography, The Peerage) or recorded as subjects of England or a Welsh
# kingdom. Used as the independent side when reconciling other sources.
_PEOPLE_SEL = """{ ?p wdt:P1415|wdt:P1648|wdt:P4638 [] } UNION
 { ?p wdt:P27 ?c . VALUES ?c { wd:Q179876 wd:Q25 wd:Q816814 wd:Q769782 wd:Q1182614 } }"""


def fetch_people(cache: str, first: int = 850, last: int = 1500, step: int = 50) -> str:
    """Write wikidata_people.json: qid -> {name, birth, death, bp, dp, father,
    mother, spouses, refs}. Dates are [y, m, d]; bp/dp are Wikidata precisions
    (9 = year, 11 = day)."""
    out_path = os.path.join(cache, "wikidata_people.json")
    if os.path.exists(out_path):
        return out_path
    people: dict[str, dict] = {}

    def ymd(v):
        m = re.match(r"^(-?\d+)-(\d\d)-(\d\d)", v)
        return [int(m.group(1)), int(m.group(2)), int(m.group(3))] if m else None

    for a in range(first, last, step):
        rng = f"FILTER(YEAR(?b) >= {a} && YEAR(?b) < {a + step})"
        rows = sparql(f"""SELECT ?p ?pLabel ?b ?bp ?d ?dp ?odnb ?dwb ?tp WHERE {{
          {_PEOPLE_SEL} ?p wdt:P31 wd:Q5 ; p:P569/psv:P569 [ wikibase:timeValue ?b ; wikibase:timePrecision ?bp ] .
          {rng}
          OPTIONAL {{ ?p p:P570/psv:P570 [ wikibase:timeValue ?d ; wikibase:timePrecision ?dp ] }}
          OPTIONAL {{ ?p wdt:P1415 ?odnb }} OPTIONAL {{ ?p wdt:P1648 ?dwb }} OPTIONAL {{ ?p wdt:P4638 ?tp }}
          SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en" }} }}""")
        for r in rows:
            q = r["p"]["value"].rsplit("/", 1)[1]
            e = people.setdefault(q, {"name": r.get("pLabel", {}).get("value", q), "birth": None, "death": None,
                                      "bp": 0, "dp": 0, "father": None, "mother": None, "spouses": [], "refs": []})
            if int(r["bp"]["value"]) >= e["bp"]:
                e["birth"], e["bp"] = ymd(r["b"]["value"]), int(r["bp"]["value"])
            if "d" in r and int(r["dp"]["value"]) >= e["dp"]:
                e["death"], e["dp"] = ymd(r["d"]["value"]), int(r["dp"]["value"])
            for k, tag in (("odnb", "ODNB"), ("dwb", "DWB"), ("tp", "ThePeerage")):
                if k in r and tag not in e["refs"]:
                    e["refs"].append(tag)
        rel = sparql(f"""SELECT ?p ?f ?m ?s WHERE {{ {_PEOPLE_SEL} ?p wdt:P569 ?b . {rng}
          {{ ?p wdt:P22 ?f }} UNION {{ ?p wdt:P25 ?m }} UNION {{ ?p wdt:P26 ?s }} }}""")
        for r in rel:
            q = r["p"]["value"].rsplit("/", 1)[1]
            if q not in people:
                continue
            for k, field in (("f", "father"), ("m", "mother")):
                if k in r:
                    people[q][field] = r[k]["value"].rsplit("/", 1)[1]
            if "s" in r:
                s = r["s"]["value"].rsplit("/", 1)[1]
                if s not in people[q]["spouses"]:
                    people[q]["spouses"].append(s)
        time.sleep(1)
    with open(out_path, "w") as f:
        json.dump(people, f)
    return out_path


def fetch_people_by_id(qids: list[str], cache: str) -> str:
    """Birth and death dates for named people (rulers missing from the main set)."""
    out_path = os.path.join(cache, "wikidata_people_extra.json")
    have = json.load(open(out_path)) if os.path.exists(out_path) else {}
    todo = [q for q in qids if q not in have]
    for i in range(0, len(todo), 100):
        vals = " ".join("wd:" + q for q in todo[i:i + 100])
        rows = sparql(f"""SELECT ?p ?pLabel ?b ?bp ?d ?dp ?f ?m WHERE {{ VALUES ?p {{ {vals} }}
          OPTIONAL {{ ?p p:P569/psv:P569 [ wikibase:timeValue ?b ; wikibase:timePrecision ?bp ] }}
          OPTIONAL {{ ?p p:P570/psv:P570 [ wikibase:timeValue ?d ; wikibase:timePrecision ?dp ] }}
          OPTIONAL {{ ?p wdt:P22 ?f }} OPTIONAL {{ ?p wdt:P25 ?m }}
          SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en" }} }}""")
        for r in rows:
            q = r["p"]["value"].rsplit("/", 1)[1]
            e = have.setdefault(q, {"name": r.get("pLabel", {}).get("value", q), "birth": None, "death": None,
                                    "bp": 0, "dp": 0, "father": None, "mother": None, "spouses": [], "refs": []})
            for k, pk, field in (("b", "bp", "birth"), ("d", "dp", "death")):
                m = re.match(r"^(-?\d+)-(\d\d)-(\d\d)", r[k]["value"]) if k in r else None
                if m and int(r[pk]["value"]) >= e[pk]:
                    e[field], e[pk] = [int(m.group(1)), int(m.group(2)), int(m.group(3))], int(r[pk]["value"])
            for k, field in (("f", "father"), ("m", "mother")):
                if k in r:
                    e[field] = r[k]["value"].rsplit("/", 1)[1]
    if todo:
        with open(out_path, "w") as f:
            json.dump(have, f)
    return out_path
