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
