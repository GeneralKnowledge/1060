"""Evidence adapter, Domesday and Gough Map adapters, on tiny synthetic files (no real data)."""

import csv
import json
import os

from history_engine.evidence import Adapter, Assertion, load, record_rows, write_outputs
from history_engine.kb import KB, Source
from history_engine.sources.domesday import HOUSEHOLD_CLASSES, LIVESTOCK, RESOURCES, DomesdayAdapter
from history_engine.sources.gough import GoughAdapter

DOM_COLS = (["placeId", "name", "county", "countyName", "hundred", "lat", "lng", "gridRef",
             "openDomesdayPath", "likelyLost", "modernPlaceName", "urban", "households"]
            + HOUSEHOLD_CLASSES + LIVESTOCK + RESOURCES
            + ["ploughTeams", "lordsTeams", "mensTeams", "ploughlands", "mills", "value1066", "valueLater",
               "value1086", "geldUnits", "meadowAcres", "church_entries", "castle_entries",
               "market_entries", "waste_entries", "lords1066", "tenantsInChief", "tenants1086"])


def _write_csv(path, cols, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in cols})


def _dom_cache(tmp):
    d = os.path.join(tmp, "zenodo", "dom1086")
    _write_csv(os.path.join(d, "domesday_places.csv"), DOM_COLS, [
        {"placeId": "1", "name": "Testwic", "county": "SUS", "countyName": "Sussex", "hundred": "Hastings",
         "lat": "50.9", "lng": "0.5", "gridRef": "TQ8109", "openDomesdayPath": "place/TQ8109/testwic",
         "likelyLost": "False", "households": "12", "villagers": "8", "slaves": "4", "ploughlands": "6",
         "ploughTeams": "5", "lordsTeams": "1", "value1066": "240", "valueLater": "120", "value1086": "180",
         "mills": "1", "pigs": "30", "church_entries": "1",
         "lords1066": "Earl Harold; Wulfweard", "tenantsInChief": "Count of Eu", "tenants1086": ""},
        {"placeId": "2", "name": "Lostham", "county": "SUS", "countyName": "Sussex", "hundred": "",
         "lat": "51.0", "lng": "0.6", "likelyLost": "True", "lords1066": "", "tenantsInChief": "",
         "tenants1086": ""},
    ])
    _write_csv(os.path.join(d, "estimates.csv"),
               ["placeId", "name", "county", "hundred", "kind", "dwellings_estimated", "method"],
               [{"placeId": "2", "kind": "no usable figure", "dwellings_estimated": "5", "method": "median"}])
    return tmp


def _gough_cache(tmp):
    d = os.path.join(tmp, "zenodo", "gough", "x", "gough-map", "data")
    _write_csv(os.path.join(d, "stations.csv"),
               ["id", "name", "county", "region", "legibility", "lon", "lat", "conf", "note", "kind"],
               [{"id": "1", "name": "London", "region": "England", "legibility": "1", "lon": "-0.1",
                 "lat": "51.5", "conf": "high", "kind": "way station"},
                {"id": "2", "name": "Canterbury", "region": "England", "legibility": "1", "lon": "1.08",
                 "lat": "51.28", "conf": "med", "kind": "way station"},
                {"id": "3", "name": "A river", "lon": "0", "lat": "51", "kind": "river"}])
    _write_csv(os.path.join(d, "red_lines.csv"),
               ["line", "a", "b", "value", "faded", "straight_km", "road_km", "main_period", "p1", "p2", "p3",
                "p4", "p5", "p6", "p0", "segments", "note"],
               [{"line": "7", "a": "1", "b": "2", "value": "45", "faded": "False", "straight_km": "85",
                 "road_km": "90", "main_period": "1", "p1": "0.9", "p4": "0.1", "segments": "1 2"}])
    roads = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"id": 1, "p": 1, "km": 50.0, "m": "1a", "c": "Watling Street"},
         "geometry": {"type": "LineString", "coordinates": [[-0.1, 51.5], [0.5, 51.4]]}},
        {"type": "Feature", "properties": {"id": 2, "p": 4, "km": 40.0},
         "geometry": {"type": "LineString", "coordinates": [[0.5, 51.4], [1.08, 51.28]]}},
        {"type": "Feature", "properties": {"id": 3, "p": 0, "km": 1.0},
         "geometry": {"type": "LineString", "coordinates": [[0, 0], [0, 1]]}}]}
    with open(os.path.join(d, "roads.geojson"), "w") as f:
        json.dump(roads, f)
    return tmp


def test_domesday_statements_keep_record_wording_and_calendar(tmp_path):
    kb = KB()
    ad = DomesdayAdapter(_dom_cache(str(tmp_path)))
    assert ad.available()
    rep = load(kb, ad)
    by = {}
    for s in kb.statements:
        by.setdefault((s.subject, s.predicate), []).append(s)
    hh = by[("dom:place:1", "households")][0]
    assert hh.data["total"] == 12 and hh.data["by_class"] == {"villagers": 8, "slaves": 4}
    assert hh.data["record"] == "dom:places/1" and hh.data["wording"] == "opendomesday:place/TQ8109/testwic"
    assert hh.calendar == "julian" and hh.status == "verified"
    values = {s.data["when"]: s for s in by[("dom:place:1", "annual_value")]}
    assert values["1066"].data["value"] == 240 and values["1066"].valid_from[0] == 1066
    assert values["later"].resolution == "interval" and values["later"].valid_to[0] == 1086
    assert values["1086"].data["alternatives"] == "dom:place:1:value:1086"
    holders = [s.object for s in by[("dom:place:1", "held_by")]]
    assert holders == ["dom:holder:earl_harold", "dom:holder:wulfweard"]
    # Place identification is a modern inference; a likely-lost place gets low confidence.
    loc = by[("dom:place:1", "located_at")][0]
    assert loc.status == "inferred" and loc.derived_from and loc.confidence == "high"
    assert by[("dom:place:2", "located_at")][0].confidence == "low"
    est = by[("dom:place:2", "dwellings_estimated")][0]
    assert est.status == "inferred" and est.data["evidence_kind"] == "inference"
    # One root however many databases copy it.
    assert rep["roots"] == {"domesday_book": "contemporary_document"}
    assert rep["independent_evidence"] and rep["database_copying"]
    assert "economy_demography" in rep["dimensions"]
    assert kb.entities["dom:shire:SUS"]["name"] == "Sussex"


def test_gough_routes_and_travel_graph(tmp_path):
    kb = KB()
    ad = GoughAdapter(_gough_cache(str(tmp_path)))
    rep = load(kb, ad)
    assert rep["entities"] == 2   # the river row is not a way station
    route = [s for s in kb.statements if s.predicate == "route_to"][0]
    assert route.data["written_miles"] == 45 and route.data["main_period"] == "roman"
    assert route.data["road_period_shares"] == {"roman": 0.9, "other_medieval": 0.1}
    roads = {s.subject: s for s in kb.statements if s.predicate == "road_segment"}
    assert roads["gough:road:1"].status == "inferred" and roads["gough:road:1"].derived_from
    assert roads["gough:road:2"].status == "verified" and roads["gough:road:2"].derived_from is None
    assert roads["gough:road:3"].status == "unknown"
    assert rep["roots"] == {"gough_map": "contemporary_document"}
    out = write_outputs(kb, ad, rep, str(tmp_path / "out"))
    g = json.load(open(out["travel_graph.json"]))
    assert set(g["nodes"]) == {"gough:station:1", "gough:station:2"}
    e = g["edges"][0]
    assert e["km"] == 90 and e["mode"] == "road" and e["root_source"] == ["gough_map"]
    rows = [json.loads(x) for x in open(out["records"])]
    assert len(rows) == rep["statements"] and all(r["licence"] == "CC BY 4.0" for r in rows)


class _Copies(Adapter):
    """Two databases that both copy one chronicle, plus a game: shared root counts once."""
    id = "tst"
    dimensions = ("rulers",)

    def sources(self):
        return [Source("chron", "A chronicle", "PD", True, "historical_record", evidence_class="later_chronicle"),
                Source("db1", "Database 1", "CC0", True, "reference_dataset", evidence_class="database",
                       derives_from=("chron",)),
                Source("db2", "Database 2", "CC0", True, "reference_dataset", evidence_class="database",
                       derives_from=("chron",)),
                Source("game", "A game", "private", False, "game", evidence_class="game", visibility="private")]

    def assertions(self):
        yield Assertion("x", "ruled", "y", "db1", "r1", valid_from=(1100, 0, 0))
        yield Assertion("x", "ruled", "y", "db2", "r9", valid_from=(1100, 0, 0))
        yield Assertion("x", "ruled", "z", "game", "g1", status="generated", evidence_kind="game",
                        alternatives="x:ruler:1100")


def test_shared_root_counts_once_and_private_stays_out(tmp_path):
    kb = KB()
    ad = _Copies("")
    rep = load(kb, ad)
    assert set(rep["roots"]) == {"chron", "game"}
    assert rep["independent_evidence"]
    rows = record_rows(kb, kb.statements[:2])
    assert rows[0]["root_source"] == rows[1]["root_source"] == ["chron"]
    out = write_outputs(kb, ad, rep, str(tmp_path))
    public = [json.loads(x) for x in open(out["records"])]
    assert len(public) == 2 and all(r["source"] != "game" for r in public)


def test_game_only_is_not_independent():
    class GameOnly(_Copies):
        def assertions(self):
            yield Assertion("x", "ruled", "z", "game", "g1", status="generated", evidence_kind="game")
    rep = load(KB(), GameOnly(""))
    assert not rep["independent_evidence"]
