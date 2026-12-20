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


def test_analogue_fills_only_missing_places_and_labels_them(tmp_path):
    from history_engine.sources.analogue import AnalogueAdapter
    kb = KB()
    dom = DomesdayAdapter(_dom_cache(str(tmp_path / "c")))
    # Five more rural donor places around Testwic, so the analogue has enough donors.
    d = os.path.join(str(tmp_path / "c"), "zenodo", "dom1086", "domesday_places.csv")
    rows = list(csv.DictReader(open(d)))
    for i in range(5):
        rows.append({**rows[0], "placeId": str(10 + i), "lat": str(50.9 + i * 0.01), "households": str(10 + i),
                     "openDomesdayPath": ""})
    _write_csv(d, DOM_COLS, rows)
    rep = load(kb, dom)
    out = str(tmp_path / "build")
    write_outputs(kb, dom, rep, out)
    targets = [("far:place", "Far", 0.5, 49.2), ("dom:place:1", "Testwic", 0.5, 50.9)]
    an = AnalogueAdapter("", build=out, targets=targets, kb=kb)
    rep2 = load(kb, an)
    got = [s for s in kb.statements if s.source == "dom_analogue"]
    assert {s.subject for s in got} == {"far:place"}          # a recorded place is not filled
    hh = next(s for s in got if s.predicate == "households")
    assert hh.status == "inferred" and hh.confidence == "low" and hh.derived_from["inputs"]
    assert hh.data["range"][0] <= hh.data["value"] <= hh.data["range"][1]
    assert "not a record" in hh.note and hh.data["basis"].startswith("England 1086")
    assert not rep2["independent_evidence"]


def test_travel_skips_edges_first_evidenced_later():
    from history_engine.travel import Travel
    g = {"nodes": {"a": {"lon": 0, "lat": 51}, "b": {"lon": 1, "lat": 51}},
         "edges": [{"from": "a", "to": "b", "mode": "road", "km": 70, "from_year": 1360}]}
    t = Travel(graph=g)
    assert t.journey("a", "b", year=1360)["basis"] == "routes"
    assert t.journey("a", "b", year=1066)["basis"] != "routes"


POMS_TTL = """@prefix vocab: <https://www.poms.ac.uk/rdf/ontology#> .
@prefix db: <https://www.poms.ac.uk/rdf/entity/> .
db:Person\\/1 a vocab:HistoricalMale ; vocab:hasPersonDisplayName "William I, king of Scots (d.1214)" ;
  vocab:hasFloruitStartYr 1150 ; vocab:hasFloruitEndYr 1214 ; vocab:linkedToPlace db:Place\\/5 .
db:Person\\/2 a vocab:HistoricalFemale ; vocab:hasPersonDisplayName "Ada de Warenne" ;
  vocab:hasFloruitStartYr 0 ; vocab:hasFloruitEndYr 0 .
db:Person\\/3 a vocab:HistoricalInstitution ; vocab:hasPersonDisplayName "Arbroath Abbey" .
db:Place\\/5 vocab:hasName "Perth " ; vocab:hasLevel 1 ; vocab:hasParent db:Place\\/4 ;
  vocab:hasGeoData "POINT(-3.43 56.39)" .
db:Place\\/4 vocab:hasName "PER (Perthshire)" ; vocab:hasLevel 0 .
db:TitleType\\/22 vocab:hasName "king of Scots" .
db:Role\\/5 vocab:hasName "Grantor" .
db:Role\\/7 vocab:hasName "Beneficiary" .
db:TransactionType\\/2 vocab:hasName "Gift" .
db:RelationshipType\\/9 vocab:hasName "Mother" .
db:Source\\/9 a vocab:Charter ; vocab:hasSourceTrad "_RRS_, ii, no. 1" ; vocab:hasLanguage db:Language\\/Latin ;
  vocab:hasFromYear 1165 ; vocab:hasToYear 1178 ; vocab:hasFirmDate "24 December 1165 X 1178" .
db:Factoid\\/10 a vocab:TitleOccupationFactoid ; vocab:hasSource db:Source\\/9 ; vocab:hasTitleType db:TitleType\\/22 .
db:PersonReference\\/100 vocab:hasFactoid db:Factoid\\/10 ; vocab:referencesPerson db:Person\\/1 ;
  vocab:hasRole db:Role\\/75 ; vocab:hasOriginalText "Willelmus rex Scottorum" .
db:Factoid\\/11 a vocab:RelationshipFactoid ; vocab:hasSource db:Source\\/9 ; vocab:hasRelationship db:RelationshipType\\/9 .
db:PersonReference\\/101 vocab:hasFactoid db:Factoid\\/11 ; vocab:referencesPerson db:Person\\/2 ; vocab:hasRole db:Role\\/74 .
db:PersonReference\\/102 vocab:hasFactoid db:Factoid\\/11 ; vocab:referencesPerson db:Person\\/1 ; vocab:hasRole db:Role\\/73 .
db:Factoid\\/12 a vocab:TransactionFactoid ; vocab:hasSource db:Source\\/9 ; vocab:isTransactionType db:TransactionType\\/2 ;
  vocab:hasShortDesc "Gift of land" .
db:PersonReference\\/103 vocab:hasFactoid db:Factoid\\/12 ; vocab:referencesPerson db:Person\\/1 ; vocab:hasRole db:Role\\/5 .
db:PersonReference\\/104 vocab:hasFactoid db:Factoid\\/12 ; vocab:referencesPerson db:Person\\/3 ; vocab:hasRole db:Role\\/7 .
"""


def test_poms_factoids_keep_document_and_mark_mentioned_acts(tmp_path):
    import pytest
    pytest.importorskip("pyoxigraph")
    from history_engine.sources.poms import PomsAdapter
    d = tmp_path / "poms" / "x" / "poms-triples"
    d.mkdir(parents=True)
    (d / "main-data.ttl").write_text(POMS_TTL)
    (d / "geographic-data.ttl").write_text("")
    kb = KB()
    rep = load(kb, PomsAdapter(str(tmp_path)))
    by = {s.predicate: s for s in kb.statements}
    t = by["held_title"]
    assert t.subject == "poms:person:1" and t.object == "poms:titletype:22"
    assert t.valid_from[0] == 1165 and t.valid_to[0] == 1178 and t.resolution == "interval"
    assert t.data["document"]["ref"] == "_RRS_, ii, no. 1" and t.data["wording"] == "Willelmus rex Scottorum"
    assert t.data["record"] == "poms:Factoid/10" and t.calendar == "julian"
    r = by["related_to"]
    assert (r.subject, r.object, r.data["relationship"]) == ("poms:person:2", "poms:person:1", "Mother")
    tr = by["transaction"]
    # Not flagged as the document's own act: it had happened by the document's date.
    assert tr.valid_from is None and tr.valid_to[0] == 1178 and tr.data["made_by_document"] is False
    roles = {p["role"] for p in tr.data["participants"]}
    assert roles == {"Grantor", "Beneficiary"}
    assert by["located_at"].status == "inferred" and by["located_at"].location["lat"] == 56.39
    assert by["floruit"].status == "inferred"
    assert kb.entities["poms:person:3"]["type"] == "institution"
    assert rep["roots"] == {"scottish_documents": "contemporary_document"}


MARKET_HTML = """<html><table>
  <tr><td colspan=3><a name="Burw"></a><B>BURWASH</B> 5677 1247. 1334 Subsidy &pound;35.05.</td></tr>
  <tr><td width="5%"></td><td width="5%" valign=top><b>M</B></TD>
    <TD WIDTH="90%"> (Letter Close) Fri; <i>mercatum</i>, gr 29 Apr 1252, by K Hen III (<I>CR</I>, p. 82).</td></tr>
  <tr><td width="5%"></td><td width="5%" valign=top><B>F</B></TD>
    <TD WIDTH="90%"> (Prescriptive: borough) recorded 1279 (<i>QW</i>, p. 759).</td></tr>
</table></html>"""


def test_markets_grants_and_prescriptive_rights(tmp_path):
    import pytest
    pytest.importorskip("pyproj")
    from history_engine.sources import markets
    d = tmp_path / "markets"
    d.mkdir()
    for c in markets.COUNTIES:
        (d / f"{c}.html").write_text(MARKET_HTML if c == "sussex" else "<html></html>", encoding="latin-1")
    kb = KB()
    ad = markets.MarketsAdapter(str(tmp_path))
    rep = load(kb, ad)
    by = {s.predicate: s for s in kb.statements}
    m, f, loc = by["market"], by["fair"], by["located_at"]
    assert m.valid_from == (1252, 4, 29) and m.status == "verified" and m.data["days"] == ["Fri"]
    assert f.valid_from == (1279, 0, 0) and f.status == "inferred" and f.derived_from
    assert abs(loc.location["lat"] - 50.997) < 0.01 and abs(loc.location["lon"] - 0.388) < 0.01
    assert rep["roots"] == {"royal_rolls": "contemporary_document"}
    # Private source: nothing in public outputs, everything when private outputs are asked for.
    pub = write_outputs(kb, ad, rep, str(tmp_path / "pub"))
    assert open(pub["records"]).read() == ""
    priv = write_outputs(kb, ad, rep, str(tmp_path / "priv"), public_only=False)
    assert len(open(priv["records"]).read().splitlines()) == 3


def test_inland_rivers_heads_and_place_names(tmp_path):
    import pytest
    shapefile = pytest.importorskip("shapefile")
    pytest.importorskip("pyproj")
    from history_engine.sources.inland import InlandAdapter
    d = tmp_path / "inlandnav"
    d.mkdir()
    for layer, cls in (("direct_evidence", "known_bulk"), ("indirect_evidence", "indirect_evidence")):
        w = shapefile.Writer(str(d / layer), shapeType=shapefile.POLYLINE)
        for f in ("Name", "Course", "Head_N", "Notes", "Class"):
            w.field(f, "C", 80)
        w.field("Length", "N", 10)
        w.line([[(530000, 180000), (540000, 180000)]])
        w.record("Thames", "OS", "Oxford", "", cls, 10000)
        w.close()
    w = shapefile.Writer(str(d / "heads_of_navigation"), shapeType=shapefile.POINT)
    for f in ("Waterway", "Head_Navi", "Class", "Last_Date", "Notes", "Obstruct", "References", "Grid_Ref"):
        w.field(f, "C", 80)
    w.field("Easting", "N", 10)
    w.field("Northing", "N", 10)
    w.point(450000, 206000)
    w.record("Thames", "Oxford", "DE, KB", "post-1348", "", "weirs", "CPR", "SP5006", 450000, 206000)
    w.close()
    w = shapefile.Writer(str(d / "pn_river_traffic"), shapeType=shapefile.POINT)
    for f in ("County", "Headform", "Generic", "Element_1", "Diagnostic", "Transl", "Mltpl_Etym", "Century",
              "Chrtr_Date", "Notes", "References", "Grid_Ref"):
        w.field(f, "C", 80)
    for f in ("LCR", "Easting", "Northing"):
        w.field(f, "N", 10)
    w.point(517039, 258864)
    w.record("Bedfordshire", "Eaton Socon", "ea-tun", "", "ea-tun", "River settlement", "N", "11th", "", "", "",
             "TL1703958864", 5, 517039, 258864)
    w.close()
    kb = KB()
    ad = InlandAdapter(str(tmp_path), build=str(tmp_path / "nobuild"))
    rep = load(kb, ad)
    segs = [s for s in kb.statements if s.predicate == "navigable_segment"]
    assert {s.status for s in segs} == {"verified", "inferred"}
    head = next(s for s in kb.statements if s.predicate == "head_of_navigation")
    assert head.status == "verified" and head.data["obstructions"] == "weirs"
    assert head.data["last_use_year"] is None    # "post-1348" is not a year
    pn = next(s for s in kb.statements if s.predicate == "river_traffic_place_name")
    assert pn.status == "inferred" and pn.valid_from == (1000, 0, 0) and pn.confidence == "medium"
    out = ad.exports(kb)
    g = out["river_graph.json"]
    assert len(g["edges"]) == 2 and g["edges"][0]["mode"] == "river" and g["edges"][0]["km"] == 10
    assert rep["roots"] == {"inland_witnesses": "contemporary_document"}
