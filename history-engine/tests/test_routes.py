import json

from history_engine.routes import SPEEDS, Graph


def g():
    return Graph.load()


def test_seed_graph_is_connected_and_labelled():
    gr = g()
    st = gr.stats()
    assert st["nodes"] >= 60 and st["edges"] >= 90
    assert set(st["by_status"]) == {"inferred"}            # nothing curated claims more
    assert all(n["source"] == "wikidata" for n in gr.nodes.values())
    assert len(gr.reach("london", "messenger", 1066, 9, days=1000)) == len(gr.nodes)


def test_travel_has_range_path_and_causes():
    r = g().travel("london", "york", "army", 1066, 9, size=5000)
    assert r["days_low"] < r["days"] < r["days_high"]
    assert r["modes"] == ["road"] and r["path"][0].startswith("road:")
    assert any("Ermine Street" in c for c in r["causes"])
    assert r["status"] == "inferred"


def test_ids_are_stable_and_coordinates_work():
    a, b = g(), g()
    assert list(a.edges) == list(b.edges)
    r = a.travel((-0.12, 51.5), (-1.08, 53.96), "messenger", 1066, 9)
    assert r["from"] == "london" and r["to"] == "york"


def test_closed_edge_reroutes_or_blocks():
    gr = g()
    base = gr.travel("saint_valery", "pevensey", "ship", 1066, 9)
    assert base["path"] == ["sea:pevensey:saint_valery"]
    alt = gr.travel("saint_valery", "pevensey", "ship", 1066, 9, closed={"sea:pevensey:saint_valery"})
    assert alt is None or alt["days"] > base["days"]
    assert gr.travel("london", "rouen", "army", 1066, 9) is None   # an army without ships cannot cross


def test_winter_and_army_size_are_slower():
    gr = g()
    s = gr.travel("london", "york", "army", 1066, 9, size=1000)["days"]
    assert gr.travel("london", "york", "army", 1066, 1, size=1000)["days"] > s
    assert gr.travel("london", "york", "army", 1066, 9, size=10000)["days"] > s


def test_every_traveller_can_move_somewhere():
    gr = g()
    for t in SPEEDS:
        assert len(gr.reach("london" if t != "ship" else "sandwich", t, 1066, 6, days=30)) > 1, t


def test_realm_and_landing_points_by_year():
    gr = g()
    assert gr.realm("york", 1066) == ["kingdom_of_england"]
    assert "norman_england" in gr.realm("london", 1080)
    lands = gr.landings("kingdom_of_england", 1066)
    assert {"pevensey", "riccall", "dover"} <= set(lands) and "york" not in lands


def test_add_gough_snaps_and_adds(tmp_path):
    g = Graph.load()
    lon, lat = g.nodes["london"]["lon"], g.nodes["london"]["lat"]
    p = tmp_path / "tg.json"
    p.write_text(json.dumps({"nodes": {"gough:station:1": {"lon": lon + 0.01, "lat": lat, "name": "London"},
                                       "gough:station:2": {"lon": lon + 0.5, "lat": lat + 0.3, "name": "Somewhere"}},
                             "edges": [{"from": "gough:station:1", "to": "gough:station:2", "mode": "road", "km": 50.0,
                                        "main_period": "roman", "record": "gough:red_lines/1", "status": "verified",
                                        "year": 1360},
                                       {"from": "gough:station:1", "to": "gough:station:2", "mode": "road", "km": 40.0,
                                        "from_year": 1360, "record": "gough:red_lines/2", "year": 1360}]}))
    r = g.add_gough(str(p))
    assert r == {"stations": 2, "snapped": 1, "added_places": 1, "roads": 2}
    e = g.edges["road:gough:station:2:london"]
    assert e.source == "gough" and e.status == "inferred" and e.confidence == "medium" and e.km == 50.0
    assert g.realm("gough:station:2", 1066) == g.realm("london", 1066)
    assert g.travel("london", "gough:station:2", "messenger", 1066, 6)["path"] == [e.id]        # 1360 road closed
    late = g.edges["road:gough:station:2:london:2"]
    assert late.valid_from == 1360 and late.confidence == "low"
    assert g.travel("london", "gough:station:2", "messenger", 1400, 6)["path"] == [late.id]


def test_engine_travel_pairs_with_graph():
    """The engine's Travel adapter over this graph: Normandy lands in England by
    sea, and a 1360 Gough road is reported as later evidence."""
    from history_engine.travel import Travel
    g = Graph.load()
    world = {"polities": {}}
    inv = Travel(g, world).invasion("duchy_of_normandy", "kingdom_of_england", year=1066, month=9)
    assert inv and inv["landing"] in g.landings("kingdom_of_england", 1066)
    assert inv["days"] > 0
    j = g.travel("london", "york", "messenger", 1066, 9)
    assert "evidence_year" in j


def test_geography_covers_seed_nodes():
    import os
    from history_engine import geography
    if not os.path.exists(geography.DATA):
        return
    geo = geography.Geography.load()
    g = Graph.load()
    places = getattr(geo, "places", None) or getattr(geo, "data", {})
    missing = [n for n in g.nodes if n not in places]
    assert len(missing) <= len(g.nodes) // 4, missing


def test_add_rivers_links_and_upstream(tmp_path):
    g = Graph.load()
    lon, lat = g.nodes["london"]["lon"], g.nodes["london"]["lat"]
    p = tmp_path / "rg.json"
    # three points up a river from near London, inland of the coast
    nodes = {"r:0": {"lon": lon + 0.02, "lat": lat}, "r:1": {"lon": lon - 0.3, "lat": lat + 0.05},
             "r:2": {"lon": lon - 0.6, "lat": lat + 0.1}}
    edges = [{"from": "r:0", "to": "r:1", "mode": "river", "km": 25.0, "class": "direct_evidence", "status": "verified"},
             {"from": "r:1", "to": "r:2", "mode": "river", "km": 25.0, "class": "indirect_evidence", "status": "verified"}]
    p.write_text(json.dumps({"nodes": nodes, "edges": edges}))
    r = g.add_rivers(str(p))
    assert r["river_stretches"] == 2 and r["systems"] == 1 and r["transfers"] >= 1
    down = g.travel("r:2", "r:0", "barge", 1066, 6)["days"]
    up = g.travel("r:0", "r:2", "barge", 1066, 6)["days"]
    assert up > down
    assert g.travel("r:0", "r:2", "barge", 1066, 6)["speed_basis"]["river_reaches"]
    assert g.edges["river:r:1:r:2"].confidence == "low" and g.realm("r:1", 1066) == g.realm("london", 1066)


def test_obstruction_and_vessels(tmp_path):
    g = Graph.load()
    lon, lat = g.nodes["london"]["lon"], g.nodes["london"]["lat"]
    nodes = {"r:0": {"lon": lon - 1.0, "lat": lat + 0.5}, "r:1": {"lon": lon - 1.2, "lat": lat + 0.55}}
    p = tmp_path / "rg.json"
    p.write_text(json.dumps({"nodes": nodes, "edges": [{"from": "r:0", "to": "r:1", "mode": "river", "km": 15.0,
                                                          "waterway": "Testbrook", "class": "direct_evidence"}]}))
    rec = tmp_path / "records.jsonl"
    rec.write_text(json.dumps({"predicate": "head_of_navigation", "object": "inland:waterway:testbrook",
                               "location": {"lon": lon - 1.2, "lat": lat + 0.55},
                               "data": {"place": "Testford", "obstructions": "Weir from 1216."}}))
    r = g.add_rivers(str(p), records=str(rec))
    assert r["obstructed_stretches"] == 1
    before = g.travel("r:0", "r:1", "barge", 1200, 6)
    after = g.travel("r:0", "r:1", "barge", 1250, 6)
    assert after["days"] > before["days"] and after["speed_basis"]["obstructions"][0]["place"] == "Testford"
    assert g.travel("r:0", "r:1", "ship", 1200, 6) is None          # not tidal: no sea-going ships


def test_bench_runs_without_loaded_sources():
    from history_engine.routes import bench
    rep = bench(Graph.load())
    assert rep["journeys"] and all(c["result"] in ("pass", "skipped") for c in rep["checks"])
