from history_engine.world import (PERIODS, REGIONS, coverage, main_point, markdown, region_of,
                                  summary_by)


def test_regions_of_known_places():
    cases = {(-1.5, 53): "british_isles", (2.5, 48.5): "europe_west", (10, 50): "europe_central",
             (12.5, 42): "mediterranean", (17, 60): "europe_north", (37, 55): "europe_east",
             (21, 41): "balkans_anatolia", (32, 39): "balkans_anatolia", (44, 33): "middle_east",
             (53, 32): "iran", (65, 45): "central_asia_steppe", (78, 22): "south_asia",
             (113, 30): "china", (127, 37): "japan_korea", (136, 35): "japan_korea",
             (104, 13): "southeast_asia", (31, 27): "africa_north", (-6, 34): "africa_north",
             (-6, 14): "africa_west", (38.5, 9): "africa_east", (39, 14.5): "africa_east",
             (30, -20): "africa_central_south", (-90, 40): "americas_north", (-99, 19): "americas_meso",
             (-72, -13): "americas_andes", (-50, -15): "americas_south", (175, -40): "oceania",
             (-157, 20): "oceania", (126, 45): "china", (100, 47): "central_asia_steppe"}
    for (x, y), want in cases.items():
        assert region_of(x, y) == want, (x, y, region_of(x, y), want)
    assert set(region_of(x, y) for (x, y) in cases) <= set(REGIONS)


def test_main_point_uses_largest_polygon():
    small = [[[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]]
    big = [[[100, 10], [110, 10], [110, 20], [100, 20], [100, 10]]]
    x, y = main_point({"type": "MultiPolygon", "coordinates": [small, big]})
    assert abs(x - 105) < 0.01 and abs(y - 15) < 0.01


def _world():
    return {"polities": {
        "a": {"name": "A", "qid": "Q1", "region": "china",
              "spans": [[{"from": 1000, "to": 1099}]],
              "reigns": [{"person": "Q9", "from": 1000, "to": 1049}]},
        "b": {"name": "B", "qid": "Q2", "region": "africa_west",
              "spans": [[{"from": 1250, "to": 1349}]], "reigns": []}}}


def test_coverage_counts_ruled_proposed_and_missing():
    cov = coverage(_world(), {"Q2": 3}, {"a": set(range(1040, 1061)), "b": {1300}},
                   [("africa_west", 1324), ("oceania", -50)])
    cell = {(c["region"], tuple(c["period"])): c for c in cov["cells"]}
    c = cell[("china", (1000, 1299))]
    assert c["polity_years"] == 100 and c["ruler_years"] == 50
    assert c["proposal_years"] == 11            # only years the record leaves empty
    w1, w2 = cell[("africa_west", (1000, 1299))], cell[("africa_west", (1300, 1599))]
    assert w1["polity_years"] + w2["polity_years"] == 100
    assert w2["polities_with_no_dated_ruler"] == 1 and w2["of_which_undated_rulers_known"] == 1
    assert w2["proposal_years"] == 1 and w2["atlas_events"] == 1
    assert cell[("oceania", (-500, 199))]["atlas_events"] == 1
    assert len(cov["cells"]) == len(REGIONS) * len(PERIODS)
    groups = summary_by(cov, "group")
    assert groups["East Asia"]["ruler_years"] == 50 and groups["Africa"]["polity_years"] == 100
    assert "| china |" in markdown(cov)


def test_game_titles_map_by_shared_rulers_and_fill_only_gaps(tmp_path):
    from history_engine.world import game_proposals
    g = tmp_path
    for d in ("common/landed_titles", "history/titles", "history/characters"):
        (g / d).mkdir(parents=True)
    (g / "common/landed_titles/t.txt").write_text("e_test = { k_alpha = { d_one = { } } }\n")
    (g / "history/titles/t.txt").write_text(
        "k_alpha = { 1000.1.1 = { holder = 1 } 1030.6.1 = { holder = 2 } 1060.6.1 = { holder = 3 } }\n")
    (g / "history/characters/c.txt").write_text(
        '1 = { name = "Ahmad" 970.1.1 = { birth = yes } 1030.6.1 = { death = yes } }\n'
        '2 = { name = "Yusuf" father = 1 1000.1.1 = { birth = yes } 1060.6.1 = { death = yes } }\n'
        '3 = { name = "Ali" father = 2 1030.1.1 = { birth = yes } 1090.1.1 = { death = yes } }\n')
    people = {"Q1": {"name": "Ahmad ibn X", "birth": [970, 1, 1], "death": [1030, 6, 1], "bp": 9, "dp": 11,
                     "father": None, "mother": None},
              "Q2": {"name": "Yusuf", "birth": [1000, 1, 1], "death": [1060, 6, 1], "bp": 9, "dp": 11,
                     "father": "Q1", "mother": None}}
    world = {"polities": {"alpha": {"name": "Alpha Sultanate", "qid": "Q100", "region": "middle_east",
                                    "spans": [[{"from": 1000, "to": 1099}]],
                                    "reigns": [{"person": "Q1", "from": 1000, "to": 1029},
                                               {"person": "Q2", "from": 1030, "to": 1059}]}}}
    proposals, rep, links = game_proposals(world, str(g), people)
    assert [(t, p, b) for t, p, b, *_ in links] == [("k_alpha", "alpha", "same ruler")]
    years = proposals["alpha"]
    assert min(years) == 1060 and max(years) == 1090      # only after the record stops
    assert all(h == "3" and not known for h, known, _ in years.values())
    assert rep["holders_matched_to_a_wikidata_ruler"] == 2
    assert rep["parents_of_matched_holders"]["father"]["agree"] == 1
    assert rep["ruler_agreement_by_region"]["middle_east"]["agree"] == 60


def test_rulers_outside_the_mapped_years_are_counted_not_attached(tmp_path):
    import json
    from history_engine.world import rulers_outside_map
    p = tmp_path / "r.json"
    p.write_text(json.dumps({"Q1": [["Q9", "x", 990, 1010, ], ["Q8", "y", None, 1000]]}))
    out = rulers_outside_map(_world(), str(p))
    assert out[("china", (600, 999))] == 10 and out[("china", (1000, 1299))] == 0


def test_readiness_keeps_dimensions_and_game_apart():
    from history_engine.world import coverage, readiness
    w = _world()
    w["polities"]["a"]["reigns"].append({"person": "Q10", "from": 1050, "to": 1099})
    w["relations"] = []
    cov = coverage(w, None, {"b": set(range(1250, 1300))})
    people = {"Q10": {"father": "Q9", "mother": None}, "Q9": {"father": None, "mother": None}}
    rows = {(r["region"], r["period"][0]): r for r in readiness(w, cov, people)}
    a, b = rows[("china", 1000)], rows[("africa_west", 1000)]
    assert a["rulers_strict_pct"] == 100 and a["game_proposal_pct"] == 0
    assert a["ruler_changes"] == 1 and a["successor_kin_pct"] == 100
    assert b["rulers_strict_pct"] == 0 and b["game_proposal_pct"] == 100   # never counted as rulers
    assert b["level"]["rulers"] == "none" and b["level"]["routes"] == "none"
    assert "economy" in a["catalogued_not_loaded"]


def test_readiness_compare_reports_dimension_changes_and_ignores_game():
    from history_engine.world import compare
    before = {"x|1000": {"routes": ["none", 0], "rulers": ["thin", 10], "game_proposal_pct": 5}}
    after = {"x|1000": {"routes": ["thin", 12], "rulers": ["thin", 8], "game_proposal_pct": 40}}
    rep = compare(before, after)
    assert rep["improved"] == {"routes": 1} and rep["worsened"] == {"rulers": 1}
    assert rep["game_proposal_cells_changed"] == 1      # reported, never an improvement


def test_evidence_loaded_counts_only_its_own_period(tmp_path):
    import json as _json
    from history_engine.world import evidence_loaded
    d = tmp_path / "gough"
    d.mkdir()
    (d / "report.json").write_text(_json.dumps({"adapter": "gough", "dimensions": ["routes"], "regions": ["england", "wales"],
                                                "period": [1350, 1370], "roots": {"gough_map": "contemporary_document"},
                                                "independent_evidence": True, "statements": 5}))
    ev = evidence_loaded(str(tmp_path))
    assert list(ev) == [("british_isles", (1300, 1599))]
    assert evidence_loaded(None) == {} and evidence_loaded(str(tmp_path / "missing")) == {}
