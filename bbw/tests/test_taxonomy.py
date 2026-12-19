"""Category and geography checks on the Reader's classification."""


def test_registry_has_twelve_subjects_and_four_nations(env):
    from bbw import taxonomy
    assert len(taxonomy.categories()) == 12
    assert {a["id"] for a in taxonomy.areas() if a["kind"] == "nation"} == {"england", "scotland", "wales", "northern-ireland"}


def test_classify_drops_what_is_not_in_registry_or_article(env):
    from bbw import taxonomy
    text = "Rents in Glenmorran rose 12% as the council planned new homes."
    cls, problems = taxonomy.classify({"primary_category": "housing", "secondary_categories": ["economy", "housing", "weather"],
                                       "subtopics": ["housing/rents", "sport/football"], "areas": ["scotland", "atlantis"],
                                       "places": ["Glenmorran", "Edinburgh"]}, text)
    assert cls["primary_category"] == "housing" and cls["secondary_categories"] == ["economy"]
    assert cls["subtopics"] == ["housing/rents"]
    assert cls["areas"] == ["scotland"] and cls["nations"] == ["scotland"]
    assert cls["places"] == ["Glenmorran"]
    assert any("Edinburgh" in p for p in problems) and any("atlantis" in p for p in problems)


def test_unknown_primary_falls_back_to_keywords_and_is_logged(env):
    from bbw import taxonomy
    cls, problems = taxonomy.classify({"primary_category": "weather"}, "Hospital waiting list for NHS patients grows")
    assert cls["primary_category"] == "health" and cls["areas"] == ["uk"]
    assert problems


def test_region_maps_to_nation_and_feed_area_is_kept(env):
    from bbw import taxonomy
    cls, _ = taxonomy.classify({"primary_category": "transport", "areas": ["england/london"]}, "Tube strike", ["england"])
    assert cls["areas"] == ["england", "england/london"] and cls["nations"] == ["england"]


def test_demo_story_is_filed_by_the_reader(env, monkeypatch):
    from conftest import run_story
    from stories import S4, A4
    out, st, conn, sid, E, script = run_story(S4, A4, monkeypatch)
    row = conn.execute("SELECT primary_category, categories, areas, classified_by FROM stories WHERE id=?", (sid,)).fetchone()
    assert row["primary_category"] == "housing" and row["classified_by"] == "reader"
    assert "scotland" in row["areas"]
