"""World Events Atlas: catalogue consistency and replay through the History Engine."""

import sys
from pathlib import Path

import pytest

ATLAS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ATLAS))
sys.path.insert(0, str(ATLAS.parent))

from atlas import catalogue as cat  # noqa: E402
from atlas.bridge import to_overlay  # noqa: E402
from history_engine.anchors import apply_overlay  # noqa: E402
from history_engine.engine import Intervention, run  # noqa: E402

EVENTS = cat.load_events()
BY_ID = {e.id: e for e in EVENTS}


def test_catalogue_is_consistent():
    assert cat.validate(EVENTS, cat.load_hypotheses()) == []


def test_catalogue_size_and_spread():
    assert 200 <= len(EVENTS) <= 400
    families = {e.raw["family"] for e in EVENTS}
    assert families == cat.FAMILIES, cat.FAMILIES - families
    for a, b in cat.VALIDATION_PERIODS:
        assert sum(1 for e in EVENTS if a <= e.start.year <= b) >= 25, (a, b)


def test_no_record_claims_more_than_its_evidence():
    for e in EVENTS:
        assert e.status in ("inferred", "unknown", "corroborated", "verified")
        if e.sources == ["curator"]:
            assert e.status in ("inferred", "unknown"), e.id


def test_validator_catches_problems():
    bad = cat.Event("x", {"id": "x", "name": "X", "family": "battle", "start": "1000", "region": ["mars"],
                         "outcome": "?", "tier": 1, "enwiki": "X", "sides": [["p:a"]], "status": "verified",
                         "causes": ["later:necessary"]}, "t", cat.parse_date("1000"), cat.parse_date("1000"),
                    [("later", "necessary"), ("missing", "maybe")])
    later = cat.Event("later", {"id": "later", "name": "L", "family": "treaty", "start": "1100", "region": ["global"],
                                "outcome": "?", "tier": 1, "enwiki": "L"}, "t", cat.parse_date("1100"),
                      cat.parse_date("1100"), [])
    errs = "\n".join(cat.validate([bad, later]))
    for needle in ("unknown region", "battle needs two sides", "needs a cited source",
                   "starts after it", "unknown cause", "unknown link type"):
        assert needle in errs, needle


def test_no_year_zero():
    with pytest.raises(ValueError):
        cat.parse_date("0")
    assert cat.parse_date("-331-10-01").year == -331


def _engine():
    anchors = apply_overlay([], to_overlay(EVENTS, {}))
    return anchors, {"polities": {}}


def test_untouched_replay_releases_nothing():
    anchors, world = _engine()
    res = run(anchors, world)
    assert res.released == {}
    assert len(res.fired) == len(EVENTS)


@pytest.mark.parametrize("target", ["hastings", "genghis_unification", "death_of_alexander",
                                    "french_revolution", "columbus_voyage"])
def test_blocking_an_event_releases_exactly_its_hard_dependants(target):
    anchors, world = _engine()
    res = run(anchors, world, [Intervention("iv", BY_ID[target].start.year, "block", f"atlas:{target}")])
    released = {a[len("atlas:"):] for a in res.released}
    expected = set(cat.downstream(EVENTS, target, hard_only=True)) | {target}
    assert released == expected
    for a in res.released:
        assert res.trace(a)[-1] == "iv:iv"
    # nothing before the change differs
    assert all(BY_ID[a[6:]].start.year >= BY_ID[target].start.year for a in res.released)


def test_hypotheses_are_never_history():
    hyp_ids = {h["id"] for h in cat.load_hypotheses()}
    assert not hyp_ids & set(BY_ID)
    assert all(h["status"] == "generated" for h in cat.load_hypotheses())


def test_wikidata_links_cover_the_catalogue():
    links = cat.load_wikidata_links()
    if not links:
        pytest.skip("wikidata_links.json not generated")
    assert sum(1 for e in EVENTS if links.get(e.id, {}).get("qid")) >= 0.9 * len(EVENTS)


def test_linked_people_were_alive_at_their_events():
    from atlas.bridge import load_entities
    ents = load_entities()
    if not ents:
        pytest.skip("entities.json not generated")
    linked = sum(1 for v in ents.values() if v.get("qid"))
    assert linked >= 0.9 * len(ents)
    for e in EVENTS:
        for p in e.participants:
            en = ents.get(p, {})
            if en.get("born") is not None:
                assert en["born"] <= e.end.year, (p, e.id)
            if en.get("died") is not None:
                assert e.start.year <= en["died"] + 1, (p, e.id)


def test_killing_a_person_releases_only_their_later_events():
    from atlas.bridge import load_entities
    ents = load_entities()
    if not ents.get("c:napoleon", {}).get("qid"):
        pytest.skip("entities.json not generated")
    qid = ents["c:napoleon"]["qid"]
    anchors = apply_overlay([], to_overlay(EVENTS, {}, ents))
    res = run(anchors, {"polities": {}}, [Intervention("k", 1800, "kill_person", qid)])
    released = {a[6:] for a in res.released}
    assert "napoleonic_wars" in released and "waterloo" in released
    assert "levee_en_masse" not in released          # started before 1800
    for a in res.released:
        assert BY_ID[a[6:]].start.year >= 1800
        assert res.trace(a)[-1] == "iv:k"


# --- Wikidata candidates (unreviewed layer) ---------------------------------

from atlas import candidates as cand  # noqa: E402


@pytest.fixture(scope="module")
def cands():
    return cand.load()


def test_candidates_are_unreviewed_and_separate(cands):
    assert len(cands) > 10_000
    curated = {v["qid"] for v in cat.load_wikidata_links().values() if v.get("qid")}
    assert all(c["status"] == "unknown" and c["source"] == "wikidata" for c in cands)
    assert not curated & {c["qid"] for c in cands}, "a curated event is duplicated as a candidate"
    ov = cand.to_overlay(cands)
    assert all(a["evidence"]["candidate"] and a["evidence"]["status"] == "unknown" for a in ov["anchors"])
    assert all(r["basis"] == "documented" for a in ov["anchors"] for r in a["requires"])


def test_candidates_replay_untouched_and_follow_their_war(cands):
    anchors = apply_overlay(apply_overlay([], to_overlay()), cand.to_overlay(cands))
    world = {"polities": {}}
    assert not run(anchors, world).released
    parts = {f"wd:{c['qid']}" for c in cands
             if "thirty_years_war" in c["atlas_parent"] and not c["parent_date_conflict"]}
    res = run(anchors, world, [Intervention("x", 1618, "block", "atlas:thirty_years_war")])
    assert parts and parts <= set(res.released)


def test_region_boxes():
    assert cand.region_of(35.8, 55.5) == "europe_east"      # Borodino
    assert cand.region_of(14.5, 35.9) == "mediterranean"    # Malta
    assert cand.region_of(44.0, 32.6) == "middle_east"      # Karbala
    assert cand.region_of(-0.1, 51.5) == "british_isles"
    assert cand.region_of(116.4, 39.9) == "china"
    assert cand.region_of(-77.0, -12.0) == "americas_andes"
