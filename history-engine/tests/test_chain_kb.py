"""Overlays, person conditions, anchor tiers, the knowledge base and the CK3 reader."""

import json
import pathlib

import pytest

from history_engine import ck3, pdx
from history_engine.anchors import Pressure, apply_overlay, build_anchors
from history_engine.engine import Intervention, compare, run
from history_engine.kb import KB, Source
from test_engine import world

ROOT = pathlib.Path(__file__).resolve().parents[1]


def link(anchor, kind="necessary", basis="documented"):
    return {"anchor": anchor, "type": kind, "basis": basis, "note": ""}


def overlay():
    return {"id": "t", "people": {"Q3": "Cat", "QX": "Xan"}, "anchors": [
        {"id": "death:Q3", "year": 1059, "kind": "death", "subject": "Q3", "text": "Cat dies."},
        {"id": "claim:QX", "year": 1059, "kind": "claim", "subject": "QX", "persons": ["QX"], "alive": ["cora"],
         "text": "Xan claims Alba.", "requires": [link("death:Q3", "triggering")]},
        {"id": "war:x", "year": 1059, "kind": "war_start", "subject": "war:x", "alive": ["cora", "alba"],
         "text": "Cora invades Alba.", "requires": [link("claim:QX")]},
        {"id": "fair", "year": 1061, "kind": "event", "subject": "cora", "text": "A fair is held.",
         "requires": [link("war:x", "contributing", "inferred")]}],
        "extend": [{"anchor": "alba:reign:Q3:1020:end", "requires": [link("death:Q3")]},
                   {"anchor": "alba:end:1060", "requires": [link("war:x", "necessary", "inferred")]}]}


def test_tiers_and_evidence_on_base_anchors():
    anchors, stats = build_anchors(world())
    by = {a.id: a for a in anchors}
    assert by["alba:border:1030"].tier == "hard"
    assert by["brega:start:1060"].tier == "conditional"          # depends on Alba ending
    assert by["alba:reign:Q3:1020:start"].persons == ("Q3",)
    assert by["alba:border:1030"].evidence["status"] == "verified"
    assert stats["hard"] + stats["conditional"] == len(anchors)


def test_overlay_replays_untouched_and_cascades_across_polities():
    w = world()
    w["people"] = overlay()["people"]
    anchors = apply_overlay(build_anchors(w)[0], overlay())
    base = run(anchors, w)
    assert base.released == {}
    alt = run(anchors, w, [Intervention("1", 1040, "kill_person", "Q3")])
    d = compare(base, alt)
    assert d["untraced_releases"] == []
    # death -> claim -> war -> Alba's end -> Brega never appears
    assert alt.trace("brega:start:1060") == ["brega:start:1060", "alba:end:1060", "war:x", "claim:QX",
                                              "death:Q3", "iv:1"]
    assert {"alba", "brega", "cora"} <= set(d["polities_touched"])
    # a contributing link weakens, it does not release
    assert "fair" in alt.fired and alt.weakened["fair"] == ["war:x"]


def test_killing_a_claimant_leaves_the_rest_of_the_record():
    w = world()
    anchors = apply_overlay(build_anchors(w)[0], overlay())
    alt = run(anchors, w, [Intervention("1", 1040, "kill_person", "QX")])
    assert "death:Q3" in alt.fired and "claim:QX" in alt.released
    assert alt.released["claim:QX"] == ("person_dead", "iv:1")


def test_pressures_are_carried_and_never_released():
    w = world()
    w["pressures"] = [Pressure("p1", "alba", "fragmentation", 0.6, 1000, 1099, {"status": "inferred"})]
    anchors, _ = build_anchors(w)
    alt = run(anchors, w, [Intervention("1", 1030, "end_polity", "alba")])
    assert alt.pressures == w["pressures"]


def test_kb_keeps_game_records_apart():
    kb = KB()
    kb.add_source(Source("wikidata", "Wikidata", "CC0", True, "reference_dataset"))
    kb.add_source(Source("ck3", "game", "all rights reserved", False, "game_files", visibility="private"))
    kb.add_source(Source("derived", "ours", "ours", True, "derived"))
    kb.add_entity("wd:Q1", "character", "Ann")
    kb.add_entity("ck3:char:7", "character", "Anne")
    a = kb.say("wd:Q1", "ruler_of", "clio:alba", "wikidata", "verified", valid_from=(1000, 0, 0))
    b = kb.say("ck3:char:7", "holder_of", "ck3:k_alba", "ck3", "unknown", valid_from=(1001, 1, 1))
    with pytest.raises(ValueError):
        kb.say("ck3:char:7", "holder_of", "ck3:k_alba", "ck3", "verified")
    kb.link("ck3:char:7", "wd:Q1", "derived", "high", "name and dates")
    assert kb.canon("ck3:char:7") == "wd:Q1"
    assert not b.independent and a.independent
    assert not kb.corroborating([a, b])          # a game record never corroborates
    assert len(list(kb.find(subject="wd:Q1"))) == 3     # both versions and the link are kept


def test_public_export_leaves_out_private_sources(tmp_path):
    kb = KB()
    kb.add_source(Source("wikidata", "Wikidata", "CC0", True, "reference_dataset"))
    kb.add_source(Source("ck3", "game", "all rights reserved", False, "game_files", visibility="private"))
    kb.add_source(Source("derived", "ours", "ours", True, "derived"))
    kb.add_entity("wd:Q1", "character", "Ann")
    kb.add_entity("ck3:char:7", "character", "Anne")
    kb.say("wd:Q1", "ruler_of", "clio:alba", "wikidata", "verified")
    kb.say("ck3:char:7", "holder_of", "ck3:k_alba", "ck3", "unknown")
    kb.link("ck3:char:7", "wd:Q1", "derived", "high", "x")
    out = tmp_path / "k.jsonl"
    kb.save(str(out), public_only=True)
    text = out.read_text()
    assert "ck3" not in text and "wd:Q1" in text


GAME = """
k_alba = { 1000.1.1 = { holder = 7 } 1020.5.2 = { holder = 8 liege = e_north succession_laws = { elective } } }
"""
PEOPLE = """
7 = { name = "Ann" dynasty = 3 900.1.1 = { birth = yes } 1020.5.2 = { death = { death_reason = death_battle killer = 8 } } }
8 = { name = Bea # a comment
  father = 7  990.3.4 = { birth = yes add_spouse = 9 effect = { add_pressed_claim = title:k_alba } } 1050.1.1 = { death = yes } }
"""
TITLES = "e_north = { k_alba = { d_x = { c_y = { b_z = { } } } } }"


def test_ck3_reader_on_made_up_files(tmp_path):
    for sub, name, text in (("history/titles", "a.txt", GAME), ("history/characters", "a.txt", PEOPLE),
                            ("common/landed_titles", "a.txt", TITLES)):
        d = tmp_path / sub
        d.mkdir(parents=True)
        (d / name).write_text(text)
    g = str(tmp_path)
    tree = ck3.title_tree(g, ("k_alba",))
    assert tree == {"k_alba": None, "d_x": "k_alba", "c_y": "d_x"}
    hist = ck3.title_history(g, set(tree))
    assert ck3.holder_spans(hist["k_alba"], 1100) == [((1000, 1, 1), (1020, 5, 2), "7"), ((1020, 5, 2), (1100, 12, 31), "8")]
    assert ck3.liege_at("k_alba", 1030, hist, tree) == "e_north" and ck3.liege_at("c_y", 1030, hist, tree) == "d_x"
    ch = ck3.characters(g)
    assert ch["7"]["killer"] == "8" and ch["7"]["death"] == (1020, 5, 2)
    assert ch["8"]["father"] == "7" and ch["8"]["spouses"] == [((990, 3, 4), "9")]
    assert ch["8"]["claims"] == [((990, 3, 4), "k_alba", True)]
    assert pdx.parse("a = { b >= 3 c }")[0] == ("a", "=", [("b", ">=", "3"), (None, None, "c")])


@pytest.mark.skipif(not (ROOT / "build" / "world.json").exists(), reason="no build/world.json")
def test_real_world_matches_frozen_baseline_and_1066_chain():
    import hashlib
    from history_engine.anchors import canonical
    w = json.loads((ROOT / "build" / "world.json").read_text())
    ref = json.loads((ROOT / "baseline" / "europe-1000-1499.json").read_text())
    anchors, _ = build_anchors(w)
    assert hashlib.sha256(canonical(anchors).encode()).hexdigest() == ref["sha256"]
    ov = json.loads((ROOT / "history_engine" / "chains" / "england_1066.json").read_text())
    w["people"] = ov["people"]
    chain = apply_overlay(anchors, ov)
    base = run(chain, w)
    assert base.released == {}
    alt = run(chain, w, [Intervention("1", 1060, "kill_person", "Q130005")])
    d = compare(base, alt)
    assert d["untraced_releases"] == []
    assert set(d["polities_touched"]) == {"duchy_of_normandy", "kingdom_of_england", "norman_england",
                                          "old_kingdom_of_norway"}
    assert alt.trace("norman_england:start:1072")[-2:] == ["death:Q130005", "iv:1"]
    # killing Hardrada instead leaves the Norman conquest in place, only weakened
    alt2 = run(chain, w, [Intervention("1", 1060, "kill_person", "Q203647")])
    assert "battle:hastings" in alt2.fired and alt2.weakened["battle:hastings"] == ["battle:stamford_bridge"]
    assert "norman_england:start:1072" in alt2.fired


def roles_overlay():
    return {"id": "r", "anchors": [
        {"id": "battle:x", "year": 1040, "kind": "battle", "subject": "battle:x", "text": "Cora beats Alba.",
         "data": {"winner": "cora", "roles": [{"person": "wd:Q7", "role": "commander", "needed": False}]}},
        {"id": "voyage:x", "year": 1041, "kind": "event", "subject": "voyage:x", "text": "Dov sails west.",
         "roles": [{"person": "wd:Q7", "role": "leader", "needed": True}]}]}


def test_a_dead_role_holder_vacates_the_role_but_a_needed_person_releases_the_event():
    w = world()
    anchors = apply_overlay(build_anchors(w)[0], roles_overlay())
    by_id = {a.id: a for a in anchors}
    assert by_id["battle:x"].persons == () and by_id["voyage:x"].persons == ("Q7",)
    assert by_id["battle:x"].data["winner"] == "cora"          # overlay data is kept, not dropped
    base = run(anchors, w)
    assert base.vacated == {} and base.released == {}
    alt = run(anchors, w, [Intervention("1", 1035, "kill_person", "Q7")])
    assert "battle:x" in alt.fired and alt.released["voyage:x"][0] == "person_dead"
    assert alt.vacated["battle:x"] == [{"person": "wd:Q7", "role": "commander", "cause": "iv:1"}]
    entry = next(e for e in alt.chronicle if e["id"] == "battle:x")
    assert entry["vacated_roles"] and "someone other than" in entry["text"]
    assert compare(base, alt)["roles_vacated"] == alt.vacated


def indep_kb():
    kb = KB()
    S = lambda i, t, **k: kb.add_source(Source(i, i, "x", True, t, **k))
    S("charter:1", "letter")                                   # a contemporary document
    S("chronicle:a", "historical_narrative")                   # written later, separately
    S("dig:1", "archaeology")
    S("db1", "reference_dataset", derives_from=("charter:1",))  # transcribes the charter
    S("db2", "reference_dataset", derives_from=("db1",))        # copies db1
    S("db3", "reference_dataset", derives_from=("db2",))        # copies db2
    S("dbx", "reference_dataset")                              # says nothing about its sources
    S("dby", "reference_dataset")
    S("book", "curator", derives_from=("chronicle:a",))
    S("derived", "derived")
    kb.add_source(Source("game", "game", "x", False, "game_files"))
    return kb


def test_three_records_with_one_root_count_once():
    kb = indep_kb()
    say = lambda src, **k: kb.say("wd:Q1", "ruler_of", "clio:alba", src, "unknown", **k)
    three = [say("db1"), say("db2"), say("db3")]
    s = kb.support(three)
    assert kb.roots("db3") == {"charter:1"} and kb.copy_chain("db3") and not kb.copy_chain("db1")
    assert s["records"] == 3 and s["groups"] == 1 and s["repeats"] == 2 and s["database_copying"]
    assert s["roots"] == {"charter:1": "contemporary_document"} and not s["corroborated"]
    # a second, separate witness corroborates; a book that only repeats that witness adds nothing more
    two = three + [say("chronicle:a")]
    assert kb.corroborating(two) and kb.support(two)["groups"] == 2
    assert kb.support(two + [say("book")])["groups"] == 2
    assert kb.support(two + [say("dig:1")])["established_groups"] == 3


def test_databases_with_unstated_sources_are_a_check_not_corroboration():
    kb = indep_kb()
    say = lambda src, **k: kb.say("wd:Q1", "ruler_of", "clio:alba", src, "unknown", **k)
    pair = [say("dbx"), say("dby")]
    s = kb.support(pair)
    assert s["groups"] == 2 and s["established_groups"] == 0 and not s["corroborated"]
    assert s["unstated_roots"] == ["dbx", "dby"]
    # neither a game record nor our own inference adds a witness
    assert not kb.corroborating(pair + [say("game"), say("derived"), say("db1")])
    # one database row can cite a specific document; rows of the same database then differ
    a = say("dbx", data={"attested": ["charter:1"]})
    b = say("dbx", data={"attested": ["chronicle:a"]})
    assert kb.corroborating([a, b]) and not kb.corroborating([a, say("db3")])
