"""People & Journeys: lives as anchors, agents with limited knowledge, evidence labels."""

import pytest

from history_engine.kb import KB, Source
from history_engine.people.checks import run_checks
from history_engine.people.data import Date, attestation, load, load_sources
from history_engine.people.timeline import Change, simulate, unit, unit_date
from history_engine.people.views import chronicle, compare, crossings, group_at, heard, journey, life, relationships


@pytest.fixture(scope="module")
def ds():
    return load("alexander")


def test_dates_bce_and_units():
    d = Date.parse("-323-06-11")
    assert d.year == -323 and d.resolution == "day" and str(d) == "11 Jun 323 BCE"
    assert Date.parse("-324").last() < Date.parse("-323-01").first()
    assert unit_date(unit(Date.parse("-334-05"))) == Date(-334, 5)
    with pytest.raises(AssertionError):
        Date.parse("0")


def test_attestation_is_a_view_not_a_status():
    src = load_sources()
    assert attestation(["arrian", "diodorus"], src)["class"] == "independent"
    assert attestation(["arrian", "plutarch"], src)["class"] == "independent"
    assert attestation(["mark", "matthew", "luke"], src)["class"] == "religious"   # one root: Mark
    assert attestation(["mark", "john"], src)["label"].endswith("(2 independent strands)")
    assert attestation(["acts_of_thomas", "eusebius"], src)["class"] == "tradition"
    assert attestation(["tacitus", "josephus", "mark"], src)["class"] == "independent"
    assert attestation([], src)["class"] == "unknown"


def test_kb_refuses_to_promote_religious_text_or_tradition():
    kb = KB()
    kb.add_source(Source("mark", "Mark", "public domain", True, "religious_text"))
    kb.add_source(Source("eus", "Eusebius", "public domain", True, "tradition"))
    kb.add_source(Source("tac", "Tacitus", "public domain", True, "historical_narrative"))
    kb.add_entity("x:twelve", "group", "The Twelve")
    with pytest.raises(ValueError):
        kb.say("x:peter", "located_at", "x:rome", "eus", "corroborated")
    with pytest.raises(ValueError):
        kb.say("x:peter", "member_of", "x:twelve", "mark", "verified")
    kb.say("x:peter", "member_of", "x:twelve", "mark", "inferred")          # allowed, labelled for what it is
    kb.say("x:jesus", "died", "x:jerusalem", "tac", "corroborated", data={"attested": ["tac", "mark"]})


def test_untouched_run_is_the_record(ds):
    tl = simulate(ds)
    assert tl.fired == set(ds.events) and not tl.released and not tl.agents.events
    assert all(x["origin"] == "recorded" for x in life(tl, "ptolemy_i"))


def test_every_change_traces_back():
    assert run_checks(seeds=1, verbose=False)


def test_participation_is_kept_apart_from_causation(ds):
    tl = simulate(ds)
    roles = {r["event"]: r["role"] for r in chronicle(tl, "ptolemy_i") if r["origin"] == "recorded"}
    assert roles["death_of_cleitus"] == "witnessed"
    assert roles["malli_wound"] == "named_absent"         # Ptolemy's own account; Curtius' version is kept
    malli = next(x for x in life(tl, "ptolemy_i") if x.get("event") == "malli_wound")
    assert malli["versions"] and "Curtius" in malli["versions"][0]["note"]
    # Parmenion was killed at Ecbatana, far from the trial: he never heard of it.
    assert journey(tl, "parmenion")[-1]["place"] == "ecbatana"


def test_news_travels_at_courier_speed(ds):
    tl = simulate(ds)
    h = {x["event"]: x for x in heard(tl, "antipater")}
    assert 40 <= h["death_of_alexander"]["days"] <= 70      # Babylon to Pella
    assert h["gaugamela"]["days"] > h["granicus"]["days"]


def test_generals_act_only_after_hearing(ds):
    tl = simulate(ds, [Change("g", "kill", "alexander_the_great", "-334-06")])
    death = unit(Date.parse("-334-06"))
    acts = [e for e in tl.agents.events if e["kind"] in ("seize", "regency", "allegiance")]
    assert acts
    know = {k["event"]: k for p in tl.agents.knowledge for k in tl.agents.knowledge[p] if p == "antipater"}
    dead_ev = next(e["id"] for e in tl.agents.events if e["kind"] == "death" and e["subject"] == "alexander_the_great")
    assert know[dead_ev]["unit"] > death                     # Antipater in Macedon hears later
    for e in acts:
        actor = next(iter(e["roles"]))
        learned = [k for k in tl.agents.knowledge[actor] if k["event"] == dead_ev]
        assert learned and learned[0]["unit"] <= e["unit"]
    # Alexander IV needs his parents' marriage (327): never born in this timeline
    assert not tl.born("alexander_iv")


def test_alternate_lives_compare_and_persist(ds):
    rec = simulate(ds)
    alt = simulate(ds, [Change("b", "survive", "alexander_the_great")], "babylon")
    rows = compare([rec, alt], ["alexander_the_great", "antigonus_i"])
    a = rows[0]["lives"]
    assert a[0]["died"]["date"] == "11 Jun 323 BCE" and a[1]["died"] != a[0]["died"]
    assert a[1]["off_record_from"]
    # Antigonus is in Phrygia, far from Babylon: his life before he hears anything is the record
    life_alt = life(alt, "antigonus_i")
    life_rec = life(rec, "antigonus_i")
    cut = next(i for i, x in enumerate(life_alt) if x["origin"] != "recorded")
    assert life_alt[:cut] == [x for x in life_rec if x["date"].mid() < life_alt[cut]["date"].mid()][:cut]
    # same seed, same story; another seed may differ
    again = simulate(ds, [Change("b", "survive", "alexander_the_great")], "babylon")
    assert [e["text"] for e in again.agents.events] == [e["text"] for e in alt.agents.events]


def test_groups_change_membership_and_paths_cross(ds):
    tl = simulate(ds)
    at = {m["person"] for m in group_at(tl, "companions", Date.parse("-329-06"))}
    assert "parmenion" not in at and "antigonus_i" not in at and "hephaestion" in at
    text = " ".join(c["text"] for c in crossings(tl, "companions"))
    assert "Hephaestion and Perdiccas part from Alexander" in text
    assert "Craterus rejoins Alexander" in text


def test_relationships_have_dates_and_labels(ds):
    tl = simulate(ds)
    rel = relationships(tl, "seleucus_i")
    kinds = {(r["name"], r["kind"]) for r in rel}
    assert ("Ptolemy I Soter", "ally") in kinds and ("Ptolemy I Soter", "rival") in kinds
    assert all(r["label"] for r in rel)


# ---------------------------------------------------------------- the disciples: an uneven record
@pytest.fixture(scope="module")
def dd():
    return load("disciples")


def test_disciples_labels_never_promote(dd):
    tl = simulate(dd)
    cls = {e: dd.att(dd.events[e])["class"] for e in dd.events}
    assert cls["crucifixion"] == "independent"            # Tacitus and Josephus as well as the gospels
    assert cls["resurrection_reports"] == "religious"     # a report in religious texts, nothing more
    assert cls["execution_of_james_brother"] == "single"  # Josephus
    assert cls["last_supper"] == "religious"
    # Peter in Rome is tradition, not fact
    rome = [x for x in journey(tl, "simon_peter") if x["place"] == "rome"]
    assert rome and all(x["label"] == "later tradition" for x in rome)
    # every record stays "inferred" or weaker, whatever it rests on
    assert all(dd.events[e]["status"] == "inferred" for e in dd.events)


def test_competing_versions_and_unknowns_are_kept(dd):
    tl = simulate(dd)
    judas = next(x for x in life(tl, "judas_iscariot") if x.get("event") == "death_of_judas")
    assert judas["versions"] and "Acts" in judas["versions"][0]["note"]
    bart = life(tl, "bartholomew")
    assert any("date and place unknown" in x["text"] and x["label"] == "unknown" for x in bart)
    thomas = life(tl, "thomas_apostle")
    assert any("Competing version of death" in x["text"] and "parthia" in x["text"] for x in thomas)


def test_the_twelve_change_membership(dd):
    tl = simulate(dd)
    before = {m["person"] for m in group_at(tl, "the_twelve", Date.parse("29-06"))}
    after = {m["person"] for m in group_at(tl, "the_twelve", Date.parse("30-06"))}
    assert "judas_iscariot" in before and "judas_iscariot" not in after and "matthias" in after
    rel = {(r["name"], r["kind"]) for r in relationships(tl, "paul_the_apostle")}
    assert ("Peter", "rival") in rel and ("Peter", "ally") in rel     # the Antioch disagreement
