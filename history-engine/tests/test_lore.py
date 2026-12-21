"""Traditions, sacred places and stories (R0: present at the start; R1: passed on with versions and provenance).

The world's records keep what happened; stories are what people tell about it, and they change in the telling.
The original record is never rewritten, every version traces back to it, and belief is kept apart from practice.
"""
from history_engine.people import lore
from history_engine.people.generator import provenance
from history_engine.people.village import Ctx, Village, load_pack, unit

PACK = load_pack("england_1066")


def _v(end="1060-02", seed=1):
    return Village(PACK, seed, 1066, [], end=end, domesday=None)


def test_the_starting_world_has_places_stories_and_disagreement():
    v = _v()
    assert v.lore["places"] and v.lore["stories"]
    by = {r.id: r for r in v.records}
    for st in v.lore["stories"].values():
        origin = by[st["origin"]]
        assert origin.unit < v.start                            # a history from before the story starts
        assert origin.category == "lore"
    readings = {h["reading"] for p in v.people.values() for h in p.lore.values()}
    assert len(readings) >= 2, "founders should not all read the stories the same way"
    assert any(pl["keepers"] for pl in v.lore["places"].values())


def test_every_version_traces_back_to_the_worlds_record_which_never_changes():
    v = _v(end="1085-12")
    before = {r.id: r.text for r in v.records}
    v.run()
    by = {r.id: r for r in v.records}
    for rid, text in before.items():
        assert by[rid].text == text, "a record of what happened was rewritten"
    for p in v.people.values():
        for sid, h in p.lore.items():
            chain = lore.lineage(v, h["version"])
            assert chain[-1]["parent"] is None
            assert chain[-1]["record"] == v.lore["stories"][sid]["origin"]
            if not v.lore["stories"][sid].get("elsewhere"):
                assert chain[-1]["reading"] == "natural"       # the world's record is the plain account


def test_stories_change_in_the_retelling_across_generations():
    v = _v(end="1100-12").run()
    young = [p for p in v.people.values() if p.born > v.start and p.lore]
    assert young, "no one born in the village ever heard a story"
    changed = [h for p in young for h in p.lore.values() if lore.lineage(v, h["version"])[0]["changed"]]
    assert changed, "every story reached the next generation unchanged"
    tellings = [r for r in v.records if r.category == "lore" and " tells " in r.text]
    assert any("believes it" in r.text for r in tellings) and any("not sure" in r.text for r in tellings)


def test_stories_pass_only_between_people_who_meet_or_live_together():
    v = _v(end="1085-12").run()
    tellings = {(r.actor, r.target) for r in v.records if r.category == "lore" and " tells " in r.text}
    for q in v.people.values():
        for sid, h in q.lore.items():
            if h["from"] is None:                                  # their own upbringing: a founder, or a newcomer's
                assert h["since"] == v.start or (q.incomer and h["since"] == q.flags.get("arrived"))
                continue
            teller = v.people[h["from"]]
            assert (teller.id, q.id) in tellings or teller.household == q.household or h["record"]


def test_practice_is_not_belief():
    v = _v(end="1080-12").run()
    offerings = [r for r in v.records if r.category == "lore" and "offering" in r.text and "At " in r.text]
    assert offerings
    conformers = [p for p in v.people.values() if p.flags.get("conforms")]
    assert conformers, "no one ever went along with the family without believing"
    for p in conformers:
        assert p.flags["conforms_at"][1] < lore.cfg(v)["offer_from"]


def test_decisions_read_what_the_person_holds_and_cite_how_they_came_by_it():
    v = _v()
    p = next(p for p in sorted(v.people.values(), key=lambda q: q.id) if p.lore)
    sid = sorted(p.lore)[0]
    lore.hold(p, sid, p.lore[sid]["version"], "spirit", 0.9, "rec:test", None, v.start, True)
    assert Ctx(v, v.start, p).num("lore.spirit") == 0.9
    assert provenance(v, "lore.spirit", p, None)[0] == "rec:test"
    lore.hold(p, sid, p.lore[sid]["version"], "natural", 0.9, "rec:test2", None, v.start, True)
    # the story's truth is the same; only what this person holds changed
    assert Ctx(v, v.start, p).num("lore.spirit") <= max((h["confidence"] for s, h in p.lore.items()
                                                         if h["reading"] == "spirit"), default=0.0)


def test_a_newcomers_story_spreads_only_along_their_relationships():
    v = _v(end="1095-12").run()
    brought = {sid: st for sid, st in v.lore["stories"].items() if st.get("elsewhere")}
    assert brought, "no newcomer ever brought a story"
    tellings = [r for r in v.records if r.category == "lore" and " tells " in r.text]
    spread = 0
    for q in v.people.values():
        for sid in set(q.lore) & set(brought):
            h = q.lore[sid]
            if h["from"] is None:
                continue                                       # the newcomer's own
            spread += 1
            teller = v.people[h["from"]]
            assert sid in teller.lore                          # heard from someone who holds it
    assert spread, "no newcomer's story ever passed to anyone"
    assert tellings
