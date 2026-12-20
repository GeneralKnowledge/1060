"""The generated village: separate systems, local knowledge, traces, persistence, determinism.

These run on a small hand-made world feed, so they need no network build. The
full experiment (real engine runs, five seeds, the Normandy intervention) is
`python -m history_engine.people experiment` and needs build/world.json.
"""

from history_engine.people import generator, mind, resolver, story
from history_engine.people.village import Village, load_pack, unit

PACK = load_pack("england_1066")


def feed():
    """A minimal stand-in world: a new king, a war, a summons, a lost battle with an army passing, a distant claim."""
    def item(i, y, m, tags, ch, claims, short, **kw):
        d = dict(id=f"test:{i}", text=short + ".", status="recorded", year=y, unit=unit(y, m), arrives=unit(y, m) + 1,
                 tags=tags, channel=ch, claims=claims, short=short, rumour=None)
        d.update(kw)
        return d
    return [
        item(1, 1061, 1, ["new_king"], "messenger", {"king": "A", "foreign_king": 0}, "A is king", king="A", foreign=False),
        item(2, 1062, 3, ["war", "danger"], "messenger", {"war": 1}, "War is declared", keep=18,
             rumour={"claims": {"war": 1}, "text": "the coast is burning"}),
        dict(item(3, 1062, 5, ["levy"], "summons", {"levy": 1}, "the fyrd is summoned", battle="test:4", weight=1.0, keep=1),
             arrives=unit(1062, 5)),
        item(4, 1062, 6, ["battle"], "traveller", {"realm_won": 0}, "A battle is lost", loss=0.3, army_near=1.0,
             rumour={"claims": {"realm_won": 1}, "text": "we won after all"}),
        item(5, 1063, 1, ["new_king", "foreign_king"], "messenger", {"king": "B", "foreign_king": 1}, "B is king",
             king="B", foreign=True),
    ]


def run(seed=1, end="1080-12", pick=None):
    # a typical village (domesday=None), so the tests do not depend on what has been downloaded here
    return Village(PACK, seed, 1066, [dict(x) for x in feed()], end=end, pick=pick, domesday=None).run()


def test_pack_is_valid_and_generic():
    assert resolver.validate(PACK) == []
    assert 25 <= len(PACK["situation"]) and 60 <= len(PACK["action"])
    # situations offer reusable actions; no action is a one-off story
    offered = [a for s in PACK["situation"] for a in s["actions"]]
    assert sum(1 for a in set(offered) if offered.count(a) > 1) >= 5


def test_deterministic_replay():
    a, b = run(3), run(3)
    assert [(r.unit, r.text, r.why) for r in a.records] == [(r.unit, r.text, r.why) for r in b.records]


def test_seeds_give_different_lives_for_the_same_people():
    a, b = run(1), run(2)
    founders = [p for p in a.people if a.people[p].born < a.start and not a.people[p].incomer]
    assert founders == [p for p in b.people if b.people[p].born < b.start and not b.people[p].incomer]  # same ids
    assert all(a.people[p].persona0 == b.people[p].persona0 for p in founders)        # same nature
    differ = sum(story.life_summary(a, p) != story.life_summary(b, p) for p in founders)
    assert differ >= len(founders) // 2


def test_everyone_is_generated_and_every_record_traces():
    v = run(1)
    assert all(p.origin == "generated" and p.id.startswith("gen:") for p in v.people.values())
    ok = {f["id"] for f in feed()}
    for r in v.records:
        for root in v.trace(r.id):
            assert root.startswith(("roll:", "fact:")) or root == "start" or root in ok, (r.text, root)


def test_world_records_keep_their_status_and_are_never_rewritten():
    src = feed()
    v = Village(PACK, 1, 1066, [dict(x) for x in src], end="1070-12").run()
    world = [r for r in v.records if r.kind == "world"]
    assert len(world) == len(src)
    for r, f in zip(world, src):
        assert r.text == f["text"] and r.status == "recorded" and r.cause == [f["id"]]


def test_people_act_only_on_news_they_have():
    v = run(1)
    world = {r.id for r in v.records if r.kind == "world"}
    for r in v.records:
        if r.kind != "decision":
            continue
        for c in r.cause:
            if c in world:
                b = [b for b in v.people[r.actor].beliefs.values() if b["record"] == c]
                assert b and b[0]["unit"] <= r.unit and b[0]["accepted"]


def test_news_spreads_by_word_of_mouth_and_can_change():
    v = Village(PACK, 1, 1066, [dict(x) for x in feed()], end="1064-12", params={}).run()
    heard = [b for p in v.people.values() for b in p.beliefs.values()]
    assert any(b["source"] == "word of mouth" for b in heard)
    assert any(b["source"] == "messenger" for b in heard)
    v2 = Village(PACK, 1, 1066, [dict(x) for x in feed()], end="1064-12")
    v2.pack = {**PACK, "knowledge": {**PACK["knowledge"], "distort": 1.0}}
    v2.run()
    assert any(not b["true"] for p in v2.people.values() for b in p.beliefs.values())


def test_distrust_of_the_teller_means_news_is_dismissed():
    v = Village(PACK, 1, 1066, [], end="1060-02")
    a, b = sorted(v.people)[1:3]
    pa, pb = v.people[a], v.people[b]
    before = mind.trust_in(v, pa, b, "word of mouth")
    mind.remember(pa, "cheated", b, "start", v.start, 0.9, "cheated")
    assert mind.trust_in(v, pa, b, "word of mouth") < before
    assert mind.trust_in(v, pa, b, "word of mouth") < PACK["knowledge"]["accept"]


def test_generator_proposes_and_resolver_disposes():
    v = Village(PACK, 1, 1066, [], end="1060-01", domesday=None)
    u = v.start
    head = next(p for p in v.living(u) if v.attr(p, "is_head", u) and not v.attr(p, "is_lord", u))
    v.houses[head.household]["food"] = 0.0
    before = (repr(v.econ.state()), len(v.econ.log), {k: repr(h.extra) for k, h in v.houses.items()})
    sits = generator.detect(v, u)
    assert (repr(v.econ.state()), len(v.econ.log), {k: repr(h.extra) for k, h in v.houses.items()}) == before   # detecting changes nothing
    mine = [s for s in sits if s.actor.id == head.id]
    assert mine and mine[0].sid in ("hunger", "hunger_alone")
    rec = resolver.resolve(v, mine[0], u)
    assert rec.why and rec.situation == mine[0].sid and rec.action in {o["id"] for o in mine[0].options}


def test_the_same_insult_draws_different_answers_from_different_natures():
    v = Village(PACK, 1, 1066, [], end="1060-01", domesday=None)
    u = v.start
    a, t = [p for p in v.living(u) if p.age(u) >= 16][:2]
    sit_def = next(s for s in PACK["situation"] if s["id"] == "grievance")
    opts = [PACK["action"][x] | {"id": x} for x in sit_def["actions"]]
    from history_engine.people.village import Ctx
    mind.remember(a, "grievance", t.id, "start", u, 0.8, "an insult")
    picks = set()
    for nature in ({"pride": 0.95, "temperament": 0.95, "courage": 0.9, "vengeance": 0.5},
                   {"courage": 0.05, "temperament": 0.1, "pride": 0.2},
                   {"vengeance": 0.98, "intrigue": 0.9, "morality": 0.1, "pride": 0.3, "temperament": 0.2},
                   {"social": 0.98, "vengeance": 0.05, "pride": 0.1, "morality": 0.9}):
        a.persona.update({k: 0.5 for k in a.persona})
        a.persona.update({k: x for k, x in nature.items() if k in a.persona})
        v.p["choice_noise"] = 0.0
        best, _, _ = mind.decide(v, a, opts, Ctx(v, u, a, t), ("test", a.id, u))
        picks.add(best["id"])
    assert len(picks) >= 3


def test_household_debt_outlives_the_borrower():
    v = Village(PACK, 1, 1066, [], end="1060-01", domesday=None)
    u = v.start
    hs = sorted(h for h in v.houses if h != "h0")
    resolver.add_debt(v, hs[0], hs[1], 10, u, "start", "loan", 1)
    head = v.head_of(hs[0])
    v.die(head, u, "test", None)
    assert v.debts[(hs[0], hs[1])]["amount"] == 10      # the household still owes it


# ---------------------------------------------------------------- the shared economy

def test_one_economy_not_a_village_copy():
    """Households, land, oxen, stores and debts are the settlements layer's; the village keeps none of its own."""
    v = run(1, end="1066-12")
    assert v.settlement.note.startswith("typical village") and "not a recorded place" in v.settlement.note
    assert set(v.houses) == {h.id for h in v.settlement.households}
    for hid, h in v.houses.items():
        assert h.hh is v.econ.household(hid)
        assert sorted(h.hh.people) == sorted(m.id for m in v.members(hid))   # the layer counts the village's people
    assert not hasattr(v, "_debts")
    for (d, c), x in v.debts.items():                    # every village debt is an obligation in the layer
        assert all(ob in v.econ.household(d).obligations for ob in x["obs"])


def test_harvest_and_shortage_records_cite_the_economy():
    v = run(1, end="1064-12")
    harvests = [r for r in v.records if r.text.startswith("The harvest of")]
    assert len(harvests) == 5 and all(r.cause[0].startswith("fact:harvest:") for r in harvests)
    short = [r for r in v.records if r.ref.startswith("sig:shortage:")]
    assert short and all(any(c.startswith("fact:holding:") for c in r.cause) for r in short)


def test_every_village_change_to_the_economy_names_its_record():
    v = run(2)
    ids = {r.id for r in v.records}
    changes = [e for e in v.econ.log if (e.get("kind") == "village" or "effect" in e)
               and e.get("source") != "roster"]          # the economy reading who lives there is not a change
    assert changes
    assert all(e["record"] in ids or str(e["record"]).startswith("fact:") for e in changes)
    lends = [e for e in changes if e.get("kind") == "lend"]
    for e in lends:                                       # a loan is an obligation, tied back to the decision
        assert v.ob_rec[e["effect"]["obligation"]] == e["record"]


def test_lean_years_are_harder_than_easy_ones():
    lean, easy = run(1, end="1075-12", pick="lean"), run(1, end="1075-12", pick="easy")
    hungry = lambda v: sum(1 for r in v.records if r.text.endswith("runs out of food."))
    assert hungry(lean) > hungry(easy)
    assert [p.id for p in lean.people.values() if p.born < lean.start and not p.incomer] == \
        [p.id for p in easy.people.values() if p.born < easy.start and not p.incomer]   # same founders


def test_engine_cohort_decides_how_many_go_and_their_fate_is_shared_out():
    f = [dict(x) for x in feed()]
    f[2].update(men=2.0, cohorts=["cohort:test"])
    f[3].update(cohort={"present": 2.0, "killed": 2.0, "wounded": 0.0, "fled": 0.0, "cohorts": ["cohort:test"]})
    v = Village(PACK, 1, 1066, f, end="1063-12", domesday=None).run()
    c = v.cohorts["test:4"]
    assert c["sent"] == 2 and len(c["summoned"]) <= 2
    assert all(x in ("killed", "came home", "wounded", "fled") for x in c.get("fate", {}).values())


# ---------------------------------------------------------------- consistency of the layers

from history_engine.people.village import Ctx, Record  # noqa: E402


def land(v):
    return round(sum(h.land_acres for h in v.settlement.households) + v.settlement.demesne_acres, 1)


def do(v, a, t, *effects, action=""):
    rec = v.add_record(Record("", v.now, "decision", "everyday", "test", a.id, t.id if t else None, ["roll:test"],
                              action=action))
    for e in effects:
        resolver.effect(v, e, Ctx(v, v.now, a, t), rec)
    v.sync()
    return rec


def fresh():
    return Village(PACK, 1, 1066, [], end="1060-01", domesday=None)


def heads(v):
    u = v.start
    return [p for p in v.living(u) if v.attr(p, "is_head", u) and not v.attr(p, "is_lord", u)
            and v.houses[p.household].hh.cls in ("villein", "free")]


def test_no_grain_appears_or_vanishes_without_a_logged_cause():
    """Month by month, all grain in the settlement changes only by the harvest step and logged causes
    (village outcomes with their record, sales, foraging soldiers), under hard and easy values too."""
    for pick in ("typical", "lean", "easy"):
        v = run(1, end="1075-12", pick=pick)
        assert v.audit == [], (pick, v.audit[:3])


def test_inheritance_splits_land_and_keeps_the_total():
    v = fresh()
    a, t = heads(v)[:2]
    before = land(v)
    acres = v.houses[a.household]["land"]
    do(v, a, t, "new_house t a 0.5")
    assert t.household != a.household and v.houses[t.household]["land"] == round(acres * 0.5)
    assert land(v) == before
    assert t.id in v.econ.household(t.household).people and t.id not in v.econ.household(a.household).people


def test_marriage_moves_the_wife_into_the_husbands_store():
    v = fresh()
    u = v.start
    man = next(p for p in v.living(u) if p.sex == "m" and not p.spouse and p.age(u) >= 16)
    woman = next(p for p in v.living(u) if p.sex == "f" and not p.spouse and p.age(u) >= 16 and p.household != man.household)
    old = woman.household
    v.marry(man, woman, u)
    v.sync()
    assert woman.id in v.econ.household(man.household).people and woman.id not in v.econ.household(old).people


def test_death_and_leaving_change_who_eats_but_not_the_land():
    v = fresh()
    a, t = heads(v)[:2]
    before = land(v)
    hid = a.household
    v.die(a, v.now, "of a test", None)
    do(v, t, None, "leave a town")
    assert a.id not in v.econ.household(hid).people and t.id not in v.econ.household(t.household).people
    assert land(v) == before and hid in v.houses                # the holding stays, for the family or the lord


def test_seizure_moves_oxen_and_land_and_settles_the_debt():
    v = fresh()
    a, t = heads(v)[:2]
    before, oxen = land(v), sum(h.livestock for h in v.settlement.households)
    do(v, a, t, "debt a t 200 0")                     # a owes t 200 person-months, due now
    owed = v.debts[(a.household, t.household)]["amount"]
    do(v, t, a, "seize a t")                          # t (acting) takes from a
    left = v.debts.get((a.household, t.household), {"amount": 0})["amount"]
    assert left < owed and land(v) == before
    assert sum(h.livestock for h in v.settlement.households) == oxen      # oxen change hands, none appear
    assert any(e.get("kind") == "seize_land" for e in v.econ.log)


def test_battle_dead_are_men_the_village_sent():
    f = [dict(x) for x in feed()]
    f[2].update(men=3.0, cohorts=["cohort:test"])
    f[3].update(cohort={"present": 3.0, "killed": 2.0, "wounded": 1.0, "fled": 0.0, "cohorts": ["cohort:test"]})
    v = Village(PACK, 2, 1066, f, end="1063-12", domesday=None).run()
    c = v.cohorts["test:4"]
    fate = c.get("fate", {})
    assert set(fate) <= set(c["summoned"])
    dead = {p.id for p in v.people.values() if (p.death_cause or "").startswith("in battle")}
    assert dead == {pid for pid, x in fate.items() if x == "killed"}
    assert v.audit == []


def test_soldiers_are_in_the_story_and_changed():
    """Every man who went has a record of what happened to him; survivors come home changed (veteran flag,
    memories, comrades, personality moved by their own amount); the families of the dead are told."""
    f = [dict(x) for x in feed()]
    f[2].update(men=6.0, cohorts=["cohort:test"])
    f[3].update(cohort={"present": 6.0, "killed": 2.0, "wounded": 2.0, "fled": 0.0, "cohorts": ["cohort:test"]})
    v = Village(PACK, 2, 1066, f, end="1063-12", domesday=None).run()
    c = v.cohorts["test:4"]
    fate = c.get("fate", {})
    assert len(fate) >= 4                               # the summons is not lost to other business
    for pid, x in fate.items():
        recs = [r for r in v.records if pid in r.involved and r.category == "military" and r.unit >= c["unit"]]
        assert recs, pid
        p = v.people[pid]
        if x != "killed":
            assert p.flags.get("veteran") and any(m.kind == "pride" or m.kind == "shame" for m in p.memories)
            assert p.persona != p.persona0
            others = [q for q, y in fate.items() if y != "killed" and q != pid]
            assert all(any(m.kind == "comrade" and m.about == q for m in p.memories) for q in others)
    if "killed" in fate.values():
        assert any(r.text.startswith("Word comes home") for r in v.records)
    assert v.audit == []


def test_engine_raises_from_the_village_as_founded():
    """The engine's copy is the village's founding state; the boundary after that is one-way."""
    import json
    import pathlib
    import pytest
    w = pathlib.Path(__file__).resolve().parents[1] / "build" / "world.json"
    if not w.exists():
        pytest.skip("no build/world.json")
    from history_engine.people.society import engine_layer
    _, _, eco, sid = engine_layer(PACK, json.load(open(w)), 1066, None, None)
    v = Village(PACK, 7, 1066, [], end="1060-01", domesday=None)
    strip = lambda st: {k: x for k, x in st.items() if k != "node"}
    assert strip(eco.state()[sid]) == strip(v.econ.state()[v.sid])
    for y in range(1060, 1160, 7):                     # one weather history for both
        assert eco.harvest_quality(y, "england") == v.econ.harvest_quality(y, "england")
