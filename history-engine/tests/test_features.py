"""Feature integration suite: no feature is complete because it can be triggered or because it writes data.
It is complete when it changes what someone can know, wants, decides, does, or experiences later.

For each feature, four questions:
    trigger      can it actually occur (in a run, not just in a unit test)?
    decision     can a person choose differently because of it (a counterfactual: change one thing only)?
    consequence  does it change the world or another person?
    persistence  does that change reach later decisions?
These run on the typical village (no downloads needed).
"""
import copy

import pytest

from history_engine.people import mind
from history_engine.people.generator import Situation
from history_engine.people.village import Ctx, Village, load_pack, unit

from test_village import feed

PACK = load_pack("england_1066")


@pytest.fixture(scope="module")
def village():
    return Village(PACK, 3, 1066, [dict(x) for x in feed()], end="1075-12", domesday=None).run()


def _scores(v, p, action_ids, t=None):
    opts = [PACK["action"][a] | {"id": a} for a in action_ids]
    _, considered, _ = mind.decide(v, p, opts, Ctx(v, v.end, p, t), ("cf", p.id))
    return dict(considered)


def _adult(v):
    return next(p for p in sorted(v.people.values(), key=lambda q: q.id)
                if p.alive(v.end) and p.present(v.end) and p.sex == "m" and 20 <= p.age(v.end) <= 50)


# ---- beliefs: every belief an action weighs changes some decision when only that belief changes

def _belief_paths():
    out = set()
    for a in PACK["action"].values():
        for k in a.get("appeal", {}):
            if k.startswith(("believe.", "know.")):
                out.add(k)
    return sorted(out)


@pytest.mark.parametrize("path", _belief_paths())
def test_belief_changes_a_decision(village, path):
    v = village
    p = copy.deepcopy(_adult(v))
    head, key = path.split(".")
    users = [aid for aid, a in PACK["action"].items() if path in a.get("appeal", {})]
    p.beliefs = {}
    before = _scores(v, p, users)
    p.beliefs = {"cf": {"unit": v.end, "tags": [key], "claims": {key: 1}, "source": "messenger", "from": None,
                        "true": True, "accepted": True, "confidence": 0.9, "text": key, "record": "cf",
                        "keep": 10 ** 6}}
    after = _scores(v, p, users)
    assert any(abs(after[a] - before[a]) > 0.05 for a in users), (path, before, after)


# ---- goals: the same person in the same situation chooses by what they are after

def test_goal_changes_a_decision(village):
    v = village
    p = copy.deepcopy(_adult(v))
    acts = ["ask_lord_for_land", "clear_waste", "work_harder", "steal", "endure", "ask_help"]
    by_goal = {}
    for g in ("land", "safety", "family", "quiet life", "revenge"):
        p.goal = g
        by_goal[g] = _scores(v, p, acts)
    assert len({tuple(sorted(s.items())) for s in by_goal.values()}) >= 3


def test_goals_are_reasons_in_a_run(village):
    dec = [r for r in village.records if r.kind == "decision"]
    assert sum(1 for r in dec if "wants " in (r.why or "")) >= 0.03 * len(dec)


# ---- labour: a death or an absence costs the household its work, and the harvest

def _continue(v, end):
    v.start, v.end = v.end + 1, unit(*map(int, end.split("-")))
    return v.run()


def test_death_costs_the_household_its_harvest():
    base = Village(PACK, 5, 1066, [], end="1061-03", domesday=None).run()
    hid = max((h for h in base.houses if base.houses[h].hh.cls in ("villein", "free", "bordar")
               and len([m for m in base.members(h) if m.age(base.end) >= 14]) >= 2),
              key=lambda h: base.houses[h]["land"])
    a, b = copy.deepcopy(base), copy.deepcopy(base)
    head = b.head_of(hid)                   # the head survives and keeps the holding; the other hands are lost
    for m in [m for m in b.members(hid) if m.age(b.end) >= 14 and m.id != head.id]:
        b.die(m, b.end, "in the test", None)
    _continue(a, "1061-10")
    _continue(b, "1061-10")
    la = next(x for x in a.work.labour_records if x["household"] == hid and x["year"] == 1061)
    lb = next((x for x in b.work.labour_records if x["household"] == hid and x["year"] == 1061), None)
    assert lb is None or lb["share"] < la["share"]
    assert a.houses[hid].hh.store_kg > b.houses[hid].hh.store_kg


# ---- work: places gather people, and social situations draw their other person from who was met

def test_work_happens_and_people_meet(village):
    s = village.work.summary()
    assert s["share_of_able_adults_working"] > 0.5
    assert s["encounters"] > 1000
    days = s["days_by_occupation_season_activity"]
    assert any(k.endswith(":fields") for d in days.values() for k in d)


def test_meet_situations_only_with_people_met():
    v = Village(PACK, 2, 1066, [], end="1063-12", domesday=None).run()
    meet = {s["id"] for s in PACK["situation"] if s.get("meet")}
    for r in v.records:
        if r.kind == "decision" and r.situation in meet and r.target and r.unit == v.end:
            assert r.target in v.work.met[r.actor]


# ---- life events: experience moves personality, each person by their own amount

def test_life_events_move_personality(village):
    events = [e for e in village.cons.ledger if e["kind"] == "person" and e["what"].startswith("life:")]
    assert len({e["what"] for e in events}) >= 4
    moved = [p for p in village.people.values() if p.persona0 and
             sum(abs(p.persona[k] - p.persona0[k]) for k in p.persona) >= 0.1]
    assert len(moved) >= 10


def test_same_experience_moves_people_differently():
    v = Village(PACK, 1, 1066, [], end="1060-02", domesday=None)
    ps = [copy.deepcopy(_adult(v)) for _ in range(2)]
    ps[1].id = ps[1].id + "x"
    for p in ps:
        v.cons.life(p, "widowed", "cf")
    assert ps[0].persona != ps[1].persona


# ---- persistence: a consequence reaches a later decision

def test_conditions_persist_until_closed(village):
    for c in village.cons.conditions.values():
        assert c.record
        if c.closed is not None:
            assert c.closed_by and c.closed >= c.since


def test_every_consequence_has_a_record(village):
    assert village.cons.summary()["unrecorded"] == 0
    assert village.audit == []


# ---- long-run frequency: built features must actually happen

def test_features_fire_in_a_long_run(village):
    resolved = {k[0] for k, n in village.sit_stats.items() if k[1] == "resolved" and n}
    for sid in ("feast", "summoned", "companionship", "hunger"):
        assert sid in resolved, sid


# ---- cross-system propagation: each step a recorded mechanism, not a correlation

def _ancestors(v, rid):
    by = {r.id: r for r in v.records}
    seen, todo = set(), [rid]
    while todo:
        x = todo.pop()
        if x in seen or x not in by:
            continue
        seen.add(x)
        todo.extend(by[x].cause)
    return [by[x] for x in seen]


def chains(v):
    """Count complete chains of a few kinds through the causal record."""
    out = {"death>labour>hunger": 0, "news>belief>decision": 0, "wound>labour": 0, "work>situation": 0}
    labour = {r.id for r in v.records if r.category == "work" and "unsown" in r.text}
    for r in v.records:
        if r.kind == "decision" and r.acting_on:
            out["news>belief>decision"] += 1
        if r.kind in ("decision", "economy") and (r.situation in ("hunger", "hunger_alone", "debt_due") or "runs out of food" in r.text):
            anc = _ancestors(v, r.id)
            if any(a.id in labour for a in anc) and any("dies" in a.text or "falls" in a.text for a in anc):
                out["death>labour>hunger"] += 1
        if r.id in labour and any("wounded" in a.text for a in _ancestors(v, r.id)):
            out["wound>labour"] += 1
        if r.kind == "decision" and r.situation in ("mill_queue", "smith_credit", "animals_in_crops"):
            out["work>situation"] += 1
    return out


def test_cross_system_chains_complete():
    total = {}
    for seed in (1, 2):
        v = Village(PACK, seed, 1066, [dict(x) for x in feed()], end="1100-12", domesday=None).run()
        for k, n in chains(v).items():
            total[k] = total.get(k, 0) + n
    assert total["news>belief>decision"] > 0
    assert total["work>situation"] > 0
    assert total["death>labour>hunger"] > 0, total


# ---- interactions: the same experience means different things to different people

def _gap(v, p, t, a1, a2):
    s = _scores(v, p, [a1, a2], t)
    return s[a1] - s[a2]


@pytest.mark.parametrize("kind,trait,lo,hi,toward,away", [
    ("grievance", "vengeance", 0.1, 0.9, "plot_revenge", "forgive"),
    ("grief", "social", 0.1, 0.9, "lean_on_others", "withdraw"),
])
def test_memory_weighs_by_personality(village, kind, trait, lo, hi, toward, away):
    """Two otherwise identical people with the same memory: its pull depends on their nature."""
    v = village
    base = copy.deepcopy(_adult(v))
    t = next(q for q in v.living(v.end) if q.id != base.id and q.age(v.end) >= 16)
    effect = {}
    for x in (lo, hi):
        p = copy.deepcopy(base)
        p.persona[trait] = x
        p.memories = []
        without = _gap(v, p, t, toward, away)
        mind.remember(p, kind, t.id, "cf", v.end, 0.9, "test")
        effect[x] = _gap(v, p, t, toward, away) - without
    assert effect[hi] - effect[lo] > 0.5, effect


def test_being_cheated_weighs_through_trust(village):
    """A lender cheated before: still trusting, they may lend again; trusting no longer, they refuse."""
    v = village
    lender = copy.deepcopy(_adult(v))
    asker = next(q for q in v.living(v.end) if q.id != lender.id and q.age(v.end) >= 16)
    resp = {o["id"]: o for o in PACK["action"]["borrow"]["response"]}
    r = v.rel(lender.id, asker.id)
    old = dict(r)
    gaps = {}
    try:
        for trust in (0.1, 0.9):
            r["trust"] = trust
            out = {}
            for cheated in (False, True):
                p = copy.deepcopy(lender)
                p.memories = []
                if cheated:
                    mind.remember(p, "cheated", asker.id, "cf", v.end, 0.9, "test")
                _, sc, _ = mind.decide(v, p, [resp["lend"] | {"id": "lend"}, resp["refuse"] | {"id": "refuse"}],
                                       Ctx(v, v.end, p, asker), ("cf", p.id))
                sc = dict(sc)
                out[cheated] = sc["lend"] - sc["refuse"]
            gaps[trust] = out[True] - out[False]            # how much being cheated moves them towards lending
        assert gaps[0.9] - gaps[0.1] > 0.5, gaps
    finally:
        r.clear()
        r.update(old)


def test_a_robbed_household_can_take_it_to_court():
    hits = []
    for seed in (1, 2):
        v = Village(PACK, seed, 1066, [], end="1100-12", domesday=None).run()
        for r in v.records:
            if r.action == "accuse_at_court":
                hits.append((v, r))
    assert hits, "no theft ever reached the court"
    for v, r in hits:
        assert "court:" in r.outcome
        assert r.cause, "the accusation names nothing behind it"
        if "yes" in r.outcome.split("court:")[1]:
            t = v.people[r.target]
            assert t.flags.get("thief")
