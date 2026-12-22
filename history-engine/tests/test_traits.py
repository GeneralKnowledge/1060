"""Human Nature & Agency: the trait catalogue, its generation, layers, the boundary and the harness.

Milestone 1 added the model; Milestone 2 made decisions read it and retired the two overall scores
(`morality`, `temperament`). These tests pin the properties the trait-model specification asks for
(docs/human-nature.md): independent axes, mild correlations, every combination common, heritability,
traits kept apart from what others can know, every trait moving some choice, nobody deterministic.
"""

import copy
import statistics
from itertools import combinations

import pytest

from history_engine.people import mind, profiles
from history_engine.people import personality as P
from history_engine.people import resolver
from history_engine.people.village import Ctx, Village, load_pack

from test_village import feed

PACK = load_pack("england_1066")
CAT = P.catalogue(PACK)
NEW = [t["id"] for t in CAT if not t.get("legacy")]


def drawn(n=10000):
    """n generated people (no parents), as full profiles."""
    return [P.profile_of(PACK, P.person_nature(PACK, f"q{i}")) for i in range(n)]


@pytest.fixture(scope="module")
def population():
    return drawn()


def test_catalogue_is_valid_and_independent_of_morality():
    assert resolver.trait_problems(PACK) == []
    ids = [t["id"] for t in CAT]
    assert len(ids) == len(set(ids)) == 21
    # no overall moral score: the catalogue has no good/bad slider, and opposites are separate axes
    assert "morality" not in ids
    assert {"honesty", "deceitfulness", "greed", "generosity"} <= set(ids)
    assert {t["group"] for t in CAT} == {"integrity", "self_interest", "social", "temperament", "power", "self_regard"}


def test_retiring_a_dimension_changes_nobody_elses_values():
    """morality and temperament are still drawn, then dropped, so every other dimension keeps its old value."""
    live = copy.deepcopy(PACK)
    for d in live["personality"]["dimension"]:
        d.pop("retired", None)
    for i in range(200):
        a, b = P.draw(PACK, f"k{i}"), P.draw(live, f"k{i}")
        assert "morality" not in a and "temperament" not in a
        assert a == {k: x for k, x in b.items() if k in a}


def test_curated_profiles_in_retired_terms_still_work():
    f = P.translate(PACK, {"morality": 0.9, "temperament": 0.2, "honesty": 0.3})
    assert f == {"honesty": 0.3, "compassion": 0.9, "conscientiousness": 0.9, "generosity": 0.9,
                 "impulsiveness": 0.2, "aggression": 0.2}
    n = P.person_nature(PACK, "x", fixed={"morality": 0.9, "ambition": 0.1})
    assert n["compassion"] == 0.9 and n["honesty"] == 0.9 and n["ambition"] == 0.1


def test_everyone_carries_every_trait_and_no_overall_score():
    v = Village(PACK, 1, 1066, [dict(x) for x in feed()], end="1066-02", domesday=None)
    keys = P.persona_keys(PACK)
    for p in v.people.values():
        assert set(p.persona) == keys
        assert p.persona == p.persona0
        assert "morality" not in p.persona and "temperament" not in p.persona
        assert P.profile(PACK, p)["sociability"] == p.persona["social"]
    w = Village(PACK, 2, 1066, [dict(x) for x in feed()], end="1066-02", domesday=None)
    assert all(w.people[k].persona0 == p.persona0 for k, p in v.people.items() if k in w.people)   # same id, same nature


def test_every_combination_is_common(population):
    """Each high/low quadrant of every pair of traits holds at least 2% of people: a greedy but compassionate
    person, a timid but ambitious one, an honest but deceitful one all turn up in a village of 100."""
    def side(x, high):
        return x > 0.6 if high else x < 0.4
    worst = (1.0, None)
    n = len(population)
    for a, b in combinations([t["id"] for t in CAT], 2):
        for ha in (True, False):
            for hb in (True, False):
                k = sum(1 for p in population if side(p[a], ha) and side(p[b], hb))
                worst = min(worst, (k / n, (a, b, ha, hb)))
    assert worst[0] >= 0.02, worst


def test_correlations_are_mild_and_as_declared(population):
    def r(a, b):
        xa, xb = [p[a] for p in population], [p[b] for p in population]
        return statistics.correlation(xa, xb)
    for pair, want in PACK["personality"]["correlation"].items():
        a, b = pair.split("|")
        assert abs(r(a, b) - want) < 0.07, (pair, r(a, b))
    assert abs(r("greed", "honesty")) < 0.05            # undeclared pairs stay independent
    assert abs(r("compassion", "vindictiveness")) < 0.05


def test_children_lean_towards_their_parents():
    hi = {t["id"]: 0.9 for t in CAT}
    lo = {t["id"]: 0.1 for t in CAT}
    to_persona = lambda prof: {t.get("legacy") or t["id"]: prof[t["id"]] for t in CAT}
    kids_hi = [P.person_nature(PACK, f"c{i}", [to_persona(hi)] * 2) for i in range(300)]
    kids_lo = [P.person_nature(PACK, f"c{i}", [to_persona(lo)] * 2) for i in range(300)]
    for t in NEW:
        assert statistics.mean(k[t] for k in kids_hi) > statistics.mean(k[t] for k in kids_lo) + 0.15


def test_layers_name_where_a_term_comes_from():
    a = profiles.person(PACK, {"traits": {t["id"]: 0.5 for t in CAT}, "id": "x"})
    L = lambda path: mind.layer(PACK, a, path)
    assert L("honesty") == "trait" and L("vengeance") == "trait"
    assert L("intrigue") == "capacity"
    assert L("h.food") == "need"
    assert L("mem.fear") == "emotion" and L("a.stress") == "emotion"
    assert L("rep.thief") == "belief" and L("know.war") == "belief"
    assert L("mem.grievance") == "memory"
    assert L("rel.trust") == "relationship"
    assert L("a.flag:reeve") == "social"
    assert L("goal") == "goal" and L("tried") == "habit"
    assert L("vengeance*mem.grievance") == "trait x memory"


def test_decisions_never_read_another_persons_traits():
    v = Village(PACK, 1, 1066, [dict(x) for x in feed()], end="1066-02", domesday=None)
    a, t = list(v.people.values())[:2]
    c = Ctx(v, v.now, a, t)
    assert c.num("a.honesty") == a.persona["honesty"]         # one's own nature is one's own
    for path in ("t.honesty", "t.greed", "t.intrigue"):
        with pytest.raises(ValueError):
            c.get(path)


@pytest.fixture(scope="module")
def harness():
    return profiles.run(PACK, samples=30)


def test_every_trait_moves_some_choice(harness):
    """Milestone 2 gate: each trait, flipped low/high on an ordinary person, changes some choice."""
    assert {t: x for t, x in harness["trait_effect"].items() if x < 0.1} == {}


def test_nobody_is_deterministic_and_circumstances_matter(harness):
    assert harness["profiles"] == 50
    assert all(x >= 0.05 for x in harness["open"].values())
    assert all(x >= 0.1 for x in harness["circumstance"].values())


def test_contradictory_natures_are_not_ordinary(harness):
    """Each named nature differs from an ordinary person somewhere. Only near-duplicates by construction may
    choose alike (the loyal brute and the cruel-but-loyal are the same three traits)."""
    assert set(harness["indistinguishable_named"]) <= {"loyal_brute = cruel_but_loyal"}
    d = harness["dist"]
    honest, schemer = d["honest_miser"], d["generous_schemer"]
    # tendencies, not scripts: the honest miser mostly renders a true account, but not always
    assert 0.5 < honest["reeve_account|desperate_wronged"].get("render_true", 0) < 1.0
    assert schemer["reeve_account|desperate_wronged"].get("keep_some_back", 0) > 0.5
