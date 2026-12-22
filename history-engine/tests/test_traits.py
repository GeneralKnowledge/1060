"""Human Nature & Agency, Milestone 1: the trait catalogue, its generation, layers, the boundary and the harness.

Milestone 1 adds the model beside the live world: no live decision reads a new trait yet, and nobody's legacy
dimensions change. These tests pin both, plus the properties the trait-model specification asks for
(docs/human-nature.md): independent axes, mild correlations, every combination common, heritability,
traits kept apart from what others can know.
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
    out = []
    for i in range(n):
        persona = P.draw(PACK, f"q{i}")
        out.append({t["id"]: (persona[t["legacy"]] if t.get("legacy") else None) for t in CAT}
                   | P.draw_traits(PACK, f"q{i}", persona))
    return out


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


def test_new_traits_leave_legacy_draws_unchanged():
    bare = copy.deepcopy(PACK)
    del bare["personality"]["trait"]
    for i in range(200):
        assert P.draw(PACK, f"k{i}") == P.draw(bare, f"k{i}")


def test_founders_keep_their_nature_and_get_new_traits():
    v = Village(PACK, 1, 1066, [dict(x) for x in feed()], end="1066-02", domesday=None)
    for p in v.people.values():
        assert set(p.traits) == set(NEW)
        assert p.traits == p.traits0
        assert all(0.02 <= x <= 0.98 for x in p.traits.values())
        assert P.profile(PACK, p)["sociability"] == p.persona["social"]
    w = Village(PACK, 2, 1066, [dict(x) for x in feed()], end="1066-02", domesday=None)
    assert all(w.people[k].traits == p.traits for k, p in v.people.items() if k in w.people)   # same id, same nature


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
    kids_hi = [P.draw_traits(PACK, f"c{i}", P.draw(PACK, f"c{i}"), [hi, hi]) for i in range(300)]
    kids_lo = [P.draw_traits(PACK, f"c{i}", P.draw(PACK, f"c{i}"), [lo, lo]) for i in range(300)]
    for t in NEW:
        assert statistics.mean(k[t] for k in kids_hi) > statistics.mean(k[t] for k in kids_lo) + 0.15


def test_layers_name_where_a_term_comes_from():
    a = profiles.person(PACK, {"traits": {t["id"]: 0.5 for t in CAT}, "id": "x"})
    L = lambda path: mind.layer(PACK, a, path)
    assert L("morality") == "trait" and L("honesty") == "trait"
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
    assert c.num("a.morality") == a.persona["morality"]       # one's own nature is one's own
    for path in ("t.morality", "t.honesty", "t.intrigue"):
        with pytest.raises(ValueError):
            c.get(path)


def test_new_traits_move_no_live_choice_yet():
    """Milestone 1 baseline: only legacy dimensions are read by the pack's decisions. Milestone 2 changes this
    test into its opposite: every trait must move some choice."""
    r = profiles.run(PACK, samples=12, situations=["hunger", "reeve_account", "grievance", "borrow:response"])
    assert all(r["trait_effect"][t] == 0 for t in NEW)
    assert r["trait_effect"]["vindictiveness"] > 0.2
    assert r["profiles"] == 50
    assert sum(1 for x in r["open"].values() if x >= 0.05) == 50          # nobody is deterministic
