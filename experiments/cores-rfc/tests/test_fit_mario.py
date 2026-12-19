"""Fit case 3, Mario: episodic progress on (state, seed) starts, a sign test, two
champions, and no use of populations (neat-python owns them) or resources."""

import math
import random
import sys

from evolution_core.evaluation import Block, SignTest, evidence, pair
from evolution_core.hall_of_fame import HallOfFame
from evolution_core.promotion import Significant


def mario_sign_test(wins, losses):
    """mel/evaluation/compare.py::_sign_test at b15eac2, verbatim logic."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


SEEN = ["YoshiIsland1", "YoshiIsland2", "YoshiIsland3", "YoshiIsland4"]
UNSEEN = ["DonutPlains2", "DonutPlains4", "Forest1", "VanillaDome3"]


def episodes(gain, rng):
    a, b = [], []
    for split, states in (("seen", SEEN), ("unseen", UNSEEN)):
        for st in states:
            for seed in range(20):
                x = rng.uniform(300, 1300)
                a.append(Block((st, seed), x, stratum=split))
                b.append(Block((st, seed), x + gain[split] + rng.gauss(0, 40), stratum=split))
    return a, b


def test_mario_compare(tmp_path):
    rng = random.Random(3)
    a, b = episodes({"seen": 120, "unseen": 2}, rng)
    ev = evidence(pair(a, b), SignTest())
    e = ev["stratum:seen"]
    assert e.p == mario_sign_test(e.extra["wins"], e.extra["losses"])
    assert Significant(0.05, key="stratum:seen").decide(ev).ok
    assert not Significant(0.05, key="stratum:unseen").decide(ev).ok

    hof = HallOfFame(str(tmp_path / "hof.json"))
    hof.add("gen41-g12", "training_best", evidence={"seen": e.mean})
    hof.add("gen38-g7", "generalist", evidence={"unseen": ev["stratum:unseen"].mean})
    hof.add("gen41-g12", "training_best")                    # idempotent, grow-only
    assert [x["role"] for x in HallOfFame(str(tmp_path / "hof.json")).all()] == ["training_best", "generalist"]


def test_mario_needs_no_population_or_resources():
    assert "evolution_core.resources" not in sys.modules
