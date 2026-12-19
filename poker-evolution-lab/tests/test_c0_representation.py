import random

from poker.agents.base import Agent
from poker.agents.opponents import RandomAgent
from poker.environment.game import play_hand
from poker.representation import exact
from poker.representation.features import NAMES, FeatureBuilder, draws, hand_category, strata
from poker.strategy.cards import new_deck


class Grab(Agent):
    def __init__(self, seed):
        super().__init__(seed)
        self.inner = RandomAgent(seed)
        self.obs = []

    def act(self, obs):
        self.obs.append(obs)
        return self.inner.act(obs)


def test_exact_layer_round_trips_losslessly():
    rng = random.Random(2)
    agents = [Grab(i) for i in range(6)]
    for _ in range(200):
        play_hand(agents, new_deck(rng), players=[f"P{i}" for i in range(6)])
    n = 0
    for a in agents:
        for o in a.obs:
            assert exact.decode(exact.encode(o)) == o
            n += 1
    assert n > 1000


def test_features_shape_and_helpers():
    assert hand_category(["Ah", "Kh", "Qh", "Jh", "Th"]) == 8
    assert hand_category(["2c", "2d"]) == 1
    assert draws(["Ah", "2h"], ["7h", "9h", "Kc"]) == (1.0, 0.0)
    assert draws(["5c", "6d"], ["7h", "8s", "Kc"])[1] == 1.0
    fb = FeatureBuilder(0, samples=20)
    a = Grab(0)
    play_hand([a] + [RandomAgent(i) for i in range(5)], new_deck(random.Random(1)))
    for o in a.obs:
        v = fb.compute(o)
        assert v.shape == (len(NAMES),)
        assert set(strata(o)) == {"street", "position", "spr_band", "multiway", "allin_or_large"}
