import random

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from poker.agents.base import Agent
from poker.agents.neural import NeuralAgent, forward, legal_mask
from poker.agents.opponents import RandomAgent
from poker.environment.game import play_hand
from poker.strategy.cards import new_deck
from training.policy import PolicyNet


def test_numpy_forward_matches_torch():
    net = PolicyNet()
    x = torch.randn(7, net.l1.in_features)
    m = torch.ones(7, 6, dtype=torch.bool)
    lt, vt = net(x, m)
    ln, vn = forward(net.export(), x.numpy())
    assert np.allclose(lt.detach().numpy(), ln, atol=1e-5)
    assert np.allclose(vt.detach().numpy(), vn, atol=1e-5)


def test_neural_agent_only_plays_legal_actions():
    w = PolicyNet().export()
    agent = NeuralAgent(0, w, record=True, equity_samples=8)
    seen = []

    class Spy(Agent):
        def act(self, obs):
            seen.append(legal_mask(obs))
            return RandomAgent(0).act(obs)

    rng = random.Random(4)
    for _ in range(40):
        rec = play_hand([agent] + [RandomAgent(i) for i in range(5)], new_deck(rng))
        assert sum(rec.payoffs) == 0
    assert agent.buffer
    for x, mask, a, lp, v, r in agent.buffer:
        assert mask[a] and mask[1]
