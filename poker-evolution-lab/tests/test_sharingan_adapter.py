"""SHARINGAN adapter: request built from public info only, consistent stacks, local server only."""
import random

import pytest

from poker.agents.base import Agent
from poker.agents.opponents import AggressiveAgent, CallingStation
from poker.agents.sharingan import SharinganAgent, to_request
from poker.environment.game import play_hand
from tournaments.runner import deck_for


class Spy(Agent):
    def __init__(self, inner):
        super().__init__(0)
        self.inner, self.obs = inner, []

    def act(self, obs):
        self.obs.append(obs)
        return self.inner.act(obs)


def test_request_is_consistent_and_public():
    spies = [Spy(AggressiveAgent(i) if i % 2 else CallingStation(i)) for i in range(6)]
    for k in range(30):
        deck = deck_for(1001, k)
        rec = play_hand(spies, deck, rng=random.Random(k))
        for s in spies:
            for o in s.obs:
                r = to_request(o, "h", 1, False)
                assert all(p["stack_start"] == 10000 for p in r["players"]), r["players"]
                assert r["hole_cards"] == list(o.hole) and r["hero_seat"] == o.seat
                others = {c for i, h in enumerate(rec.hole) if i != o.seat for c in h}
                assert not others & set(r["hole_cards"] + r["board"])  # no hidden cards leak
                assert len(r["history"]) == len(o.history)
            s.obs.clear()


def test_local_only():
    with pytest.raises(ValueError):
        SharinganAgent(0, "http://arena.sharingan.poker")
