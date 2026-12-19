"""Selective fallback: information boundary of the deployable path, and oracle replay determinism.

Tests that talk to SHARINGAN are skipped unless a local sharingan-serve answers on 127.0.0.1:8090.
"""
import dataclasses
import http.client
import random

import numpy as np
import pytest

from poker.environment.game import play_hand
from poker.environment.observations import Obs
from poker.strategy.cards import new_deck
from tournaments.opponents import make

PORT = 8090


def _server():
    try:
        c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=2)
        c.request("GET", "/v1/info")
        return c.getresponse().status == 200
    except OSError:
        return False


needs_server = pytest.mark.skipif(not _server(), reason="no local sharingan-serve")


def test_observation_carries_no_hidden_information():
    """Router features are computed from Obs only; Obs has the agent's own cards and public state only."""
    names = {f.name for f in dataclasses.fields(Obs)}
    assert names.isdisjoint({"holes", "deck", "opponent_holes", "future_board", "payoffs", "outcome"})


class _Grab:
    """Wraps the fallback subject and keeps the feature vector of its first decision."""

    def __init__(self, inner):
        self.inner, self.x = inner, None
        orig = inner.features

        def spy(obs, resp, a_ex):
            v = orig(obs, resp, a_ex)
            if self.x is None:
                self.x = v.copy()
            return v
        inner.features = spy


@needs_server
def test_router_features_ignore_hidden_cards_and_future_board():
    """Two decks that differ only in opponents' hole cards and the board: the subject (first to act preflop,
    seat 2 of 6) must compute bit-identical router features at its first decision."""
    base = new_deck(random.Random(5))
    mine = base[4:6]  # seat 2's hole cards
    rest = [c for c in base if c not in mine]
    other = list(rest)
    random.Random(9).shuffle(other)
    deck2 = other[:4] + mine + other[4:]
    assert deck2[4:6] == base[4:6] and deck2 != base
    xs = []
    for deck in (base, deck2):
        agents = [make(s, 11 + i) for i, s in enumerate(
            ["station", "station", f"fallback:{PORT},router,results/fallback_router.json", "tight", "tight", "tight"])]
        for i, a in enumerate(agents):
            a.rng.seed(1000 + i)
        g = _Grab(agents[2])
        play_hand(agents, deck, rng=random.Random(0))
        xs.append(g.x)
    assert xs[0] is not None and np.array_equal(xs[0], xs[1])


@needs_server
def test_deployable_modes_never_call_the_oracle():
    def boom(*a):
        raise AssertionError("oracle reached from a deployable mode")
    for spec in (f"fallback:{PORT},router,results/fallback_router.json", f"fallback:{PORT},thresh,0.02"):
        agents = [make(spec, 1)] + [make(s, 2 + i) for i, s in enumerate(["random", "station", "tight", "aggressive", "balanced"])]
        agents[0].oracle = boom
        for k in range(30):
            play_hand(agents, new_deck(random.Random(k)), rng=random.Random(k))


@needs_server
def test_oracle_labelling_replays_exactly_and_pairs_with_runner():
    """label_only oracle runs play E1-A, so they must equal the plain e1a wrapper run on the same seed, and
    _work_oracle asserts that replaying the real choices reproduces each real hand."""
    from research.fallback_router import run_oracle
    from tournaments.runner import run_match
    L = ["random", "station", "tight", "aggressive", "balanced"]
    m, rows = run_oracle([f"fallback:{PORT},oracle,0"] + L, 6, 10999, label_only=True, workers=1, chunk=6)
    r = run_match([f"fallback:{PORT},e1a,0"] + L, 6, 10999, workers=1, chunk=6)
    assert m["_blocks"] == r["_blocks"] and rows
    assert all(set(x) == {"x", "d", "street"} for x in rows)
