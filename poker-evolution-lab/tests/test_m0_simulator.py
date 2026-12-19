"""M0 gate: rules, settlement, information isolation, replay and duplicate dealing."""
import dataclasses
import random

import pytest

from poker.agents.base import Agent
from poker.agents.opponents import OPPONENTS, CallingStation, RandomAgent
from poker.environment.actions import CALL, FOLD, RAISE, Action
from poker.environment.game import play_hand
from poker.strategy.cards import DECK, new_deck
from tournaments.runner import deck_for
from tournaments.seating import rotations


class Scripted(Agent):
    """Plays a fixed list of actions, then checks/calls."""

    def __init__(self, script):
        super().__init__(0)
        self.script = list(script)

    def act(self, obs):
        return self.script.pop(0) if self.script else Action(CALL)


class Spy(Agent):
    """Records everything it is shown."""

    def __init__(self, seed=0):
        super().__init__(seed)
        self.seen_obs = []
        self.seen_results = []
        self.inner = RandomAgent(seed)

    def act(self, obs):
        self.seen_obs.append(obs)
        return self.inner.act(obs)

    def end_hand(self, result):
        self.seen_results.append(result)


def _cards_in(obj) -> set[str]:
    found = set()
    if isinstance(obj, str):
        if obj in DECK:
            found.add(obj)
    elif dataclasses.is_dataclass(obj):
        for f in dataclasses.fields(obj):
            found |= _cards_in(getattr(obj, f.name))
    elif isinstance(obj, (list, tuple)):
        for x in obj:
            found |= _cards_in(x)
    return found


def test_chips_conserved_many_hands():
    rng = random.Random(3)
    agents = [RandomAgent(i) for i in range(6)]
    for _ in range(500):
        rec = play_hand(agents, new_deck(rng))
        assert sum(rec.payoffs) == 0
        assert all(p >= -10000 for p in rec.payoffs)


def test_agents_never_see_other_hole_cards():
    rng = random.Random(5)
    spies = [Spy(i) for i in range(6)]
    for _ in range(300):
        rec = play_hand(spies, new_deck(rng))
        for seat, spy in enumerate(spies):
            others = {c for s, h in enumerate(rec.hole) if s != seat for c in h}
            for obs in spy.seen_obs:
                leaked = _cards_in(obs) & others
                assert not leaked, f"seat {seat} saw {leaked}"
            res = spy.seen_results[-1]
            for s, shown in enumerate(res.shown):
                if s != seat and not rec.showdown[s]:
                    assert shown is None, "a hand that did not reach showdown was revealed"
            spy.seen_obs.clear()


def test_side_pot_settlement():
    # Seat 0 short-stacked all-in with the best hand; seats 1 and 2 build a side pot that seat 1 wins.
    deck = ["As", "Ad", "Ks", "Kd", "Qs", "Qd",  # holes: seat0 AA, seat1 KK, seat2 QQ
            "2c", "3h", "7c", "9d", "2h", "4s", "3c", "8h"]  # burn, flop 3h 7c 9d, burn, turn 4s, burn, river 8h
    deck += [c for c in DECK if c not in deck]
    agents = [Scripted([Action(RAISE, 1000)]), Scripted([Action(RAISE, 3000)]), Scripted([])]
    rec = play_hand(agents, deck, stacks=[1000, 5000, 5000], sb=50, bb=100, players=["a", "b", "c"])
    # Main pot 3 x 1000 to AA; side pot 2 x 2000 to KK.
    assert rec.payoffs == [2000, 1000, -3000]


def test_illegal_choices_are_corrected():
    class AlwaysFold(Agent):
        def act(self, obs):
            return Action(FOLD)

    class HugeRaise(Agent):
        def act(self, obs):
            return Action(RAISE, 10 ** 9)

    rec = play_hand([AlwaysFold(), HugeRaise(), CallingStation()], new_deck(random.Random(1)))
    assert sum(rec.payoffs) == 0
    # The big blind folding with a free check must become a check; the huge raise is clamped to all-in.
    for e in rec.history:
        assert not (e.kind == FOLD and e.to_call == 0)


def test_seeded_replay_is_exact():
    def run():
        rng = random.Random(11)
        agents = [OPPONENTS[k](i) for i, k in enumerate(["random", "station", "tight", "aggressive",
                                                          "balanced", "random"])]
        out = []
        for _ in range(60):
            rec = play_hand(agents, new_deck(rng))
            out.append((rec.payoffs, [(e.seat, e.kind, e.amount) for e in rec.history], rec.board))
        return out

    assert run() == run()


def test_duplicate_deal_each_agent_holds_each_seat_once():
    deck = deck_for(7, 0)
    held = {a: [] for a in range(6)}
    for rot in rotations(6):
        class Rec(Agent):
            def act(self, obs):
                return Action(CALL)
        seated = [Rec() for _ in range(6)]
        rec = play_hand(seated, deck)
        for seat, a in enumerate(rot):
            held[a].append((seat, tuple(rec.hole[seat])))
    seat_cards = {seat: tuple(deck[2 * seat:2 * seat + 2]) for seat in range(6)}
    for a, items in held.items():
        assert sorted(s for s, _ in items) == list(range(6))
        for seat, cards in items:
            assert cards == seat_cards[seat]
    assert deck_for(7, 0) == deck_for(7, 0) and deck_for(7, 0) != deck_for(7, 1)
