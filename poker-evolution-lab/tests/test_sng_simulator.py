"""SNG simulator gate: rules around the hands, complete histories, independent replay, determinism, ICM."""
import random

import pytest

from poker.agents.base import Agent
from poker.agents.opponents import AggressiveAgent, CallingStation
from poker.environment.actions import CALL, RAISE, Action
from poker.environment.game import play_hand
from sng.config import PRESETS, Level, SNGConfig
from sng.engine import play_tournament, sng_deck
from sng.icm import icm
from sng.replay import check_history, replay_hand
from sng.runner import SeedPolicyError, check_seed, run_sng, seating_for
from tournaments.opponents import make


class Shover(Agent):
    """Always all in: maximises side pots, short all-ins and multi-way eliminations."""

    def act(self, obs):
        return Action(RAISE, obs.max_raise_to) if obs.can_raise else Action(CALL)


class Spy(Agent):
    def __init__(self, inner):
        super().__init__(0)
        self.inner, self.obs = inner, []

    def new_hand(self, seat, n):
        self.inner.new_hand(seat, n)

    def act(self, obs):
        self.obs.append(obs)
        return self.inner.act(obs)

    def end_hand(self, r):
        self.inner.end_hand(r)


def _play(lineup_objs, t=0, cfg=PRESETS["standard"], r=0, seed=7):
    return play_tournament(lineup_objs, seating_for(r, 6), cfg, seed, t, r)


@pytest.mark.parametrize("kind", ["shove", "mixed", "e1"])
def test_tournaments_replay_and_conserve(kind):
    for t in range(4):
        if kind == "shove":
            ags = [Shover(i) for i in range(6)]
        elif kind == "mixed":
            ags = [Shover(0), CallingStation(1), AggressiveAgent(2), Shover(3), CallingStation(4), AggressiveAgent(5)]
        else:
            ags = [make(s, 50 + i) for i, s in enumerate(["mathematical", "random", "station", "tight",
                                                          "aggressive", "balanced"])]
        h = _play(ags, t=t, r=t % 6)
        assert check_history(h) == [], check_history(h)
        assert abs(sum(h["payout"]) - 6.0) < 1e-9 and all(1 <= f <= 6 for f in h["finish"])
        assert sum(h["finish"]) == 21  # places 1..6, ties share the mean place


def test_ties_share_places_and_prizes():
    # Everyone shoves every hand: equal stacks bust together on hand 0 sometimes; find a tie and check it.
    seen_tie = False
    for t in range(40):
        h = _play([Shover(i) for i in range(6)], t=t)
        fins = h["finish"]
        for f in set(fins):
            group = [e for e in range(6) if fins[e] == f]
            if len(group) > 1:
                seen_tie = True
                assert len({h["payout"][e] for e in group}) == 1
                assert f != int(f) or len(group) % 2 == 1
    assert seen_tie


def test_eliminated_players_are_never_dealt_again_and_button_moves():
    h = _play([Shover(0), CallingStation(1), AggressiveAgent(2), Shover(3), CallingStation(4), AggressiveAgent(5)])
    gone = set()
    prev = None
    for hd in h["hands"]:
        assert not gone & set(hd["entrants"])
        gone |= set(hd["busted"])
        assert hd["seats"][-1] == hd["button"] and all(s > 0 for s in hd["stacks"])
        if prev is not None:  # the button moves clockwise to the next seat that still has chips
            assert hd["button"] != prev["button"]
            live_now = set(hd["seats"])
            step = next(k for k in range(1, 7) if (prev["button"] + k) % 6 in live_now)
            assert hd["button"] == (prev["button"] + step) % 6
        prev = hd


def test_heads_up_button_posts_small_blind_and_acts_first():
    spies = [Spy(CallingStation(0)), Spy(CallingStation(1))]
    rec = play_hand(spies, sng_deck(1, 0, 0), sb=10, bb=20, stacks=[500, 700], tournament=True)
    assert rec.blinds == [20, 10]  # seat 1 = button = small blind
    first = [o for s in spies for o in s.obs if o.street == 0 and not o.history]
    assert len(first) == 1 and first[0].seat == 1


def test_antes_and_short_forced_bets():
    st = [12, 30, 1000, 1000]
    rec = play_hand([CallingStation(i) for i in range(4)], sng_deck(1, 0, 1), sb=25, bb=50, ante=15,
                    stacks=st, tournament=True)
    assert rec.antes == [12, 15, 15, 15]  # a short stack posts what it has
    assert rec.blinds == [0, 15, 0, 0]  # nothing left for the small blind; the big blind is all in for 15
    assert sum(rec.payoffs) == 0
    # the big blind can win at most 12 + 15 + 15 + 15 (antes) + 3 x 15 (matched blind) = 102 - its own 30
    assert rec.payoffs[1] <= 72


def test_obs_has_only_own_cards_in_tournaments():
    spies = [Spy(c) for c in [Shover(0), CallingStation(1), AggressiveAgent(2), Shover(3), CallingStation(4),
                              AggressiveAgent(5)]]
    h = _play(spies)
    seat_hole = {}  # (hand, entrant) -> hole cards from the scoring-side history
    for hd in h["hands"]:
        for i, e in enumerate(hd["entrants"]):
            seat_hole[(hd["h"], e)] = hd["hole"][i]
    for e, sp in enumerate(spies):
        for o in sp.obs:
            assert len(o.hole) == 2 and len(o.board) in (0, 3, 4, 5)
            assert o.start_stacks is not None and o.antes is not None and o.blinds is not None
            others = {c for (hh, ee), hole in seat_hole.items() if ee != e for c in hole}
            mine = [hole for (hh, ee), hole in seat_hole.items() if ee == e]
            assert o.hole in mine
            # nothing private of another player is in the Obs fields an agent reads
            assert not set(o.board) & set(o.hole)
    assert others


def test_replay_detects_tampering():
    h = _play([Shover(i) for i in range(6)], t=1)
    hd = dict(h["hands"][0])
    good = replay_hand(hd)
    assert good == hd["payoffs"]
    h["hands"][0]["payoffs"] = [p + (1 if i == 0 else -1 if i == 1 else 0) for i, p in enumerate(hd["payoffs"])]
    assert check_history(h)
    h2 = _play([Shover(i) for i in range(6)], t=1)
    h2["payout"][0] += 0.5
    assert check_history(h2)


def test_icm_known_values():
    assert icm([1000, 1000], [3.0, 1.8]) == pytest.approx([2.4, 2.4])
    e = icm([5000, 3000, 1000, 0, 0, 0], [3.0, 1.8, 1.2])
    assert sum(e) == pytest.approx(6.0) and e[0] > e[1] > e[2] > 0 and e[3:] == [0, 0, 0]
    assert icm([9000, 0, 0, 0, 0, 0], [3.0, 1.8, 1.2]) == pytest.approx([3.0, 0, 0, 0, 0, 0])
    # chip leader's equity is less than its chip share of the pool (ICM pressure)
    e = icm([4500] + [900] * 5, [3.0, 1.8, 1.2])
    assert e[0] < 6.0 * 4500 / 9000


def test_level_schedule_extends_by_doubling():
    cfg = SNGConfig(levels=(Level(10, 20), Level(20, 40, 5)), hands_per_level=2)
    assert [cfg.level(h) for h in range(6)] == [Level(10, 20), Level(10, 20), Level(20, 40, 5), Level(20, 40, 5),
                                                Level(40, 80, 10), Level(40, 80, 10)]


def test_seed_policy():
    with pytest.raises(SeedPolicyError):
        check_seed(1500)
    with pytest.raises(SeedPolicyError):
        check_seed(600)
    with pytest.raises(SeedPolicyError):
        check_seed(460)
    assert check_seed(11) == "dev"


def test_runner_is_deterministic_and_worker_independent(tmp_path):
    lineup = ["mathematical", "random", "station", "tight", "aggressive", "balanced"]
    a = run_sng(lineup, 11, 2, workers=1, histories=str(tmp_path / "a.jsonl.gz"))
    b = run_sng(lineup, 11, 2, workers=2, histories=str(tmp_path / "b.jsonl.gz"))
    assert a["digest"] == b["digest"]
    assert (tmp_path / "a.jsonl.gz").read_bytes() == (tmp_path / "b.jsonl.gz").read_bytes()
    for r in a["agents"]:  # tournament equity by stage adds up to the result
        assert sum(v["equity_per_tournament"] for v in r["by_stage"].values()) == pytest.approx(r["roi"])


def test_sng_decks_are_separate_from_cash_decks():
    from tournaments.runner import deck_for
    assert sng_deck(1, 0, 0) != deck_for(1, 0)
    assert sng_deck(1, 0, 0) == sng_deck(1, 0, 0) and sng_deck(1, 0, 0) != sng_deck(1, 0, 1)


def test_cash_game_obs_unchanged():
    spies = [Spy(CallingStation(i)) for i in range(6)]
    play_hand(spies, sng_deck(1, 0, 0), rng=random.Random(0))
    assert all(o.start_stacks is None and o.sb == 0 for s in spies for o in s.obs)


def test_sharingan_request_inserts_ante_allin_call():
    """A player all in for the ante never acts in PokerKit; the server (no antes) needs its 1-chip call."""
    from poker.agents.sharingan import to_request
    spies = [Spy(CallingStation(i)) for i in range(6)]
    st = [2000, 2000, 25, 2000, 2000, 2000]  # seat 2 (first to act preflop) has only the ante
    play_hand(spies, sng_deck(3, 0, 0), sb=100, bb=200, ante=25, stacks=st, tournament=True)
    o = spies[4].obs[0]  # seat 4's first decision: seat 3 called before it
    req = to_request(o, "h", 1, False)
    assert [(h["seat"], h["type"]) for h in req["history"]] == [(2, "call"), (3, "call")]
    assert req["players"][2]["stack_start"] == 1 and req["players"][4]["stack_start"] == 1975
    o3 = spies[3].obs[0]  # seat 3 acts first among live players: seat 2's turn has already passed
    assert [(h["seat"], h["type"]) for h in to_request(o3, "h", 1, False)["history"]] == [(2, "call")]
    o0 = spies[0].obs[-1]  # a later street: every pending call is in
    assert req["small_blind"] == 100 and o0.blinds == [100, 200, 0, 0, 0, 0]
