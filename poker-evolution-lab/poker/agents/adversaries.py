"""Development adversaries for adaptive agents (dev pool only; separate code from the held-out Switcher).

BaitSwitch: plays like a calling station for `bait` hands (inviting thin value bets and fewer bluffs),
then like a maniac for `punish` hands (punishing a model that still believes it is a station), repeating.
Phases have random lengths so a fixed period can't be learned. ShowBluffer: bluffs heavily early
(building a 'bluffer' read), then stops bluffing and only bets strong hands (punishing hero-calls).
"""
from __future__ import annotations

from .base import Agent
from .opponents import AggressiveAgent, CallingStation, TightAgent


class BaitSwitch(Agent):
    name = "baitswitch"

    def __init__(self, seed: int = 0, bait=(40, 80), punish=(30, 60)):
        super().__init__(seed)
        self.station, self.maniac = CallingStation(seed), AggressiveAgent(seed + 1)
        self.bait, self.punish = bait, punish
        self.left, self.mode = 0, None

    def new_hand(self, seat, n):
        super().new_hand(seat, n)
        if self.left <= 0:
            self.mode = "punish" if self.mode == "bait" else "bait"
            lo, hi = self.bait if self.mode == "bait" else self.punish
            self.left = self.rng.randint(lo, hi)
        self.left -= 1

    def act(self, obs):
        inner = self.station if self.mode == "bait" else self.maniac
        inner.rng = self.rng
        return inner.act(obs)


class ShowBluffer(Agent):
    name = "showbluffer"

    def __init__(self, seed: int = 0, bluff_hands: int = 150):
        super().__init__(seed)
        self.loose, self.tight = AggressiveAgent(seed), TightAgent(seed + 1)
        self.hands, self.bluff_hands = 0, bluff_hands

    def new_hand(self, seat, n):
        super().new_hand(seat, n)
        self.hands += 1

    def act(self, obs):
        inner = self.loose if self.hands <= self.bluff_hands else self.tight
        inner.rng = self.rng
        return inner.act(obs)
